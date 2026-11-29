"""Static .tflite profiling stage orchestrator (zero TensorFlow, atomic CAS persistence)."""

from __future__ import annotations

import json
import math
import platform
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core._tflite_schema import TFLITE_SCHEMA_VERSION_NOTE
from edgeforge_core.arena_estimator import (
    ARENA_ALIGNMENT_BYTES,
    PER_TENSOR_OVERHEAD_BYTES,
    estimate_tensor_arena,
)
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    ProfileCliData,
    ProfileCliEnvelope,
    StructuredError,
    build_stage_failure_error,
)
from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.mcu_targets import McuTargetProfile, resolve_mcu_targets
from edgeforge_core.ops_compat import (
    TflmOpsCatalog,
    analyze_model_compatibility,
    discover_default_catalog_path,
    load_tflm_ops_catalog,
)
from edgeforge_core.profile_report import (
    build_profile_report,
    format_profile_summary,
    infer_variant_from_inspection,
    sanitize_safe_id,
)
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    ArtifactDigest,
    ProfileReport,
    ProfileVariantName,
    RunStageManifest,
    ToolchainLock,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.store import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
)
from edgeforge_core.tflite_flatbuffer import inspect_tflite_flatbuffer
from edgeforge_core.verdict import evaluate_targets

PLANNER_VERSION = "1.0.0"

VALID_PROFILE_VARIANTS: tuple[ProfileVariantName, ...] = (
    "fp32",
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
    "unknown",
)

_RUN_VARIANT_PRIORITY: tuple[ProfileVariantName, ...] = (
    "int8_full",
    "int8_full_floatio",
    "int8_dynamic",
    "fp16",
    "fp32",
)


@dataclass(frozen=True)
class _ResolvedProfileTarget:
    variant: ProfileVariantName
    path: Path
    digest: ArtifactDigest


def _is_standalone_file_target(target: str | Path, model_path: Path | None) -> bool:
    if model_path is not None or isinstance(target, Path):
        return True
    if target.endswith(".tflite") or "/" in target or "\\" in target or target.startswith("."):
        return True
    return Path(target).is_file()


def _parse_manifest_timestamp(manifest_file: Path) -> datetime:
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        raw_ts = payload.get("timestamp_utc")
        if isinstance(raw_ts, str) and raw_ts:
            normalized = raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts
            dt = datetime.fromisoformat(normalized)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return datetime.fromtimestamp(manifest_file.stat().st_mtime, tz=UTC)


def _find_latest_stage_manifest(
    artifacts_root: Path,
    model_id: str,
    stage: str,
) -> tuple[str, Path] | None:
    model_dir = artifacts_root / model_id
    if not model_dir.is_dir():
        return None
    candidates: list[tuple[datetime, int, str, Path]] = []
    for run_dir in model_dir.iterdir():
        if not run_dir.is_dir():
            continue
        manifest_file = run_dir / stage / "manifest.json"
        if manifest_file.is_file():
            ts = _parse_manifest_timestamp(manifest_file)
            candidates.append((ts, manifest_file.stat().st_mtime_ns, run_dir.name, manifest_file))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    latest = candidates[-1]
    return latest[2], latest[3]


def _verify_artifact_file(
    digest: ArtifactDigest,
    workspace_root: Path,
    model_id: str,
) -> Path:
    raw_p = Path(digest.path_rel)
    path = raw_p if raw_p.is_absolute() else (workspace_root / raw_p)
    if not path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Required .tflite artifact {digest.name!r} missing at {digest.path_rel}.",
                remediation=f"Re-run `edgeforge convert {model_id}` and `edgeforge quantize`.",
            )
        )
    actual_sha = compute_sha256(path)
    if actual_sha != digest.sha256:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"Artifact {digest.name!r} failed SHA-256 verification "
                    f"(expected {digest.sha256[:12]}, got {actual_sha[:12]})."
                ),
                remediation=f"Re-run `edgeforge convert {model_id} --force` and `quantize`.",
            )
        )
    return path


def _load_available_run_variants(
    *,
    artifacts_root: Path,
    workspace_root: Path,
    model_id: str,
    active_run_id: str,
) -> dict[ProfileVariantName, _ResolvedProfileTarget]:
    available: dict[ProfileVariantName, _ResolvedProfileTarget] = {}

    conv_manifest_path = artifacts_root / model_id / active_run_id / "convert" / "manifest.json"
    if conv_manifest_path.is_file():
        try:
            conv_manifest = RunStageManifest.model_validate_json(
                conv_manifest_path.read_text(encoding="utf-8")
            )
        except Exception as exc:  # noqa: BLE001
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="profile",
                    message=f"Corrupted convert manifest for {model_id}/{active_run_id}: {exc}",
                    raw_log=str(exc),
                    remediation=f"Re-run `edgeforge convert {model_id} --force`.",
                )
            ) from exc
        fp32_digest = next((o for o in conv_manifest.outputs if o.name == "fp32_tflite"), None)
        if fp32_digest is not None:
            fp32_path = _verify_artifact_file(fp32_digest, workspace_root, model_id)
            available["fp32"] = _ResolvedProfileTarget(
                variant="fp32",
                path=fp32_path,
                digest=fp32_digest,
            )

    q_manifests: list[RunStageManifest] = []
    agg_path = artifacts_root / model_id / active_run_id / "quantize" / "manifest.json"
    if agg_path.is_file():
        try:
            q_manifests.append(
                RunStageManifest.model_validate_json(agg_path.read_text(encoding="utf-8"))
            )
        except Exception as exc:  # noqa: BLE001
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="profile",
                    message=f"Corrupted quantize manifest for {model_id}/{active_run_id}: {exc}",
                    raw_log=str(exc),
                    remediation=f"Re-run `edgeforge quantize {model_id} --force`.",
                )
            ) from exc
    else:
        for mode_name in ("fp16", "int8_dynamic", "int8_full", "int8_full_floatio"):
            sub_path = (
                artifacts_root
                / model_id
                / active_run_id
                / f"quantize_{mode_name}"
                / "manifest.json"
            )
            if sub_path.is_file():
                try:
                    q_manifests.append(
                        RunStageManifest.model_validate_json(sub_path.read_text(encoding="utf-8"))
                    )
                except Exception as exc:  # noqa: BLE001
                    raise EdgeForgeConvertError(
                        build_stage_failure_error(
                            stage="profile",
                            message=(
                                f"Corrupted quantize_{mode_name} manifest for "
                                f"{model_id}/{active_run_id}: {exc}"
                            ),
                            raw_log=str(exc),
                            remediation=f"Re-run `edgeforge quantize {model_id} --force`.",
                        )
                    ) from exc

    for q_manifest in q_manifests:
        for q_var in q_manifest.variants or []:
            v_digest = ArtifactDigest(
                name=f"{q_var.variant}_tflite",
                path_rel=q_var.tflite_path_rel,
                sha256=q_var.model_sha256,
                size_bytes=q_var.file_size_bytes,
            )
            v_path = _verify_artifact_file(v_digest, workspace_root, model_id)
            available[q_var.variant] = _ResolvedProfileTarget(
                variant=q_var.variant,
                path=v_path,
                digest=v_digest,
            )

    return available


def _resolve_run_target(
    *,
    artifacts_root: Path,
    workspace_root: Path,
    model_id: str,
    run_id: str | None,
    requested_variant: ProfileVariantName | None,
) -> tuple[str, _ResolvedProfileTarget]:
    if run_id is not None:
        active_run_id = run_id
    else:
        found = _find_latest_stage_manifest(
            artifacts_root, model_id, "quantize"
        ) or _find_latest_stage_manifest(artifacts_root, model_id, "convert")
        if found is None:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="profile",
                    message=f"No completed convert or quantize run found for {model_id!r}.",
                    remediation=(
                        f"Run `edgeforge convert {model_id}` and `edgeforge quantize {model_id}` "
                        "first, or pass a direct .tflite file path."
                    ),
                )
            )
        active_run_id = found[0]

    available = _load_available_run_variants(
        artifacts_root=artifacts_root,
        workspace_root=workspace_root,
        model_id=model_id,
        active_run_id=active_run_id,
    )
    if not available:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"No .tflite artifacts found for {model_id!r} under run {active_run_id!r}.",
                remediation=(
                    f"Run `edgeforge convert {model_id} --run-id {active_run_id}` before profiling."
                ),
            )
        )

    if requested_variant is not None and requested_variant != "unknown":
        chosen = available.get(requested_variant)
        if chosen is None:
            known = ", ".join(sorted(available.keys()))
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="profile",
                    message=(
                        f"Variant {requested_variant!r} not found for "
                        f"{model_id}/{active_run_id} (available: {known})."
                    ),
                    remediation=f"Pass `--variant` from: {known}.",
                )
            )
        return active_run_id, chosen

    for candidate_var in _RUN_VARIANT_PRIORITY:
        if candidate_var in available:
            return active_run_id, available[candidate_var]

    first_key = sorted(available.keys())[0]
    return active_run_id, available[first_key]


def _build_core_tool_versions(lock: ToolchainLock) -> dict[str, str]:
    versions: dict[str, str] = {
        "edgeforge_core": CORE_VERSION,
        "python": platform.python_version(),
        "planner": PLANNER_VERSION,
        "tflite_schema": TFLITE_SCHEMA_VERSION_NOTE,
    }
    core_env = lock.environments.get("core")
    if core_env is not None:
        versions["core.python"] = core_env.python_version
        for pkg_name, pkg_ver in core_env.packages.items():
            versions[f"core.{pkg_name}"] = pkg_ver
    return versions


def _try_restore_cached_profile(
    store: ArtifactStore,
    *,
    cached: dict[str, Any],
    active_run_id: str,
    variant_dir: Path,
    tmp_dir: Path,
) -> tuple[ProfileReport, ArtifactDigest, ArtifactDigest, dict[str, str]] | None:
    outputs_raw = cached.get("outputs")
    tool_versions_raw = cached.get("tool_versions")
    if not isinstance(outputs_raw, list) or not isinstance(tool_versions_raw, dict):
        return None
    by_name = {
        entry["name"]: entry
        for entry in outputs_raw
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    if "profile_json" not in by_name or "profile_summary" not in by_name:
        return None

    prof_sha = str(by_name["profile_json"].get("sha256") or "")
    sum_sha = str(by_name["profile_summary"].get("sha256") or "")
    if len(prof_sha) != 64 or len(sum_sha) != 64:
        return None

    try:
        prof_blob = store.cas_blob_path(prof_sha)
        sum_blob = store.cas_blob_path(sum_sha)
        if not prof_blob.is_file() or compute_sha256(prof_blob) != prof_sha:
            return None
        if not sum_blob.is_file() or compute_sha256(sum_blob) != sum_sha:
            return None

        cached_report = ProfileReport.model_validate_json(prof_blob.read_text(encoding="utf-8"))
        if cached_report.run_id == active_run_id:
            report = cached_report
            prof_digest = store.restore_cas_output(
                prof_sha, "profile_json", variant_dir / "profile.json"
            )
            sum_digest = store.restore_cas_output(
                sum_sha, "profile_summary", variant_dir / "summary.md"
            )
        else:
            report = cached_report.model_copy(update={"run_id": active_run_id})
            summary_text = format_profile_summary(report)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            prof_tmp = tmp_dir / "profile.json.tmp"
            sum_tmp = tmp_dir / "summary.md.tmp"
            atomic_write_json(prof_tmp, report.model_dump(mode="json"))
            atomic_write_text(sum_tmp, summary_text)
            prof_digest = store.store_stage_output(
                prof_tmp, "profile_json", variant_dir / "profile.json"
            )
            sum_digest = store.store_stage_output(
                sum_tmp, "profile_summary", variant_dir / "summary.md"
            )

        versions = {str(k): str(v) for k, v in tool_versions_raw.items()}
        versions.setdefault("edgeforge_core", CORE_VERSION)
        versions.setdefault("python", platform.python_version())
        return report, prof_digest, sum_digest, versions
    except (OSError, ValidationError, ValueError, KeyError):
        return None


def _persist_failed_run_stage(stage_dir: Path, err: StructuredError) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage_dir / "stage.log"
    entry = f"[{utc_now_iso()}] ERROR profile: {err.message}\n"
    if not log_path.is_file() or log_path.stat().st_size == 0:
        extra = f"{err.log_excerpt}\n" if err.log_excerpt else ""
        atomic_write_text(log_path, entry + extra)
    else:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)
    atomic_write_json(stage_dir / "error.json", err.model_dump(mode="json"))


def _validate_target_overrides(
    *,
    reserved_sram_pct: float | None,
    margin_threshold_pct: float | None,
) -> tuple[float | None, float | None]:
    if reserved_sram_pct is not None and (
        isinstance(reserved_sram_pct, bool)
        or not math.isfinite(reserved_sram_pct)
        or not (0.0 <= reserved_sram_pct <= 90.0)
    ):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"Invalid reserved_sram_pct override {reserved_sram_pct!r}: "
                    "must be finite and within [0, 90]."
                ),
                remediation="Pass --reserved-sram-pct in the inclusive range [0, 90].",
            )
        )
    if margin_threshold_pct is not None and (
        isinstance(margin_threshold_pct, bool)
        or not math.isfinite(margin_threshold_pct)
        or not (0.0 < margin_threshold_pct <= 90.0)
    ):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"Invalid margin_threshold_pct override {margin_threshold_pct!r}: "
                    "must be finite and within (0, 90]."
                ),
                remediation="Pass --margin-threshold-pct strictly > 0 and <= 90.",
            )
        )
    return (
        float(reserved_sram_pct) if reserved_sram_pct is not None else None,
        float(margin_threshold_pct) if margin_threshold_pct is not None else None,
    )


def _flatten_target_names(targets: list[str] | None) -> list[str]:
    if not targets:
        return []
    return [part.strip() for item in targets for part in item.split(",")]


def _profile_via_run_store(
    *,
    store: ArtifactStore,
    art_root: Path,
    model_id: str,
    active_run_id: str,
    resolved_variant: ProfileVariantName,
    tflite_path: Path,
    input_digest: ArtifactDigest,
    core_versions: dict[str, str],
    seed: int,
    force: bool,
    git_info: Any,
    t_start: float,
    output_path: Path | None,
    target_profiles: list[McuTargetProfile],
    target_digests: list[ArtifactDigest],
    ops_catalog: TflmOpsCatalog,
    ops_catalog_sha256: str,
    catalog_digest: ArtifactDigest,
    reserved_sram_pct: float | None,
    margin_threshold_pct: float | None,
) -> tuple[ProfileCliEnvelope, Path]:
    stage_dir = store.stage_dir(model_id, active_run_id, "profile")
    variant_dir = stage_dir / resolved_variant
    tmp_dir = art_root / model_id / active_run_id / ".tmp_profile"

    target_names = [prof.name for prof in target_profiles]
    all_input_digests = [input_digest, catalog_digest, *target_digests]
    shared_params: dict[str, Any] = {
        "variant": resolved_variant,
        "planner_version": PLANNER_VERSION,
        "alignment_bytes": ARENA_ALIGNMENT_BYTES,
        "per_tensor_overhead_bytes": PER_TENSOR_OVERHEAD_BYTES,
        "targets": target_names,
        "reserved_sram_pct": reserved_sram_pct,
        "margin_threshold_pct": margin_threshold_pct,
        "tflm_ops_list_version": ops_catalog.tflm_version,
        "ops_catalog_sha256": ops_catalog_sha256,
    }

    stage_input_hash = store.compute_stage_input_hash(
        stage="profile",
        model_id=model_id,
        input_digests=all_input_digests,
        manifest_subset=shared_params,
        tool_versions=core_versions,
        seed=seed,
    )

    if not force:
        cached = store.lookup_stage_cache(stage_input_hash)
        if cached is not None:
            restored = _try_restore_cached_profile(
                store,
                cached=cached,
                active_run_id=active_run_id,
                variant_dir=variant_dir,
                tmp_dir=tmp_dir,
            )
            if restored is not None:
                c_report, prof_digest, sum_digest, c_versions = restored
                c_versions.setdefault("tflm_ops_list", ops_catalog.tflm_version)
                stage_outputs = [prof_digest, sum_digest]
                prior_found = _find_latest_stage_manifest(art_root, model_id, "profile")
                rerun_cmp = compute_rerun_comparison(
                    stage_outputs, prior_found[1] if prior_found else None
                )
                duration_sec = round(max(0.0, time.monotonic() - t_start), 4)
                manifest = RunStageManifest(
                    schema_version="1.4.0",
                    model_id=model_id,
                    run_id=active_run_id,
                    stage="profile",
                    inputs=all_input_digests,
                    outputs=stage_outputs,
                    tool_versions=c_versions,
                    parameters={
                        **shared_params,
                        "stage_input_hash": stage_input_hash,
                        "cache_hit": True,
                    },
                    seed=seed,
                    git=git_info,
                    timestamp_utc=utc_now_iso(),
                    duration_sec=duration_sec,
                    rerun_comparison=rerun_cmp,
                )
                atomic_write_json(stage_dir / "manifest.json", manifest.model_dump(mode="json"))
                (stage_dir / "error.json").unlink(missing_ok=True)
                if output_path is not None:
                    atomic_write_json(output_path.resolve(), c_report.model_dump(mode="json"))
                ArtifactStore.cleanup_scratch_dir(tmp_dir)
                return (
                    ProfileCliEnvelope(
                        schema_version="1.4.0",
                        command="profile",
                        ok=True,
                        data=ProfileCliData(
                            profile_path_rel=prof_digest.path_rel,
                            profile=c_report,
                            manifest=manifest,
                        ),
                        error=None,
                    ),
                    tmp_dir,
                )

    try:
        inspection = inspect_tflite_flatbuffer(tflite_path)
    except (OSError, ValueError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Failed parsing TFLite FlatBuffer {tflite_path.name}: {exc}",
                raw_log=str(exc),
                remediation=(
                    "Ensure the target file is a valid uncompressed TFLite v3 ('TFL3') binary."
                ),
            )
        ) from exc

    arena = estimate_tensor_arena(inspection)
    compat = analyze_model_compatibility(
        inspection,
        catalog=ops_catalog,
        catalog_sha256=ops_catalog_sha256,
        targets=target_profiles or None,
        variant=resolved_variant,
    )
    verdicts = (
        evaluate_targets(
            target_profiles,
            flash_used_bytes=max(1, inspection.file_size_bytes),
            arena=arena,
            reserved_sram_pct_override=reserved_sram_pct,
            margin_threshold_pct_override=margin_threshold_pct,
        )
        if target_profiles
        else []
    )
    report = build_profile_report(
        inspection,
        arena,
        model_id=model_id,
        run_id=active_run_id,
        variant=resolved_variant,
        compatibility=compat,
        target_verdicts=verdicts,
    )
    summary_text = format_profile_summary(report)

    tmp_dir.mkdir(parents=True, exist_ok=True)
    prof_tmp = tmp_dir / "profile.json.tmp"
    sum_tmp = tmp_dir / "summary.md.tmp"
    atomic_write_json(prof_tmp, report.model_dump(mode="json"))
    atomic_write_text(sum_tmp, summary_text)

    prof_digest = store.store_stage_output(prof_tmp, "profile_json", variant_dir / "profile.json")
    sum_digest = store.store_stage_output(sum_tmp, "profile_summary", variant_dir / "summary.md")
    stage_outputs = [prof_digest, sum_digest]

    store.save_stage_cache(
        stage_input_hash,
        {
            "stage": "profile",
            "variant": resolved_variant,
            "tool_versions": core_versions,
            "outputs": [d.model_dump(mode="json") for d in stage_outputs],
        },
    )

    prior_found = _find_latest_stage_manifest(art_root, model_id, "profile")
    rerun_cmp = compute_rerun_comparison(stage_outputs, prior_found[1] if prior_found else None)
    duration_sec = round(max(0.0, time.monotonic() - t_start), 4)
    manifest = RunStageManifest(
        schema_version="1.4.0",
        model_id=model_id,
        run_id=active_run_id,
        stage="profile",
        inputs=all_input_digests,
        outputs=stage_outputs,
        tool_versions=core_versions,
        parameters={
            **shared_params,
            "stage_input_hash": stage_input_hash,
            "cache_hit": False,
        },
        seed=seed,
        git=git_info,
        timestamp_utc=utc_now_iso(),
        duration_sec=duration_sec,
        rerun_comparison=rerun_cmp,
    )
    atomic_write_json(stage_dir / "manifest.json", manifest.model_dump(mode="json"))
    (stage_dir / "error.json").unlink(missing_ok=True)
    if output_path is not None:
        atomic_write_json(output_path.resolve(), report.model_dump(mode="json"))
    ArtifactStore.cleanup_scratch_dir(tmp_dir)

    return (
        ProfileCliEnvelope(
            schema_version="1.4.0",
            command="profile",
            ok=True,
            data=ProfileCliData(
                profile_path_rel=prof_digest.path_rel,
                profile=report,
                manifest=manifest,
            ),
            error=None,
        ),
        tmp_dir,
    )


def run_profile_stage(
    target: str | Path,
    *,
    run_id: str | None = None,
    variant: str | None = None,
    model_path: Path | None = None,
    output_path: Path | None = None,
    targets: list[str] | None = None,
    targets_root: Path | None = None,
    reserved_sram_pct: float | None = None,
    margin_threshold_pct: float | None = None,
    ops_catalog_path: Path | None = None,
    seed: int = 42,
    force: bool = False,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
) -> ProfileCliEnvelope:
    """Statically profile a standalone .tflite file or pipeline run variant without TensorFlow."""
    if seed < 0:
        return ProfileCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="profile",
                message=f"Invalid seed {seed}: seed must be >= 0.",
                remediation="Provide a non-negative integer for --seed (e.g., --seed 42).",
            ),
        )
    if run_id is not None and not re.match(SAFE_ID_PATTERN, run_id):
        return ProfileCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="profile",
                message=f"Invalid run_id {run_id!r}.",
                remediation="Provide a safe alphanumeric run_id without path separators.",
            ),
        )
    if variant is not None and variant not in VALID_PROFILE_VARIANTS:
        supported_vars = ", ".join(VALID_PROFILE_VARIANTS)
        return ProfileCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="profile",
                message=f"Unsupported variant {variant!r}.",
                remediation=f"Specify one of: {supported_vars}.",
            ),
        )

    standalone_mode = _is_standalone_file_target(target, model_path)
    ws_root = (workspace_root or PACKAGE_ROOT).resolve()
    art_root = (artifacts_root or (ws_root / "artifacts")).resolve()
    store = ArtifactStore(art_root, workspace_root=ws_root)
    tmp_dir: Path | None = None
    run_stage_dir: Path | None = None

    try:
        t_start = time.monotonic()
        lock = load_toolchain_lock(toolchain_lock_path)
        core_versions = _build_core_tool_versions(lock)
        git_info = detect_git_provenance(ws_root)
        requested_var: ProfileVariantName | None = variant

        norm_reserved_pct, norm_margin_pct = _validate_target_overrides(
            reserved_sram_pct=reserved_sram_pct,
            margin_threshold_pct=margin_threshold_pct,
        )
        flat_target_names = _flatten_target_names(targets)
        resolved_target_pairs = (
            resolve_mcu_targets(flat_target_names, targets_dir=targets_root, error_stage="profile")
            if flat_target_names
            else []
        )
        target_profiles = [prof for prof, _ in resolved_target_pairs]
        target_digests = [
            ArtifactDigest(
                name=f"mcu_target_{prof.name}",
                path_rel=store.relative_path(path),
                sha256=compute_sha256(path),
                size_bytes=path.stat().st_size,
            )
            for prof, path in resolved_target_pairs
        ]

        resolved_catalog_path = (
            ops_catalog_path.resolve()
            if ops_catalog_path is not None
            else discover_default_catalog_path()
        )
        ops_catalog, ops_catalog_sha256 = load_tflm_ops_catalog(resolved_catalog_path)
        catalog_digest = ArtifactDigest(
            name="tflm_ops_catalog",
            path_rel=store.relative_path(resolved_catalog_path),
            sha256=ops_catalog_sha256,
            size_bytes=resolved_catalog_path.stat().st_size,
        )
        core_versions["tflm_ops_list"] = ops_catalog.tflm_version

        if standalone_mode:
            raw_file = model_path if model_path is not None else Path(target)
            if not raw_file.is_absolute() and not raw_file.exists() and workspace_root is not None:
                resolved_file = (ws_root / raw_file).resolve()
            else:
                resolved_file = raw_file.resolve()
            if not resolved_file.is_file():
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="profile",
                        message=f"TFLite model file not found: {raw_file}.",
                        remediation="Verify the .tflite file path exists and is readable.",
                    )
                )

            try:
                inspection = inspect_tflite_flatbuffer(resolved_file)
            except (OSError, ValueError) as exc:
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="profile",
                        message=f"Failed parsing TFLite FlatBuffer {resolved_file.name}: {exc}",
                        raw_log=str(exc),
                        remediation=(
                            "Ensure the target file is a valid uncompressed TFLite v3 "
                            "('TFL3') FlatBuffer binary."
                        ),
                    )
                ) from exc

            arena = estimate_tensor_arena(inspection)
            safe_model_id = sanitize_safe_id(
                str(target) if model_path is not None else resolved_file.stem,
                fallback="model",
            )
            active_run_id = run_id or "run_standalone"
            resolved_variant = requested_var or infer_variant_from_inspection(inspection)

            if (
                output_path is None
                and model_path is not None
                and (artifacts_root is not None or workspace_root is not None)
            ):
                input_digest = ArtifactDigest(
                    name="model_tflite",
                    path_rel=store.relative_path(resolved_file),
                    sha256=inspection.model_sha256,
                    size_bytes=inspection.file_size_bytes,
                )
                tmp_dir = art_root / safe_model_id / active_run_id / ".tmp_profile"
                run_stage_dir = store.stage_dir(safe_model_id, active_run_id, "profile")
                env, tmp_dir = _profile_via_run_store(
                    store=store,
                    art_root=art_root,
                    model_id=safe_model_id,
                    active_run_id=active_run_id,
                    resolved_variant=resolved_variant,
                    tflite_path=resolved_file,
                    input_digest=input_digest,
                    core_versions=core_versions,
                    seed=seed,
                    force=force,
                    git_info=git_info,
                    t_start=t_start,
                    output_path=None,
                    target_profiles=target_profiles,
                    target_digests=target_digests,
                    ops_catalog=ops_catalog,
                    ops_catalog_sha256=ops_catalog_sha256,
                    catalog_digest=catalog_digest,
                    reserved_sram_pct=norm_reserved_pct,
                    margin_threshold_pct=norm_margin_pct,
                )
                return env

            compat = analyze_model_compatibility(
                inspection,
                catalog=ops_catalog,
                catalog_sha256=ops_catalog_sha256,
                targets=target_profiles or None,
                variant=resolved_variant,
            )
            verdicts = (
                evaluate_targets(
                    target_profiles,
                    flash_used_bytes=max(1, inspection.file_size_bytes),
                    arena=arena,
                    reserved_sram_pct_override=norm_reserved_pct,
                    margin_threshold_pct_override=norm_margin_pct,
                )
                if target_profiles
                else []
            )
            report = build_profile_report(
                inspection,
                arena,
                model_id=safe_model_id,
                run_id=active_run_id,
                variant=resolved_variant,
                compatibility=compat,
                target_verdicts=verdicts,
            )
            dest_json = (
                output_path.resolve()
                if output_path is not None
                else resolved_file.with_suffix(".profile.json")
            )
            atomic_write_json(dest_json, report.model_dump(mode="json"))
            rel_str = (
                store.relative_path(dest_json)
                if (workspace_root is not None or artifacts_root is not None)
                else str(dest_json)
            )
            return ProfileCliEnvelope(
                schema_version="1.4.0",
                command="profile",
                ok=True,
                data=ProfileCliData(
                    profile_path_rel=rel_str,
                    profile=report,
                    manifest=None,
                ),
                error=None,
            )

        # Pipeline run-store mode
        model_id_str = str(target)
        if not re.match(SAFE_ID_PATTERN, model_id_str):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="profile",
                    message=f"Invalid model identifier {model_id_str!r}.",
                    remediation="Provide a safe model_id or a valid .tflite file path.",
                )
            )
        manifest_obj, _ = load_zoo_model_by_id(model_id_str, zoo_dir=zoo_root)
        if targets is None and manifest_obj.export.mcu_targets:
            resolved_target_pairs = resolve_mcu_targets(
                list(manifest_obj.export.mcu_targets),
                targets_dir=targets_root,
                error_stage="profile",
            )
            target_profiles = [prof for prof, _ in resolved_target_pairs]
            target_digests = [
                ArtifactDigest(
                    name=f"mcu_target_{prof.name}",
                    path_rel=store.relative_path(path),
                    sha256=compute_sha256(path),
                    size_bytes=path.stat().st_size,
                )
                for prof, path in resolved_target_pairs
            ]
        if run_id is not None and (art_root / manifest_obj.id / run_id).is_dir():
            run_stage_dir = store.stage_dir(manifest_obj.id, run_id, "profile")

        active_run_id, resolved_target = _resolve_run_target(
            artifacts_root=art_root,
            workspace_root=ws_root,
            model_id=manifest_obj.id,
            run_id=run_id,
            requested_variant=requested_var,
        )
        run_stage_dir = store.stage_dir(manifest_obj.id, active_run_id, "profile")
        tmp_dir = art_root / manifest_obj.id / active_run_id / ".tmp_profile"
        env, tmp_dir = _profile_via_run_store(
            store=store,
            art_root=art_root,
            model_id=manifest_obj.id,
            active_run_id=active_run_id,
            resolved_variant=resolved_target.variant,
            tflite_path=resolved_target.path,
            input_digest=resolved_target.digest,
            core_versions=core_versions,
            seed=seed,
            force=force,
            git_info=git_info,
            t_start=t_start,
            output_path=output_path,
            target_profiles=target_profiles,
            target_digests=target_digests,
            ops_catalog=ops_catalog,
            ops_catalog_sha256=ops_catalog_sha256,
            catalog_digest=catalog_digest,
            reserved_sram_pct=norm_reserved_pct,
            margin_threshold_pct=norm_margin_pct,
        )
        return env

    except EdgeForgeConvertError as exc:
        if tmp_dir is not None:
            ArtifactStore.cleanup_scratch_dir(tmp_dir)
        err = exc.structured_error
        if err.stage != "profile":
            err = err.model_copy(update={"stage": "profile"})
        if not standalone_mode and run_stage_dir is not None and run_stage_dir.parent.is_dir():
            _persist_failed_run_stage(run_stage_dir, err)
        return ProfileCliEnvelope(schema_version="1.4.0", command="profile", ok=False, error=err)
    except Exception as exc:  # noqa: BLE001 - guarantee structured error on unexpected failure
        if tmp_dir is not None:
            ArtifactStore.cleanup_scratch_dir(tmp_dir)
        err = build_stage_failure_error(
            stage="profile",
            message=f"Unexpected profile failure: {type(exc).__name__}: {exc}",
            raw_log=f"{type(exc).__name__}: {exc}",
            remediation="Inspect model file integrity, workspace artifacts, and permissions.",
        )
        if not standalone_mode and run_stage_dir is not None and run_stage_dir.parent.is_dir():
            _persist_failed_run_stage(run_stage_dir, err)
        return ProfileCliEnvelope(schema_version="1.4.0", command="profile", ok=False, error=err)
