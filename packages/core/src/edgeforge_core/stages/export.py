"""Firmware bundle export stage orchestrator (zero TensorFlow, deterministic ZIP, atomic CAS)."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core._tflite_schema import TFLITE_SCHEMA_VERSION_NOTE
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    ExportCliData,
    ExportCliEnvelope,
    StructuredError,
    build_stage_failure_error,
)
from edgeforge_core.export_bundle import ExportBundleFiles, write_export_bundle
from edgeforge_core.export_codegen import (
    build_model_symbol_name,
    render_model_data_cc,
    render_model_data_h,
    render_ops_resolver_h,
    render_readme_integration_md,
)
from edgeforge_core.export_metadata import ModelMetadataReport, build_model_metadata
from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.ops_compat import discover_default_catalog_path, load_tflm_ops_catalog
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    ArtifactDigest,
    ProfileReport,
    RunStageManifest,
    ToolchainLock,
    VariantName,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.store import (
    ArtifactStore,
    atomic_copy_file,
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
)
from edgeforge_core.tflite_flatbuffer import inspect_tflite_flatbuffer

VALID_EXPORT_MODES: tuple[VariantName, ...] = (
    "fp32",
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
)


def _build_export_tool_versions(lock: ToolchainLock, tflm_version: str) -> dict[str, str]:
    versions: dict[str, str] = {
        "edgeforge_core": CORE_VERSION,
        "python": platform.python_version(),
        "tflite_schema": TFLITE_SCHEMA_VERSION_NOTE,
        "tflm_ops_list": tflm_version,
    }
    core_env = lock.environments.get("core")
    if core_env is not None:
        versions["core.python"] = core_env.python_version
        for pkg_name, pkg_ver in core_env.packages.items():
            versions[f"core.{pkg_name}"] = pkg_ver
    return versions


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


def _find_latest_export_manifest(artifacts_root: Path, model_id: str) -> tuple[str, Path] | None:
    model_dir = artifacts_root / model_id
    if not model_dir.is_dir():
        return None
    candidates: list[tuple[datetime, int, str, Path]] = []
    for run_dir in model_dir.iterdir():
        if not run_dir.is_dir():
            continue
        manifest_file = run_dir / "export" / "manifest.json"
        if manifest_file.is_file():
            ts = _parse_manifest_timestamp(manifest_file)
            candidates.append((ts, manifest_file.stat().st_mtime_ns, run_dir.name, manifest_file))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    latest = candidates[-1]
    return latest[2], latest[3]


def _persist_failed_export_stage(stage_dir: Path, err: StructuredError) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage_dir / "stage.log"
    entry = f"[{utc_now_iso()}] ERROR export: {err.message}\n"
    if not log_path.is_file() or log_path.stat().st_size == 0:
        extra = f"{err.log_excerpt}\n" if err.log_excerpt else ""
        atomic_write_text(log_path, entry + extra)
    else:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)
    atomic_write_json(stage_dir / "error.json", err.model_dump(mode="json"))


def _resolve_verified_artifact(
    digest: ArtifactDigest,
    *,
    workspace_root: Path,
    model_id: str,
) -> Path:
    raw_p = Path(digest.path_rel)
    path = raw_p if raw_p.is_absolute() else (workspace_root / raw_p)
    if not path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=f"Required .tflite artifact {digest.name!r} missing at {digest.path_rel}.",
                remediation=f"Re-run `edgeforge convert {model_id}` and `edgeforge quantize`.",
            )
        )
    actual_sha = compute_sha256(path)
    if actual_sha != digest.sha256:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=(
                    f"Artifact {digest.name!r} failed SHA-256 verification "
                    f"(expected {digest.sha256[:12]}, got {actual_sha[:12]})."
                ),
                remediation=f"Re-run `edgeforge convert {model_id} --force` and `quantize`.",
            )
        )
    return path


def _resolve_variant_tflite(
    *,
    artifacts_root: Path,
    workspace_root: Path,
    model_id: str,
    run_id: str,
    mode: VariantName,
) -> tuple[Path, ArtifactDigest, str | None]:
    run_dir = artifacts_root / model_id / run_id
    if not run_dir.is_dir():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=f"Run directory not found for {model_id}/{run_id}.",
                remediation=(
                    f"Verify `--run {run_id}` or run convert, quantize, and profile first."
                ),
            )
        )

    if mode == "fp32":
        conv_manifest_path = run_dir / "convert" / "manifest.json"
        if not conv_manifest_path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="export",
                    message=f"Convert manifest missing for {model_id}/{run_id}.",
                    remediation=f"Run `edgeforge convert {model_id} --run-id {run_id}` first.",
                )
            )
        try:
            conv_manifest = RunStageManifest.model_validate_json(
                conv_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError, ValueError) as exc:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="export",
                    message=f"Corrupted convert manifest for {model_id}/{run_id}: {exc}",
                    raw_log=str(exc),
                    remediation=f"Re-run `edgeforge convert {model_id} --run-id {run_id} --force`.",
                )
            ) from exc
        fp32_digest = next((o for o in conv_manifest.outputs if o.name == "fp32_tflite"), None)
        if fp32_digest is None:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="export",
                    message=f"FP32 .tflite output missing in convert manifest for {run_id}.",
                    remediation=f"Re-run `edgeforge convert {model_id} --run-id {run_id} --force`.",
                )
            )
        path = _resolve_verified_artifact(
            fp32_digest, workspace_root=workspace_root, model_id=model_id
        )
        return path, fp32_digest, conv_manifest.timestamp_utc

    candidate_manifests = [
        run_dir / "quantize" / "manifest.json",
        run_dir / f"quantize_{mode}" / "manifest.json",
    ]
    for q_path in candidate_manifests:
        if not q_path.is_file():
            continue
        try:
            q_manifest = RunStageManifest.model_validate_json(q_path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, ValueError) as exc:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="export",
                    message=f"Corrupted quantize manifest at {q_path.name}: {exc}",
                    raw_log=str(exc),
                    remediation=(
                        f"Re-run `edgeforge quantize {model_id} --run-id {run_id} --force`."
                    ),
                )
            ) from exc
        for q_var in q_manifest.variants or []:
            if q_var.variant == mode:
                digest = ArtifactDigest(
                    name=f"{mode}_tflite",
                    path_rel=q_var.tflite_path_rel,
                    sha256=q_var.model_sha256,
                    size_bytes=q_var.file_size_bytes,
                )
                path = _resolve_verified_artifact(
                    digest, workspace_root=workspace_root, model_id=model_id
                )
                return path, digest, q_manifest.timestamp_utc

    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="export",
            message=f"Quantized variant {mode!r} not found for {model_id}/{run_id}.",
            remediation=(
                f"Run `edgeforge quantize {model_id} --modes {mode} --run-id {run_id}` first."
            ),
        )
    )


def _load_profile_for_variant(
    *,
    artifacts_root: Path,
    model_id: str,
    run_id: str,
    mode: VariantName,
    expected_model_sha256: str,
) -> tuple[ProfileReport, Path, str | None]:
    profile_dir = artifacts_root / model_id / run_id / "profile"
    variant_path = profile_dir / mode / "profile.json"
    flat_path = profile_dir / "profile.json"
    target_path = variant_path if variant_path.is_file() else flat_path
    if not target_path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=f"Profile report missing for {model_id}/{run_id} variant {mode!r}.",
                remediation=(
                    f"Run `edgeforge profile {model_id} --run {run_id} --variant {mode}` first."
                ),
            )
        )
    try:
        report = ProfileReport.model_validate_json(target_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=f"Invalid profile.json for {model_id}/{run_id}/{mode}: {exc}",
                raw_log=str(exc),
                remediation=(
                    f"Re-run `edgeforge profile {model_id} --run {run_id} "
                    f"--variant {mode} --force`."
                ),
            )
        ) from exc

    if report.model_id != model_id or report.run_id != run_id or report.variant != mode:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=(
                    f"Profile report at {target_path.name} identifies "
                    f"{report.model_id}/{report.run_id}/{report.variant}, "
                    f"expected {model_id}/{run_id}/{mode}."
                ),
                remediation=(
                    f"Re-run `edgeforge profile {model_id} --run {run_id} "
                    f"--variant {mode} --force`."
                ),
            )
        )

    if report.model_sha256 != expected_model_sha256:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=(
                    f"Stale profile.json for {model_id}/{run_id}/{mode}: profile model_sha256 "
                    f"({report.model_sha256[:12]}) does not match .tflite artifact "
                    f"({expected_model_sha256[:12]})."
                ),
                remediation=(
                    f"Re-run `edgeforge profile {model_id} --run {run_id} "
                    f"--variant {mode} --force` so profile.json matches the current .tflite."
                ),
            )
        )

    profile_timestamp: str | None = None
    prof_manifest_path = profile_dir / "manifest.json"
    if prof_manifest_path.is_file():
        try:
            prof_manifest = RunStageManifest.model_validate_json(
                prof_manifest_path.read_text(encoding="utf-8")
            )
            profile_timestamp = prof_manifest.timestamp_utc
        except (OSError, ValidationError, ValueError):
            profile_timestamp = None

    return report, target_path, profile_timestamp


def _try_restore_cached_export(
    store: ArtifactStore,
    *,
    cached: dict[str, Any],
    bundle_dir: Path,
    out_zip_path: Path,
    model_filename: str,
) -> tuple[list[ArtifactDigest], ModelMetadataReport, str, int, dict[str, Path]] | None:
    outputs_raw = cached.get("outputs")
    if not isinstance(outputs_raw, list):
        return None

    by_name = {
        entry["name"]: entry
        for entry in outputs_raw
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    required_names = (
        model_filename,
        "model_data.h",
        "model_data.cc",
        "model_metadata.json",
        "model_ops_resolver.h",
        "README_integration.md",
        "bundle.zip",
    )
    if any(name not in by_name for name in required_names):
        return None

    shas: dict[str, str] = {}
    for name in required_names:
        sha = str(by_name[name].get("sha256") or "")
        if len(sha) != 64:
            return None
        blob = store.cas_blob_path(sha)
        if not blob.is_file() or compute_sha256(blob) != sha:
            return None
        shas[name] = sha

    meta_blob = store.cas_blob_path(shas["model_metadata.json"])
    try:
        metadata = ModelMetadataReport.model_validate_json(meta_blob.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None

    zip_blob = store.cas_blob_path(shas["bundle.zip"])
    resolved_out = out_zip_path.resolve()
    resolved_bundle_dir = bundle_dir.resolve()
    store_zip_dest = (resolved_bundle_dir / "bundle.zip").resolve()
    if resolved_out.is_dir():
        raise IsADirectoryError(f"Output path points to a directory: {resolved_out}")

    resolved_bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{resolved_bundle_dir.name}.staging.",
            dir=str(resolved_bundle_dir.parent),
        )
    )
    backup_dir: Path | None = None
    out_tmp: Path | None = None
    promoted_bundle = False
    try:
        output_digests: list[ArtifactDigest] = []
        for name in sorted(required_names):
            staged_dest = staging_dir / name
            blob_path = store.cas_blob_path(shas[name])
            atomic_copy_file(blob_path, staged_dest)
            final_dest = resolved_bundle_dir / name
            output_digests.append(
                ArtifactDigest(
                    name=name,
                    path_rel=store.relative_path(final_dest),
                    sha256=shas[name],
                    size_bytes=staged_dest.stat().st_size,
                )
            )

        if resolved_out != store_zip_dest:
            resolved_out.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{resolved_out.name}.",
                suffix=".tmp",
                dir=str(resolved_out.parent),
            )
            out_tmp = Path(tmp_name)
            with os.fdopen(fd, "wb") as dst_fh, zip_blob.open("rb") as src_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=65536)
                dst_fh.flush()
                os.fsync(dst_fh.fileno())

        if resolved_bundle_dir.exists():
            backup_candidate = (
                resolved_bundle_dir.parent
                / f".{resolved_bundle_dir.name}.bak.{uuid.uuid4().hex[:8]}"
            )
            os.replace(resolved_bundle_dir, backup_candidate)
            backup_dir = backup_candidate

        os.replace(staging_dir, resolved_bundle_dir)
        promoted_bundle = True

        if out_tmp is not None:
            os.replace(out_tmp, resolved_out)
            out_tmp = None

        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        written_paths = {name: resolved_bundle_dir / name for name in sorted(required_names)}
        zip_size = written_paths["bundle.zip"].stat().st_size
        return output_digests, metadata, shas["bundle.zip"], zip_size, written_paths
    except BaseException:
        if out_tmp is not None and out_tmp.exists():
            out_tmp.unlink(missing_ok=True)
        if promoted_bundle:
            if resolved_bundle_dir.exists():
                shutil.rmtree(resolved_bundle_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists():
                os.replace(backup_dir, resolved_bundle_dir)
        elif backup_dir is not None and backup_dir.exists() and not resolved_bundle_dir.exists():
            os.replace(backup_dir, resolved_bundle_dir)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def run_export_stage(
    model_id: str,
    *,
    run_id: str,
    mode: str,
    out_path: Path,
    force: bool = False,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
    ops_catalog_path: Path | None = None,
) -> ExportCliEnvelope:
    """Export a firmware-ready .zip bundle for (model_id, run_id, mode) atomically."""
    if not re.match(SAFE_ID_PATTERN, model_id):
        return ExportCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="export",
                message=f"Invalid model_id {model_id!r}.",
                remediation="Provide a safe alphanumeric model_id without path separators.",
            ),
        )
    if not re.match(SAFE_ID_PATTERN, run_id):
        return ExportCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="export",
                message=f"Invalid run_id {run_id!r}.",
                remediation="Provide a safe alphanumeric run_id without path separators.",
            ),
        )
    if mode not in VALID_EXPORT_MODES:
        supported = ", ".join(VALID_EXPORT_MODES)
        return ExportCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="export",
                message=f"Unsupported export mode {mode!r}.",
                remediation=f"Specify `--mode` from: {supported}.",
            ),
        )
    resolved_mode: VariantName = mode

    ws_root = (workspace_root or PACKAGE_ROOT).resolve()
    art_root = (artifacts_root or (ws_root / "artifacts")).resolve()
    store = ArtifactStore(art_root, workspace_root=ws_root)
    export_stage_dir: Path | None = None

    try:
        t_start = time.monotonic()
        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        manifest, manifest_path = load_zoo_model_by_id(model_id, zoo_dir=zoo_root)
        manifest_sha256 = compute_sha256(manifest_path)

        if (art_root / manifest.id / run_id).is_dir():
            export_stage_dir = store.stage_dir(manifest.id, run_id, "export")

        tflite_path, tflite_digest, source_ts = _resolve_variant_tflite(
            artifacts_root=art_root,
            workspace_root=ws_root,
            model_id=manifest.id,
            run_id=run_id,
            mode=resolved_mode,
        )
        profile, profile_path, prof_ts = _load_profile_for_variant(
            artifacts_root=art_root,
            model_id=manifest.id,
            run_id=run_id,
            mode=resolved_mode,
            expected_model_sha256=tflite_digest.sha256,
        )
        generated_at_utc = prof_ts or source_ts or utc_now_iso()

        resolved_catalog_path = (
            ops_catalog_path.resolve()
            if ops_catalog_path is not None
            else discover_default_catalog_path()
        )
        catalog, catalog_sha256 = load_tflm_ops_catalog(resolved_catalog_path)
        if (
            profile.tflm_ops_list_version != "not_evaluated"
            and profile.tflm_ops_list_version != catalog.tflm_version
        ):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="export",
                    message=(
                        f"Profile TFLM catalog version {profile.tflm_ops_list_version!r} does "
                        f"not match export catalog version {catalog.tflm_version!r}."
                    ),
                    remediation=(
                        f"Pass matching `--ops-catalog` or re-run `edgeforge profile "
                        f"{manifest.id} --run {run_id} --variant {resolved_mode} --force`."
                    ),
                )
            )
        tool_versions = _build_export_tool_versions(lock, catalog.tflm_version)

        profile_digest = ArtifactDigest(
            name=f"{resolved_mode}_profile",
            path_rel=store.relative_path(profile_path),
            sha256=compute_sha256(profile_path),
            size_bytes=profile_path.stat().st_size,
        )
        catalog_digest = ArtifactDigest(
            name="tflm_ops_catalog",
            path_rel=store.relative_path(resolved_catalog_path),
            sha256=catalog_sha256,
            size_bytes=resolved_catalog_path.stat().st_size,
        )
        input_digests = [tflite_digest, profile_digest, catalog_digest]
        expected_c_symbol = build_model_symbol_name(manifest.id, resolved_mode)
        model_filename = f"model_{manifest.id}_{resolved_mode}.tflite"

        stage_input_hash = store.compute_stage_input_hash(
            stage="export",
            model_id=manifest.id,
            input_digests=input_digests,
            manifest_subset={
                "mode": resolved_mode,
                "manifest_sha256": manifest_sha256,
                "generated_at_utc": generated_at_utc,
                "c_symbol_name": expected_c_symbol,
            },
            tool_versions=tool_versions,
            seed=0,
        )

        export_stage_dir = store.stage_dir(manifest.id, run_id, "export")
        bundle_dir = export_stage_dir / resolved_mode
        resolved_out = out_path if out_path.is_absolute() else (Path.cwd() / out_path)
        resolved_out = resolved_out.resolve()
        prior_found = _find_latest_export_manifest(art_root, manifest.id)

        if not force:
            cached = store.lookup_stage_cache(stage_input_hash)
            if cached is not None:
                restored = _try_restore_cached_export(
                    store,
                    cached=cached,
                    bundle_dir=bundle_dir,
                    out_zip_path=resolved_out,
                    model_filename=model_filename,
                )
                if restored is not None:
                    (
                        output_digests,
                        metadata,
                        zip_sha256,
                        zip_size,
                        written_paths,
                    ) = restored
                    rerun_cmp = compute_rerun_comparison(
                        output_digests,
                        prior_found[1] if prior_found else None,
                    )
                    duration_sec = round(max(0.0, time.monotonic() - t_start), 4)
                    stage_manifest = RunStageManifest(
                        schema_version="1.4.0",
                        model_id=manifest.id,
                        run_id=run_id,
                        stage="export",
                        inputs=input_digests,
                        outputs=output_digests,
                        tool_versions=tool_versions,
                        parameters={
                            "mode": resolved_mode,
                            "force": False,
                            "cache_hit": True,
                            "stage_input_hash": stage_input_hash,
                            "generated_at_utc": generated_at_utc,
                            "mcu_ready": metadata.mcu_ready,
                            "out_path": str(resolved_out),
                        },
                        seed=0,
                        git=git_info,
                        timestamp_utc=utc_now_iso(),
                        duration_sec=duration_sec,
                        rerun_comparison=rerun_cmp,
                    )
                    atomic_write_json(
                        export_stage_dir / "manifest.json",
                        stage_manifest.model_dump(mode="json"),
                    )
                    (export_stage_dir / "error.json").unlink(missing_ok=True)
                    archive_names = sorted(name for name in written_paths if name != "bundle.zip")
                    return ExportCliEnvelope(
                        schema_version="1.5.0",
                        command="export",
                        ok=True,
                        data=ExportCliData(
                            bundle_dir_rel=store.relative_path(bundle_dir),
                            tflite_path_rel=store.relative_path(written_paths[model_filename]),
                            header_path_rel=store.relative_path(written_paths["model_data.h"]),
                            source_path_rel=store.relative_path(written_paths["model_data.cc"]),
                            resolver_path_rel=store.relative_path(
                                written_paths["model_ops_resolver.h"]
                            ),
                            readme_path_rel=store.relative_path(
                                written_paths["README_integration.md"]
                            ),
                            metadata_path_rel=store.relative_path(
                                written_paths["model_metadata.json"]
                            ),
                            bundle_zip_path_rel=store.relative_path(written_paths["bundle.zip"]),
                            out_path=str(resolved_out),
                            bundle_sha256=zip_sha256,
                            bundle_size_bytes=zip_size,
                            files=archive_names,
                            metadata=metadata,
                            manifest=stage_manifest,
                        ),
                        error=None,
                    )

        inspection = inspect_tflite_flatbuffer(tflite_path)
        tflite_bytes = tflite_path.read_bytes()

        metadata = build_model_metadata(
            inspection=inspection,
            profile=profile,
            manifest=manifest,
            catalog=catalog,
            generated_at_utc=generated_at_utc,
            tool_version=CORE_VERSION,
        )
        c_symbol = metadata.c_symbol_name or expected_c_symbol
        actual_model_filename = metadata.model_filename or model_filename

        model_data_h = render_model_data_h(
            symbol_name=c_symbol,
            model_sha256=metadata.model_sha256,
            tool_version=CORE_VERSION,
            generated_date=generated_at_utc,
        )
        model_data_cc = render_model_data_cc(
            tflite_bytes=tflite_bytes,
            symbol_name=c_symbol,
            model_sha256=metadata.model_sha256,
            tool_version=CORE_VERSION,
            generated_date=generated_at_utc,
        )
        model_ops_resolver_h = render_ops_resolver_h(metadata)
        readme_md = render_readme_integration_md(metadata)
        metadata_json_str = json.dumps(metadata.model_dump(mode="json"), indent=2) + "\n"

        bundle_files = ExportBundleFiles(
            tflite_filename=actual_model_filename,
            tflite_bytes=tflite_bytes,
            model_data_h=model_data_h,
            model_data_cc=model_data_cc,
            model_metadata_json=metadata_json_str,
            model_ops_resolver_h=model_ops_resolver_h,
            readme_integration_md=readme_md,
        )

        staged_digests: list[ArtifactDigest] = []

        def _stage_to_cas(staged_paths: dict[str, Path]) -> None:
            for entry_name, entry_path in sorted(staged_paths.items()):
                sha_val, size_val, _ = store.put_file_in_cas(entry_path)
                final_path = bundle_dir / entry_name
                staged_digests.append(
                    ArtifactDigest(
                        name=entry_name,
                        path_rel=store.relative_path(final_path),
                        sha256=sha_val,
                        size_bytes=size_val,
                    )
                )

        zip_bytes, zip_sha256, written_paths = write_export_bundle(
            bundle_files,
            bundle_dir=bundle_dir,
            out_zip_path=resolved_out,
            timestamp_utc=generated_at_utc,
            verify_round_trip=True,
            on_staged=_stage_to_cas,
        )

        store.save_stage_cache(
            stage_input_hash,
            {
                "stage": "export",
                "model_id": manifest.id,
                "mode": resolved_mode,
                "outputs": [d.model_dump(mode="json") for d in staged_digests],
                "tool_versions": tool_versions,
            },
        )

        rerun_cmp = compute_rerun_comparison(
            staged_digests,
            prior_found[1] if prior_found else None,
        )
        duration_sec = round(max(0.0, time.monotonic() - t_start), 4)
        stage_manifest = RunStageManifest(
            schema_version="1.4.0",
            model_id=manifest.id,
            run_id=run_id,
            stage="export",
            inputs=input_digests,
            outputs=staged_digests,
            tool_versions=tool_versions,
            parameters={
                "mode": resolved_mode,
                "force": force,
                "cache_hit": False,
                "stage_input_hash": stage_input_hash,
                "generated_at_utc": generated_at_utc,
                "mcu_ready": metadata.mcu_ready,
                "out_path": str(resolved_out),
            },
            seed=0,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=duration_sec,
            rerun_comparison=rerun_cmp,
        )
        atomic_write_json(
            export_stage_dir / "manifest.json",
            stage_manifest.model_dump(mode="json"),
        )
        (export_stage_dir / "error.json").unlink(missing_ok=True)

        bundle_zip_path = written_paths["bundle.zip"]
        archive_names = [name for name, _ in bundle_files.to_archive_entries()]
        return ExportCliEnvelope(
            schema_version="1.5.0",
            command="export",
            ok=True,
            data=ExportCliData(
                bundle_dir_rel=store.relative_path(bundle_dir),
                tflite_path_rel=store.relative_path(written_paths[actual_model_filename]),
                header_path_rel=store.relative_path(written_paths["model_data.h"]),
                source_path_rel=store.relative_path(written_paths["model_data.cc"]),
                resolver_path_rel=store.relative_path(written_paths["model_ops_resolver.h"]),
                readme_path_rel=store.relative_path(written_paths["README_integration.md"]),
                metadata_path_rel=store.relative_path(written_paths["model_metadata.json"]),
                bundle_zip_path_rel=store.relative_path(bundle_zip_path),
                out_path=str(resolved_out),
                bundle_sha256=zip_sha256,
                bundle_size_bytes=len(zip_bytes),
                files=archive_names,
                metadata=metadata,
                manifest=stage_manifest,
            ),
            error=None,
        )
    except EdgeForgeConvertError as exc:
        if export_stage_dir is not None:
            _persist_failed_export_stage(export_stage_dir, exc.structured_error)
        return ExportCliEnvelope(ok=False, data=None, error=exc.structured_error)
    except (OSError, ValueError, ValidationError) as exc:
        err = build_stage_failure_error(
            stage="export",
            message=f"Export failed for {model_id}/{run_id}/{mode}: {exc}",
            raw_log=f"{type(exc).__name__}: {exc}",
            remediation=(
                "Verify input artifacts, profile.json, and destination output path permissions."
            ),
        )
        if export_stage_dir is not None:
            _persist_failed_export_stage(export_stage_dir, err)
        return ExportCliEnvelope(ok=False, data=None, error=err)
