"""Firmware bundle export stage orchestrator (zero TensorFlow, deterministic ZIP, atomic CAS)."""

from __future__ import annotations

import json
import platform
import re
import time
from pathlib import Path

from pydantic import ValidationError

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core._tflite_schema import TFLITE_SCHEMA_VERSION_NOTE
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    ExportCliData,
    ExportCliEnvelope,
    build_stage_failure_error,
)
from edgeforge_core.export_bundle import ExportBundleFiles, write_export_bundle
from edgeforge_core.export_codegen import (
    render_model_data_cc,
    render_model_data_h,
    render_ops_resolver_h,
    render_readme_integration_md,
)
from edgeforge_core.export_metadata import build_model_metadata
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
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.store import ArtifactStore, atomic_write_json, compute_sha256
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

    if report.variant != mode:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="export",
                message=(
                    f"Profile report at {target_path.name} is for variant {report.variant!r}, "
                    f"expected {mode!r}."
                ),
                remediation=(
                    f"Run `edgeforge profile {model_id} --run {run_id} --variant {mode}` first."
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

    try:
        t_start = time.monotonic()
        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        manifest, _ = load_zoo_model_by_id(model_id, zoo_dir=zoo_root)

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
        )
        generated_at_utc = prof_ts or source_ts or utc_now_iso()

        resolved_catalog_path = (
            ops_catalog_path.resolve()
            if ops_catalog_path is not None
            else discover_default_catalog_path()
        )
        catalog, catalog_sha256 = load_tflm_ops_catalog(resolved_catalog_path)
        tool_versions = _build_export_tool_versions(lock, catalog.tflm_version)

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
        c_symbol = metadata.c_symbol_name or f"model_{manifest.id}_{resolved_mode}_data"
        model_filename = metadata.model_filename or f"model_{manifest.id}_{resolved_mode}.tflite"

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
            tflite_filename=model_filename,
            tflite_bytes=tflite_bytes,
            model_data_h=model_data_h,
            model_data_cc=model_data_cc,
            model_metadata_json=metadata_json_str,
            model_ops_resolver_h=model_ops_resolver_h,
            readme_integration_md=readme_md,
        )

        export_stage_dir = store.stage_dir(manifest.id, run_id, "export")
        bundle_dir = export_stage_dir / resolved_mode
        resolved_out = out_path if out_path.is_absolute() else (Path.cwd() / out_path)
        resolved_out = resolved_out.resolve()

        zip_bytes, zip_sha256, written_paths = write_export_bundle(
            bundle_files,
            bundle_dir=bundle_dir,
            out_zip_path=resolved_out,
            timestamp_utc=generated_at_utc,
            verify_round_trip=True,
        )

        bundle_zip_path = written_paths["bundle.zip"]
        store.put_file_in_cas(bundle_zip_path)

        output_digests: list[ArtifactDigest] = []
        for entry_name, entry_path in sorted(written_paths.items()):
            output_digests.append(
                ArtifactDigest(
                    name=entry_name,
                    path_rel=store.relative_path(entry_path),
                    sha256=compute_sha256(entry_path),
                    size_bytes=entry_path.stat().st_size,
                )
            )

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

        duration_sec = round(max(0.0, time.monotonic() - t_start), 4)
        stage_manifest = RunStageManifest(
            schema_version="1.2.0",
            model_id=manifest.id,
            run_id=run_id,
            stage="export",
            inputs=[tflite_digest, profile_digest, catalog_digest],
            outputs=output_digests,
            tool_versions=tool_versions,
            parameters={
                "mode": resolved_mode,
                "force": force,
                "mcu_ready": metadata.mcu_ready,
                "out_path": str(resolved_out),
            },
            seed=0,
            git=git_info,
            timestamp_utc=generated_at_utc,
            duration_sec=duration_sec,
        )
        atomic_write_json(
            export_stage_dir / "manifest.json", stage_manifest.model_dump(mode="json")
        )

        archive_names = [name for name, _ in bundle_files.to_archive_entries()]
        return ExportCliEnvelope(
            schema_version="1.5.0",
            command="export",
            ok=True,
            data=ExportCliData(
                bundle_dir_rel=store.relative_path(bundle_dir),
                tflite_path_rel=store.relative_path(written_paths[model_filename]),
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
        return ExportCliEnvelope(ok=False, data=None, error=exc.structured_error)
    except (OSError, ValueError, ValidationError) as exc:
        return ExportCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="export",
                message=f"Export failed for {model_id}/{run_id}/{mode}: {exc}",
                raw_log=f"{type(exc).__name__}: {exc}",
                remediation=(
                    "Verify input artifacts, profile.json, and destination output path permissions."
                ),
            ),
        )
