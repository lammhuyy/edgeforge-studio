"""Multi-mode TFLite quantization stage orchestrator running isolated tf-convert workers."""

from __future__ import annotations

import json
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.calibration import CalibrationProvenance, prepare_calibration_dataset
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    QuantizeCliData,
    QuantizeCliEnvelope,
    StructuredError,
    build_stage_failure_error,
)
from edgeforge_core.manifest import ZooModelManifest, load_zoo_model_by_id
from edgeforge_core.preprocess import (
    generate_parity_samples_nhwc,
    save_npy_float32,
)
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    ArtifactDigest,
    CorrelationSanityReport,
    OutputTensorQuantizationReport,
    QuantizationCheckReport,
    QuantizedVariantRecord,
    QuantizeMode,
    QuantizeStageName,
    RunStageManifest,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.quantize_collapse import inspect_multi_output_quantization
from edgeforge_core.quantize_math import compute_output_correlation
from edgeforge_core.stages.runner import QuantizeWorkerRequest, run_quantize_worker
from edgeforge_core.store import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
)
from edgeforge_core.tflite_flatbuffer import (
    primary_offending_float_op,
    verify_quantized_tflite,
)
from edgeforge_core.zoo.entrypoints import (
    PyTorchEntrypointError,
    ensure_pytorch_entrypoint_enabled,
)

SUPPORTED_QUANTIZE_MODES: tuple[QuantizeMode, ...] = (
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
)


def _mode_stage_name(mode: QuantizeMode) -> QuantizeStageName:
    return cast(QuantizeStageName, f"quantize_{mode}")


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
    *,
    exclude_run_id: str | None = None,
) -> tuple[str, Path] | None:
    model_dir = artifacts_root / model_id
    if not model_dir.is_dir():
        return None
    candidates: list[tuple[datetime, int, str, Path]] = []
    for run_dir in model_dir.iterdir():
        if not run_dir.is_dir():
            continue
        if exclude_run_id is not None and run_dir.name == exclude_run_id:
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


def _resolve_requested_modes(
    modes: list[str] | None,
    manifest: ZooModelManifest,
) -> list[QuantizeMode]:
    supported_str = ", ".join(SUPPORTED_QUANTIZE_MODES)
    if modes is None:
        raw_modes: list[str] = [
            mode for mode in manifest.quantization.default_modes if mode != "fp32"
        ]
        if not raw_modes:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        f"Manifest {manifest.id!r} declares no non-FP32 default quantization modes."
                    ),
                    remediation=f"Pass --modes explicitly (valid modes: {supported_str}).",
                )
            )
    else:
        raw_modes = [m.strip() for m in modes if m.strip()]
        if not raw_modes:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message="Empty quantization modes list supplied.",
                    remediation=f"Specify one or more valid modes: {supported_str}.",
                )
            )

    deduped: list[QuantizeMode] = []
    seen: set[str] = set()
    for mode in raw_modes:
        if mode == "fp32":
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        "Mode 'fp32' is the baseline produced by the convert stage, "
                        "not a quantization mode."
                    ),
                    remediation=f"Specify quantization modes from: {supported_str}.",
                )
            )
        if mode not in SUPPORTED_QUANTIZE_MODES:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=f"Unsupported quantization mode {mode!r}.",
                    remediation=f"Choose from supported modes: {supported_str}.",
                )
            )
        if mode not in seen:
            seen.add(mode)
            deduped.append(mode)
    return deduped


def _resolve_convert_baseline(
    *,
    artifacts_root: Path,
    workspace_root: Path,
    model_id: str,
    run_id: str | None,
) -> tuple[str, Path, ArtifactDigest, Path, ArtifactDigest]:
    if run_id is not None:
        conv_manifest_path = artifacts_root / model_id / run_id / "convert" / "manifest.json"
        if not conv_manifest_path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        f"No completed convert baseline found for {model_id!r} "
                        f"under run_id={run_id!r}."
                    ),
                    remediation=f"Run `edgeforge convert {model_id} --run-id {run_id}` first.",
                )
            )
        active_run_id = run_id
    else:
        found = _find_latest_stage_manifest(artifacts_root, model_id, "convert")
        if found is None:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=f"No completed convert baseline found for model {model_id!r}.",
                    remediation=f"Run `edgeforge convert {model_id}` before quantizing.",
                )
            )
        active_run_id, conv_manifest_path = found

    try:
        conv_manifest = RunStageManifest.model_validate_json(
            conv_manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:  # noqa: BLE001
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(f"Corrupted convert manifest for {model_id}/{active_run_id}: {exc}"),
                raw_log=str(exc),
                remediation=f"Re-run `edgeforge convert {model_id} --force` to rebuild baseline.",
            )
        ) from exc

    outputs_by_name = {item.name: item for item in conv_manifest.outputs}
    onnx_digest = outputs_by_name.get("onnx")
    fp32_digest = outputs_by_name.get("fp32_tflite")
    if onnx_digest is None or fp32_digest is None:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(
                    f"Convert manifest for {model_id}/{active_run_id} is missing "
                    "required 'onnx' or 'fp32_tflite' outputs."
                ),
                remediation=f"Re-run `edgeforge convert {model_id} --force`.",
            )
        )

    def _resolve_artifact(digest: ArtifactDigest) -> Path:
        raw_p = Path(digest.path_rel)
        path = raw_p if raw_p.is_absolute() else (workspace_root / raw_p)
        if not path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        f"Convert baseline artifact {digest.name!r} missing at {digest.path_rel}."
                    ),
                    remediation=f"Re-run `edgeforge convert {model_id} --force`.",
                )
            )
        actual_sha = compute_sha256(path)
        if actual_sha != digest.sha256:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        f"Convert baseline artifact {digest.name!r} failed SHA-256 verification "
                        f"(expected {digest.sha256[:12]}, got {actual_sha[:12]})."
                    ),
                    remediation=f"Re-run `edgeforge convert {model_id} --force`.",
                )
            )
        return path

    onnx_path = _resolve_artifact(onnx_digest)
    fp32_path = _resolve_artifact(fp32_digest)
    return active_run_id, onnx_path, onnx_digest, fp32_path, fp32_digest


def _compute_mode_cache_key(
    store: ArtifactStore,
    *,
    mode: QuantizeMode,
    stage_name: QuantizeStageName,
    manifest: ZooModelManifest,
    onnx_digest: ArtifactDigest,
    fp32_digest: ArtifactDigest,
    sanity_samples_sha256: str,
    cal_provenance: CalibrationProvenance | None,
    lock_versions: dict[str, str],
    seed: int,
) -> str:
    """Compute canonical per-mode stage_input_hash with selective calibration invalidation."""
    output_specs_payload = (
        [t.model_dump(mode="json") for t in manifest.output.tensors]
        if manifest.output.tensors
        else None
    )
    output_section: dict[str, Any] = {"num_classes": manifest.output.num_classes}
    if output_specs_payload is not None and len(output_specs_payload) > 1:
        output_section["tensors"] = output_specs_payload
    manifest_subset: dict[str, Any] = {
        "mode": mode,
        "entrypoint": manifest.source.entrypoint,
        "input": manifest.input.model_dump(mode="json"),
        "preprocess": manifest.preprocess.model_dump(mode="json"),
        "output": output_section,
    }
    if mode != "fp16":
        manifest_subset["sanity_samples_sha256"] = sanity_samples_sha256
        manifest_subset["correlation_min"] = manifest.quantization.correlation_min
        if output_specs_payload is not None and len(output_specs_payload) > 1:
            manifest_subset["min_unique_bins"] = manifest.quantization.min_unique_bins
    if mode in ("int8_full", "int8_full_floatio"):
        manifest_subset["calibration_set_sha256"] = (
            cal_provenance.calibration_set_sha256 if cal_provenance is not None else None
        )
        manifest_subset["calibration_count"] = (
            cal_provenance.requested_count if cal_provenance is not None else None
        )
        manifest_subset["io_type"] = (
            manifest.quantization.io_type if mode == "int8_full" else "float32"
        )
        manifest_subset["leak_policy"] = manifest.quantization.leak_policy

    return store.compute_stage_input_hash(
        stage=stage_name,
        model_id=manifest.id,
        input_digests=[onnx_digest, fp32_digest],
        manifest_subset=manifest_subset,
        tool_versions=lock_versions,
        seed=seed,
    )


def _try_restore_cached_mode(
    store: ArtifactStore,
    *,
    cached: dict[str, Any],
    mode: QuantizeMode,
    dest_tflite: Path,
    stage_dir: Path,
    is_multi_output: bool = False,
) -> (
    tuple[
        ArtifactDigest,
        list[ArtifactDigest],
        QuantizationCheckReport,
        CorrelationSanityReport | None,
        list[OutputTensorQuantizationReport] | None,
        bool | None,
        dict[str, str],
    ]
    | None
):
    """Restore verified CAS artifacts and reports for a cached quantization mode."""
    logical_name = f"{mode}_tflite"
    outputs_raw = cached.get("outputs")
    tool_versions_raw = cached.get("tool_versions")
    if not isinstance(outputs_raw, list) or not isinstance(tool_versions_raw, dict):
        return None
    by_name = {
        entry["name"]: entry
        for entry in outputs_raw
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    if logical_name not in by_name or "quantization_check" not in by_name:
        return None
    if is_multi_output:
        if "per_output_check" not in by_name:
            return None
    elif mode != "fp16" and "correlation_sanity" not in by_name:
        return None

    try:
        variant_digest = store.restore_cas_output(
            str(by_name[logical_name]["sha256"]), logical_name, dest_tflite
        )
        check_dest = stage_dir / "quantization_check.json"
        check_digest = store.restore_cas_output(
            str(by_name["quantization_check"]["sha256"]), "quantization_check", check_dest
        )
        check_report = QuantizationCheckReport.model_validate_json(
            check_dest.read_text(encoding="utf-8")
        )
        stage_outputs: list[ArtifactDigest] = [variant_digest, check_digest]
        corr_report: CorrelationSanityReport | None = None
        output_reports: list[OutputTensorQuantizationReport] | None = None
        collapse_detected: bool | None = None
        if is_multi_output:
            per_out_dest = stage_dir / "per_output_check.json"
            per_out_digest = store.restore_cas_output(
                str(by_name["per_output_check"]["sha256"]), "per_output_check", per_out_dest
            )
            raw_per_out = json.loads(per_out_dest.read_text(encoding="utf-8"))
            output_reports = [
                OutputTensorQuantizationReport.model_validate(item)
                for item in raw_per_out["output_tensors"]
            ]
            collapse_detected = bool(raw_per_out["collapse_detected"])
            stage_outputs.append(per_out_digest)
        elif mode != "fp16":
            corr_dest = stage_dir / "correlation_sanity.json"
            corr_digest = store.restore_cas_output(
                str(by_name["correlation_sanity"]["sha256"]), "correlation_sanity", corr_dest
            )
            corr_report = CorrelationSanityReport.model_validate_json(
                corr_dest.read_text(encoding="utf-8")
            )
            stage_outputs.append(corr_digest)
        stage_versions = {str(k): str(v) for k, v in tool_versions_raw.items()}
        stage_versions.setdefault("edgeforge_core", CORE_VERSION)
        stage_versions.setdefault("python", platform.python_version())
        return (
            variant_digest,
            stage_outputs,
            check_report,
            corr_report,
            output_reports,
            collapse_detected,
            stage_versions,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _persist_failed_mode_artifacts(
    stage_dir: Path,
    stage_name: QuantizeStageName,
    err: StructuredError,
) -> None:
    """Atomically persist error.json and ensure stage.log records the failure."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage_dir / "stage.log"
    entry = f"[{utc_now_iso()}] ERROR {stage_name}: {err.message}\n"
    if not log_path.is_file() or log_path.stat().st_size == 0:
        extra = f"{err.log_excerpt}\n" if err.log_excerpt else ""
        atomic_write_text(log_path, entry + extra)
    else:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)
    atomic_write_json(stage_dir / "error.json", err.model_dump(mode="json"))


def run_quantize_stage(
    model_id: str,
    *,
    modes: list[str] | None = None,
    run_id: str | None = None,
    seed: int = 42,
    force: bool = False,
    calibration_count: int | None = None,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
    tf_python: str | None = None,
) -> QuantizeCliEnvelope:
    """Quantize a converted zoo model into requested TFLite precision variants."""
    if run_id is not None and not re.match(SAFE_ID_PATTERN, run_id):
        return QuantizeCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="zoo",
                message=f"Invalid run_id {run_id!r}.",
                remediation="Provide a safe alphanumeric run_id without path separators.",
            ),
        )
    if seed < 0:
        return QuantizeCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="zoo",
                message=f"Invalid seed {seed}: seed must be >= 0.",
                remediation="Provide a non-negative integer for --seed (e.g., --seed 42).",
            ),
        )

    ws_root = (workspace_root or PACKAGE_ROOT).resolve()
    art_root = (artifacts_root or (ws_root / "artifacts")).resolve()
    store = ArtifactStore(art_root, workspace_root=ws_root)
    current_stage: Any = "quantize"
    tmp_dir: Path | None = None
    active_run_id: str | None = None

    try:
        manifest, manifest_path = load_zoo_model_by_id(model_id, zoo_dir=zoo_root)
        if manifest.source.framework == "pytorch":
            try:
                ensure_pytorch_entrypoint_enabled(manifest.source.entrypoint)
            except PyTorchEntrypointError as exc:
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="quantize",
                        message=str(exc),
                        raw_log=str(exc),
                        remediation=exc.remediation,
                    )
                ) from exc
        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        requested_modes = _resolve_requested_modes(modes, manifest)

        active_run_id, onnx_path, onnx_digest, fp32_path, fp32_digest = _resolve_convert_baseline(
            artifacts_root=art_root,
            workspace_root=ws_root,
            model_id=manifest.id,
            run_id=run_id,
        )
        manifest_digest = ArtifactDigest(
            name="zoo_manifest",
            path_rel=store.relative_path(manifest_path),
            sha256=compute_sha256(manifest_path),
            size_bytes=manifest_path.stat().st_size,
        )

        run_root = art_root / manifest.id / active_run_id
        tmp_dir = run_root / ".tmp_quantize"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        sanity_samples_path = tmp_dir / "sanity_samples_nhwc.npy"
        sanity_shape, sanity_flat = generate_parity_samples_nhwc(manifest, seed=seed, count=16)
        save_npy_float32(sanity_samples_path, sanity_shape, sanity_flat)
        sanity_samples_sha256 = compute_sha256(sanity_samples_path)

        needs_calibration = any(m in ("int8_full", "int8_full_floatio") for m in requested_modes)
        cal_npy_path: Path | None = None
        cal_provenance: CalibrationProvenance | None = None
        if needs_calibration:
            cal_npy_path, cal_provenance = prepare_calibration_dataset(
                manifest,
                dest_npy_path=tmp_dir / "calibration_samples_nhwc.npy",
                calibration_count=calibration_count,
            )

        core_lock = lock.environments["core"]
        tf_lock = lock.environments["tf-convert"]
        quantize_lock_versions = {
            "edgeforge_core": CORE_VERSION,
            "core.python_version": core_lock.python_version,
            **{f"core.{pkg}": ver for pkg, ver in core_lock.packages.items()},
            "tf-convert.python_version": tf_lock.python_version,
            **tf_lock.packages,
        }

        fp32_size_bytes = fp32_path.stat().st_size
        fp32_sanity_outputs_path = tmp_dir / "fp32_sanity_outputs.npy"
        output_specs_payload = (
            [t.model_dump(mode="json") for t in manifest.output.tensors]
            if manifest.output.tensors
            else None
        )
        is_multi_output = bool(
            manifest.task == "detection"
            or (output_specs_payload and len(output_specs_payload) > 1)
            or manifest.output.kind == "yolo_split_norm"
        )
        fp32_sanity_outputs_npz_path = (
            tmp_dir / "fp32_sanity_outputs.npz" if is_multi_output else None
        )

        variant_records: list[QuantizedVariantRecord] = []
        agg_outputs: list[ArtifactDigest] = []
        combined_versions: dict[str, str] = {
            "edgeforge_core": CORE_VERSION,
            "python": platform.python_version(),
        }
        sub_stages_meta: dict[str, dict[str, Any]] = {}
        mode_errors: list[tuple[QuantizeMode, QuantizeStageName, StructuredError]] = []
        total_duration = 0.0

        for mode in requested_modes:
            stage_name = _mode_stage_name(mode)
            current_stage = stage_name
            m_start = time.monotonic()
            stage_dir = store.stage_dir(manifest.id, active_run_id, stage_name)
            dest_tflite = stage_dir / f"{manifest.id}_{mode}.tflite"
            tmp_tflite = tmp_dir / f"{manifest.id}_{mode}.tflite.tmp"
            var_out_npy = (
                None
                if (mode == "fp16" or is_multi_output)
                else (tmp_dir / f"{mode}_sanity_outputs.npy")
            )
            var_out_npz = tmp_dir / f"{mode}_sanity_outputs.npz" if is_multi_output else None
            var_quant_npz = tmp_dir / f"{mode}_quantized_outputs.npz" if is_multi_output else None
            check_tmp = tmp_dir / f"{stage_name}_quantization_check.json.tmp"
            corr_tmp = tmp_dir / f"{stage_name}_correlation_sanity.json.tmp"
            per_out_tmp = tmp_dir / f"{stage_name}_per_output_check.json.tmp"
            req_json = tmp_dir / f"{stage_name}.request.json"
            mode_temps = [
                p
                for p in (
                    tmp_tflite,
                    var_out_npy,
                    var_out_npz,
                    var_quant_npz,
                    check_tmp,
                    corr_tmp,
                    per_out_tmp,
                    req_json,
                )
                if p
            ]

            try:
                mode_cache_key = _compute_mode_cache_key(
                    store,
                    mode=mode,
                    stage_name=stage_name,
                    manifest=manifest,
                    onnx_digest=onnx_digest,
                    fp32_digest=fp32_digest,
                    sanity_samples_sha256=sanity_samples_sha256,
                    cal_provenance=cal_provenance,
                    lock_versions=quantize_lock_versions,
                    seed=seed,
                )

                cached = None if force else store.lookup_stage_cache(mode_cache_key)
                restored = (
                    _try_restore_cached_mode(
                        store,
                        cached=cached,
                        mode=mode,
                        dest_tflite=dest_tflite,
                        stage_dir=stage_dir,
                        is_multi_output=is_multi_output,
                    )
                    if cached is not None
                    else None
                )

                if restored is not None:
                    (
                        variant_digest,
                        stage_outputs,
                        check_report,
                        corr_report,
                        output_reports,
                        collapse_detected,
                        stage_versions,
                    ) = restored
                    mode_cache_hit = True
                else:
                    req = QuantizeWorkerRequest(
                        stage=stage_name,
                        mode=mode,
                        model_id=manifest.id,
                        run_id=active_run_id,
                        seed=seed,
                        entrypoint=manifest.source.entrypoint,
                        input_shape_nhwc=manifest.input.shape,
                        io_type=manifest.quantization.io_type,
                        leak_policy=manifest.quantization.leak_policy,
                        input_onnx_path=str(onnx_path),
                        fp32_tflite_path=str(fp32_path),
                        calibration_samples_npy_path=(
                            str(cal_npy_path)
                            if mode in ("int8_full", "int8_full_floatio")
                            and cal_npy_path is not None
                            else None
                        ),
                        sanity_samples_npy_path=str(sanity_samples_path),
                        output_artifact_path=str(tmp_tflite),
                        fp32_outputs_npy_path=(
                            None
                            if (mode == "fp16" or is_multi_output)
                            else str(fp32_sanity_outputs_path)
                        ),
                        variant_outputs_npy_path=(
                            str(var_out_npy) if var_out_npy is not None else None
                        ),
                        fp32_outputs_npz_path=(
                            str(fp32_sanity_outputs_npz_path)
                            if fp32_sanity_outputs_npz_path is not None
                            else None
                        ),
                        variant_outputs_npz_path=(
                            str(var_out_npz) if var_out_npz is not None else None
                        ),
                        variant_quantized_outputs_npz_path=(
                            str(var_quant_npz) if var_quant_npz is not None else None
                        ),
                        output_specs=output_specs_payload,
                        log_file_path=str(stage_dir / "stage.log"),
                    )
                    res = run_quantize_worker(
                        req,
                        req_json,
                        python_executable=tf_python,
                    )

                    # Gate 1: TensorFlow-free FlatBuffer verification in core
                    check_report = verify_quantized_tflite(
                        tmp_tflite,
                        mode=mode,
                        manifest_io_type=manifest.quantization.io_type,
                        leak_policy=manifest.quantization.leak_policy,
                    )
                    if check_report.status == "failed":
                        if not check_report.io_dtype_valid or not check_report.quant_params_valid:
                            raise EdgeForgeConvertError(
                                build_stage_failure_error(
                                    stage=stage_name,
                                    message=(
                                        f"{stage_name} failed post-quantization verification: "
                                        f"{check_report.mcu_deployable_reason}"
                                    ),
                                    raw_log=check_report.mcu_deployable_reason,
                                    op_name_if_known=None,
                                    remediation=(
                                        "Inspect tensor quantization scales (>0, finite), "
                                        "zero-point dtype bounds, and manifest "
                                        "quantization.io_type."
                                    ),
                                )
                            )
                        offending_op = primary_offending_float_op(
                            check_report.float_ops_detected
                        ) or (
                            check_report.flex_ops_detected[0]
                            if check_report.flex_ops_detected
                            else None
                        )
                        leaked_summary: list[str] = list(check_report.float_ops_detected)
                        if check_report.flex_ops_detected:
                            leaked_summary.extend(check_report.flex_ops_detected)
                        raise EdgeForgeConvertError(
                            build_stage_failure_error(
                                stage=stage_name,
                                message=(
                                    f"{stage_name} quantization leak detected under "
                                    f"leak_policy='fail': offending operators "
                                    f"{leaked_summary}."
                                ),
                                raw_log=check_report.mcu_deployable_reason,
                                op_name_if_known=offending_op,
                                remediation=(
                                    "Replace offending float or Flex operators with "
                                    "INT8-quantizable equivalents or set "
                                    "quantization.leak_policy to 'flag' if non-MCU fallback "
                                    "is acceptable."
                                ),
                            )
                        )

                    # Gate 2: Per-output collapse check (multi-output) or single-output correlation
                    corr_report = None
                    output_reports = None
                    collapse_detected = None
                    if is_multi_output:
                        fp32_out_dict: dict[str, Any] = {}
                        var_out_dict: dict[str, Any] = {}
                        var_quant_dict: dict[str, Any] = {}
                        if fp32_sanity_outputs_npz_path and fp32_sanity_outputs_npz_path.is_file():
                            with np.load(fp32_sanity_outputs_npz_path, allow_pickle=False) as f_npz:
                                fp32_out_dict = {
                                    k: np.asarray(f_npz[k], dtype=np.float32) for k in f_npz.files
                                }
                        if var_out_npz is not None and var_out_npz.is_file():
                            with np.load(var_out_npz, allow_pickle=False) as v_npz:
                                var_out_dict = {
                                    k: np.asarray(v_npz[k], dtype=np.float32) for k in v_npz.files
                                }
                        if var_quant_npz is not None and var_quant_npz.is_file():
                            with np.load(var_quant_npz, allow_pickle=False) as q_npz:
                                var_quant_dict = {k: np.asarray(q_npz[k]) for k in q_npz.files}
                        if mode != "fp16" and (not fp32_out_dict or not var_out_dict):
                            raise EdgeForgeConvertError(
                                build_stage_failure_error(
                                    stage=stage_name,
                                    message=(
                                        f"{stage_name} missing multi-output probe inference "
                                        "archives for per-output collapse inspection."
                                    ),
                                    remediation=(
                                        "Inspect stage.log for TFLite CPU probe inference errors."
                                    ),
                                )
                            )
                        output_reports, collapse_detected = inspect_multi_output_quantization(
                            tmp_tflite,
                            output_specs=manifest.output.tensors or [],
                            fp32_outputs=fp32_out_dict or None,
                            variant_outputs=var_out_dict or None,
                            variant_quantized_outputs=var_quant_dict or None,
                            min_unique_bins=manifest.quantization.min_unique_bins,
                            require_split_detection_head=(
                                manifest.task == "detection" and mode != "fp16"
                            ),
                        )
                        if collapse_detected and manifest.quantization.leak_policy == "fail":
                            collapsed_names = [r.tensor_name for r in output_reports if r.collapsed]
                            reasons = "; ".join(
                                r.collapse_reason or r.tensor_name
                                for r in output_reports
                                if r.collapsed
                            )
                            raise EdgeForgeConvertError(
                                build_stage_failure_error(
                                    stage=stage_name,
                                    message=(
                                        f"{stage_name} output collapse detected in "
                                        f"{collapsed_names}: {reasons}"
                                    ),
                                    raw_log=reasons,
                                    remediation=(
                                        "Split/normalize mixed-scale detection outputs or inspect "
                                        "calibration range for collapsed tensor(s)."
                                    ),
                                )
                            )
                    elif mode != "fp16":
                        if (
                            not fp32_sanity_outputs_path.is_file()
                            or var_out_npy is None
                            or not var_out_npy.is_file()
                        ):
                            raise EdgeForgeConvertError(
                                build_stage_failure_error(
                                    stage=stage_name,
                                    message=(
                                        f"{stage_name} missing sanity inference outputs "
                                        "for correlation check."
                                    ),
                                    remediation=(
                                        "Inspect stage.log for TFLite CPU sanity inference errors."
                                    ),
                                )
                            )
                        fp32_arr = np.load(fp32_sanity_outputs_path, allow_pickle=False)
                        var_arr = np.load(var_out_npy, allow_pickle=False)
                        corr_report = compute_output_correlation(
                            fp32_arr,
                            var_arr,
                            mode=mode,
                            seed=seed,
                            threshold_min=manifest.quantization.correlation_min,
                        )
                        if not corr_report.passed:
                            raise EdgeForgeConvertError(
                                build_stage_failure_error(
                                    stage=stage_name,
                                    message=(
                                        f"{stage_name} failed INT8-vs-FP32 output correlation "
                                        f"sanity check (not an accuracy claim): "
                                        f"pearson_r={corr_report.correlation:.4f} "
                                        f"< threshold={corr_report.threshold_min} "
                                        f"(all_finite={corr_report.all_finite}, "
                                        f"non_degenerate={corr_report.non_degenerate})."
                                    ),
                                    remediation=(
                                        "Inspect calibration distribution, preprocessing scaling, "
                                        "or quantization.correlation_min threshold."
                                    ),
                                )
                            )

                    logical_name = f"{mode}_tflite"
                    variant_digest = store.store_stage_output(tmp_tflite, logical_name, dest_tflite)
                    atomic_write_json(check_tmp, check_report.model_dump(mode="json"))
                    check_digest = store.store_stage_output(
                        check_tmp, "quantization_check", stage_dir / "quantization_check.json"
                    )
                    stage_outputs = [variant_digest, check_digest]
                    if output_reports is not None:
                        atomic_write_json(
                            per_out_tmp,
                            {
                                "collapse_detected": bool(collapse_detected),
                                "output_tensors": [
                                    r.model_dump(mode="json") for r in output_reports
                                ],
                            },
                        )
                        per_out_digest = store.store_stage_output(
                            per_out_tmp, "per_output_check", stage_dir / "per_output_check.json"
                        )
                        stage_outputs.append(per_out_digest)
                    if corr_report is not None:
                        atomic_write_json(corr_tmp, corr_report.model_dump(mode="json"))
                        corr_digest = store.store_stage_output(
                            corr_tmp, "correlation_sanity", stage_dir / "correlation_sanity.json"
                        )
                        stage_outputs.append(corr_digest)

                    raw_versions = res.payload.get("tool_versions") or {}
                    worker_versions = {str(k): str(v) for k, v in raw_versions.items()}
                    stage_versions = {
                        "edgeforge_core": CORE_VERSION,
                        "python": platform.python_version(),
                        **worker_versions,
                    }
                    mode_cache_hit = False
                    store.save_stage_cache(
                        mode_cache_key,
                        {
                            "stage": stage_name,
                            "mode": mode,
                            "tool_versions": stage_versions,
                            "outputs": [d.model_dump(mode="json") for d in stage_outputs],
                        },
                    )

                compression_ratio = round(fp32_size_bytes / variant_digest.size_bytes, 4)
                variant_record = QuantizedVariantRecord(
                    variant=mode,
                    tflite_path_rel=variant_digest.path_rel,
                    model_sha256=variant_digest.sha256,
                    file_size_bytes=variant_digest.size_bytes,
                    compression_ratio=compression_ratio,
                    mcu_deployable=check_report.mcu_deployable,
                    mcu_deployable_reason=check_report.mcu_deployable_reason,
                    io_type=check_report.expected_io_dtype,
                    float_ops_detected=check_report.float_ops_detected,
                    correlation_sanity=(
                        corr_report.to_summary() if corr_report is not None else None
                    ),
                )
                combined_versions.update(stage_versions)

                m_duration = round(max(0.0, time.monotonic() - m_start), 4)
                total_duration = round(total_duration + m_duration, 4)
                prior_found = _find_latest_stage_manifest(art_root, manifest.id, stage_name)
                rerun_cmp = compute_rerun_comparison(
                    stage_outputs, prior_found[1] if prior_found else None
                )

                stage_schema_version = (
                    "1.5.0"
                    if (output_reports is not None or collapse_detected is not None)
                    else "1.2.0"
                )
                stage_manifest = RunStageManifest(
                    schema_version=stage_schema_version,
                    model_id=manifest.id,
                    run_id=active_run_id,
                    stage=stage_name,
                    inputs=[onnx_digest, fp32_digest, manifest_digest],
                    outputs=stage_outputs,
                    tool_versions=stage_versions,
                    parameters={
                        "mode": mode,
                        "io_type": check_report.expected_io_dtype,
                        "leak_policy": manifest.quantization.leak_policy,
                        "check_status": check_report.status,
                        "stage_input_hash": mode_cache_key,
                        "calibration_count": (
                            cal_provenance.requested_count
                            if mode in ("int8_full", "int8_full_floatio")
                            and cal_provenance is not None
                            else None
                        ),
                        "calibration_provenance": (
                            cal_provenance.model_dump(mode="json")
                            if mode in ("int8_full", "int8_full_floatio")
                            and cal_provenance is not None
                            else None
                        ),
                        "cache_hit": mode_cache_hit,
                    },
                    seed=seed,
                    git=git_info,
                    timestamp_utc=utc_now_iso(),
                    duration_sec=m_duration,
                    rerun_comparison=rerun_cmp,
                    variants=[variant_record],
                    output_tensors=output_reports,
                    collapse_detected=collapse_detected,
                )
                atomic_write_json(
                    stage_dir / "manifest.json", stage_manifest.model_dump(mode="json")
                )
                (stage_dir / "error.json").unlink(missing_ok=True)

                variant_records.append(variant_record)
                agg_outputs.append(variant_digest)
                mode_meta: dict[str, Any] = {
                    "duration_sec": m_duration,
                    "cache_hit": mode_cache_hit,
                    "stage_input_hash": mode_cache_key,
                    "check_status": check_report.status,
                    "mcu_deployable": check_report.mcu_deployable,
                    "compression_ratio": compression_ratio,
                }
                if output_reports is not None:
                    mode_meta["output_tensors"] = [
                        r.model_dump(mode="json") for r in output_reports
                    ]
                    mode_meta["collapse_detected"] = bool(collapse_detected)
                sub_stages_meta[stage_name] = mode_meta
            except EdgeForgeConvertError as exc:
                ArtifactStore.cleanup_temp_files(*mode_temps)
                mode_err = exc.structured_error
                if mode_err.stage != stage_name:
                    mode_err = mode_err.model_copy(update={"stage": stage_name})
                _persist_failed_mode_artifacts(stage_dir, stage_name, mode_err)
                mode_errors.append((mode, stage_name, mode_err))
            except Exception as exc:  # noqa: BLE001 - isolate unexpected failure per mode
                ArtifactStore.cleanup_temp_files(*mode_temps)
                mode_err = build_stage_failure_error(
                    stage=stage_name,
                    message=f"Unexpected failure in {stage_name}: {type(exc).__name__}: {exc}",
                    raw_log=str(exc),
                )
                _persist_failed_mode_artifacts(stage_dir, stage_name, mode_err)
                mode_errors.append((mode, stage_name, mode_err))

        current_stage = "quantize"
        agg_dir = store.stage_dir(manifest.id, active_run_id, "quantize")

        if mode_errors:
            _primary_mode, _primary_stage, primary_err = mode_errors[0]
            succeeded_modes = [v.variant for v in variant_records]
            failed_modes = [m for m, _, _ in mode_errors]
            notes: list[str] = []
            if len(mode_errors) > 1:
                notes.append(f"Failed modes: {', '.join(failed_modes)}.")
            if succeeded_modes:
                notes.append(f"Succeeded modes preserved intact: {', '.join(succeeded_modes)}.")
            returned_err = (
                primary_err.model_copy(
                    update={"remediation": f"{primary_err.remediation} {' '.join(notes)}"}
                )
                if notes
                else primary_err
            )
            atomic_write_json(agg_dir / "error.json", returned_err.model_dump(mode="json"))
            return QuantizeCliEnvelope(ok=False, data=None, error=returned_err)

        agg_prior = _find_latest_stage_manifest(art_root, manifest.id, "quantize")
        agg_rerun_cmp = compute_rerun_comparison(agg_outputs, agg_prior[1] if agg_prior else None)
        agg_collapse_detected = (
            any(bool(m.get("collapse_detected")) for m in sub_stages_meta.values())
            if is_multi_output
            else None
        )
        agg_schema_version = "1.5.0" if agg_collapse_detected is not None else "1.2.0"
        agg_manifest = RunStageManifest(
            schema_version=agg_schema_version,
            model_id=manifest.id,
            run_id=active_run_id,
            stage="quantize",
            inputs=[onnx_digest, fp32_digest, manifest_digest],
            outputs=agg_outputs,
            tool_versions=combined_versions,
            parameters={
                "modes": list(requested_modes),
                "io_type": manifest.quantization.io_type,
                "leak_policy": manifest.quantization.leak_policy,
                "calibration_count": (
                    cal_provenance.requested_count if cal_provenance is not None else None
                ),
                "calibration_provenance": (
                    cal_provenance.model_dump(mode="json") if cal_provenance is not None else None
                ),
                "sub_stages": sub_stages_meta,
            },
            seed=seed,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=total_duration,
            rerun_comparison=agg_rerun_cmp,
            variants=variant_records,
            collapse_detected=agg_collapse_detected,
        )
        atomic_write_json(agg_dir / "manifest.json", agg_manifest.model_dump(mode="json"))
        (agg_dir / "error.json").unlink(missing_ok=True)

        return QuantizeCliEnvelope(
            ok=True,
            data=QuantizeCliData(
                model_id=manifest.id,
                run_id=active_run_id,
                variants=variant_records,
                manifest=agg_manifest,
            ),
            error=None,
        )
    except EdgeForgeConvertError as exc:
        if active_run_id is not None and str(current_stage).startswith("quantize"):
            err_dir = store.stage_dir(model_id, active_run_id, str(current_stage))
            atomic_write_json(err_dir / "error.json", exc.structured_error.model_dump(mode="json"))
        return QuantizeCliEnvelope(ok=False, data=None, error=exc.structured_error)
    except Exception as exc:  # noqa: BLE001 - guarantee zero raw tracebacks escape facade/CLI
        err = build_stage_failure_error(
            stage=current_stage,
            message=f"Unexpected failure in {current_stage}: {type(exc).__name__}: {exc}",
            raw_log=str(exc),
        )
        if active_run_id is not None and str(current_stage).startswith("quantize"):
            err_dir = store.stage_dir(model_id, active_run_id, str(current_stage))
            atomic_write_json(err_dir / "error.json", err.model_dump(mode="json"))
        return QuantizeCliEnvelope(ok=False, data=None, error=err)
    finally:
        if tmp_dir is not None:
            store.cleanup_scratch_dir(tmp_dir)
