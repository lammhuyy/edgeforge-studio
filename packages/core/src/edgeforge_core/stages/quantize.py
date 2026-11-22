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
    QuantizedVariantRecord,
    QuantizeMode,
    QuantizeStageName,
    RunStageManifest,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.quantize_math import compute_output_correlation
from edgeforge_core.stages.runner import QuantizeWorkerRequest, run_quantize_worker
from edgeforge_core.store import (
    ArtifactStore,
    atomic_write_json,
    compute_sha256,
)
from edgeforge_core.tflite_flatbuffer import (
    primary_offending_float_op,
    verify_quantized_tflite,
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
                message=(
                    f"Corrupted convert manifest for {model_id}/{active_run_id}: {exc}"
                ),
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
    _ = force  # Full input-hash resumability & --force override wired in US4 (T034).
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
        lock = load_toolchain_lock(toolchain_lock_path)
        _ = lock  # Pinned versions incorporated into stage cache keys in T034.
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

        needs_calibration = any(
            m in ("int8_full", "int8_full_floatio") for m in requested_modes
        )
        cal_npy_path: Path | None = None
        cal_provenance: CalibrationProvenance | None = None
        if needs_calibration:
            cal_npy_path, cal_provenance = prepare_calibration_dataset(
                manifest,
                dest_npy_path=tmp_dir / "calibration_samples_nhwc.npy",
                calibration_count=calibration_count,
            )

        fp32_size_bytes = fp32_path.stat().st_size
        fp32_sanity_outputs_path = tmp_dir / "fp32_sanity_outputs.npy"

        variant_records: list[QuantizedVariantRecord] = []
        agg_outputs: list[ArtifactDigest] = []
        combined_versions: dict[str, str] = {
            "edgeforge_core": CORE_VERSION,
            "python": platform.python_version(),
        }
        sub_stages_meta: dict[str, dict[str, Any]] = {}
        total_duration = 0.0

        for mode in requested_modes:
            stage_name = _mode_stage_name(mode)
            current_stage = stage_name
            m_start = time.monotonic()
            stage_dir = store.stage_dir(manifest.id, active_run_id, stage_name)
            dest_tflite = stage_dir / f"{manifest.id}_{mode}.tflite"
            tmp_tflite = tmp_dir / f"{manifest.id}_{mode}.tflite.tmp"
            var_out_npy = (
                None if mode == "fp16" else (tmp_dir / f"{mode}_sanity_outputs.npy")
            )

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
                    if mode in ("int8_full", "int8_full_floatio") and cal_npy_path is not None
                    else None
                ),
                sanity_samples_npy_path=str(sanity_samples_path),
                output_artifact_path=str(tmp_tflite),
                fp32_outputs_npy_path=(
                    None if mode == "fp16" else str(fp32_sanity_outputs_path)
                ),
                variant_outputs_npy_path=str(var_out_npy) if var_out_npy is not None else None,
                log_file_path=str(stage_dir / "stage.log"),
            )
            res = run_quantize_worker(
                req,
                tmp_dir / f"{stage_name}.request.json",
                python_executable=tf_python,
            )

            # Gate 1: TensorFlow-free FlatBuffer verification in core (dtypes, qparams, float ops)
            check_report = verify_quantized_tflite(
                tmp_tflite,
                mode=mode,
                manifest_io_type=manifest.quantization.io_type,
                leak_policy=manifest.quantization.leak_policy,
            )
            if check_report.status == "failed":
                ArtifactStore.cleanup_temp_files(tmp_tflite)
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
                                "Inspect tensor quantization scales (>0, finite), zero-point "
                                "dtype bounds, and manifest quantization.io_type."
                            ),
                        )
                    )
                offending_op = primary_offending_float_op(check_report.float_ops_detected)
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage=stage_name,
                        message=(
                            f"{stage_name} quantization leak detected under leak_policy='fail': "
                            f"remaining float operators {check_report.float_ops_detected}."
                        ),
                        raw_log=check_report.mcu_deployable_reason,
                        op_name_if_known=offending_op,
                        remediation=(
                            "Replace offending float operators with INT8-quantizable equivalents "
                            "or set quantization.leak_policy to 'flag' if non-MCU fallback "
                            "is acceptable."
                        ),
                    )
                )

            # Gate 2: INT8 vs FP32 correlation sanity check in core (not an accuracy claim)
            corr_report: CorrelationSanityReport | None = None
            if mode != "fp16":
                if (
                    not fp32_sanity_outputs_path.is_file()
                    or var_out_npy is None
                    or not var_out_npy.is_file()
                ):
                    ArtifactStore.cleanup_temp_files(tmp_tflite)
                    raise EdgeForgeConvertError(
                        build_stage_failure_error(
                            stage=stage_name,
                            message=(
                                f"{stage_name} missing sanity inference outputs "
                                "for correlation check."
                            ),
                            remediation="Inspect stage.log for TFLite CPU sanity inference errors.",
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
                    ArtifactStore.cleanup_temp_files(tmp_tflite)
                    raise EdgeForgeConvertError(
                        build_stage_failure_error(
                            stage=stage_name,
                            message=(
                                f"{stage_name} failed INT8-vs-FP32 output correlation sanity check "
                                f"(not an accuracy claim): pearson_r={corr_report.correlation:.4f} "
                                f"< threshold={corr_report.threshold_min} "
                                f"(all_finite={corr_report.all_finite}, "
                                f"non_degenerate={corr_report.non_degenerate})."
                            ),
                            remediation=(
                                "Inspect calibration distribution, preprocessing scaling, or "
                                "quantization.correlation_min threshold."
                            ),
                        )
                    )

            logical_name = f"{mode}_tflite"
            variant_digest = store.store_stage_output(tmp_tflite, logical_name, dest_tflite)
            check_tmp = tmp_dir / f"{stage_name}_quantization_check.json.tmp"
            atomic_write_json(check_tmp, check_report.model_dump(mode="json"))
            check_digest = store.store_stage_output(
                check_tmp, "quantization_check", stage_dir / "quantization_check.json"
            )
            stage_outputs: list[ArtifactDigest] = [variant_digest, check_digest]
            if corr_report is not None:
                corr_tmp = tmp_dir / f"{stage_name}_correlation_sanity.json.tmp"
                atomic_write_json(corr_tmp, corr_report.model_dump(mode="json"))
                corr_digest = store.store_stage_output(
                    corr_tmp, "correlation_sanity", stage_dir / "correlation_sanity.json"
                )
                stage_outputs.append(corr_digest)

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
                correlation_sanity=corr_report.to_summary() if corr_report is not None else None,
            )

            raw_versions = res.payload.get("tool_versions") or {}
            worker_versions = {str(k): str(v) for k, v in raw_versions.items()}
            stage_versions = {
                "edgeforge_core": CORE_VERSION,
                "python": platform.python_version(),
                **worker_versions,
            }
            combined_versions.update(stage_versions)

            m_duration = round(max(0.0, time.monotonic() - m_start), 4)
            total_duration = round(total_duration + m_duration, 4)
            prior_found = _find_latest_stage_manifest(
                art_root, manifest.id, stage_name, exclude_run_id=active_run_id
            )
            rerun_cmp = compute_rerun_comparison(
                stage_outputs, prior_found[1] if prior_found else None
            )

            stage_manifest = RunStageManifest(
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
                    "calibration_count": (
                        cal_provenance.requested_count
                        if mode in ("int8_full", "int8_full_floatio") and cal_provenance is not None
                        else None
                    ),
                    "calibration_provenance": (
                        cal_provenance.model_dump(mode="json")
                        if mode in ("int8_full", "int8_full_floatio") and cal_provenance is not None
                        else None
                    ),
                    "cache_hit": False,
                },
                seed=seed,
                git=git_info,
                timestamp_utc=utc_now_iso(),
                duration_sec=m_duration,
                rerun_comparison=rerun_cmp,
                variants=[variant_record],
            )
            atomic_write_json(stage_dir / "manifest.json", stage_manifest.model_dump(mode="json"))

            variant_records.append(variant_record)
            agg_outputs.append(variant_digest)
            sub_stages_meta[stage_name] = {
                "duration_sec": m_duration,
                "cache_hit": False,
                "check_status": check_report.status,
                "mcu_deployable": check_report.mcu_deployable,
                "compression_ratio": compression_ratio,
            }

        current_stage = "quantize"
        agg_dir = store.stage_dir(manifest.id, active_run_id, "quantize")
        agg_prior = _find_latest_stage_manifest(
            art_root, manifest.id, "quantize", exclude_run_id=active_run_id
        )
        agg_rerun_cmp = compute_rerun_comparison(
            agg_outputs, agg_prior[1] if agg_prior else None
        )
        agg_manifest = RunStageManifest(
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
        )
        atomic_write_json(agg_dir / "manifest.json", agg_manifest.model_dump(mode="json"))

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
