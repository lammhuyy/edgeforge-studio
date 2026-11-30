"""Two-stage FP32 conversion pipeline orchestrator (Source -> ONNX -> TFLite FP32)."""

from __future__ import annotations

import json
import platform
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.errors import (
    ConvertCliData,
    ConvertCliEnvelope,
    EdgeForgeConvertError,
    build_stage_failure_error,
)
from edgeforge_core.manifest import ZooModelManifest, load_zoo_model_by_id
from edgeforge_core.preprocess import generate_parity_samples_nhwc, save_npy_float32
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    ArtifactDigest,
    ParityReport,
    RunStageManifest,
    compute_rerun_comparison,
    detect_git_provenance,
    generate_run_id,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.stages.runner import StageWorkerRequest, run_stage_worker
from edgeforge_core.store import (
    ArtifactStore,
    atomic_copy_file,
    atomic_write_json,
    compute_sha256,
)
from edgeforge_core.zoo.entrypoints import (
    PyTorchEntrypointError,
    ensure_pytorch_entrypoint_enabled,
)


def _resolve_weights_path(
    manifest: ZooModelManifest,
    manifest_path: Path,
    workspace_root: Path,
) -> Path:
    weights_spec = manifest.source.weights
    if weights_spec.location_type == "local_path":
        raw_path = Path(weights_spec.location)
        candidates = (
            [raw_path]
            if raw_path.is_absolute()
            else [manifest_path.parent / raw_path, workspace_root / raw_path]
        )
        resolved = next((p for p in candidates if p.is_file()), None)
        if resolved is None:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="zoo",
                    message=f"Local model weights not found at {weights_spec.location!r}.",
                    remediation=(
                        "Provision local uncommitted weights matching manifest "
                        "source.weights.location (see data/README.md and "
                        "scripts/setup_venvs.sh --yolov8n-only; never commit weights)."
                    ),
                )
            )
    else:
        cache_dir = workspace_root / "cache" / "weights"
        candidates = [
            cache_dir / f"{manifest.id}.pth",
            cache_dir / f"{manifest.id}.pt",
            cache_dir / f"{manifest.id}.weights",
            cache_dir / Path(weights_spec.location).name,
        ]
        resolved = next((p for p in candidates if p.is_file()), None)
        if resolved is None:
            dest_name = cache_dir / Path(weights_spec.location).name
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="zoo",
                    message=(
                        f"Pretrained weights for {manifest.id!r} are not cached under {cache_dir}."
                    ),
                    remediation=(
                        f"Download weights from {weights_spec.location} into {dest_name} "
                        "before running offline conversion."
                    ),
                )
            )

    actual_sha = compute_sha256(resolved)
    if weights_spec.sha256 and actual_sha != weights_spec.sha256:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="zoo",
                message=(
                    f"Weights SHA-256 mismatch for {resolved.name}: "
                    f"expected {weights_spec.sha256}, got {actual_sha}."
                ),
                remediation=(
                    "Re-download or regenerate the model weights matching source.weights.sha256."
                ),
            )
        )
    return resolved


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


def _find_latest_prior_stage_manifest(
    artifacts_root: Path,
    model_id: str,
    stage: str,
    current_run_id: str,
) -> Path | None:
    model_dir = artifacts_root / model_id
    if not model_dir.is_dir():
        return None
    candidates: list[tuple[datetime, int, str, Path]] = []
    for run_dir in model_dir.iterdir():
        if not run_dir.is_dir() or run_dir.name == current_run_id:
            continue
        manifest_file = run_dir / stage / "manifest.json"
        if manifest_file.is_file():
            ts = _parse_manifest_timestamp(manifest_file)
            candidates.append((ts, manifest_file.stat().st_mtime_ns, run_dir.name, manifest_file))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return candidates[-1][3]


def run_convert_stage(
    model_id: str,
    *,
    run_id: str | None = None,
    seed: int = 42,
    force: bool = False,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
    torch_python: str | None = None,
    tf_python: str | None = None,
) -> ConvertCliEnvelope:
    """Execute Source -> ONNX -> TFLite FP32 conversion with parity validation and CAS output."""
    if run_id is not None and not re.match(SAFE_ID_PATTERN, run_id):
        return ConvertCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="zoo",
                message=f"Invalid run_id {run_id!r}.",
                remediation="Provide a safe alphanumeric run_id without path separators.",
            ),
        )
    if seed < 0:
        return ConvertCliEnvelope(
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
    active_run_id = run_id or generate_run_id()
    current_stage: Any = "zoo"
    tmp_dir: Path | None = None

    try:
        manifest, manifest_path = load_zoo_model_by_id(model_id, zoo_dir=zoo_root)
        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        weights_path = _resolve_weights_path(manifest, manifest_path, ws_root)

        manifest_digest = ArtifactDigest(
            name="zoo_manifest",
            path_rel=store.relative_path(manifest_path),
            sha256=compute_sha256(manifest_path),
            size_bytes=manifest_path.stat().st_size,
        )
        weights_digest = ArtifactDigest(
            name=f"{manifest.id}_weights",
            path_rel=store.relative_path(weights_path),
            sha256=compute_sha256(weights_path),
            size_bytes=weights_path.stat().st_size,
        )

        # Prepare 16-sample parity batch via the single manifest-driven preprocessing path
        run_root = art_root / manifest.id / active_run_id
        tmp_dir = run_root / ".tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        parity_samples_path = tmp_dir / "parity_samples_nhwc.npy"
        sample_shape, sample_flat = generate_parity_samples_nhwc(manifest, seed=seed, count=16)
        save_npy_float32(parity_samples_path, sample_shape, sample_flat)
        parity_samples_sha256 = compute_sha256(parity_samples_path)

        core_lock = lock.environments["core"]
        core_lock_versions = {
            "core.python_version": core_lock.python_version,
            **{f"core.{pkg}": ver for pkg, ver in core_lock.packages.items()},
        }

        # ---- Stage 1: source_to_onnx ----
        current_stage = "source_to_onnx"
        if manifest.source.framework == "pytorch":
            try:
                ensure_pytorch_entrypoint_enabled(manifest.source.entrypoint)
            except PyTorchEntrypointError as exc:
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="source_to_onnx",
                        message=str(exc),
                        raw_log=str(exc),
                        remediation=exc.remediation,
                    )
                ) from exc
        s1_start = time.monotonic()
        s1_dir = store.stage_dir(manifest.id, active_run_id, "source_to_onnx")
        s1_onnx_dest = s1_dir / f"{manifest.id}.onnx"
        s1_parity_dest = s1_dir / "parity_report.json"
        s1_manifest_dest = s1_dir / "manifest.json"
        s1_ref_outputs_tmp = tmp_dir / "source_to_onnx_outputs.npy"
        output_specs_payload = (
            [t.model_dump(mode="json") for t in manifest.output.tensors]
            if manifest.output.tensors
            else None
        )
        output_names_payload = (
            [t.name for t in manifest.output.tensors] if manifest.output.tensors else None
        )
        s1_ref_npz_tmp = (
            tmp_dir / "source_to_onnx_outputs.npz"
            if output_names_payload and len(output_names_payload) > 1
            else None
        )
        s1_output_subset: dict[str, Any] = {"num_classes": manifest.output.num_classes}
        if manifest.output.tensors:
            s1_output_subset["tensors"] = output_specs_payload

        s1_env_lock = lock.environments["torch-export"]
        s1_lock_versions = {
            "edgeforge_core": CORE_VERSION,
            **core_lock_versions,
            "torch-export.python_version": s1_env_lock.python_version,
            **s1_env_lock.packages,
        }
        s1_cache_key = store.compute_stage_input_hash(
            stage="source_to_onnx",
            model_id=manifest.id,
            input_digests=[manifest_digest, weights_digest],
            manifest_subset={
                "source": manifest.source.model_dump(mode="json"),
                "input": manifest.input.model_dump(mode="json"),
                "preprocess": manifest.preprocess.model_dump(mode="json"),
                "output": s1_output_subset,
                "export": manifest.export.model_dump(mode="json"),
            },
            tool_versions=s1_lock_versions,
            seed=seed,
        )

        s1_cached = None if force else store.lookup_stage_cache(s1_cache_key)
        if s1_cached is not None:
            cached_out_by_name = {o["name"]: o for o in s1_cached["outputs"]}
            onnx_digest = store.restore_cas_output(
                cached_out_by_name["onnx"]["sha256"], "onnx", s1_onnx_dest
            )
            s1_parity_digest = store.restore_cas_output(
                cached_out_by_name["parity_report"]["sha256"], "parity_report", s1_parity_dest
            )
            s1_tool_versions = dict(s1_cached["tool_versions"])
            s1_tool_versions.setdefault("python", platform.python_version())
            s1_converting_opset = int(s1_cached.get("converting_opset", manifest.export.opset))
            s1_cache_hit = True
        else:
            s1_onnx_tmp = tmp_dir / f"{manifest.id}.onnx.tmp"
            s1_parity_tmp = tmp_dir / "s1_parity_report.json.tmp"
            s1_req = StageWorkerRequest(
                stage="source_to_onnx",
                model_id=manifest.id,
                run_id=active_run_id,
                seed=seed,
                entrypoint=manifest.source.entrypoint,
                weights_path=str(weights_path),
                input_shape_nhwc=manifest.input.shape,
                input_dtype=manifest.input.dtype,
                layout_source=manifest.input.layout_source,
                num_classes=manifest.output.num_classes,
                opset=manifest.export.opset,
                parity_atol=manifest.export.parity_atol,
                parity_samples_npy_path=str(parity_samples_path),
                reference_outputs_npy_path=str(s1_ref_outputs_tmp),
                reference_outputs_npz_path=str(s1_ref_npz_tmp) if s1_ref_npz_tmp else None,
                output_names=output_names_payload,
                output_specs=output_specs_payload,
                output_artifact_path=str(s1_onnx_tmp),
                parity_report_path=str(s1_parity_tmp),
                log_file_path=str(s1_dir / "stage.log"),
            )
            res1 = run_stage_worker(
                s1_req,
                tmp_dir / "source_to_onnx.request.json",
                python_executable=torch_python,
            )
            onnx_digest = store.store_stage_output(s1_onnx_tmp, "onnx", s1_onnx_dest)
            s1_parity_digest = store.store_stage_output(
                s1_parity_tmp, "parity_report", s1_parity_dest
            )
            raw_versions1 = res1.payload.get("tool_versions") or {}
            worker_versions = {str(k): str(v) for k, v in raw_versions1.items()}
            s1_tool_versions = {
                "edgeforge_core": CORE_VERSION,
                "python": platform.python_version(),
                **worker_versions,
            }
            s1_converting_opset = int(res1.payload.get("converting_opset", manifest.export.opset))
            s1_cache_hit = False
            store.save_stage_cache(
                s1_cache_key,
                {
                    "stage": "source_to_onnx",
                    "tool_versions": s1_tool_versions,
                    "converting_opset": s1_converting_opset,
                    "outputs": [
                        onnx_digest.model_dump(mode="json"),
                        s1_parity_digest.model_dump(mode="json"),
                    ],
                },
            )

        s1_duration = round(max(0.0, time.monotonic() - s1_start), 4)
        s1_parity_obj = ParityReport.model_validate_json(s1_parity_dest.read_text(encoding="utf-8"))
        s1_prior_path = _find_latest_prior_stage_manifest(
            art_root, manifest.id, "source_to_onnx", active_run_id
        )
        s1_rerun_cmp = compute_rerun_comparison([onnx_digest, s1_parity_digest], s1_prior_path)
        s1_params: dict[str, Any] = {
            "opset": manifest.export.opset,
            "converting_opset": s1_converting_opset,
            "input_shape": manifest.input.shape,
            "parity_atol": manifest.export.parity_atol,
            "stage_input_hash": s1_cache_key,
            "cache_hit": s1_cache_hit,
            "parity_max_abs_diff": s1_parity_obj.max_abs_diff,
        }
        if output_specs_payload:
            s1_params["output_tensors"] = output_specs_payload
        s1_manifest = RunStageManifest(
            model_id=manifest.id,
            run_id=active_run_id,
            stage="source_to_onnx",
            inputs=[weights_digest, manifest_digest],
            outputs=[onnx_digest, s1_parity_digest],
            tool_versions=s1_tool_versions,
            parameters=s1_params,
            seed=seed,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=s1_duration,
            rerun_comparison=s1_rerun_cmp,
        )
        atomic_write_json(s1_manifest_dest, s1_manifest.model_dump(mode="json"))

        # ---- Stage 2: onnx_to_tflite_fp32 ----
        current_stage = "onnx_to_tflite_fp32"
        s2_start = time.monotonic()
        s2_dir = store.stage_dir(manifest.id, active_run_id, "onnx_to_tflite_fp32")
        s2_tflite_dest = s2_dir / f"{manifest.id}_fp32.tflite"
        s2_parity_dest = s2_dir / "parity_report.json"
        s2_manifest_dest = s2_dir / "manifest.json"

        s2_env_lock = lock.environments["tf-convert"]
        s2_lock_versions = {
            "edgeforge_core": CORE_VERSION,
            **core_lock_versions,
            "tf-convert.python_version": s2_env_lock.python_version,
            **s2_env_lock.packages,
        }
        s2_manifest_subset: dict[str, Any] = {
            "input": manifest.input.model_dump(mode="json"),
            "preprocess": manifest.preprocess.model_dump(mode="json"),
            "export": manifest.export.model_dump(mode="json"),
            "parity_samples_sha256": parity_samples_sha256,
        }
        if output_specs_payload:
            s2_manifest_subset["output_tensors"] = output_specs_payload
        s2_cache_key = store.compute_stage_input_hash(
            stage="onnx_to_tflite_fp32",
            model_id=manifest.id,
            input_digests=[onnx_digest],
            manifest_subset=s2_manifest_subset,
            tool_versions=s2_lock_versions,
            seed=seed,
        )

        s2_cached = None if force else store.lookup_stage_cache(s2_cache_key)
        if s2_cached is not None:
            cached_out_by_name = {o["name"]: o for o in s2_cached["outputs"]}
            tflite_digest = store.restore_cas_output(
                cached_out_by_name["fp32_tflite"]["sha256"], "fp32_tflite", s2_tflite_dest
            )
            s2_parity_digest = store.restore_cas_output(
                cached_out_by_name["parity_report"]["sha256"], "parity_report", s2_parity_dest
            )
            s2_tool_versions = dict(s2_cached["tool_versions"])
            s2_tool_versions.setdefault("python", platform.python_version())
            s2_converting_opset = int(s2_cached.get("converting_opset", s1_converting_opset))
            s2_cache_hit = True
        else:
            s2_tflite_tmp = tmp_dir / f"{manifest.id}_fp32.tflite.tmp"
            s2_parity_tmp = tmp_dir / "s2_parity_report.json.tmp"
            s2_req = StageWorkerRequest(
                stage="onnx_to_tflite_fp32",
                model_id=manifest.id,
                run_id=active_run_id,
                seed=seed,
                entrypoint=manifest.source.entrypoint,
                weights_path=str(weights_path),
                input_shape_nhwc=manifest.input.shape,
                input_dtype=manifest.input.dtype,
                layout_source=manifest.input.layout_source,
                num_classes=manifest.output.num_classes,
                opset=s1_converting_opset,
                parity_atol=manifest.export.parity_atol,
                input_artifact_path=str(s1_onnx_dest),
                parity_samples_npy_path=str(parity_samples_path),
                reference_outputs_npy_path=str(s1_ref_outputs_tmp),
                reference_outputs_npz_path=str(s1_ref_npz_tmp) if s1_ref_npz_tmp else None,
                output_names=output_names_payload,
                output_specs=output_specs_payload,
                output_artifact_path=str(s2_tflite_tmp),
                parity_report_path=str(s2_parity_tmp),
                log_file_path=str(s2_dir / "stage.log"),
            )
            res2 = run_stage_worker(
                s2_req,
                tmp_dir / "onnx_to_tflite_fp32.request.json",
                python_executable=tf_python,
            )
            tflite_digest = store.store_stage_output(s2_tflite_tmp, "fp32_tflite", s2_tflite_dest)
            s2_parity_digest = store.store_stage_output(
                s2_parity_tmp, "parity_report", s2_parity_dest
            )
            raw_versions2 = res2.payload.get("tool_versions") or {}
            worker_versions = {str(k): str(v) for k, v in raw_versions2.items()}
            s2_tool_versions = {
                "edgeforge_core": CORE_VERSION,
                "python": platform.python_version(),
                **worker_versions,
            }
            s2_converting_opset = int(res2.payload.get("converting_opset", s1_converting_opset))
            s2_cache_hit = False
            store.save_stage_cache(
                s2_cache_key,
                {
                    "stage": "onnx_to_tflite_fp32",
                    "tool_versions": s2_tool_versions,
                    "converting_opset": s2_converting_opset,
                    "outputs": [
                        tflite_digest.model_dump(mode="json"),
                        s2_parity_digest.model_dump(mode="json"),
                    ],
                },
            )

        s2_duration = round(max(0.0, time.monotonic() - s2_start), 4)
        s2_parity_obj = ParityReport.model_validate_json(s2_parity_dest.read_text(encoding="utf-8"))
        s2_prior_path = _find_latest_prior_stage_manifest(
            art_root, manifest.id, "onnx_to_tflite_fp32", active_run_id
        )
        s2_rerun_cmp = compute_rerun_comparison([tflite_digest, s2_parity_digest], s2_prior_path)
        s2_manifest = RunStageManifest(
            model_id=manifest.id,
            run_id=active_run_id,
            stage="onnx_to_tflite_fp32",
            inputs=[onnx_digest],
            outputs=[tflite_digest, s2_parity_digest],
            tool_versions=s2_tool_versions,
            parameters={
                "opset": manifest.export.opset,
                "converting_opset": s2_converting_opset,
                "input_shape": manifest.input.shape,
                "parity_atol": manifest.export.parity_atol,
                "stage_input_hash": s2_cache_key,
                "cache_hit": s2_cache_hit,
                "parity_max_abs_diff": s2_parity_obj.max_abs_diff,
            },
            seed=seed,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=s2_duration,
            rerun_comparison=s2_rerun_cmp,
        )
        atomic_write_json(s2_manifest_dest, s2_manifest.model_dump(mode="json"))

        # ---- Aggregate convert stage manifest ----
        current_stage = "convert"
        convert_dir = store.stage_dir(manifest.id, active_run_id, "convert")
        conv_onnx_dest = convert_dir / f"{manifest.id}.onnx"
        conv_tflite_dest = convert_dir / f"{manifest.id}_fp32.tflite"
        atomic_copy_file(s1_onnx_dest, conv_onnx_dest)
        atomic_copy_file(s2_tflite_dest, conv_tflite_dest)

        conv_onnx_digest = ArtifactDigest(
            name="onnx",
            path_rel=store.relative_path(conv_onnx_dest),
            sha256=onnx_digest.sha256,
            size_bytes=onnx_digest.size_bytes,
        )
        conv_tflite_digest = ArtifactDigest(
            name="fp32_tflite",
            path_rel=store.relative_path(conv_tflite_dest),
            sha256=tflite_digest.sha256,
            size_bytes=tflite_digest.size_bytes,
        )
        prior_manifest_path = _find_latest_prior_stage_manifest(
            art_root, manifest.id, "convert", active_run_id
        )
        rerun_cmp = compute_rerun_comparison(
            [conv_onnx_digest, conv_tflite_digest], prior_manifest_path
        )

        combined_versions = {
            **s1_tool_versions,
            **s2_tool_versions,
            "edgeforge_core": CORE_VERSION,
            "python": platform.python_version(),
        }
        total_duration = round(s1_duration + s2_duration, 4)
        convert_params: dict[str, Any] = {
            "opset": manifest.export.opset,
            "converting_opset": s2_converting_opset,
            "input_shape": manifest.input.shape,
            "parity_atol": manifest.export.parity_atol,
            "sub_stages": {
                "source_to_onnx": {
                    "duration_sec": s1_duration,
                    "cache_hit": s1_cache_hit,
                    "stage_input_hash": s1_cache_key,
                },
                "onnx_to_tflite_fp32": {
                    "duration_sec": s2_duration,
                    "cache_hit": s2_cache_hit,
                    "stage_input_hash": s2_cache_key,
                },
            },
            "parity_summary": {
                "source_vs_onnx_max_abs_diff": s1_parity_obj.max_abs_diff,
                "onnx_vs_tflite_fp32_max_abs_diff": s2_parity_obj.max_abs_diff,
                "threshold_atol": manifest.export.parity_atol,
            },
        }
        if output_specs_payload:
            convert_params["output_tensors"] = output_specs_payload
        convert_manifest = RunStageManifest(
            model_id=manifest.id,
            run_id=active_run_id,
            stage="convert",
            inputs=[weights_digest, manifest_digest],
            outputs=[conv_onnx_digest, conv_tflite_digest],
            tool_versions=combined_versions,
            parameters=convert_params,
            seed=seed,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=total_duration,
            rerun_comparison=rerun_cmp,
        )
        atomic_write_json(convert_dir / "manifest.json", convert_manifest.model_dump(mode="json"))

        return ConvertCliEnvelope(
            ok=True,
            data=ConvertCliData(
                model_id=manifest.id,
                run_id=active_run_id,
                onnx_path_rel=conv_onnx_digest.path_rel,
                tflite_fp32_path_rel=conv_tflite_digest.path_rel,
                model_sha256=conv_tflite_digest.sha256,
                manifest=convert_manifest,
            ),
            error=None,
        )
    except EdgeForgeConvertError as exc:
        if current_stage in ("source_to_onnx", "onnx_to_tflite_fp32", "convert"):
            err_dir = store.stage_dir(model_id, active_run_id, str(current_stage))
            atomic_write_json(err_dir / "error.json", exc.structured_error.model_dump(mode="json"))
        return ConvertCliEnvelope(ok=False, data=None, error=exc.structured_error)
    except Exception as exc:  # noqa: BLE001 - guarantee zero raw tracebacks escape facade/CLI
        err = build_stage_failure_error(
            stage=current_stage,
            message=f"Unexpected failure in {current_stage}: {type(exc).__name__}: {exc}",
            raw_log=str(exc),
        )
        if current_stage in ("source_to_onnx", "onnx_to_tflite_fp32", "convert"):
            err_dir = store.stage_dir(model_id, active_run_id, str(current_stage))
            atomic_write_json(err_dir / "error.json", err.model_dump(mode="json"))
        return ConvertCliEnvelope(ok=False, data=None, error=err)
    finally:
        if tmp_dir is not None:
            store.cleanup_scratch_dir(tmp_dir)
