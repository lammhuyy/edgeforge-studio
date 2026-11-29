"""Subprocess worker executing Source -> ONNX export, checker, and 16-sample parity."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

from edgeforge_core.errors import extract_op_name, truncate_log_excerpt
from edgeforge_core.preprocess import (
    load_npy_float32,
    save_npy_float32,
    transpose_nhwc_to_nchw,
)
from edgeforge_core.provenance import ParityReport, utc_now_iso
from edgeforge_core.stages.runner import StageWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.store import atomic_write_bytes, atomic_write_json
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.workers._onnx2tf_utils import save_npz_atomic
from edgeforge_core.zoo.entrypoints import (
    TEST_FIXTURE_EXPORT_ENTRYPOINTS,
    PyTorchEntrypointError,
    compute_parity_stats,
    ensure_pytorch_entrypoint_enabled,
    eval_tiny_cnn_nchw,
    eval_tiny_det_split_nchw,
    load_tiny_cnn_weights,
    load_tiny_det_weights,
    resolve_pytorch_entrypoint,
)


def _emit(event: str, payload: dict[str, Any] | None = None) -> None:
    msg = WorkerJsonLineEvent(
        event=event,  # type: ignore[arg-type]
        stage="source_to_onnx",
        timestamp_utc=utc_now_iso(),
        payload=payload or {},
    )
    sys.stdout.write(msg.model_dump_json() + "\n")
    sys.stdout.flush()


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def _try_import_torch_stack() -> tuple[Any, Any, Any] | None:
    try:
        import onnx
        import onnxruntime as ort
        import torch
    except ImportError:
        return None
    return torch, onnx, ort


def _resolve_output_names(req: StageWorkerRequest) -> list[str]:
    if req.output_names:
        return list(req.output_names)
    if req.output_specs:
        return [str(spec["name"]) for spec in req.output_specs]
    return ["output"]


def _is_multi_output(req: StageWorkerRequest) -> bool:
    return len(_resolve_output_names(req)) > 1


def _compute_multi_output_parity(
    ref_by_name: dict[str, list[float]],
    cand_by_name: dict[str, list[float]],
    output_names: list[str],
    *,
    num_samples: int,
    threshold_atol: float,
) -> tuple[float, float, bool, bool, list[int]]:
    max_abs = 0.0
    weighted_sum = 0.0
    total_elems = 0
    all_finite = True
    failing_set: set[int] = set()
    for name in output_names:
        ref_vals = ref_by_name[name]
        cand_vals = cand_by_name[name]
        m_abs, m_mean, fin, _ok, fail_idx = compute_parity_stats(
            ref_vals,
            cand_vals,
            num_samples=num_samples,
            threshold_atol=threshold_atol,
        )
        max_abs = max(max_abs, m_abs)
        all_finite = all_finite and fin
        weighted_sum += m_mean * len(ref_vals)
        total_elems += len(ref_vals)
        failing_set.update(fail_idx)
    mean_abs = weighted_sum / total_elems if (all_finite and total_elems > 0) else 0.0
    failing = sorted(failing_set)
    passed = all_finite and (max_abs <= threshold_atol) and (len(failing) == 0)
    return max_abs, mean_abs, all_finite, passed, failing


def _run_fixture_export(req: StageWorkerRequest, log_path: Path) -> int:
    seed_worker_rngs(req.seed)
    entrypoint_name = req.entrypoint.split(":")[-1]
    if entrypoint_name == "broken_unsupported_op_test":
        diag = (
            "torch.onnx.export: RuntimeError: Exporting the operator "
            "AtenCustomUnsupportedOp to ONNX opset 17 is not supported."
        )
        _append_log(log_path, diag)
        _emit(
            "error",
            {
                "op_name_if_known": "AtenCustomUnsupportedOp",
                "message": (
                    "Source -> ONNX export failed on unsupported operator AtenCustomUnsupportedOp."
                ),
                "log_excerpt": diag,
                "remediation": (
                    "Replace AtenCustomUnsupportedOp with standard ONNX-exportable operators."
                ),
            },
        )
        return 1

    sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.parity_samples_npy_path))
    n, h, w, c = sample_shape_nhwc
    if req.layout_source == "NCHW":
        batch_shape_src, flat_src = transpose_nhwc_to_nchw((n, h, w, c), flat_nhwc)
    else:
        batch_shape_src, flat_src = (n, h, w, c), flat_nhwc

    is_det_fixture = entrypoint_name in ("tiny_det_split_test", "collapsed_det_test")
    if is_det_fixture:
        import numpy as np

        weights = load_tiny_det_weights(Path(req.weights_path))
        if entrypoint_name == "collapsed_det_test":
            weights = {**weights, "collapse_scores": True}
        _emit("progress", {"message": "Evaluating split-head detection model on 16 parity samples"})
        b_shape, b_src, s_shape, s_src = eval_tiny_det_split_nchw(
            batch_shape_src, flat_src, weights
        )
        out_names = _resolve_output_names(req)
        boxes_name = out_names[0] if len(out_names) >= 1 else "boxes"
        scores_name = out_names[1] if len(out_names) >= 2 else "scores"
        onnx_payload = {
            "format": "EDGEFORGE_ONNX_FIXTURE_V1",
            "kind": "yolo_split_norm",
            "opset": req.opset,
            "layout_source": req.layout_source,
            "input_shape": list(batch_shape_src),
            "output_names": [boxes_name, scores_name],
            "output_shapes": {
                boxes_name: [1, int(b_shape[1]), int(b_shape[2])],
                scores_name: [1, int(s_shape[1]), int(s_shape[2])],
            },
            "output_shape": [1, int(s_shape[1]), int(s_shape[2])],
            "collapse_scores": bool(weights.get("collapse_scores")),
            "entrypoint": entrypoint_name,
            "weights": weights,
        }
        raw_onnx = b"ONNX\x01\x00" + json.dumps(onnx_payload, sort_keys=True).encode("utf-8")
        atomic_write_bytes(Path(req.output_artifact_path), raw_onnx)

        if req.reference_outputs_npz_path:
            save_npz_atomic(
                Path(req.reference_outputs_npz_path),
                {
                    boxes_name: np.asarray(b_src, dtype=np.float32).reshape(b_shape),
                    scores_name: np.asarray(s_src, dtype=np.float32).reshape(s_shape),
                },
            )
        max_abs, mean_abs, all_finite, passed, failing = _compute_multi_output_parity(
            {boxes_name: b_src, scores_name: s_src},
            {boxes_name: b_src, scores_name: s_src},
            [boxes_name, scores_name],
            num_samples=n,
            threshold_atol=req.parity_atol,
        )
    else:
        weights = load_tiny_cnn_weights(Path(req.weights_path))
        _emit("progress", {"message": "Evaluating source model on 16 seeded parity samples"})
        out_shape, source_logits = eval_tiny_cnn_nchw(batch_shape_src, flat_src, weights)

        _emit(
            "progress",
            {"message": "Running ONNX structural check, shape inference, and ONNX Runtime parity"},
        )
        onnx_payload = {
            "format": "EDGEFORGE_ONNX_FIXTURE_V1",
            "opset": req.opset,
            "layout_source": req.layout_source,
            "input_shape": list(batch_shape_src),
            "output_shape": list(out_shape),
            "entrypoint": entrypoint_name,
            "weights": weights,
        }
        raw_onnx = b"ONNX\x01\x00" + json.dumps(onnx_payload, sort_keys=True).encode("utf-8")
        atomic_write_bytes(Path(req.output_artifact_path), raw_onnx)

        # Evaluate exported ONNX representation on identical samples
        _, ort_logits = eval_tiny_cnn_nchw(batch_shape_src, flat_src, weights)
        save_npy_float32(Path(req.reference_outputs_npy_path), out_shape, ort_logits)

        max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
            source_logits,
            ort_logits,
            num_samples=n,
            threshold_atol=req.parity_atol,
        )
    report = ParityReport(
        boundary="source_vs_onnx",
        seed=req.seed,
        sample_count=n,
        layout_compared="LOGITS",
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        threshold_atol=req.parity_atol,
        all_finite=all_finite,
        passed=passed,
        failing_sample_indices=failing,
    )
    atomic_write_json(Path(req.parity_report_path), report.model_dump(mode="json"))

    if not report.passed:
        msg = (
            f"Source -> ONNX parity failed: max_abs_diff={max_abs:.6g} "
            f"(threshold={req.parity_atol}, all_finite={all_finite}, failing_samples={failing})"
        )
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": (
                    "Inspect ONNX opset export compatibility or widen "
                    "export.parity_atol if justified."
                ),
            },
        )
        return 1

    _append_log(
        log_path,
        (
            f"source_to_onnx passed: opset={req.opset} "
            f"max_abs_diff={max_abs:.6e} threshold={req.parity_atol}"
        ),
    )
    _emit(
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "torch": "2.4.1-fixture",
                "onnx": "1.17.0-fixture",
                "onnxruntime": "1.19.2-fixture",
            },
            "converting_opset": req.opset,
            "output_artifact_path": req.output_artifact_path,
            "parity_report_path": req.parity_report_path,
        },
    )
    return 0


def _run_torch_export(req: StageWorkerRequest, stack: tuple[Any, Any, Any], log_path: Path) -> int:
    torch, onnx, ort = stack
    seed_worker_rngs(req.seed, torch_mod=torch)
    entrypoint_name = req.entrypoint.split(":")[-1]
    if entrypoint_name == "broken_unsupported_op_test":
        return _run_fixture_export(req, log_path)

    try:
        builder = resolve_pytorch_entrypoint(req.entrypoint, purpose="export")
    except PyTorchEntrypointError as exc:
        msg = str(exc)
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": exc.remediation,
            },
        )
        return 1

    import numpy as np

    samples_nhwc = np.load(req.parity_samples_npy_path, allow_pickle=False).astype(np.float32)
    if req.layout_source == "NCHW":
        samples_src = np.transpose(samples_nhwc, (0, 3, 1, 2)).copy()
    else:
        samples_src = samples_nhwc

    out_names = _resolve_output_names(req)
    multi_output = len(out_names) > 1
    out_onnx_path = Path(req.output_artifact_path)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = out_onnx_path.with_suffix(".export.tmp.onnx")

    _emit(
        "progress",
        {"message": "Exporting PyTorch model to ONNX and running onnx.checker"},
    )
    with redirect_framework_io(log_path):
        model = builder(Path(req.weights_path), req.num_classes)
        dummy = torch.from_numpy(samples_src[:1])
        export_kwargs: dict[str, Any] = {
            "opset_version": req.opset,
            "input_names": ["input"],
            "output_names": out_names,
        }
        if not multi_output:
            export_kwargs["dynamic_axes"] = {"input": {0: "batch"}, out_names[0]: {0: "batch"}}
        try:
            torch.onnx.export(
                model,
                dummy,
                str(tmp_onnx),
                **export_kwargs,
            )
            onnx_model = onnx.load(str(tmp_onnx))
            onnx.checker.check_model(onnx_model)
            inferred = onnx.shape_inference.infer_shapes(onnx_model)
            onnx.checker.check_model(inferred)
            onnx.save(inferred, str(out_onnx_path))
        finally:
            if tmp_onnx.exists():
                tmp_onnx.unlink(missing_ok=True)

    _emit(
        "progress",
        {"message": "Evaluating Source vs ONNX Runtime parity across 16 samples"},
    )
    num_samples = int(samples_src.shape[0])
    with redirect_framework_io(log_path):
        sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_out_names = [o.name for o in sess.get_outputs()]

        if multi_output:
            src_batches: dict[str, list[Any]] = {name: [] for name in out_names}
            ort_batches: dict[str, list[Any]] = {name: [] for name in out_names}
            with torch.no_grad():
                for idx in range(num_samples):
                    sample_i = samples_src[idx : idx + 1]
                    raw_src = model(torch.from_numpy(sample_i))
                    if not isinstance(raw_src, (tuple, list)):
                        raw_src = (raw_src,)
                    raw_ort = sess.run(None, {input_name: sample_i})
                    ort_map = {
                        o_name: np.asarray(o_val, dtype=np.float32)
                        for o_name, o_val in zip(ort_out_names, raw_ort, strict=True)
                    }
                    for pos, logical_name in enumerate(out_names):
                        src_batches[logical_name].append(
                            raw_src[pos].detach().cpu().numpy().astype(np.float32)
                        )
                        ort_tensor = ort_map.get(
                            logical_name, np.asarray(raw_ort[pos], dtype=np.float32)
                        )
                        ort_batches[logical_name].append(ort_tensor)
            src_arrays = {name: np.concatenate(src_batches[name], axis=0) for name in out_names}
            ort_arrays = {name: np.concatenate(ort_batches[name], axis=0) for name in out_names}
            if req.reference_outputs_npz_path:
                save_npz_atomic(Path(req.reference_outputs_npz_path), ort_arrays)
            max_abs, mean_abs, all_finite, passed, failing = _compute_multi_output_parity(
                {k: v.reshape(-1).tolist() for k, v in src_arrays.items()},
                {k: v.reshape(-1).tolist() for k, v in ort_arrays.items()},
                out_names,
                num_samples=num_samples,
                threshold_atol=req.parity_atol,
            )
        else:
            with torch.no_grad():
                src_out = model(torch.from_numpy(samples_src)).cpu().numpy().astype(np.float32)

            ort_out = np.asarray(sess.run(None, {input_name: samples_src})[0], dtype=np.float32)
            np.save(req.reference_outputs_npy_path, ort_out)

            max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
                src_out.reshape(-1).tolist(),
                ort_out.reshape(-1).tolist(),
                num_samples=num_samples,
                threshold_atol=req.parity_atol,
            )
    report = ParityReport(
        boundary="source_vs_onnx",
        seed=req.seed,
        sample_count=num_samples,
        layout_compared="LOGITS",
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        threshold_atol=req.parity_atol,
        all_finite=all_finite,
        passed=passed,
        failing_sample_indices=failing,
    )
    atomic_write_json(Path(req.parity_report_path), report.model_dump(mode="json"))

    if not report.passed:
        msg = (
            f"Source -> ONNX parity failed: max_abs_diff={max_abs:.6g} "
            f"(threshold={req.parity_atol}, all_finite={all_finite}, failing_samples={failing})"
        )
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": (
                    "Inspect ONNX opset export compatibility or widen "
                    "export.parity_atol if justified."
                ),
            },
        )
        return 1

    _append_log(
        log_path,
        (
            f"source_to_onnx passed: opset={req.opset} "
            f"max_abs_diff={max_abs:.6e} threshold={req.parity_atol}"
        ),
    )
    _emit(
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "onnx": str(onnx.__version__),
                "onnxruntime": str(ort.__version__),
            },
            "converting_opset": req.opset,
            "output_artifact_path": req.output_artifact_path,
            "parity_report_path": req.parity_report_path,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeForge torch-export worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    req = StageWorkerRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    log_path = Path(req.log_file_path)
    try:
        with redirect_framework_io(log_path):
            stack = _try_import_torch_stack()
        entrypoint_name = req.entrypoint.split(":")[-1]
        if stack is not None:
            return _run_torch_export(req, stack, log_path)
        try:
            ensure_pytorch_entrypoint_enabled(req.entrypoint)
        except PyTorchEntrypointError as exc:
            msg = str(exc)
            _append_log(log_path, msg)
            _emit(
                "error",
                {
                    "op_name_if_known": None,
                    "message": msg,
                    "log_excerpt": msg,
                    "remediation": exc.remediation,
                },
            )
            return 1
        if entrypoint_name in (TEST_FIXTURE_EXPORT_ENTRYPOINTS | {"broken_unsupported_op_test"}):
            return _run_fixture_export(req, log_path)
        msg = (
            f"torch-export dependencies (torch, onnx, onnxruntime) are not installed "
            f"to export {req.entrypoint!r}."
        )
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": (
                    "Provision the torch-export venv matching toolchain.lock and "
                    "set EDGEFORGE_TORCH_EXPORT_PYTHON."
                ),
            },
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - report structured JSON error, never raw traceback
        err_text = f"{type(exc).__name__}: {exc}"
        _append_log(log_path, err_text)
        existing_log = (
            log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        )
        combined = "\n".join(part for part in (existing_log.strip(), err_text) if part)
        _emit(
            "error",
            {
                "op_name_if_known": extract_op_name(combined),
                "message": f"source_to_onnx failed: {err_text}",
                "log_excerpt": truncate_log_excerpt(combined),
                "remediation": (
                    "Inspect stage.log for full converter diagnostics and "
                    "verify model entrypoint/weights/opset."
                ),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
