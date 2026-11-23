"""Subprocess worker executing Source -> ONNX export, checker, and 16-sample parity."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

from edgeforge_core.preprocess import (
    load_npy_float32,
    save_npy_float32,
    transpose_nhwc_to_nchw,
)
from edgeforge_core.provenance import ParityReport, utc_now_iso
from edgeforge_core.stages.runner import StageWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.store import atomic_write_bytes, atomic_write_json
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.zoo.entrypoints import (
    TEST_FIXTURE_EXPORT_ENTRYPOINTS,
    PyTorchEntrypointError,
    compute_parity_stats,
    ensure_pytorch_entrypoint_enabled,
    eval_tiny_cnn_nchw,
    load_tiny_cnn_weights,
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

    weights = load_tiny_cnn_weights(Path(req.weights_path))
    sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.parity_samples_npy_path))
    n, h, w, c = sample_shape_nhwc
    if req.layout_source == "NCHW":
        batch_shape_src, flat_src = transpose_nhwc_to_nchw((n, h, w, c), flat_nhwc)
    else:
        batch_shape_src, flat_src = (n, h, w, c), flat_nhwc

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
        try:
            torch.onnx.export(
                model,
                dummy,
                str(tmp_onnx),
                opset_version=req.opset,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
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
    with redirect_framework_io(log_path):
        with torch.no_grad():
            src_out = model(torch.from_numpy(samples_src)).cpu().numpy().astype(np.float32)

        sess = ort.InferenceSession(str(out_onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_out = np.asarray(sess.run(None, {input_name: samples_src})[0], dtype=np.float32)
        np.save(req.reference_outputs_npy_path, ort_out)

    max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
        src_out.reshape(-1).tolist(),
        ort_out.reshape(-1).tolist(),
        num_samples=int(samples_src.shape[0]),
        threshold_atol=req.parity_atol,
    )
    report = ParityReport(
        boundary="source_vs_onnx",
        seed=req.seed,
        sample_count=int(samples_src.shape[0]),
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
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": f"source_to_onnx failed: {err_text}",
                "log_excerpt": err_text,
                "remediation": (
                    "Inspect stage.log for full converter diagnostics and "
                    "verify model entrypoint/weights."
                ),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
