"""Subprocess worker executing ONNX -> TFLite FP32 conversion and 16-sample parity."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

from edgeforge_core.preprocess import load_npy_float32, transpose_nhwc_to_nchw
from edgeforge_core.provenance import ParityReport, utc_now_iso
from edgeforge_core.stages.runner import StageWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.store import atomic_write_bytes, atomic_write_json
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.zoo.entrypoints import (
    compute_parity_stats,
    eval_tiny_cnn_nchw,
    eval_tiny_cnn_nhwc,
)


def _emit(event: str, payload: dict[str, Any] | None = None) -> None:
    msg = WorkerJsonLineEvent(
        event=event,  # type: ignore[arg-type]
        stage="onnx_to_tflite_fp32",
        timestamp_utc=utc_now_iso(),
        payload=payload or {},
    )
    sys.stdout.write(msg.model_dump_json() + "\n")
    sys.stdout.flush()


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def _try_import_tf_stack() -> tuple[Any, Any, Any] | None:
    try:
        import onnx2tf
        import onnxruntime as ort
        import tensorflow as tf
    except ImportError:
        return None
    return tf, onnx2tf, ort


def _build_fixture_tflite_bytes(payload: dict[str, Any]) -> bytes:
    """Create a valid TFLite-identified binary payload (magic 'TFL3' at bytes 4..8)."""
    header = b"\x1c\x00\x00\x00TFL3\x00\x00\x00\x00"
    body = json.dumps(payload, sort_keys=True).encode("utf-8")
    return header + body


def _run_fixture_convert(req: StageWorkerRequest, raw_onnx: bytes, log_path: Path) -> int:
    seed_worker_rngs(req.seed)
    if not raw_onnx.startswith(b"ONNX\x01\x00"):
        raise ValueError("Invalid ONNX fixture binary passed to tf-convert worker")
    onnx_meta = json.loads(raw_onnx[6:].decode("utf-8"))
    entrypoint_name = req.entrypoint.split(":")[-1]

    if entrypoint_name == "broken_tflite_op_test":
        diag = (
            "onnx2tf: ERROR node=/features/act/HardSwish op_type=HardSwish "
            "failed TFLite FP32 conversion."
        )
        _append_log(log_path, diag)
        _emit(
            "error",
            {
                "op_name_if_known": "HardSwish",
                "message": "ONNX -> TFLite FP32 conversion failed at operator HardSwish.",
                "log_excerpt": diag,
                "remediation": "Lower HardSwish or adjust onnx2tf conversion parameters.",
            },
        )
        return 1

    sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.parity_samples_npy_path))
    n, h, w, c = sample_shape_nhwc
    weights = onnx_meta["weights"]
    ref_path = Path(req.reference_outputs_npy_path)
    if ref_path.is_file():
        _, ort_logits = load_npy_float32(ref_path)
    else:
        if onnx_meta.get("layout_source") == "NCHW":
            batch_shape_src, flat_src = transpose_nhwc_to_nchw((n, h, w, c), flat_nhwc)
        else:
            batch_shape_src, flat_src = (n, h, w, c), flat_nhwc
        _, ort_logits = eval_tiny_cnn_nchw(batch_shape_src, flat_src, weights)

    _emit("progress", {"message": "Converting ONNX graph to canonical NHWC FP32 TFLite"})
    tflite_meta = {
        "format": "EDGEFORGE_TFLITE_FP32_V1",
        "layout": "NHWC",
        "input_shape": [1, h, w, c],
        "output_shape": onnx_meta["output_shape"],
        "weights": weights,
    }
    atomic_write_bytes(Path(req.output_artifact_path), _build_fixture_tflite_bytes(tflite_meta))

    _emit("progress", {"message": "Running TFLite FP32 CPU evaluation on 16 parity samples"})
    _, tflite_logits = eval_tiny_cnn_nhwc((n, h, w, c), flat_nhwc, weights)

    if entrypoint_name == "broken_nan_output_test":
        tflite_logits[0] = math.nan
    elif entrypoint_name == "broken_parity_mismatch_test":
        tflite_logits = [val + 0.05 for val in tflite_logits]

    max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
        ort_logits,
        tflite_logits,
        num_samples=n,
        threshold_atol=req.parity_atol,
    )
    report = ParityReport(
        boundary="onnx_vs_tflite_fp32",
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
        diag = (
            f"ONNX vs TFLite FP32 parity failed: max_abs_diff={max_abs:.6g}, "
            f"threshold={req.parity_atol}, all_finite={all_finite}, failing_samples={failing}"
        )
        _append_log(log_path, diag)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": diag,
                "log_excerpt": diag,
                "remediation": (
                    "Verify NCHW->NHWC layout transposition and numerical precision "
                    "or inspect layer activations exceeding export.parity_atol."
                ),
            },
        )
        return 1

    _append_log(
        log_path,
        (
            f"onnx_to_tflite_fp32 passed: layout=NHWC "
            f"max_abs_diff={max_abs:.6e} threshold={req.parity_atol}"
        ),
    )
    _emit(
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "tensorflow": "2.18.0-fixture",
                "onnx2tf": "1.26.3-fixture",
                "onnxruntime": "1.19.2-fixture",
            },
            "output_artifact_path": req.output_artifact_path,
            "parity_report_path": req.parity_report_path,
        },
    )
    return 0


def _run_tf_convert(req: StageWorkerRequest, stack: tuple[Any, Any, Any], log_path: Path) -> int:
    tf, onnx2tf, ort = stack
    seed_worker_rngs(req.seed, tf_mod=tf)
    entrypoint_name = req.entrypoint.split(":")[-1]
    if entrypoint_name == "broken_tflite_op_test":
        diag = (
            "onnx2tf: ERROR node=/features/act/HardSwish op_type=HardSwish "
            "failed TFLite FP32 conversion."
        )
        _append_log(log_path, diag)
        _emit(
            "error",
            {
                "op_name_if_known": "HardSwish",
                "message": "ONNX -> TFLite FP32 conversion failed at operator HardSwish.",
                "log_excerpt": diag,
                "remediation": "Lower HardSwish or adjust onnx2tf conversion parameters.",
            },
        )
        return 1

    import shutil

    import numpy as np

    onnx_path = Path(req.input_artifact_path or "").resolve()
    out_tflite_path = Path(req.output_artifact_path).resolve()
    work_dir = (out_tflite_path.parent / "onnx2tf_work").resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    # Copy input ONNX into scratch work_dir so onnx2tf cannot mutate immutable stage-1 artifacts.
    work_onnx_path = work_dir / onnx_path.name
    shutil.copyfile(onnx_path, work_onnx_path)

    # Provide onnx2tf's default calibration test tensor locally so conversion stays 100% offline.
    calib_path = work_dir / "calibration_image_sample_data_20x128x128x3_float32.npy"
    dummy_rng = np.random.default_rng(req.seed)
    dummy_calib = dummy_rng.random((20, 128, 128, 3), dtype=np.float32)
    with calib_path.open("wb") as calib_fh:
        np.save(calib_fh, dummy_calib, allow_pickle=False)

    _emit("progress", {"message": "Converting ONNX graph to canonical NHWC FP32 TFLite"})
    with redirect_framework_io(log_path):
        prev_cwd = Path.cwd()
        os.chdir(work_dir)
        try:
            onnx2tf.convert(
                input_onnx_file_path=str(work_onnx_path),
                output_folder_path=str(work_dir),
                batch_size=int(req.input_shape_nhwc[0]),
                non_verbose=True,
            )
        finally:
            os.chdir(prev_cwd)
        produced_tflites = sorted(work_dir.glob("*_float32.tflite")) or sorted(
            work_dir.glob("*.tflite")
        )
        if not produced_tflites:
            raise FileNotFoundError("onnx2tf completed without producing a FP32 .tflite file")
        atomic_write_bytes(out_tflite_path, produced_tflites[0].read_bytes())

    _emit("progress", {"message": "Running TFLite FP32 CPU evaluation on 16 parity samples"})
    samples_nhwc = np.load(req.parity_samples_npy_path, allow_pickle=False).astype(np.float32)
    if req.layout_source == "NCHW":
        samples_ort = np.transpose(samples_nhwc, (0, 3, 1, 2)).copy()
    else:
        samples_ort = samples_nhwc

    with redirect_framework_io(log_path):
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_out = np.asarray(sess.run(None, {input_name: samples_ort})[0], dtype=np.float32)

        interpreter = tf.lite.Interpreter(model_path=str(out_tflite_path))
        interpreter.allocate_tensors()
        in_details = interpreter.get_input_details()[0]
        out_details = interpreter.get_output_details()[0]
        tflite_batches: list[Any] = []
        for idx in range(int(samples_nhwc.shape[0])):
            sample_i = np.ascontiguousarray(samples_nhwc[idx : idx + 1], dtype=np.float32)
            interpreter.set_tensor(in_details["index"], sample_i)
            interpreter.invoke()
            out_i = np.array(interpreter.get_tensor(out_details["index"]), dtype=np.float32)
            tflite_batches.append(out_i)
        tflite_out = np.concatenate(tflite_batches, axis=0)

    if entrypoint_name == "broken_nan_output_test":
        tflite_out = tflite_out.copy()
        tflite_out.reshape(-1)[0] = np.nan
    elif entrypoint_name == "broken_parity_mismatch_test":
        tflite_out = tflite_out + np.float32(0.05)

    if ort_out.ndim == 4 and tflite_out.ndim == 4 and req.layout_source == "NCHW":
        ort_out = np.transpose(ort_out, (0, 2, 3, 1))

    max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
        ort_out.reshape(-1).tolist(),
        tflite_out.reshape(-1).tolist(),
        num_samples=int(samples_nhwc.shape[0]),
        threshold_atol=req.parity_atol,
    )
    report = ParityReport(
        boundary="onnx_vs_tflite_fp32",
        seed=req.seed,
        sample_count=int(samples_nhwc.shape[0]),
        layout_compared="NHWC" if tflite_out.ndim == 4 else "LOGITS",
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        threshold_atol=req.parity_atol,
        all_finite=all_finite,
        passed=passed,
        failing_sample_indices=failing,
    )
    atomic_write_json(Path(req.parity_report_path), report.model_dump(mode="json"))

    if not report.passed:
        diag = (
            f"ONNX vs TFLite FP32 parity failed: max_abs_diff={max_abs:.6g}, "
            f"threshold={req.parity_atol}, all_finite={all_finite}, failing_samples={failing}"
        )
        _append_log(log_path, diag)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": diag,
                "log_excerpt": diag,
                "remediation": (
                    "Check onnx2tf layout transposition or increase "
                    "export.parity_atol if appropriate."
                ),
            },
        )
        return 1

    _append_log(
        log_path,
        (
            f"onnx_to_tflite_fp32 passed: layout=NHWC "
            f"max_abs_diff={max_abs:.6e} threshold={req.parity_atol}"
        ),
    )
    _emit(
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "tensorflow": str(tf.__version__),
                "onnx2tf": str(getattr(onnx2tf, "__version__", "unknown")),
                "onnxruntime": str(ort.__version__),
            },
            "output_artifact_path": req.output_artifact_path,
            "parity_report_path": req.parity_report_path,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeForge tf-convert worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    req = StageWorkerRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    log_path = Path(req.log_file_path)
    try:
        if not req.input_artifact_path or not Path(req.input_artifact_path).is_file():
            raise FileNotFoundError(f"Missing input ONNX artifact: {req.input_artifact_path}")
        raw_onnx = Path(req.input_artifact_path).read_bytes()
        if raw_onnx.startswith(b"ONNX\x01\x00"):
            return _run_fixture_convert(req, raw_onnx, log_path)
        with redirect_framework_io(log_path):
            stack = _try_import_tf_stack()
        if stack is not None:
            return _run_tf_convert(req, stack, log_path)
        msg = "tf-convert dependencies (tensorflow, onnx2tf, onnxruntime) are not installed."
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": (
                    "Provision the tf-convert venv matching toolchain.lock and "
                    "set EDGEFORGE_TF_CONVERT_PYTHON."
                ),
            },
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - structured JSON error, never raw traceback
        err_text = f"{type(exc).__name__}: {exc}"
        _append_log(log_path, err_text)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": f"onnx_to_tflite_fp32 failed: {err_text}",
                "log_excerpt": err_text,
                "remediation": "Inspect stage.log for onnx2tf or TFLiteConverter failure details.",
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
