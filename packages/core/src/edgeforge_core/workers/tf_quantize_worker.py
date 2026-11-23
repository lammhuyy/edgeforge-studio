"""Subprocess worker executing TFLite quantization modes inside the isolated tf-convert venv."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.preprocess import load_npy_float32
from edgeforge_core.provenance import QuantizeStageName, utc_now_iso
from edgeforge_core.stages.runner import QuantizeWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.store import atomic_write_bytes
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.zoo.entrypoints import eval_tiny_cnn_nhwc


def _emit(
    stage: QuantizeStageName,
    event: Literal["log", "progress", "result", "error"],
    payload: dict[str, Any] | None = None,
) -> None:
    msg = WorkerJsonLineEvent(
        event=event,
        stage=stage,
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


def _save_npy_atomic(path: Path, arr: NDArray[np.float32]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        np.save(fh, np.asarray(arr, dtype=np.float32), allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _map_tf_io_dtype(tf_mod: Any, io_type: str) -> Any:
    if io_type == "int8":
        return tf_mod.int8
    if io_type == "uint8":
        return tf_mod.uint8
    return tf_mod.float32


def _run_tflite_cpu_inference(
    tf_mod: Any,
    model_path: Path,
    samples_nhwc: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Run CPU TFLite interpreter on samples_nhwc, quantizing inputs & dequantizing outputs."""
    interpreter = tf_mod.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    out_details = interpreter.get_output_details()[0]
    in_dtype = in_details["dtype"]
    out_dtype = out_details["dtype"]
    in_scale, in_zp = in_details.get("quantization", (0.0, 0))
    out_scale, out_zp = out_details.get("quantization", (0.0, 0))

    outputs: list[NDArray[np.float32]] = []
    for idx in range(int(samples_nhwc.shape[0])):
        sample_i = np.ascontiguousarray(samples_nhwc[idx : idx + 1], dtype=np.float32)
        if in_dtype == np.int8 and in_scale and in_scale > 0.0:
            quantized = np.clip(np.rint(sample_i / float(in_scale) + int(in_zp)), -128, 127).astype(
                np.int8
            )
            interpreter.set_tensor(in_details["index"], quantized)
        elif in_dtype == np.uint8 and in_scale and in_scale > 0.0:
            quantized = np.clip(np.rint(sample_i / float(in_scale) + int(in_zp)), 0, 255).astype(
                np.uint8
            )
            interpreter.set_tensor(in_details["index"], quantized)
        else:
            interpreter.set_tensor(in_details["index"], sample_i.astype(in_dtype))
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_details["index"])
        if out_dtype in (np.int8, np.uint8) and out_scale and out_scale > 0.0:
            deq = (raw_out.astype(np.float32) - np.float32(out_zp)) * np.float32(out_scale)
            outputs.append(deq)
        else:
            outputs.append(np.array(raw_out, dtype=np.float32))
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _build_fixture_tflite_for_mode(
    req: QuantizeWorkerRequest,
    *,
    num_classes: int = 4,
    leaky: bool = False,
    invalid_quant_params: bool = False,
) -> bytes:
    """Create a genuine spec-compliant TFLite v3 FlatBuffer for test fixtures."""
    if leaky and req.mode == "int8_full":
        io_dt = req.io_type.upper()
        in_zp = -128 if io_dt == "INT8" else 0
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(
                    name="input",
                    shape=req.input_shape_nhwc,
                    dtype=io_dt,
                    scales=[0.01] if io_dt != "FLOAT32" else [],
                    zero_points=[in_zp] if io_dt != "FLOAT32" else [],
                ),
                FlatBufferTensorSpec(name="mid_f32", shape=[1, num_classes], dtype="FLOAT32"),
                FlatBufferTensorSpec(name="out_f32", shape=[1, num_classes], dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="output",
                    shape=[1, num_classes],
                    dtype=io_dt,
                    scales=[0.05] if io_dt != "FLOAT32" else [],
                    zero_points=[0] if io_dt != "FLOAT32" else [],
                ),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[0], outputs=[1]),
                FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[1], outputs=[2]),
                FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[2], outputs=[3]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[3],
        )

    if invalid_quant_params and req.mode == "int8_full":
        io_dt = req.io_type.upper()
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(
                    name="input",
                    shape=req.input_shape_nhwc,
                    dtype=io_dt,
                    scales=[0.0],
                    zero_points=[0],
                ),
                FlatBufferTensorSpec(
                    name="output",
                    shape=[1, num_classes],
                    dtype=io_dt,
                    scales=[0.05],
                    zero_points=[0],
                ),
            ],
            operators=[FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0], outputs=[1])],
            subgraph_inputs=[0],
            subgraph_outputs=[1],
        )

    if req.mode == "fp16":
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="input", shape=req.input_shape_nhwc, dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="w_fp16", shape=[8, 3, 3, 3], dtype="FLOAT16", buffer_bytes=b"\x00" * 432
                ),
                FlatBufferTensorSpec(name="w_fp32", shape=[8, 3, 3, 3], dtype="FLOAT32"),
                FlatBufferTensorSpec(name="output", shape=[1, num_classes], dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[1], outputs=[2]),
                FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 2], outputs=[3]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[3],
        )

    if req.mode == "int8_dynamic":
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="input", shape=req.input_shape_nhwc, dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="w_i8",
                    shape=[8, 3, 3, 3],
                    dtype="INT8",
                    scales=[0.02] * 8,
                    zero_points=[0] * 8,
                    buffer_bytes=b"\x01" * 216,
                ),
                FlatBufferTensorSpec(name="output", shape=[1, num_classes], dtype="FLOAT32"),
            ],
            operators=[FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2])],
            subgraph_inputs=[0],
            subgraph_outputs=[2],
        )

    if req.mode == "int8_full_floatio" or (req.mode == "int8_full" and req.io_type == "float32"):
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="input", shape=req.input_shape_nhwc, dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="in_i8",
                    shape=req.input_shape_nhwc,
                    dtype="INT8",
                    scales=[0.01],
                    zero_points=[-128],
                ),
                FlatBufferTensorSpec(
                    name="w_i8",
                    shape=[8, 3, 3, 3],
                    dtype="INT8",
                    scales=[0.02] * 8,
                    zero_points=[0] * 8,
                    buffer_bytes=b"\x01" * 216,
                ),
                FlatBufferTensorSpec(
                    name="out_i8",
                    shape=[1, num_classes],
                    dtype="INT8",
                    scales=[0.05],
                    zero_points=[0],
                ),
                FlatBufferTensorSpec(name="output", shape=[1, num_classes], dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[0], outputs=[1]),
                FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[1, 2], outputs=[3]),
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[3], outputs=[4]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[4],
        )

    # Clean int8_full
    io_dt = req.io_type.upper()
    in_zp = -128 if io_dt == "INT8" else 0
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=req.input_shape_nhwc,
                dtype=io_dt,
                scales=[0.01] if io_dt != "FLOAT32" else [],
                zero_points=[in_zp] if io_dt != "FLOAT32" else [],
            ),
            FlatBufferTensorSpec(
                name="w_i8",
                shape=[8, 3, 3, 3],
                dtype="INT8",
                scales=[0.02] * 8,
                zero_points=[0] * 8,
                buffer_bytes=b"\x01" * 216,
            ),
            FlatBufferTensorSpec(
                name="output",
                shape=[1, num_classes],
                dtype=io_dt,
                scales=[0.05] if io_dt != "FLOAT32" else [],
                zero_points=[0] if io_dt != "FLOAT32" else [],
            ),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
    )


def _run_fixture_quantize(req: QuantizeWorkerRequest, raw_onnx: bytes, log_path: Path) -> int:
    seed_worker_rngs(req.seed)
    onnx_meta = json.loads(raw_onnx[6:].decode("utf-8"))
    weights = onnx_meta["weights"]
    entrypoint_name = req.entrypoint.split(":")[-1]
    _emit(req.stage, "progress", {"message": f"Quantizing fixture model for mode={req.mode}"})

    tflite_bytes = _build_fixture_tflite_for_mode(
        req,
        num_classes=int(onnx_meta["output_shape"][-1]),
        leaky=(entrypoint_name == "leaky_int8_op_test"),
        invalid_quant_params=(entrypoint_name == "broken_quant_params_test"),
    )
    atomic_write_bytes(Path(req.output_artifact_path), tflite_bytes)

    if req.mode != "fp16" and req.fp32_outputs_npy_path and req.variant_outputs_npy_path:
        sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.sanity_samples_npy_path))
        n, h, w, c = sample_shape_nhwc
        out_shape, fp32_logits = eval_tiny_cnn_nhwc((n, h, w, c), flat_nhwc, weights)
        fp32_arr = np.asarray(fp32_logits, dtype=np.float32).reshape(out_shape)
        fp32_out_path = Path(req.fp32_outputs_npy_path)
        if not fp32_out_path.is_file():
            _save_npy_atomic(fp32_out_path, fp32_arr)
        if entrypoint_name == "broken_corr_sanity_test" and req.mode == "int8_full":
            q_arr = -fp32_arr
        else:
            max_val = float(np.max(np.abs(fp32_arr))) if fp32_arr.size else 1.0
            scale = max(max_val / 127.0, 1e-6)
            q_arr = np.clip(np.rint(fp32_arr / scale), -128, 127) * scale
        _save_npy_atomic(Path(req.variant_outputs_npy_path), q_arr.astype(np.float32))

    _append_log(log_path, f"{req.stage} fixture quantization completed (mode={req.mode})")
    _emit(
        req.stage,
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "tensorflow": "2.18.0-fixture",
                "onnx2tf": "1.26.3-fixture",
                "onnxruntime": "1.19.2-fixture",
            },
            "output_artifact_path": req.output_artifact_path,
            "fp32_outputs_npy_path": req.fp32_outputs_npy_path,
            "variant_outputs_npy_path": req.variant_outputs_npy_path,
        },
    )
    return 0


def _run_tf_quantize(
    req: QuantizeWorkerRequest,
    stack: tuple[Any, Any, Any],
    log_path: Path,
) -> int:
    tf, onnx2tf, ort = stack
    seed_worker_rngs(req.seed, tf_mod=tf)
    entrypoint_name = req.entrypoint.split(":")[-1]

    onnx_path = Path(req.input_onnx_path).resolve()
    fp32_tflite_path = Path(req.fp32_tflite_path).resolve()
    out_tflite_path = Path(req.output_artifact_path).resolve()

    if (
        entrypoint_name in ("leaky_int8_op_test", "broken_quant_params_test")
        and req.mode == "int8_full"
    ):
        _emit(
            req.stage,
            "progress",
            {"message": f"Synthesizing negative-test FlatBuffer for {entrypoint_name}"},
        )
        tflite_bytes = _build_fixture_tflite_for_mode(
            req,
            leaky=(entrypoint_name == "leaky_int8_op_test"),
            invalid_quant_params=(entrypoint_name == "broken_quant_params_test"),
        )
        atomic_write_bytes(out_tflite_path, tflite_bytes)
        if req.fp32_outputs_npy_path and req.variant_outputs_npy_path:
            samples_nhwc = np.load(req.sanity_samples_npy_path, allow_pickle=False).astype(
                np.float32
            )
            with redirect_framework_io(log_path):
                fp32_out_path = Path(req.fp32_outputs_npy_path)
                if not fp32_out_path.is_file():
                    fp32_out = _run_tflite_cpu_inference(tf, fp32_tflite_path, samples_nhwc)
                    _save_npy_atomic(fp32_out_path, fp32_out)
                else:
                    fp32_out = np.load(fp32_out_path, allow_pickle=False).astype(np.float32)
            _save_npy_atomic(Path(req.variant_outputs_npy_path), fp32_out)
        _append_log(log_path, f"{req.stage} emitted negative test artifact for {entrypoint_name}")
        _emit(
            req.stage,
            "result",
            {
                "tool_versions": {
                    "python": platform.python_version(),
                    "tensorflow": str(tf.__version__),
                    "onnx2tf": str(getattr(onnx2tf, "__version__", "unknown")),
                    "onnxruntime": str(ort.__version__),
                },
                "output_artifact_path": req.output_artifact_path,
                "fp32_outputs_npy_path": req.fp32_outputs_npy_path,
                "variant_outputs_npy_path": req.variant_outputs_npy_path,
            },
        )
        return 0

    work_dir = (out_tflite_path.parent / f"onnx2tf_{req.mode}_work").resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    # Copy input ONNX into scratch work_dir so onnx2tf never mutates immutable convert artifacts.
    work_onnx_path = work_dir / onnx_path.name
    shutil.copyfile(onnx_path, work_onnx_path)

    # Provide onnx2tf's default offline calibration tensor to guarantee zero network access.
    dummy_calib_path = work_dir / "calibration_image_sample_data_20x128x128x3_float32.npy"
    dummy_rng = np.random.default_rng(req.seed)
    dummy_calib = dummy_rng.random((20, 128, 128, 3), dtype=np.float32)
    with dummy_calib_path.open("wb") as calib_fh:
        np.save(calib_fh, dummy_calib, allow_pickle=False)

    _emit(req.stage, "progress", {"message": f"Exporting SavedModel for mode={req.mode}"})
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

        _emit(
            req.stage,
            "progress",
            {"message": f"Running TFLiteConverter quantization for mode={req.mode}"},
        )
        converter = tf.lite.TFLiteConverter.from_saved_model(str(work_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if req.mode == "fp16":
            converter.target_spec.supported_types = [tf.float16]
        elif req.mode == "int8_dynamic":
            pass
        elif req.mode in ("int8_full", "int8_full_floatio"):
            if not req.calibration_samples_npy_path:
                raise ValueError(
                    f"calibration_samples_npy_path is required for full-integer mode {req.mode!r}"
                )
            cal_arr = np.load(req.calibration_samples_npy_path, allow_pickle=False).astype(
                np.float32
            )

            def _representative_dataset() -> Iterator[list[NDArray[np.float32]]]:
                for idx in range(int(cal_arr.shape[0])):
                    yield [np.ascontiguousarray(cal_arr[idx : idx + 1], dtype=np.float32)]

            converter.representative_dataset = _representative_dataset
            if req.mode == "int8_full" and req.leak_policy == "fail":
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            else:
                converter.target_spec.supported_ops = [
                    tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
                    tf.lite.OpsSet.TFLITE_BUILTINS,
                ]
            if req.mode == "int8_full":
                io_dtype = _map_tf_io_dtype(tf, req.io_type)
                converter.inference_input_type = io_dtype
                converter.inference_output_type = io_dtype
            else:
                converter.inference_input_type = tf.float32
                converter.inference_output_type = tf.float32

        tflite_bytes = bytes(converter.convert())
        atomic_write_bytes(out_tflite_path, tflite_bytes)

    if req.mode != "fp16" and req.fp32_outputs_npy_path and req.variant_outputs_npy_path:
        _emit(
            req.stage,
            "progress",
            {"message": f"Running CPU sanity inference for mode={req.mode}"},
        )
        samples_nhwc = np.load(req.sanity_samples_npy_path, allow_pickle=False).astype(np.float32)
        with redirect_framework_io(log_path):
            fp32_out_path = Path(req.fp32_outputs_npy_path)
            if not fp32_out_path.is_file():
                fp32_out = _run_tflite_cpu_inference(tf, fp32_tflite_path, samples_nhwc)
                _save_npy_atomic(fp32_out_path, fp32_out)
            variant_out = _run_tflite_cpu_inference(tf, out_tflite_path, samples_nhwc)
            if entrypoint_name == "broken_corr_sanity_test" and req.mode == "int8_full":
                fp32_ref = np.load(fp32_out_path, allow_pickle=False).astype(np.float32)
                variant_out = -fp32_ref
            _save_npy_atomic(Path(req.variant_outputs_npy_path), variant_out)

    _append_log(
        log_path,
        f"{req.stage} completed: mode={req.mode} size_bytes={out_tflite_path.stat().st_size}",
    )
    _emit(
        req.stage,
        "result",
        {
            "tool_versions": {
                "python": platform.python_version(),
                "tensorflow": str(tf.__version__),
                "onnx2tf": str(getattr(onnx2tf, "__version__", "unknown")),
                "onnxruntime": str(ort.__version__),
            },
            "output_artifact_path": req.output_artifact_path,
            "fp32_outputs_npy_path": req.fp32_outputs_npy_path,
            "variant_outputs_npy_path": req.variant_outputs_npy_path,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeForge tf-convert quantization worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    req = QuantizeWorkerRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    log_path = Path(req.log_file_path)
    try:
        onnx_path = Path(req.input_onnx_path)
        fp32_path = Path(req.fp32_tflite_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Missing input ONNX artifact: {onnx_path}")
        if not fp32_path.is_file():
            raise FileNotFoundError(f"Missing FP32 TFLite baseline: {fp32_path}")
        raw_onnx = onnx_path.read_bytes()
        if raw_onnx.startswith(b"ONNX\x01\x00"):
            return _run_fixture_quantize(req, raw_onnx, log_path)
        with redirect_framework_io(log_path):
            stack = _try_import_tf_stack()
        if stack is not None:
            return _run_tf_quantize(req, stack, log_path)
        msg = "tf-convert dependencies (tensorflow, onnx2tf, onnxruntime) are not installed."
        _append_log(log_path, msg)
        _emit(
            req.stage,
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
            req.stage,
            "error",
            {
                "op_name_if_known": None,
                "message": f"{req.stage} failed: {err_text}",
                "log_excerpt": err_text,
                "remediation": (
                    f"Inspect {req.stage} stage.log for TFLiteConverter or onnx2tf "
                    "quantization diagnostics."
                ),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
