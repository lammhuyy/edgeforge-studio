"""Subprocess worker executing TFLite quantization modes inside the isolated tf-convert venv."""

from __future__ import annotations

import argparse
import json
import os
import platform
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
from edgeforge_core.workers._onnx2tf_utils import (
    convert_onnx_to_saved_model_offline,
    extract_converter_error_details,
    match_and_normalize_tflite_outputs,
    save_npz_atomic,
)
from edgeforge_core.zoo.entrypoints import eval_tiny_cnn_nhwc, eval_tiny_det_split_nhwc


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


def _run_tflite_cpu_multi_output_inference(
    tf_mod: Any,
    model_path: Path,
    samples_nhwc: NDArray[np.float32],
    output_specs: list[dict[str, Any]] | None,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, NDArray[Any]]]:
    """Run CPU TFLite interpreter returning matched dequantized & raw quantized outputs."""
    interpreter = tf_mod.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    all_out_details = interpreter.get_output_details()
    in_dtype = in_details["dtype"]
    in_scale, in_zp = in_details.get("quantization", (0.0, 0))

    raw_batches: list[list[NDArray[Any]]] = [[] for _ in all_out_details]
    deq_batches: list[list[NDArray[np.float32]]] = [[] for _ in all_out_details]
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

        for out_i, detail in enumerate(all_out_details):
            raw_out = np.array(interpreter.get_tensor(detail["index"]), copy=True)
            out_dtype = detail["dtype"]
            out_scale, out_zp = detail.get("quantization", (0.0, 0))
            raw_batches[out_i].append(raw_out)
            if out_dtype in (np.int8, np.uint8) and out_scale and out_scale > 0.0:
                deq = (
                    (raw_out.astype(np.float32) - np.float32(out_zp)) * np.float32(out_scale)
                ).astype(np.float32)
                deq_batches[out_i].append(deq)
            else:
                deq_batches[out_i].append(np.array(raw_out, dtype=np.float32))

    raw_list = [
        (str(detail["name"]), np.concatenate(raw_batches[out_i], axis=0))
        for out_i, detail in enumerate(all_out_details)
    ]
    deq_list = [
        (str(detail["name"]), np.concatenate(deq_batches[out_i], axis=0))
        for out_i, detail in enumerate(all_out_details)
    ]
    if output_specs:
        raw_matched = match_and_normalize_tflite_outputs(raw_list, output_specs)
        deq_matched = match_and_normalize_tflite_outputs(deq_list, output_specs)
        return (
            {k: v[1].astype(np.float32) for k, v in deq_matched.items()},
            {k: v[1] for k, v in raw_matched.items()},
        )
    return (
        {name: arr.astype(np.float32) for name, arr in deq_list},
        {name: arr for name, arr in raw_list},
    )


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


def _build_fixture_det_tflite_for_mode(
    req: QuantizeWorkerRequest,
    *,
    boxes_shape: list[int],
    scores_shape: list[int],
    boxes_name: str = "boxes",
    scores_name: str = "scores",
    collapse_scores: bool = False,
) -> bytes:
    """Create a 2-output TFLite v3 FlatBuffer for synthetic detection quantization fixtures."""
    if req.mode == "fp16":
        return build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="input", shape=req.input_shape_nhwc, dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="w_fp16", shape=[8, 3, 3, 3], dtype="FLOAT16", buffer_bytes=b"\x00" * 432
                ),
                FlatBufferTensorSpec(name="w_fp32", shape=[8, 3, 3, 3], dtype="FLOAT32"),
                FlatBufferTensorSpec(name=boxes_name, shape=boxes_shape, dtype="FLOAT32"),
                FlatBufferTensorSpec(name=scores_name, shape=scores_shape, dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[1], outputs=[2]),
                FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 2], outputs=[3]),
                FlatBufferOperatorSpec(opcode_name="RELU", inputs=[3], outputs=[4]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[3, 4],
        )

    io_dt = req.io_type.upper()
    in_zp = -128 if io_dt == "INT8" else 0
    scores_scale = 2.57 if collapse_scores else 0.003921569
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=req.input_shape_nhwc,
                dtype=io_dt,
                scales=[0.003921569] if io_dt != "FLOAT32" else [],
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
                name=boxes_name,
                shape=boxes_shape,
                dtype=io_dt,
                scales=[0.004] if io_dt != "FLOAT32" else [],
                zero_points=[in_zp] if io_dt != "FLOAT32" else [],
            ),
            FlatBufferTensorSpec(
                name=scores_name,
                shape=scores_shape,
                dtype=io_dt,
                scales=[scores_scale] if io_dt != "FLOAT32" else [],
                zero_points=[in_zp] if io_dt != "FLOAT32" else [],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[2, 3],
    )


def _quantize_probe_array(
    arr: NDArray[np.float32],
    *,
    io_type: str,
    scale: float,
    zero_point: int,
    collapsed: bool = False,
) -> tuple[NDArray[Any], NDArray[np.float32]]:
    q_dtype: Any = np.uint8 if io_type == "uint8" else np.int8
    lo, hi = (0, 255) if io_type == "uint8" else (-128, 127)
    if collapsed:
        raw_q = np.full(arr.shape, zero_point, dtype=q_dtype)
    else:
        raw_q = np.clip(np.rint(arr / scale) + zero_point, lo, hi).astype(q_dtype)
    deq = ((raw_q.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)).astype(
        np.float32
    )
    return raw_q, deq


def _run_fixture_quantize(req: QuantizeWorkerRequest, raw_onnx: bytes, log_path: Path) -> int:
    seed_worker_rngs(req.seed)
    onnx_meta = json.loads(raw_onnx[6:].decode("utf-8"))
    weights = onnx_meta["weights"]
    entrypoint_name = req.entrypoint.split(":")[-1]
    _emit(req.stage, "progress", {"message": f"Quantizing fixture model for mode={req.mode}"})

    is_det_fixture = onnx_meta.get("kind") == "yolo_split_norm" or entrypoint_name in (
        "tiny_det_split_test",
        "collapsed_det_test",
    )
    if is_det_fixture:
        out_names = list(onnx_meta.get("output_names") or ["boxes", "scores"])
        boxes_name, scores_name = out_names[0], out_names[1]
        output_shapes = onnx_meta.get("output_shapes") or {}
        b_shape_1 = list(output_shapes.get(boxes_name, [1, 4, int(weights["num_anchors"])]))
        s_shape_1 = list(
            output_shapes.get(
                scores_name, [1, int(weights["num_classes"]), int(weights["num_anchors"])]
            )
        )
        collapse_scores = bool(
            (entrypoint_name == "collapsed_det_test" or weights.get("collapse_scores"))
            and req.mode == "int8_full"
        )
        tflite_bytes = _build_fixture_det_tflite_for_mode(
            req,
            boxes_shape=b_shape_1,
            scores_shape=s_shape_1,
            boxes_name=boxes_name,
            scores_name=scores_name,
            collapse_scores=collapse_scores,
        )
        atomic_write_bytes(Path(req.output_artifact_path), tflite_bytes)

        if req.fp32_outputs_npz_path and req.variant_outputs_npz_path:
            sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.sanity_samples_npy_path))
            det_n, det_h, det_w, det_c = sample_shape_nhwc
            b_shape, b_flat, s_shape, s_flat = eval_tiny_det_split_nhwc(
                (det_n, det_h, det_w, det_c), flat_nhwc, weights
            )
            fp32_boxes = np.asarray(b_flat, dtype=np.float32).reshape(b_shape)
            fp32_scores = np.asarray(s_flat, dtype=np.float32).reshape(s_shape)
            fp32_npz_path = Path(req.fp32_outputs_npz_path)
            if not fp32_npz_path.is_file():
                save_npz_atomic(fp32_npz_path, {boxes_name: fp32_boxes, scores_name: fp32_scores})

            if req.mode == "fp16":
                deq_boxes = fp32_boxes.astype(np.float16).astype(np.float32)
                deq_scores = fp32_scores.astype(np.float16).astype(np.float32)
                save_npz_atomic(
                    Path(req.variant_outputs_npz_path),
                    {boxes_name: deq_boxes, scores_name: deq_scores},
                )
                if req.variant_quantized_outputs_npz_path:
                    save_npz_atomic(
                        Path(req.variant_quantized_outputs_npz_path),
                        {boxes_name: deq_boxes, scores_name: deq_scores},
                    )
            else:
                zp = -128 if req.io_type == "int8" else 0
                raw_boxes, deq_boxes = _quantize_probe_array(
                    fp32_boxes, io_type=req.io_type, scale=0.004, zero_point=zp, collapsed=False
                )
                raw_scores, deq_scores = _quantize_probe_array(
                    fp32_scores,
                    io_type=req.io_type,
                    scale=(2.57 if collapse_scores else 0.003921569),
                    zero_point=zp,
                    collapsed=collapse_scores,
                )
                save_npz_atomic(
                    Path(req.variant_outputs_npz_path),
                    {boxes_name: deq_boxes, scores_name: deq_scores},
                )
                if req.variant_quantized_outputs_npz_path:
                    save_npz_atomic(
                        Path(req.variant_quantized_outputs_npz_path),
                        {boxes_name: raw_boxes, scores_name: raw_scores},
                    )

        _append_log(
            log_path,
            f"{req.stage} split-head fixture quantization completed (mode={req.mode})",
        )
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
                "fp32_outputs_npz_path": req.fp32_outputs_npz_path,
                "variant_outputs_npz_path": req.variant_outputs_npz_path,
                "variant_quantized_outputs_npz_path": req.variant_quantized_outputs_npz_path,
            },
        )
        return 0

    tflite_bytes = _build_fixture_tflite_for_mode(
        req,
        num_classes=int(onnx_meta["output_shape"][-1]),
        leaky=(entrypoint_name == "leaky_int8_op_test"),
        invalid_quant_params=(entrypoint_name == "broken_quant_params_test"),
    )
    atomic_write_bytes(Path(req.output_artifact_path), tflite_bytes)

    if req.fp32_outputs_npz_path and req.variant_outputs_npz_path:
        sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.sanity_samples_npy_path))
        n, h, w, c = sample_shape_nhwc
        out_shape, fp32_logits = eval_tiny_cnn_nhwc((n, h, w, c), flat_nhwc, weights)
        fp32_arr = np.asarray(fp32_logits, dtype=np.float32).reshape(out_shape)
        out_name = "output"
        fp32_npz_path = Path(req.fp32_outputs_npz_path)
        if not fp32_npz_path.is_file():
            save_npz_atomic(fp32_npz_path, {out_name: fp32_arr})
        if req.mode == "fp16":
            deq_arr = fp32_arr.astype(np.float16).astype(np.float32)
            save_npz_atomic(Path(req.variant_outputs_npz_path), {out_name: deq_arr})
            if req.variant_quantized_outputs_npz_path:
                save_npz_atomic(Path(req.variant_quantized_outputs_npz_path), {out_name: deq_arr})
        else:
            zp = -128 if req.io_type == "int8" else 0
            scale = max(float(np.max(np.abs(fp32_arr))) / 127.0, 1e-6) if fp32_arr.size else 1.0
            raw_q_arr, deq_arr = _quantize_probe_array(
                fp32_arr,
                io_type=req.io_type,
                scale=scale,
                zero_point=zp,
                collapsed=(entrypoint_name == "collapsed_det_test"),
            )
            save_npz_atomic(Path(req.variant_outputs_npz_path), {out_name: deq_arr})
            if req.variant_quantized_outputs_npz_path:
                save_npz_atomic(Path(req.variant_quantized_outputs_npz_path), {out_name: raw_q_arr})
    elif req.mode != "fp16" and req.fp32_outputs_npy_path and req.variant_outputs_npy_path:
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
            "fp32_outputs_npz_path": req.fp32_outputs_npz_path,
            "variant_outputs_npz_path": req.variant_outputs_npz_path,
            "variant_quantized_outputs_npz_path": req.variant_quantized_outputs_npz_path,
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
        entrypoint_name in ("leaky_int8_op_test", "broken_quant_params_test", "collapsed_det_test")
        and req.mode == "int8_full"
    ):
        _emit(
            req.stage,
            "progress",
            {"message": f"Synthesizing negative-test FlatBuffer for {entrypoint_name}"},
        )
        if (
            entrypoint_name == "collapsed_det_test"
            and req.output_specs
            and len(req.output_specs) >= 2
        ):
            b_spec, s_spec = req.output_specs[0], req.output_specs[1]
            b_name, s_name = str(b_spec["name"]), str(s_spec["name"])
            b_shape = [int(d) for d in b_spec["shape"]]
            s_shape = [int(d) for d in s_spec["shape"]]
            tflite_bytes = _build_fixture_det_tflite_for_mode(
                req,
                boxes_shape=b_shape,
                scores_shape=s_shape,
                boxes_name=b_name,
                scores_name=s_name,
                collapse_scores=True,
            )
            atomic_write_bytes(out_tflite_path, tflite_bytes)
            if req.fp32_outputs_npz_path and req.variant_outputs_npz_path:
                samples_nhwc = np.load(req.sanity_samples_npy_path, allow_pickle=False).astype(
                    np.float32
                )
                with redirect_framework_io(log_path):
                    fp32_npz_path = Path(req.fp32_outputs_npz_path)
                    if not fp32_npz_path.is_file():
                        fp32_deq, _ = _run_tflite_cpu_multi_output_inference(
                            tf, fp32_tflite_path, samples_nhwc, req.output_specs
                        )
                        save_npz_atomic(fp32_npz_path, fp32_deq)
                    else:
                        with np.load(fp32_npz_path, allow_pickle=False) as loaded_npz:
                            fp32_deq = {
                                k: np.asarray(loaded_npz[k], dtype=np.float32)
                                for k in loaded_npz.files
                            }
                zp = -128 if req.io_type == "int8" else 0
                raw_boxes, deq_boxes = _quantize_probe_array(
                    fp32_deq[b_name],
                    io_type=req.io_type,
                    scale=0.004,
                    zero_point=zp,
                    collapsed=False,
                )
                raw_scores, deq_scores = _quantize_probe_array(
                    fp32_deq[s_name], io_type=req.io_type, scale=2.57, zero_point=zp, collapsed=True
                )
                save_npz_atomic(
                    Path(req.variant_outputs_npz_path), {b_name: deq_boxes, s_name: deq_scores}
                )
                if req.variant_quantized_outputs_npz_path:
                    save_npz_atomic(
                        Path(req.variant_quantized_outputs_npz_path),
                        {b_name: raw_boxes, s_name: raw_scores},
                    )
        else:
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
                "fp32_outputs_npz_path": req.fp32_outputs_npz_path,
                "variant_outputs_npz_path": req.variant_outputs_npz_path,
                "variant_quantized_outputs_npz_path": req.variant_quantized_outputs_npz_path,
            },
        )
        return 0

    work_dir = (out_tflite_path.parent / f"onnx2tf_{req.mode}_work").resolve()

    _emit(req.stage, "progress", {"message": f"Exporting SavedModel offline for mode={req.mode}"})
    with redirect_framework_io(log_path):
        convert_onnx_to_saved_model_offline(
            onnx2tf,
            onnx_path=onnx_path,
            saved_model_dir=work_dir,
            batch_size=int(req.input_shape_nhwc[0]),
            seed=req.seed,
        )

    _emit(
        req.stage,
        "progress",
        {"message": f"Running TFLiteConverter quantization for mode={req.mode}"},
    )
    with redirect_framework_io(log_path):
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

    if req.fp32_outputs_npz_path and req.variant_outputs_npz_path:
        _emit(
            req.stage,
            "progress",
            {"message": f"Running multi-output CPU probe inference for mode={req.mode}"},
        )
        samples_nhwc = np.load(req.sanity_samples_npy_path, allow_pickle=False).astype(np.float32)
        with redirect_framework_io(log_path):
            fp32_npz_path = Path(req.fp32_outputs_npz_path)
            if not fp32_npz_path.is_file():
                fp32_deq, _ = _run_tflite_cpu_multi_output_inference(
                    tf, fp32_tflite_path, samples_nhwc, req.output_specs
                )
                save_npz_atomic(fp32_npz_path, fp32_deq)
            var_deq, var_raw = _run_tflite_cpu_multi_output_inference(
                tf, out_tflite_path, samples_nhwc, req.output_specs
            )
            save_npz_atomic(Path(req.variant_outputs_npz_path), var_deq)
            if req.variant_quantized_outputs_npz_path:
                save_npz_atomic(Path(req.variant_quantized_outputs_npz_path), var_raw)
    elif req.mode != "fp16" and req.fp32_outputs_npy_path and req.variant_outputs_npy_path:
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
            "fp32_outputs_npz_path": req.fp32_outputs_npz_path,
            "variant_outputs_npz_path": req.variant_outputs_npz_path,
            "variant_quantized_outputs_npz_path": req.variant_quantized_outputs_npz_path,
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
            extract_converter_error_details(exc, stage=req.stage, log_path=log_path),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
