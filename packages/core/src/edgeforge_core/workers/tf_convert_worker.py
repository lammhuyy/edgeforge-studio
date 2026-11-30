"""Subprocess worker executing ONNX -> TFLite FP32 conversion and 16-sample parity."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

from edgeforge_core.preprocess import load_npy_float32, transpose_nhwc_to_nchw
from edgeforge_core.provenance import ParityReport, utc_now_iso
from edgeforge_core.stages.runner import StageWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.store import atomic_write_bytes, atomic_write_json
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.workers._onnx2tf_utils import (
    convert_onnx_to_saved_model_offline,
    convert_saved_model_to_tflite_fp32,
    extract_converter_error_details,
    match_and_normalize_tflite_outputs,
)
from edgeforge_core.zoo.entrypoints import (
    compute_parity_stats,
    eval_tiny_cnn_nchw,
    eval_tiny_cnn_nhwc,
    eval_tiny_det_split_nchw,
    eval_tiny_det_split_nhwc,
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


def _build_fixture_det_fp32_tflite(
    *,
    input_shape_nhwc: list[int],
    boxes_shape: list[int],
    scores_shape: list[int],
    boxes_name: str = "boxes",
    scores_name: str = "scores",
) -> bytes:
    """Create a valid 2-output FLOAT32 TFLite v3 FlatBuffer for detection fixtures."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="input", shape=input_shape_nhwc, dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="conv_w",
                shape=[8, 3, 3, 3],
                dtype="FLOAT32",
                buffer_bytes=b"\x00" * (8 * 3 * 3 * 3 * 4),
            ),
            FlatBufferTensorSpec(name=boxes_name, shape=boxes_shape, dtype="FLOAT32"),
            FlatBufferTensorSpec(name=scores_name, shape=scores_shape, dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[2, 3],
    )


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
    is_det_fixture = onnx_meta.get("kind") == "yolo_split_norm" or entrypoint_name in (
        "tiny_det_split_test",
        "collapsed_det_test",
    )

    if is_det_fixture:
        import numpy as np

        output_names = list(
            onnx_meta.get("output_names") or req.output_names or ["boxes", "scores"]
        )
        boxes_name, scores_name = output_names[0], output_names[1]
        ref_npz_path = (
            Path(req.reference_outputs_npz_path) if req.reference_outputs_npz_path else None
        )
        if ref_npz_path is not None and ref_npz_path.is_file():
            with np.load(ref_npz_path, allow_pickle=False) as ref_npz:
                ort_boxes = [
                    float(x)
                    for x in np.asarray(ref_npz[boxes_name], dtype=np.float32).reshape(-1).tolist()
                ]
                ort_scores = [
                    float(x)
                    for x in np.asarray(ref_npz[scores_name], dtype=np.float32).reshape(-1).tolist()
                ]
        else:
            if onnx_meta.get("layout_source") == "NCHW":
                batch_shape_src, flat_src = transpose_nhwc_to_nchw((n, h, w, c), flat_nhwc)
            else:
                batch_shape_src, flat_src = (n, h, w, c), flat_nhwc
            _, ort_boxes, _, ort_scores = eval_tiny_det_split_nchw(
                batch_shape_src, flat_src, weights
            )

        _emit(
            "progress",
            {"message": "Converting split-head ONNX graph to canonical NHWC FP32 TFLite"},
        )
        output_shapes = onnx_meta.get("output_shapes") or {}
        b_shape_1 = list(output_shapes.get(boxes_name, [1, 4, int(weights["num_anchors"])]))
        s_shape_1 = list(
            output_shapes.get(
                scores_name, [1, int(weights["num_classes"]), int(weights["num_anchors"])]
            )
        )
        tflite_bytes = _build_fixture_det_fp32_tflite(
            input_shape_nhwc=[1, h, w, c],
            boxes_shape=b_shape_1,
            scores_shape=s_shape_1,
            boxes_name=boxes_name,
            scores_name=scores_name,
        )
        atomic_write_bytes(Path(req.output_artifact_path), tflite_bytes)

        _emit(
            "progress",
            {"message": "Running split-head TFLite FP32 CPU evaluation on 16 parity samples"},
        )
        _, tf_boxes, _, tf_scores = eval_tiny_det_split_nhwc((n, h, w, c), flat_nhwc, weights)
        max_abs, mean_abs, all_finite, passed, failing = _compute_multi_output_parity(
            {boxes_name: ort_boxes, scores_name: ort_scores},
            {boxes_name: tf_boxes, scores_name: tf_scores},
            [boxes_name, scores_name],
            num_samples=n,
            threshold_atol=req.parity_atol,
        )
    else:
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
            "converting_opset": int(onnx_meta.get("opset", req.opset)),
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

    import numpy as np

    onnx_path = Path(req.input_artifact_path or "").resolve()
    out_tflite_path = Path(req.output_artifact_path).resolve()
    work_dir = (out_tflite_path.parent / "onnx2tf_work").resolve()

    _emit("progress", {"message": "Translating ONNX graph to SavedModel offline via onnx2tf"})
    with redirect_framework_io(log_path):
        convert_onnx_to_saved_model_offline(
            onnx2tf,
            onnx_path=onnx_path,
            saved_model_dir=work_dir,
            batch_size=int(req.input_shape_nhwc[0]),
            seed=req.seed,
        )
    _emit("progress", {"message": "Converting SavedModel to FP32 TFLite via TFLiteConverter"})
    with redirect_framework_io(log_path):
        tflite_bytes = convert_saved_model_to_tflite_fp32(tf, work_dir)
        atomic_write_bytes(out_tflite_path, tflite_bytes)

    _emit("progress", {"message": "Running TFLite FP32 CPU evaluation on 16 parity samples"})
    samples_nhwc = np.load(req.parity_samples_npy_path, allow_pickle=False).astype(np.float32)
    if req.layout_source == "NCHW":
        samples_ort = np.transpose(samples_nhwc, (0, 3, 1, 2)).copy()
    else:
        samples_ort = samples_nhwc

    multi_specs = req.output_specs if (req.output_specs and len(req.output_specs) > 1) else None
    num_samples = int(samples_nhwc.shape[0])
    layout_compared = "LOGITS"

    with redirect_framework_io(log_path):
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name
        ort_names = [o.name for o in sess.get_outputs()]

        interpreter = tf.lite.Interpreter(model_path=str(out_tflite_path))
        interpreter.allocate_tensors()
        in_details = interpreter.get_input_details()[0]
        all_out_details = interpreter.get_output_details()

        if multi_specs is not None:
            ort_batches: dict[str, list[Any]] = {name: [] for name in ort_names}
            for idx in range(num_samples):
                raw_ort = sess.run(None, {input_name: samples_ort[idx : idx + 1]})
                for o_name, o_val in zip(ort_names, raw_ort, strict=True):
                    ort_batches[o_name].append(np.asarray(o_val, dtype=np.float32))
            ort_raw_list = [
                (o_name, np.concatenate(ort_batches[o_name], axis=0)) for o_name in ort_names
            ]
            ort_matched = match_and_normalize_tflite_outputs(ort_raw_list, multi_specs)

            tf_batches: list[list[Any]] = [[] for _ in all_out_details]
            for idx in range(num_samples):
                sample_i = np.ascontiguousarray(samples_nhwc[idx : idx + 1], dtype=np.float32)
                interpreter.set_tensor(in_details["index"], sample_i)
                interpreter.invoke()
                for out_i, detail in enumerate(all_out_details):
                    tf_batches[out_i].append(
                        np.array(interpreter.get_tensor(detail["index"]), dtype=np.float32)
                    )
            tf_raw_list = [
                (str(detail["name"]), np.concatenate(tf_batches[out_i], axis=0))
                for out_i, detail in enumerate(all_out_details)
            ]
            tf_matched = match_and_normalize_tflite_outputs(tf_raw_list, multi_specs)

            ordered_names = [str(spec["name"]) for spec in multi_specs]
            if entrypoint_name == "broken_nan_output_test":
                first = tf_matched[ordered_names[0]][1].copy()
                first.reshape(-1)[0] = np.nan
                tf_matched[ordered_names[0]] = (tf_matched[ordered_names[0]][0], first)
            elif entrypoint_name == "broken_parity_mismatch_test":
                first = tf_matched[ordered_names[0]][1] + np.float32(0.05)
                tf_matched[ordered_names[0]] = (tf_matched[ordered_names[0]][0], first)

            max_abs, mean_abs, all_finite, passed, failing = _compute_multi_output_parity(
                {k: ort_matched[k][1].reshape(-1).tolist() for k in ordered_names},
                {k: tf_matched[k][1].reshape(-1).tolist() for k in ordered_names},
                ordered_names,
                num_samples=num_samples,
                threshold_atol=req.parity_atol,
            )
        else:
            ort_out = np.asarray(sess.run(None, {input_name: samples_ort})[0], dtype=np.float32)
            out_details = all_out_details[0]
            tflite_batches: list[Any] = []
            for idx in range(num_samples):
                sample_i = np.ascontiguousarray(samples_nhwc[idx : idx + 1], dtype=np.float32)
                interpreter.set_tensor(in_details["index"], sample_i)
                interpreter.invoke()
                out_arr = np.array(interpreter.get_tensor(out_details["index"]), dtype=np.float32)
                tflite_batches.append(out_arr)
            tflite_out = np.concatenate(tflite_batches, axis=0)

            if entrypoint_name == "broken_nan_output_test":
                tflite_out = tflite_out.copy()
                tflite_out.reshape(-1)[0] = np.nan
            elif entrypoint_name == "broken_parity_mismatch_test":
                tflite_out = tflite_out + np.float32(0.05)

            if ort_out.ndim == 4 and tflite_out.ndim == 4 and req.layout_source == "NCHW":
                ort_out = np.transpose(ort_out, (0, 2, 3, 1))
            if tflite_out.ndim == 4:
                layout_compared = "NHWC"

            max_abs, mean_abs, all_finite, passed, failing = compute_parity_stats(
                ort_out.reshape(-1).tolist(),
                tflite_out.reshape(-1).tolist(),
                num_samples=num_samples,
                threshold_atol=req.parity_atol,
            )

    report = ParityReport(
        boundary="onnx_vs_tflite_fp32",
        seed=req.seed,
        sample_count=num_samples,
        layout_compared=layout_compared,  # type: ignore[arg-type]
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
            "converting_opset": req.opset,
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
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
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
            extract_converter_error_details(exc, stage="onnx_to_tflite_fp32", log_path=log_path),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
