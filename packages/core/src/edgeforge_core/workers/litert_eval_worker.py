"""CPU-only LiteRT process-pool worker for deterministic TFLite variant evaluation."""

from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.provenance import VariantName
from edgeforge_core.workers._onnx2tf_utils import match_and_normalize_tflite_outputs
from edgeforge_core.zoo.entrypoints import (
    eval_tiny_cnn_nhwc,
    eval_tiny_det_split_nhwc,
    load_tiny_cnn_weights,
    load_tiny_det_weights,
)

CPU_ENV_OVERRIDES: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}

_KNOWN_FIXTURE_ENTRYPOINTS: frozenset[str] = frozenset(
    {
        "tiny_cnn_nhwc_test",
        "leaky_int8_op_test",
        "broken_quant_params_test",
        "broken_corr_sanity_test",
        "tiny_det_split_test",
        "collapsed_det_test",
    }
)
_DET_FIXTURE_ENTRYPOINTS: frozenset[str] = frozenset({"tiny_det_split_test", "collapsed_det_test"})


@dataclass(frozen=True)
class LitertFixtureContext:
    """Explicit fixture context strictly for synthetic CI artifacts built without tf-convert."""

    variant: VariantName
    weights_path: str
    entrypoint: str


@dataclass
class _WorkerState:
    mode: Literal["litert", "fixture"]
    tflite_path: str
    input_dtype: np.dtype[Any]
    output_dtype: np.dtype[Any]
    interpreter: Any = None
    input_index: int = 0
    output_index: int = 0
    in_scale: float = 0.0
    in_zp: int = 0
    out_scale: float = 0.0
    out_zp: int = 0
    output_details_list: list[tuple[int, str, np.dtype[Any], float, int]] = field(
        default_factory=list
    )
    fixture_variant: VariantName = "fp32"
    fixture_entrypoint: str = ""
    fixture_weights: dict[str, Any] | None = None


_WORKER_STATE: _WorkerState | None = None


def quantize_input_tensor(
    tensor: NDArray[np.float32],
    *,
    target_dtype: np.dtype[Any],
    scale: float,
    zero_point: int,
) -> NDArray[Any]:
    """Quantize finite float32 input tensor into int8/uint8 via affine round-half-to-even."""
    arr = np.asarray(tensor, dtype=np.float32)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Cannot quantize non-finite float values in input tensor.")
    dt = np.dtype(target_dtype)
    if dt == np.dtype(np.int8):
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Input quantization scale must be finite and > 0, got {scale!r}")
        q_f64 = np.rint(arr.astype(np.float64) / float(scale) + float(zero_point))
        return np.ascontiguousarray(np.clip(q_f64, -128, 127).astype(np.int8))
    if dt == np.dtype(np.uint8):
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Input quantization scale must be finite and > 0, got {scale!r}")
        q_f64 = np.rint(arr.astype(np.float64) / float(scale) + float(zero_point))
        return np.ascontiguousarray(np.clip(q_f64, 0, 255).astype(np.uint8))
    return np.ascontiguousarray(arr, dtype=dt)


def dequantize_output_tensor(
    raw_output: NDArray[Any],
    *,
    scale: float,
    zero_point: int,
) -> NDArray[np.float32]:
    """Dequantize int8/uint8 output tensor to float32 via (q - zero_point) * scale."""
    arr = np.asarray(raw_output)
    if arr.dtype in (np.dtype(np.int8), np.dtype(np.uint8)) and scale > 0.0:
        if not math.isfinite(scale):
            raise ValueError(f"Output quantization scale must be finite, got {scale!r}")
        deq = (arr.astype(np.float64) - float(zero_point)) * float(scale)
        return np.ascontiguousarray(deq.astype(np.float32))
    return np.ascontiguousarray(arr.astype(np.float32))


def _extract_affine_params(detail: dict[str, Any]) -> tuple[float, int]:
    q_params = detail.get("quantization_parameters")
    if isinstance(q_params, dict):
        scales = q_params.get("scales")
        zps = q_params.get("zero_points")
        if scales is not None and len(scales) > 0:
            zp = int(zps[0]) if zps is not None and len(zps) > 0 else 0
            return float(scales[0]), zp
    legacy_q = detail.get("quantization")
    if isinstance(legacy_q, tuple | list) and len(legacy_q) >= 2:
        return float(legacy_q[0]), int(legacy_q[1])
    return 0.0, 0


def init_litert_worker(
    tflite_path: str,
    fixture_context: LitertFixtureContext | None = None,
) -> None:
    """Initialize process-local CPU-only LiteRT interpreter (or explicit CI fixture evaluator)."""
    global _WORKER_STATE
    os.environ.update(CPU_ENV_OVERRIDES)

    model_file = Path(tflite_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"TFLite model file not found: {model_file}")

    if fixture_context is not None:
        entrypoint_name = fixture_context.entrypoint.split(":")[-1]
        if entrypoint_name not in _KNOWN_FIXTURE_ENTRYPOINTS:
            raise ValueError(
                f"Unknown fixture entrypoint {fixture_context.entrypoint!r}; "
                "real models must execute via ai_edge_litert.interpreter.Interpreter."
            )
        if entrypoint_name in _DET_FIXTURE_ENTRYPOINTS:
            weights = load_tiny_det_weights(Path(fixture_context.weights_path))
        else:
            weights = load_tiny_cnn_weights(Path(fixture_context.weights_path))
        io_dt = (
            np.dtype(np.int8) if fixture_context.variant == "int8_full" else np.dtype(np.float32)
        )
        _WORKER_STATE = _WorkerState(
            mode="fixture",
            tflite_path=str(model_file),
            input_dtype=io_dt,
            output_dtype=io_dt,
            fixture_variant=fixture_context.variant,
            fixture_entrypoint=entrypoint_name,
            fixture_weights=weights,
        )
        return

    # Lazy import strictly inside spawned worker process so parent orchestrator stays LiteRT-free.
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(model_file), num_threads=1)
    interpreter.allocate_tensors()
    in_details = interpreter.get_input_details()[0]
    all_out_details = interpreter.get_output_details()
    out_details = all_out_details[0]
    in_scale, in_zp = _extract_affine_params(in_details)
    out_scale, out_zp = _extract_affine_params(out_details)
    out_list: list[tuple[int, str, np.dtype[Any], float, int]] = []
    for d in all_out_details:
        d_scale, d_zp = _extract_affine_params(d)
        out_list.append((int(d["index"]), str(d["name"]), np.dtype(d["dtype"]), d_scale, d_zp))

    _WORKER_STATE = _WorkerState(
        mode="litert",
        tflite_path=str(model_file),
        interpreter=interpreter,
        input_index=int(in_details["index"]),
        output_index=int(out_details["index"]),
        input_dtype=np.dtype(in_details["dtype"]),
        output_dtype=np.dtype(out_details["dtype"]),
        in_scale=in_scale,
        in_zp=in_zp,
        out_scale=out_scale,
        out_zp=out_zp,
        output_details_list=out_list,
    )


def get_worker_runtime_info() -> dict[str, Any]:
    """Return process-local CPU environment and LiteRT interpreter metadata for verification."""
    if _WORKER_STATE is None:
        raise RuntimeError("LiteRT worker process has not been initialized.")
    return {
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "num_threads": 1,
        "num_delegates": 0,
        "mode": _WORKER_STATE.mode,
        "input_dtype": _WORKER_STATE.input_dtype.name,
        "output_dtype": _WORKER_STATE.output_dtype.name,
    }


def eval_litert_chunk(
    chunk_task: tuple[int, NDArray[np.float32]],
) -> tuple[int, NDArray[np.float32]]:
    """Evaluate a contiguous slice of NHWC float32 samples on CPU and return float32 logits."""
    if _WORKER_STATE is None:
        raise RuntimeError("LiteRT worker process has not been initialized.")
    start_idx, samples_chunk = chunk_task
    arr = np.ascontiguousarray(samples_chunk, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] <= 0:
        raise ValueError(f"Expected non-empty 4D NHWC sample chunk, got shape {arr.shape}")

    state = _WORKER_STATE
    if state.mode == "fixture":
        if state.fixture_weights is None:
            raise RuntimeError("Fixture weights missing in LiteRT worker state.")
        m, h, w, c = (int(dim) for dim in arr.shape)
        out_shape, flat_logits = eval_tiny_cnn_nhwc(
            (m, h, w, c),
            arr.reshape(-1).tolist(),
            state.fixture_weights,
        )
        logits = np.asarray(flat_logits, dtype=np.float32).reshape(out_shape)
        if state.fixture_variant == "fp16":
            logits = logits.astype(np.float16).astype(np.float32)
        elif state.fixture_variant in ("int8_dynamic", "int8_full", "int8_full_floatio"):
            # Per-sample scale guarantees chunk-size and worker-count bit-identity.
            row_max = np.max(np.abs(logits), axis=1, keepdims=True)
            row_scale = np.maximum(row_max / np.float32(127.0), np.float32(1e-6))
            quantized = np.clip(np.rint(logits / row_scale), -128.0, 127.0)
            logits = (quantized * row_scale).astype(np.float32)
        return start_idx, np.ascontiguousarray(logits, dtype=np.float32)

    outputs: list[NDArray[np.float32]] = []
    for idx in range(int(arr.shape[0])):
        sample_i = np.ascontiguousarray(arr[idx : idx + 1], dtype=np.float32)
        q_in = quantize_input_tensor(
            sample_i,
            target_dtype=state.input_dtype,
            scale=state.in_scale,
            zero_point=state.in_zp,
        )
        state.interpreter.set_tensor(state.input_index, q_in)
        state.interpreter.invoke()
        raw_out = state.interpreter.get_tensor(state.output_index)
        deq_out = dequantize_output_tensor(
            raw_out,
            scale=state.out_scale,
            zero_point=state.out_zp,
        )
        outputs.append(deq_out.reshape(1, -1))
    return start_idx, np.concatenate(outputs, axis=0).astype(np.float32)


def resolve_effective_workers(requested_workers: int | None, num_samples: int) -> int:
    """Determine bounded CPU worker pool size for a given sample count."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if requested_workers is not None:
        if requested_workers < 1:
            raise ValueError(f"workers must be >= 1, got {requested_workers}")
        return min(requested_workers, num_samples)
    cpu_count = os.cpu_count() or 1
    return max(1, min(cpu_count, 8, max(1, num_samples // 8)))


def partition_samples_into_chunks(
    samples_nhwc: NDArray[np.float32],
    *,
    num_workers: int,
    target_chunks_per_worker: int = 4,
) -> list[tuple[int, NDArray[np.float32]]]:
    """Partition [N, H, W, C] float32 samples into deterministic indexed contiguous slices."""
    total = int(samples_nhwc.shape[0])
    if total < 1:
        raise ValueError("Cannot partition empty sample array.")
    num_chunks = min(total, max(1, num_workers * max(1, target_chunks_per_worker)))
    base_size, rem = divmod(total, num_chunks)
    chunks: list[tuple[int, NDArray[np.float32]]] = []
    cursor = 0
    for chunk_idx in range(num_chunks):
        size = base_size + (1 if chunk_idx < rem else 0)
        end = cursor + size
        slice_arr = np.ascontiguousarray(samples_nhwc[cursor:end], dtype=np.float32)
        chunks.append((cursor, slice_arr))
        cursor = end
    return chunks


def evaluate_tflite_in_pool(
    tflite_path: Path,
    samples_nhwc: NDArray[np.float32],
    *,
    workers: int | None = None,
    fixture_context: LitertFixtureContext | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[NDArray[np.float32], float, int]:
    """Evaluate a .tflite model on CPU via spawn ProcessPoolExecutor and return (logits, sec, w)."""
    if not tflite_path.is_file():
        raise FileNotFoundError(f"TFLite model file not found: {tflite_path}")
    samples = np.ascontiguousarray(samples_nhwc, dtype=np.float32)
    num_samples = int(samples.shape[0])
    if samples.ndim != 4 or num_samples < 1:
        raise ValueError(f"Expected non-empty 4D NHWC samples array, got shape {samples.shape}")

    effective_workers = resolve_effective_workers(workers, num_samples)
    chunks = partition_samples_into_chunks(samples, num_workers=effective_workers)

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    all_logits: NDArray[np.float32] | None = None
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=effective_workers,
        mp_context=ctx,
        initializer=init_litert_worker,
        initargs=(str(tflite_path), fixture_context),
    ) as pool:
        futures = [pool.submit(eval_litert_chunk, chunk) for chunk in chunks]
        for fut in concurrent.futures.as_completed(futures):
            start_idx, chunk_logits = fut.result()
            if all_logits is None:
                all_logits = np.empty((num_samples, chunk_logits.shape[1]), dtype=np.float32)
            chunk_len = int(chunk_logits.shape[0])
            all_logits[start_idx : start_idx + chunk_len] = chunk_logits
            completed += chunk_len
            if progress_callback is not None:
                progress_callback(completed, num_samples)

    wall_sec = round(max(0.0, time.monotonic() - t0), 4)
    if all_logits is None:
        raise RuntimeError(f"No evaluation chunks completed for {tflite_path}.")
    return all_logits, wall_sec, effective_workers


def eval_litert_multi_output_chunk(
    chunk_task: tuple[int, NDArray[np.float32]],
) -> tuple[int, list[tuple[str, NDArray[np.float32]]], dict[str, set[int]]]:
    """Evaluate a multi-output chunk on CPU and track unique integer output bins."""
    if _WORKER_STATE is None:
        raise RuntimeError("LiteRT worker process has not been initialized.")
    start_idx, samples_chunk = chunk_task
    arr = np.ascontiguousarray(samples_chunk, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] <= 0:
        raise ValueError(f"Expected non-empty 4D NHWC sample chunk, got shape {arr.shape}")

    state = _WORKER_STATE
    unique_bins: dict[str, set[int]] = {}

    if state.mode == "fixture":
        if state.fixture_weights is None:
            raise RuntimeError("Fixture weights missing in LiteRT worker state.")
        m, h, w, c = (int(dim) for dim in arr.shape)
        b_shape, flat_boxes, s_shape, flat_scores = eval_tiny_det_split_nhwc(
            (m, h, w, c),
            arr.reshape(-1).tolist(),
            state.fixture_weights,
        )
        boxes = np.asarray(flat_boxes, dtype=np.float32).reshape(b_shape)
        scores = np.asarray(flat_scores, dtype=np.float32).reshape(s_shape)
        if state.fixture_variant == "fp16":
            boxes = boxes.astype(np.float16).astype(np.float32)
            scores = scores.astype(np.float16).astype(np.float32)
        elif state.fixture_variant in ("int8_dynamic", "int8_full", "int8_full_floatio"):
            boxes_scale = np.float32(0.004)
            boxes_zp = -128
            q_boxes = np.clip(np.rint(boxes / boxes_scale) + boxes_zp, -128, 127).astype(np.int8)
            unique_bins["boxes"] = {int(v) for v in np.unique(q_boxes).tolist()}
            boxes = ((q_boxes.astype(np.float32) - boxes_zp) * boxes_scale).astype(np.float32)

            if state.fixture_entrypoint == "collapsed_det_test":
                # Replicate the naive 2.57 INT8 scale spike where every [0, 1] score collapses to 0.
                scores_scale = np.float32(2.57)
                scores_zp = -128
                q_scores = np.full(scores.shape, scores_zp, dtype=np.int8)
                unique_bins["scores"] = {scores_zp}
                scores = np.zeros(scores.shape, dtype=np.float32)
            else:
                scores_scale = np.float32(0.003921569)
                scores_zp = -128
                q_scores = np.clip(np.rint(scores / scores_scale) + scores_zp, -128, 127).astype(
                    np.int8
                )
                unique_bins["scores"] = {int(v) for v in np.unique(q_scores).tolist()}
                scores = ((q_scores.astype(np.float32) - scores_zp) * scores_scale).astype(
                    np.float32
                )
        return (
            start_idx,
            [
                ("boxes", np.ascontiguousarray(boxes, dtype=np.float32)),
                ("scores", np.ascontiguousarray(scores, dtype=np.float32)),
            ],
            unique_bins,
        )

    per_out_batches: list[list[NDArray[np.float32]]] = [[] for _ in state.output_details_list]
    for _, out_name, out_dt, _, _ in state.output_details_list:
        if out_dt in (np.dtype(np.int8), np.dtype(np.uint8)):
            unique_bins[out_name] = set()

    for idx in range(int(arr.shape[0])):
        sample_i = np.ascontiguousarray(arr[idx : idx + 1], dtype=np.float32)
        q_in = quantize_input_tensor(
            sample_i,
            target_dtype=state.input_dtype,
            scale=state.in_scale,
            zero_point=state.in_zp,
        )
        state.interpreter.set_tensor(state.input_index, q_in)
        state.interpreter.invoke()
        for out_pos, (out_idx, out_name, out_dt, out_scale, out_zp) in enumerate(
            state.output_details_list
        ):
            raw_out = np.array(state.interpreter.get_tensor(out_idx), copy=True)
            if out_dt in (np.dtype(np.int8), np.dtype(np.uint8)):
                unique_bins[out_name].update(int(v) for v in np.unique(raw_out).tolist())
            deq_out = dequantize_output_tensor(raw_out, scale=out_scale, zero_point=out_zp)
            per_out_batches[out_pos].append(deq_out)

    stacked_outputs: list[tuple[str, NDArray[np.float32]]] = []
    for out_pos, (_, out_name, _, _, _) in enumerate(state.output_details_list):
        stacked = np.concatenate(per_out_batches[out_pos], axis=0).astype(np.float32)
        stacked_outputs.append((out_name, np.ascontiguousarray(stacked, dtype=np.float32)))
    return start_idx, stacked_outputs, unique_bins


def evaluate_tflite_multi_output_in_pool(
    tflite_path: Path,
    samples_nhwc: NDArray[np.float32],
    *,
    output_specs: list[dict[str, Any]],
    workers: int | None = None,
    fixture_context: LitertFixtureContext | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[dict[str, NDArray[np.float32]], dict[str, int], float, int]:
    """Evaluate a multi-output .tflite model on CPU returning matched tensors and bin counts."""
    if not tflite_path.is_file():
        raise FileNotFoundError(f"TFLite model file not found: {tflite_path}")
    samples = np.ascontiguousarray(samples_nhwc, dtype=np.float32)
    num_samples = int(samples.shape[0])
    if samples.ndim != 4 or num_samples < 1:
        raise ValueError(f"Expected non-empty 4D NHWC samples array, got shape {samples.shape}")

    effective_workers = resolve_effective_workers(workers, num_samples)
    chunks = partition_samples_into_chunks(samples, num_workers=effective_workers)

    t0 = time.monotonic()
    ctx = multiprocessing.get_context("spawn")
    chunk_results: list[tuple[int, list[tuple[str, NDArray[np.float32]]], dict[str, set[int]]]] = []
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=effective_workers,
        mp_context=ctx,
        initializer=init_litert_worker,
        initargs=(str(tflite_path), fixture_context),
    ) as pool:
        futures = [pool.submit(eval_litert_multi_output_chunk, chunk) for chunk in chunks]
        for fut in concurrent.futures.as_completed(futures):
            start_idx, out_list, chunk_bins = fut.result()
            chunk_results.append((start_idx, out_list, chunk_bins))
            chunk_len = int(out_list[0][1].shape[0])
            completed += chunk_len
            if progress_callback is not None:
                progress_callback(completed, num_samples)

    wall_sec = round(max(0.0, time.monotonic() - t0), 4)
    if not chunk_results:
        raise RuntimeError(f"No evaluation chunks completed for {tflite_path}.")

    chunk_results.sort(key=lambda item: item[0])
    num_outputs = len(chunk_results[0][1])
    raw_names = [pair[0] for pair in chunk_results[0][1]]
    combined_raw: list[tuple[str, NDArray[np.float32]]] = []
    merged_bins: dict[str, set[int]] = {}

    for out_pos in range(num_outputs):
        raw_name = raw_names[out_pos]
        parts = [res[1][out_pos][1] for res in chunk_results]
        full_arr = np.concatenate(parts, axis=0).astype(np.float32)
        combined_raw.append((raw_name, full_arr))

    for _, _, chunk_bins in chunk_results:
        for raw_name, bin_set in chunk_bins.items():
            merged_bins.setdefault(raw_name, set()).update(bin_set)

    matched = match_and_normalize_tflite_outputs(combined_raw, output_specs)
    outputs_by_name = {spec_name: pair[1].astype(np.float32) for spec_name, pair in matched.items()}
    unique_counts_by_name: dict[str, int] = {}
    for spec_name, (matched_raw_name, _) in matched.items():
        if matched_raw_name in merged_bins:
            unique_counts_by_name[spec_name] = len(merged_bins[matched_raw_name])
    return outputs_by_name, unique_counts_by_name, wall_sec, effective_workers
