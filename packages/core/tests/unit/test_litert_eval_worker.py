"""Unit tests for the CPU-only LiteRT process-pool worker and affine I/O quantization."""

from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from edgeforge_core.quantize_math import (
    dequantize_affine,
    load_golden_quantize_vector,
    quantize_affine_int8,
)
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from edgeforge_core.workers.litert_eval_worker import (
    LitertFixtureContext,
    dequantize_output_tensor,
    eval_litert_chunk,
    evaluate_tflite_in_pool,
    get_worker_runtime_info,
    init_litert_worker,
    partition_samples_into_chunks,
    quantize_input_tensor,
    resolve_effective_workers,
)
from tests.conftest import PACKAGE_ROOT


def _build_fp32_reshape_tanh_tflite(out_path: Path) -> Path:
    shape_bytes = struct.pack("<2i", 1, 4)
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="input", shape=[1, 1, 2, 2], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="shape_const",
                shape=[2],
                dtype="INT32",
                buffer_bytes=shape_bytes,
            ),
            FlatBufferTensorSpec(name="reshaped", shape=[1, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="output", shape=[1, 4], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RESHAPE", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="TANH", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
    )
    out_path.write_bytes(raw)
    return out_path


def _build_quantized_reshape_requantize_tflite(
    out_path: Path,
    *,
    dtype: str,
    in_scale: float,
    in_zp: int,
    out_scale: float,
    out_zp: int,
) -> Path:
    shape_bytes = struct.pack("<2i", 1, 4)
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 1, 2, 2],
                dtype=dtype,
                scales=[in_scale],
                zero_points=[in_zp],
            ),
            FlatBufferTensorSpec(
                name="shape_const",
                shape=[2],
                dtype="INT32",
                buffer_bytes=shape_bytes,
            ),
            FlatBufferTensorSpec(
                name="reshaped",
                shape=[1, 4],
                dtype=dtype,
                scales=[in_scale],
                zero_points=[in_zp],
            ),
            FlatBufferTensorSpec(
                name="output",
                shape=[1, 4],
                dtype=dtype,
                scales=[out_scale],
                zero_points=[out_zp],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RESHAPE", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
    )
    out_path.write_bytes(raw)
    return out_path


def test_affine_quantize_and_dequantize_golden_vector_parity() -> None:
    """Verify vector affine INT8/UINT8 quantization & dequantization against golden-vectors."""
    repo_root = PACKAGE_ROOT.parent.parent
    golden_path = (
        repo_root
        / "contracts"
        / "golden-vectors"
        / "fixtures"
        / "valid"
        / "quantize-vector--affine-int8.json"
    )
    vec = load_golden_quantize_vector(golden_path)
    arr = np.asarray(vec.input_float, dtype=np.float32)

    q_int8 = quantize_input_tensor(
        arr,
        target_dtype=np.dtype(np.int8),
        scale=vec.scale,
        zero_point=vec.zero_point,
    )
    assert q_int8.dtype == np.int8
    assert q_int8.tolist() == vec.expected_int8
    assert q_int8.tolist() == quantize_affine_int8(
        vec.input_float, scale=vec.scale, zero_point=vec.zero_point
    )

    ties_and_sat = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -500.0, 500.0]
    q_ties = quantize_input_tensor(
        np.asarray(ties_and_sat, dtype=np.float32),
        target_dtype=np.dtype(np.int8),
        scale=1.0,
        zero_point=0,
    )
    assert q_ties.tolist() == quantize_affine_int8(
        ties_and_sat, scale=1.0, zero_point=0, rounding_mode="round_half_to_even"
    )

    q_uint8 = quantize_input_tensor(
        np.asarray([-10.0, -0.02, 0.0, 0.5, 10.0], dtype=np.float32),
        target_dtype=np.dtype(np.uint8),
        scale=0.02,
        zero_point=128,
    )
    assert q_uint8.dtype == np.uint8
    assert q_uint8.tolist() == [0, 127, 128, 153, 255]

    passthru = quantize_input_tensor(
        arr,
        target_dtype=np.dtype(np.float32),
        scale=0.0,
        zero_point=0,
    )
    assert passthru.dtype == np.float32
    assert np.array_equal(passthru, arr)

    int8_raw = np.asarray([-128, -30, -10, 0, 127], dtype=np.int8)
    deq_int8 = dequantize_output_tensor(int8_raw, scale=0.05, zero_point=-128)
    assert deq_int8.dtype == np.float32
    assert deq_int8.tolist() == pytest.approx(
        dequantize_affine(int8_raw, scale=0.05, zero_point=-128)
    )

    uint8_raw = np.asarray([0, 128, 255], dtype=np.uint8)
    deq_uint8 = dequantize_output_tensor(uint8_raw, scale=0.01, zero_point=128)
    assert deq_uint8.dtype == np.float32
    assert deq_uint8.tolist() == pytest.approx(
        dequantize_affine(uint8_raw, scale=0.01, zero_point=128)
    )

    deq_f32 = dequantize_output_tensor(arr, scale=0.0, zero_point=0)
    assert deq_f32.dtype == np.float32
    assert np.array_equal(deq_f32, arr)

    with pytest.raises(ValueError, match="non-finite"):
        quantize_input_tensor(
            np.asarray([0.0, math.nan], dtype=np.float32),
            target_dtype=np.dtype(np.int8),
            scale=0.1,
            zero_point=0,
        )
    with pytest.raises(ValueError, match="non-finite"):
        quantize_input_tensor(
            np.asarray([np.inf], dtype=np.float32),
            target_dtype=np.dtype(np.float32),
            scale=0.0,
            zero_point=0,
        )
    with pytest.raises(ValueError, match="scale"):
        quantize_input_tensor(
            np.asarray([0.0], dtype=np.float32),
            target_dtype=np.dtype(np.int8),
            scale=0.0,
            zero_point=0,
        )


def test_litert_pool_real_fp32_cpu_execution_and_worker_determinism(tmp_path: Path) -> None:
    """Execute real FP32 TFLite via spawn ProcessPoolExecutor and assert CPU-only determinism."""
    fp32_path = _build_fp32_reshape_tanh_tflite(tmp_path / "fp32_tanh.tflite")
    rng = np.random.default_rng(7)
    samples = rng.uniform(-1.5, 1.5, size=(24, 1, 2, 2)).astype(np.float32)

    progress_events: list[tuple[int, int]] = []

    def on_progress(done: int, total: int) -> None:
        progress_events.append((done, total))

    logits_w1, wall_1, eff_1 = evaluate_tflite_in_pool(fp32_path, samples, workers=1)
    logits_w2, wall_2, eff_2 = evaluate_tflite_in_pool(
        fp32_path, samples, workers=2, progress_callback=on_progress
    )

    assert "ai_edge_litert" not in sys.modules
    assert eff_1 == 1
    assert eff_2 == 2
    assert wall_1 >= 0.0 and wall_2 >= 0.0
    assert logits_w1.dtype == np.float32
    assert logits_w1.shape == (24, 4)
    assert np.array_equal(logits_w1, logits_w2)
    assert np.allclose(logits_w1, np.tanh(samples.reshape(24, 4)), atol=1e-6)

    assert progress_events
    assert all(a < b for a, b in zip(progress_events, progress_events[1:], strict=False))
    assert progress_events[-1] == (24, 24)

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=2,
        mp_context=ctx,
        initializer=init_litert_worker,
        initargs=(str(fp32_path), None),
    ) as pool:
        infos: list[dict[str, Any]] = [
            pool.submit(get_worker_runtime_info).result(),
            pool.submit(get_worker_runtime_info).result(),
        ]

    for info in infos:
        assert info["pid"] != os.getpid()
        assert info["cuda_visible_devices"] == ""
        assert info["omp_num_threads"] == "1"
        assert info["openblas_num_threads"] == "1"
        assert info["mkl_num_threads"] == "1"
        assert info["num_threads"] == 1
        assert info["num_delegates"] == 0
        assert info["mode"] == "litert"
        assert info["input_dtype"] == "float32"
        assert info["output_dtype"] == "float32"


def test_litert_pool_real_int8_and_uint8_io_execution(tmp_path: Path) -> None:
    """Execute real INT8 I/O and UINT8 I/O TFLite graphs via LiteRT CPU process pool."""
    int8_path = _build_quantized_reshape_requantize_tflite(
        tmp_path / "int8_io.tflite",
        dtype="INT8",
        in_scale=0.05,
        in_zp=-10,
        out_scale=0.025,
        out_zp=4,
    )
    uint8_path = _build_quantized_reshape_requantize_tflite(
        tmp_path / "uint8_io.tflite",
        dtype="UINT8",
        in_scale=0.02,
        in_zp=128,
        out_scale=0.01,
        out_zp=128,
    )
    rng = np.random.default_rng(19)
    samples = rng.uniform(-1.5, 1.5, size=(20, 1, 2, 2)).astype(np.float32)

    i8_w1, _, _ = evaluate_tflite_in_pool(int8_path, samples, workers=1)
    i8_w2, _, _ = evaluate_tflite_in_pool(int8_path, samples, workers=2)
    assert np.array_equal(i8_w1, i8_w2)

    q_in_i8 = quantize_input_tensor(
        samples.reshape(20, 4),
        target_dtype=np.dtype(np.int8),
        scale=0.05,
        zero_point=-10,
    )
    real_in_i8 = (q_in_i8.astype(np.float64) - (-10.0)) * 0.05
    q_out_i8 = np.clip(np.rint(real_in_i8 / 0.025 + 4.0), -128, 127).astype(np.int8)
    expected_i8 = ((q_out_i8.astype(np.float64) - 4.0) * 0.025).astype(np.float32)
    assert np.allclose(i8_w1, expected_i8, atol=0.025 + 1e-5)

    u8_w1, _, _ = evaluate_tflite_in_pool(uint8_path, samples, workers=1)
    u8_w2, _, _ = evaluate_tflite_in_pool(uint8_path, samples, workers=2)
    assert np.array_equal(u8_w1, u8_w2)

    q_in_u8 = quantize_input_tensor(
        samples.reshape(20, 4),
        target_dtype=np.dtype(np.uint8),
        scale=0.02,
        zero_point=128,
    )
    real_in_u8 = (q_in_u8.astype(np.float64) - 128.0) * 0.02
    q_out_u8 = np.clip(np.rint(real_in_u8 / 0.01 + 128.0), 0, 255).astype(np.uint8)
    expected_u8 = ((q_out_u8.astype(np.float64) - 128.0) * 0.01).astype(np.float32)
    assert np.allclose(u8_w1, expected_u8, atol=0.01 + 1e-5)


def test_litert_worker_fails_cleanly_on_missing_or_corrupt_model_and_rejects_unknown_fixture(
    tmp_path: Path,
) -> None:
    """Missing/corrupted TFLite files and unknown fixture entrypoints fail cleanly."""
    samples = np.zeros((4, 1, 2, 2), dtype=np.float32)

    with pytest.raises(FileNotFoundError):
        evaluate_tflite_in_pool(tmp_path / "does_not_exist.tflite", samples, workers=1)

    corrupt_path = tmp_path / "corrupt.tflite"
    corrupt_path.write_bytes(b"NOT_A_TFLITE_MODEL")
    with pytest.raises(Exception):  # noqa: B017
        evaluate_tflite_in_pool(corrupt_path, samples, workers=1)

    valid_path = _build_fp32_reshape_tanh_tflite(tmp_path / "valid_fp32.tflite")
    unknown_ctx = LitertFixtureContext(
        variant="fp32",
        weights_path=str(tmp_path / "weights.json"),
        entrypoint="edgeforge_core.zoo.entrypoints:mobilenetv2_035_96",
    )
    with pytest.raises(ValueError, match="Unknown fixture entrypoint"):
        init_litert_worker(str(valid_path), unknown_ctx)

    assert callable(eval_litert_chunk)


def test_resolve_effective_workers_and_chunk_partitioning() -> None:
    """Verify default/explicit worker bounds and contiguous deterministic sample partitioning."""
    w_auto = resolve_effective_workers(None, 500)
    assert 1 <= w_auto <= 8
    assert resolve_effective_workers(2, 24) == 2
    assert resolve_effective_workers(8, 3) == 3

    with pytest.raises(ValueError, match="workers"):
        resolve_effective_workers(0, 24)

    samples: NDArray[np.float32] = np.arange(25 * 2 * 2 * 3, dtype=np.float32).reshape(25, 2, 2, 3)
    chunks = partition_samples_into_chunks(samples, num_workers=2)
    assert chunks[0][0] == 0
    cursor = 0
    reassembled_parts: list[NDArray[np.float32]] = []
    for start_idx, part in chunks:
        assert start_idx == cursor
        assert part.shape[0] > 0
        cursor += int(part.shape[0])
        reassembled_parts.append(part)
    assert cursor == 25
    assert np.array_equal(np.concatenate(reassembled_parts, axis=0), samples)
