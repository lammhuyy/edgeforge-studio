"""Unit tests for TensorFlow-free pure-Python TFLite v3 FlatBuffer parsing & leak detection."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_flatbuffer,
    verify_quantized_tflite,
)


def _write_clean_int8_full(path: Path, *, io_dtype: str = "INT8") -> Path:
    zp = -128 if io_dtype == "INT8" else 0
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 16, 16, 3],
                dtype=io_dtype,
                scales=[0.0039215688],
                zero_points=[zp],
            ),
            FlatBufferTensorSpec(
                name="conv_weights",
                shape=[8, 3, 3, 3],
                dtype="INT8",
                scales=[0.01 * (i + 1) for i in range(8)],
                zero_points=[0] * 8,
                quantized_dimension=0,
                buffer_bytes=bytes([1] * (8 * 3 * 3 * 3)),
            ),
            FlatBufferTensorSpec(
                name="conv_bias",
                shape=[8],
                dtype="INT32",
                scales=[0.0001 * (i + 1) for i in range(8)],
                zero_points=[0] * 8,
                buffer_bytes=bytes([0] * 32),
            ),
            FlatBufferTensorSpec(
                name="output",
                shape=[1, 4],
                dtype=io_dtype,
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
            )
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
    )
    path.write_bytes(raw)
    return path


def _write_leaky_int8_full(path: Path) -> Path:
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 16, 16, 3],
                dtype="INT8",
                scales=[0.01],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="mid_float",
                shape=[1, 4],
                dtype="FLOAT32",
            ),
            FlatBufferTensorSpec(
                name="out_float",
                shape=[1, 4],
                dtype="FLOAT32",
            ),
            FlatBufferTensorSpec(
                name="output",
                shape=[1, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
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
    path.write_bytes(raw)
    return path


def test_parse_and_verify_clean_int8_full_without_tensorflow(tmp_path: Path) -> None:
    """Clean INT8 and UINT8 FlatBuffers certify mcu_deployable=True with 0 float ops."""
    int8_path = _write_clean_int8_full(tmp_path / "clean_int8.tflite", io_dtype="INT8")
    insp = inspect_tflite_flatbuffer(int8_path)
    assert insp.schema_version == 3
    assert insp.subgraph_count == 1
    assert [t.dtype for t in insp.inputs] == ["INT8"]
    assert [t.dtype for t in insp.outputs] == ["INT8"]
    assert insp.float_operator_names == []
    assert insp.has_quantized_weights is True
    assert insp.has_fp16_weights is False

    report = verify_quantized_tflite(
        int8_path,
        mode="int8_full",
        manifest_io_type="int8",
        leak_policy="fail",
    )
    assert report.status == "passed"
    assert report.io_dtype_valid is True
    assert report.quant_params_valid is True
    assert report.quant_param_violations == []
    assert report.float_ops_detected == []
    assert report.mcu_deployable is True
    assert report.mcu_deployable_reason == "all ops INT8"

    uint8_path = _write_clean_int8_full(tmp_path / "clean_uint8.tflite", io_dtype="UINT8")
    u_report = verify_quantized_tflite(
        uint8_path,
        mode="int8_full",
        manifest_io_type="uint8",
        leak_policy="fail",
    )
    assert u_report.status == "passed"
    assert u_report.mcu_deployable is True
    assert "uint8" in u_report.mcu_deployable_reason.lower()


def test_leaky_int8_full_flag_vs_fail_policies(tmp_path: Path) -> None:
    """Leaky int8_full flags offending float ops under 'flag' and fails under 'fail'."""
    leaky_path = _write_leaky_int8_full(tmp_path / "leaky.tflite")

    flag_report = verify_quantized_tflite(
        leaky_path,
        mode="int8_full",
        manifest_io_type="int8",
        leak_policy="flag",
    )
    assert flag_report.status == "flagged"
    assert flag_report.mcu_deployable is False
    assert "SOFTMAX" in flag_report.float_ops_detected
    assert "SOFTMAX" in flag_report.mcu_deployable_reason

    fail_report = verify_quantized_tflite(
        leaky_path,
        mode="int8_full",
        manifest_io_type="int8",
        leak_policy="fail",
    )
    assert fail_report.status == "failed"
    assert fail_report.mcu_deployable is False
    assert "SOFTMAX" in fail_report.float_ops_detected


def test_int8_full_floatio_allows_boundary_adapters_and_flags_internal_float_ops(
    tmp_path: Path,
) -> None:
    """int8_full_floatio permits boundary QUANTIZE/DEQUANTIZE but catches internal float ops."""
    clean_floatio = tmp_path / "clean_floatio.tflite"
    clean_floatio.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="in_f32", shape=[1, 4], dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="in_i8", shape=[1, 4], dtype="INT8", scales=[0.05], zero_points=[0]
                ),
                FlatBufferTensorSpec(
                    name="w_i8",
                    shape=[4, 4],
                    dtype="INT8",
                    scales=[0.02],
                    zero_points=[0],
                    buffer_bytes=bytes([1] * 16),
                ),
                FlatBufferTensorSpec(
                    name="out_i8", shape=[1, 4], dtype="INT8", scales=[0.05], zero_points=[0]
                ),
                FlatBufferTensorSpec(name="out_f32", shape=[1, 4], dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[0], outputs=[1]),
                FlatBufferOperatorSpec(opcode_name="FULLY_CONNECTED", inputs=[1, 2], outputs=[3]),
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[3], outputs=[4]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[4],
        )
    )
    clean_rep = verify_quantized_tflite(
        clean_floatio,
        mode="int8_full_floatio",
        manifest_io_type="int8",
        leak_policy="fail",
    )
    assert clean_rep.status == "passed"
    assert clean_rep.float_ops_detected == []
    assert clean_rep.mcu_deployable is False
    assert "partial" in clean_rep.mcu_deployable_reason.lower()

    # Now include an internal float MUL operator between boundary adapters
    leaky_floatio = tmp_path / "leaky_floatio.tflite"
    leaky_floatio.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="in_f32", shape=[1, 4], dtype="FLOAT32"),
                FlatBufferTensorSpec(name="mid_f32", shape=[1, 4], dtype="FLOAT32"),
                FlatBufferTensorSpec(name="out_f32", shape=[1, 4], dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="MUL", inputs=[0, 0], outputs=[1]),
                FlatBufferOperatorSpec(opcode_name="RELU", inputs=[1], outputs=[2]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[2],
        )
    )
    leaky_rep = verify_quantized_tflite(
        leaky_floatio,
        mode="int8_full_floatio",
        manifest_io_type="int8",
        leak_policy="flag",
    )
    assert leaky_rep.status == "flagged"
    assert "MUL" in leaky_rep.float_ops_detected
    assert "MUL" in leaky_rep.mcu_deployable_reason


@pytest.mark.parametrize(
    ("bad_scale", "bad_zp", "io_dtype", "expected_substr"),
    [
        (0.0, 0, "INT8", "scale"),
        (-0.5, 0, "INT8", "scale"),
        (math.nan, 0, "INT8", "scale"),
        (math.inf, 0, "INT8", "scale"),
        (0.05, 200, "INT8", "zero_point"),
        (0.05, -1, "UINT8", "zero_point"),
        (0.05, 300, "UINT8", "zero_point"),
    ],
)
def test_invalid_quantization_parameters_fail_validation(
    tmp_path: Path,
    bad_scale: float,
    bad_zp: int,
    io_dtype: str,
    expected_substr: str,
) -> None:
    """Non-positive/non-finite scales and out-of-range zero-points fail verification."""
    bad_path = tmp_path / "bad_qparams.tflite"
    bad_path.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(
                    name="input",
                    shape=[1, 4],
                    dtype=io_dtype,
                    scales=[bad_scale],
                    zero_points=[bad_zp],
                ),
                FlatBufferTensorSpec(
                    name="output",
                    shape=[1, 4],
                    dtype=io_dtype,
                    scales=[0.05],
                    zero_points=[0],
                ),
            ],
            operators=[FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1])],
            subgraph_inputs=[0],
            subgraph_outputs=[1],
        )
    )
    report = verify_quantized_tflite(
        bad_path,
        mode="int8_full",
        manifest_io_type="int8" if io_dtype == "INT8" else "uint8",
        leak_policy="flag",
    )
    assert report.status == "failed"
    assert report.quant_params_valid is False
    assert any(expected_substr in v.lower() for v in report.quant_param_violations)


def test_fp16_and_int8_dynamic_verdicts_and_invalid_magic_rejected(tmp_path: Path) -> None:
    """fp16 and int8_dynamic report honest non-MCU verdicts; invalid binaries raise ValueError."""
    fp16_path = tmp_path / "fp16.tflite"
    fp16_path.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="in", shape=[1, 4], dtype="FLOAT32"),
                FlatBufferTensorSpec(
                    name="w16", shape=[4, 4], dtype="FLOAT16", buffer_bytes=bytes([0] * 32)
                ),
                FlatBufferTensorSpec(name="w32", shape=[4, 4], dtype="FLOAT32"),
                FlatBufferTensorSpec(name="out", shape=[1, 4], dtype="FLOAT32"),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[1], outputs=[2]),
                FlatBufferOperatorSpec(opcode_name="FULLY_CONNECTED", inputs=[0, 2], outputs=[3]),
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[3],
        )
    )
    fp16_rep = verify_quantized_tflite(
        fp16_path,
        mode="fp16",
        manifest_io_type="int8",
        leak_policy="flag",
    )
    assert fp16_rep.status == "passed"
    assert fp16_rep.mcu_deployable is False
    assert "fp16" in fp16_rep.mcu_deployable_reason.lower()

    bad_magic = tmp_path / "not_tflite.bin"
    bad_magic.write_bytes(b"NOT_A_FLATBUFFER")
    with pytest.raises(ValueError, match="TFL3"):
        inspect_tflite_flatbuffer(bad_magic)


def test_missing_quantization_parameters_on_io_and_weight_tensors_fail(tmp_path: Path) -> None:
    """Missing quantization parameters on INT8/UINT8 I/O or weight tensors fail verification."""
    missing_io = tmp_path / "missing_io_qparams.tflite"
    missing_io.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(name="input", shape=[1, 4], dtype="INT8"),
                FlatBufferTensorSpec(
                    name="output", shape=[1, 4], dtype="INT8", scales=[0.05], zero_points=[0]
                ),
            ],
            operators=[FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1])],
            subgraph_inputs=[0],
            subgraph_outputs=[1],
        )
    )
    io_rep = verify_quantized_tflite(
        missing_io, mode="int8_full", manifest_io_type="int8", leak_policy="flag"
    )
    assert io_rep.status == "failed"
    assert io_rep.quant_params_valid is False
    assert any("input" in v and "missing" in v.lower() for v in io_rep.quant_param_violations)

    missing_weight = tmp_path / "missing_weight_qparams.tflite"
    missing_weight.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(
                    name="input", shape=[1, 4], dtype="INT8", scales=[0.05], zero_points=[0]
                ),
                FlatBufferTensorSpec(
                    name="w_i8", shape=[4, 4], dtype="INT8", buffer_bytes=bytes([1] * 16)
                ),
                FlatBufferTensorSpec(
                    name="output", shape=[1, 4], dtype="INT8", scales=[0.05], zero_points=[0]
                ),
            ],
            operators=[
                FlatBufferOperatorSpec(opcode_name="FULLY_CONNECTED", inputs=[0, 1], outputs=[2])
            ],
            subgraph_inputs=[0],
            subgraph_outputs=[2],
        )
    )
    w_rep = verify_quantized_tflite(
        missing_weight, mode="int8_full", manifest_io_type="int8", leak_policy="flag"
    )
    assert w_rep.status == "failed"
    assert w_rep.quant_params_valid is False
    assert any("w_i8" in v and "missing" in v.lower() for v in w_rep.quant_param_violations)
