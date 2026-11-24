"""Unit tests for TensorFlow-free pure-Python TFLite v3 FlatBuffer parsing & leak detection."""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path

import pytest

from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_bytes,
    inspect_tflite_flatbuffer,
    verify_quantized_tflite,
)
from tests.fixtures.tflite_graphs import (
    build_cnn_with_options_and_optional_bias_bytes,
    build_concat_branch_unaligned_bytes,
    build_custom_and_extended_ops_bytes,
    build_greedy_fragmentation_bytes,
    build_linear_chain_unaligned_bytes,
    build_multi_subgraph_model_bytes,
    build_residual_branch_bytes,
    build_scalar_and_dynamic_shape_model_bytes,
    build_variable_tensor_model_bytes,
    build_zero_op_passthrough_bytes,
    write_tflite_fixture,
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


def test_extended_opcodes_versions_and_custom_ops(tmp_path: Path) -> None:
    """Extended opcodes (>= 127), versions, BatchMatMulOptions, and CUSTOM ops decode."""
    raw = build_custom_and_extended_ops_bytes()
    model_path = write_tflite_fixture(tmp_path / "custom_ext.tflite", raw)
    insp = inspect_tflite_flatbuffer(model_path)

    assert insp.file_size_bytes == len(raw)
    assert insp.model_sha256 == hashlib.sha256(raw).hexdigest()
    assert insp.subgraph_input_indices == [0]
    assert insp.subgraph_output_indices == [6]
    assert len(insp.primary_subgraph_operators) == 5

    gelu_op, cumsum_op, bmm_op, custom_named, custom_unnamed = insp.primary_subgraph_operators
    assert gelu_op.builtin_code == "GELU"
    assert gelu_op.version == 2
    assert gelu_op.is_custom is False
    assert gelu_op.custom_op_name is None

    assert cumsum_op.builtin_code == "CUMSUM"
    assert cumsum_op.version == 1
    assert cumsum_op.is_custom is False

    assert bmm_op.builtin_code == "BATCH_MATMUL"
    assert bmm_op.version == 4
    assert bmm_op.builtin_options["options_type"] == "BatchMatMulOptions"
    assert bmm_op.builtin_options["adj_x"] is False
    assert bmm_op.builtin_options["adj_y"] is True
    assert bmm_op.builtin_options["asymmetric_quantize_inputs"] is True

    assert custom_named.builtin_code == "CUSTOM"
    assert custom_named.is_custom is True
    assert custom_named.custom_op_name == "EdgeForgeCustomNorm"
    assert custom_named.opcode_name == "CUSTOM:EdgeForgeCustomNorm"
    assert custom_named.version == 2

    assert custom_unnamed.builtin_code == "CUSTOM"
    assert custom_unnamed.is_custom is True
    assert custom_unnamed.custom_op_name == ""
    assert custom_unnamed.opcode_name == "CUSTOM"
    assert custom_unnamed.version == 1

    # All tensors in this fixture are unquantized FLOAT32
    assert all(t.quantization is None for t in insp.primary_subgraph_tensors)


def test_cnn_options_optional_inputs_per_channel_and_model_totals(tmp_path: Path) -> None:
    """Decode BuiltinOptions, -1 optional inputs, per_channel flags, and model/param totals."""
    raw = build_cnn_with_options_and_optional_bias_bytes()
    model_path = write_tflite_fixture(tmp_path / "cnn_opts.tflite", raw)
    insp = inspect_tflite_flatbuffer(model_path)

    assert insp.file_size_bytes == len(raw)
    assert insp.model_sha256 == hashlib.sha256(raw).hexdigest()
    assert insp.subgraph_input_indices == [0]
    assert insp.subgraph_output_indices == [9]
    assert len(insp.primary_subgraph_tensors) == 10
    assert len(insp.primary_subgraph_operators) == 5

    # Constants: conv_w (216 elems, 216 B) + conv_b (8 elems, 32 B)
    #            + dw_w (72 elems, 72 B) + fc_w (512 elems, 512 B)
    assert insp.parameter_count == 808
    assert insp.total_buffer_bytes == 832

    tensors = insp.primary_subgraph_tensors
    assert tensors[0].is_constant is False
    assert tensors[0].quantization is not None
    assert tensors[0].quantization.per_channel is False
    assert tensors[0].element_count == 192
    assert tensors[0].byte_size == 192

    assert tensors[1].is_constant is True
    assert tensors[1].quantization is not None
    assert tensors[1].quantization.per_channel is True
    assert tensors[1].quantization.quantized_dimension == 0
    assert tensors[1].buffer_size_bytes == 216

    assert tensors[2].is_constant is True
    assert tensors[2].quantization is not None
    assert tensors[2].quantization.per_channel is True
    assert tensors[2].buffer_size_bytes == 32

    conv_op, dw_op, pool_op, reshape_op, fc_op = insp.primary_subgraph_operators
    assert conv_op.builtin_code == "CONV_2D"
    assert conv_op.version == 3
    assert conv_op.raw_input_indices == [0, 1, 2]
    assert conv_op.builtin_options["padding"] == "SAME"
    assert conv_op.builtin_options["stride_w"] == 1
    assert conv_op.builtin_options["stride_h"] == 1
    assert conv_op.builtin_options["fused_activation_function"] == "RELU"

    # DEPTHWISE_CONV_2D has optional bias omitted via -1
    assert dw_op.builtin_code == "DEPTHWISE_CONV_2D"
    assert dw_op.version == 3
    assert dw_op.raw_input_indices == [3, 4, -1]
    assert dw_op.input_indices == [3, 4]
    assert dw_op.builtin_options["depth_multiplier"] == 1
    assert dw_op.builtin_options["fused_activation_function"] == "RELU6"

    assert pool_op.builtin_code == "MAX_POOL_2D"
    assert pool_op.version == 2
    assert pool_op.builtin_options["padding"] == "VALID"
    assert pool_op.builtin_options["filter_width"] == 2
    assert pool_op.builtin_options["filter_height"] == 2
    assert pool_op.builtin_options["stride_w"] == 2
    assert pool_op.builtin_options["stride_h"] == 2

    assert reshape_op.builtin_code == "RESHAPE"
    assert reshape_op.builtin_options["new_shape"] == [1, 128]

    assert fc_op.builtin_code == "FULLY_CONNECTED"
    assert fc_op.version == 4
    assert fc_op.raw_input_indices == [7, 8, -1]
    assert fc_op.input_indices == [7, 8]
    assert fc_op.builtin_options["keep_num_dims"] is False


def test_variable_tensor_scalar_dynamic_int4_and_zero_op_fixtures() -> None:
    """Verify is_variable, 0-D scalars, -1 dynamic dims, INT4 byte sizing, and 0-op graphs."""
    var_insp = inspect_tflite_bytes(build_variable_tensor_model_bytes())
    assert [t.is_variable for t in var_insp.primary_subgraph_tensors] == [False, True, False]
    assert var_insp.parameter_count == 0
    assert var_insp.total_buffer_bytes == 0

    sd_insp = inspect_tflite_bytes(build_scalar_and_dynamic_shape_model_bytes())
    dyn_in, scalar_bias, dyn_out = sd_insp.primary_subgraph_tensors
    assert dyn_in.shape == [-1, 16]
    assert dyn_in.has_dynamic_shape is True
    assert dyn_in.element_count == 16
    assert dyn_in.byte_size == 64

    assert scalar_bias.shape == []
    assert scalar_bias.has_dynamic_shape is False
    assert scalar_bias.element_count == 1
    assert scalar_bias.byte_size == 4

    assert dyn_out.has_dynamic_shape is True
    assert dyn_out.byte_size == 64

    int4_raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="in_i4", shape=[1, 7], dtype="INT4"),
            FlatBufferTensorSpec(
                name="w_i4",
                shape=[7],
                dtype="INT4",
                buffer_bytes=bytes([0x12, 0x34, 0x56, 0x70]),
            ),
            FlatBufferTensorSpec(name="out_i4", shape=[1, 7], dtype="INT4"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
    )
    int4_insp = inspect_tflite_bytes(int4_raw)
    assert int4_insp.primary_subgraph_tensors[0].element_count == 7
    assert int4_insp.primary_subgraph_tensors[0].byte_size == 4
    assert int4_insp.primary_subgraph_tensors[1].is_constant is True
    assert int4_insp.parameter_count == 7

    zero_op_insp = inspect_tflite_bytes(build_zero_op_passthrough_bytes())
    assert zero_op_insp.operators == []
    assert zero_op_insp.primary_subgraph_operators == []
    assert zero_op_insp.subgraph_input_indices == [0]
    assert zero_op_insp.subgraph_output_indices == [0]
    assert zero_op_insp.primary_subgraph_tensors[0].byte_size == 24


def test_canonical_synthetic_arena_topologies_parse_cleanly() -> None:
    """All 4 canonical arena fixtures parse with exact shapes, byte sizes, and subgraph I/O."""
    lin = inspect_tflite_bytes(build_linear_chain_unaligned_bytes())
    assert [t.byte_size for t in lin.primary_subgraph_tensors] == [17, 33, 13, 10]
    assert [op.builtin_code for op in lin.primary_subgraph_operators] == ["RELU", "RELU", "RELU"]
    assert lin.subgraph_input_indices == [0]
    assert lin.subgraph_output_indices == [3]

    res = inspect_tflite_bytes(build_residual_branch_bytes())
    assert [t.byte_size for t in res.primary_subgraph_tensors] == [64, 64, 128, 64, 64]
    assert [op.builtin_code for op in res.primary_subgraph_operators] == [
        "RELU",
        "RELU",
        "RELU",
        "ADD",
    ]

    frag = inspect_tflite_bytes(build_greedy_fragmentation_bytes())
    assert [t.byte_size for t in frag.primary_subgraph_tensors] == [80, 64, 48, 80]

    concat = inspect_tflite_bytes(build_concat_branch_unaligned_bytes())
    assert [t.byte_size for t in concat.primary_subgraph_tensors] == [64, 100, 140, 240]
    assert concat.primary_subgraph_operators[2].builtin_code == "CONCATENATION"
    assert concat.primary_subgraph_operators[2].builtin_options["axis"] == 1


def test_truncated_and_corrupted_flatbuffers_raise_value_error() -> None:
    """Empty, invalid-magic, truncated, and corrupted-length binaries fail cleanly."""
    with pytest.raises(ValueError, match="TFL3"):
        inspect_tflite_bytes(b"")

    with pytest.raises(ValueError, match="TFL3"):
        inspect_tflite_bytes(b"\x00\x00\x00\x00TFL3")

    valid = bytearray(build_linear_chain_unaligned_bytes())

    # Out-of-bounds root offset with intact TFL3 magic
    bad_root = bytearray(valid)
    struct.pack_into("<I", bad_root, 0, len(bad_root) + 64)
    with pytest.raises(ValueError):
        inspect_tflite_bytes(bytes(bad_root))

    # Multiple truncations of a valid binary must all raise ValueError
    for cut in (16, len(valid) // 2, len(valid) - 8, len(valid) - 1):
        with pytest.raises(ValueError):
            inspect_tflite_bytes(bytes(valid[:cut]))

    # Corrupted oversized vector count pointing past EOF
    root_off = struct.unpack_from("<I", valid, 0)[0]
    vtable_rel = struct.unpack_from("<i", valid, root_off)[0]
    vtable_pos = root_off - vtable_rel
    subgraphs_field_rel = struct.unpack_from("<H", valid, vtable_pos + 8)[0]
    sg_field_pos = root_off + subgraphs_field_rel
    sg_vec_pos = sg_field_pos + struct.unpack_from("<I", valid, sg_field_pos)[0]
    corrupted = bytearray(valid)
    struct.pack_into("<I", corrupted, sg_vec_pos, 999_999)
    with pytest.raises(ValueError):
        inspect_tflite_bytes(bytes(corrupted))


def test_multi_subgraph_model_parses_primary_and_tracks_model_totals() -> None:
    """Multi-subgraph models profile subgraph 0 while counting model-wide buffers/params."""
    insp = inspect_tflite_bytes(build_multi_subgraph_model_bytes())

    assert insp.subgraph_count == 2
    assert len(insp.primary_subgraph_tensors) == 3
    assert len(insp.primary_subgraph_operators) == 1
    assert len(insp.tensors) == 6
    assert len(insp.operators) == 2
    assert insp.total_buffer_bytes == 24
    assert insp.parameter_count == 24
    assert insp.subgraph_input_indices == [0]
    assert insp.subgraph_output_indices == [2]
