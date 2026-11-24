"""Synthetic .tflite FlatBuffer fixture builders for static parsing and arena tests."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import flatbuffers

from edgeforge_core._tflite_schema import (
    BufferAddData,
    BufferEnd,
    BufferStart,
    BuiltinOperator,
    FinishModelBuffer,
    ModelAddBuffers,
    ModelAddDescription,
    ModelAddOperatorCodes,
    ModelAddSubgraphs,
    ModelAddVersion,
    ModelEnd,
    ModelStart,
    ModelStartBuffersVector,
    ModelStartOperatorCodesVector,
    ModelStartSubgraphsVector,
    OperatorAddInputs,
    OperatorAddOpcodeIndex,
    OperatorAddOutputs,
    OperatorCodeAddBuiltinCode,
    OperatorCodeAddDeprecatedBuiltinCode,
    OperatorCodeAddVersion,
    OperatorCodeEnd,
    OperatorCodeStart,
    OperatorEnd,
    OperatorStart,
    OperatorStartInputsVector,
    OperatorStartOutputsVector,
    QuantizationParametersAddQuantizedDimension,
    QuantizationParametersAddScale,
    QuantizationParametersAddZeroPoint,
    QuantizationParametersEnd,
    QuantizationParametersStart,
    QuantizationParametersStartScaleVector,
    QuantizationParametersStartZeroPointVector,
    SubGraphAddInputs,
    SubGraphAddName,
    SubGraphAddOperators,
    SubGraphAddOutputs,
    SubGraphAddTensors,
    SubGraphEnd,
    SubGraphStart,
    SubGraphStartInputsVector,
    SubGraphStartOperatorsVector,
    SubGraphStartOutputsVector,
    SubGraphStartTensorsVector,
    TensorAddBuffer,
    TensorAddName,
    TensorAddQuantization,
    TensorAddShape,
    TensorAddType,
    TensorEnd,
    TensorStart,
    TensorStartShapeVector,
    TensorType,
)
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)


def write_tflite_fixture(path: Path, raw_bytes: bytes) -> Path:
    """Persist serialized .tflite fixture bytes and return the written path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return path


def build_linear_chain_unaligned_bytes() -> bytes:
    """Build unaligned linear chain matching data-model.md §3.1 (50 B / 144 B)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="t0", shape=[1, 17], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t1", shape=[1, 33], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t2", shape=[1, 13], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t3", shape=[1, 10], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="linear_chain_unaligned",
    )


def build_residual_branch_bytes() -> bytes:
    """Build residual/skip branch graph matching data-model.md §3.2 (256 B / 336 B)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="t0", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t1", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t2", shape=[1, 128], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t3", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t4", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
            FlatBufferOperatorSpec(opcode_name="ADD", inputs=[1, 3], outputs=[4]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[4],
        description="residual_branch",
    )


def build_greedy_fragmentation_bytes() -> bytes:
    """Build greedy fragmentation proof graph matching data-model.md §3.3 (144 B / 256 B)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="t_a", shape=[1, 80], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t_c", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t_d", shape=[1, 48], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t_b", shape=[1, 80], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="greedy_fragmentation",
    )


def build_concat_branch_unaligned_bytes() -> bytes:
    """Build multi-branch concatenation graph matching data-model.md §3.4 (480 B / 560 B)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="t0", shape=[1, 64], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t1", shape=[1, 100], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t2", shape=[1, 140], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="t3", shape=[1, 240], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[2]),
            FlatBufferOperatorSpec(
                opcode_name="CONCATENATION",
                inputs=[1, 2],
                outputs=[3],
                builtin_options_type="ConcatenationOptions",
                builtin_options={"axis": 1, "fused_activation_function": "NONE"},
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="concat_branch_unaligned",
    )


def build_cnn_with_options_and_optional_bias_bytes() -> bytes:
    """Build INT8 CNN fixture exercising BuiltinOptions, per-channel weights, and -1 biases."""
    conv_scales = [0.01 * (i + 1) for i in range(8)]
    bias_scales = [0.0001 * (i + 1) for i in range(8)]
    dw_scales = [0.02 * (i + 1) for i in range(8)]
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 8, 8, 3],
                dtype="INT8",
                scales=[0.0039215688],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="conv_w",
                shape=[8, 3, 3, 3],
                dtype="INT8",
                scales=conv_scales,
                zero_points=[0] * 8,
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 216),
            ),
            FlatBufferTensorSpec(
                name="conv_b",
                shape=[8],
                dtype="INT32",
                scales=bias_scales,
                zero_points=[0] * 8,
                buffer_bytes=bytes([0] * 32),
            ),
            FlatBufferTensorSpec(
                name="conv_out",
                shape=[1, 8, 8, 8],
                dtype="INT8",
                scales=[0.02],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="dw_w",
                shape=[1, 3, 3, 8],
                dtype="INT8",
                scales=dw_scales,
                zero_points=[0] * 8,
                quantized_dimension=3,
                buffer_bytes=bytes([2] * 72),
            ),
            FlatBufferTensorSpec(
                name="dw_out",
                shape=[1, 8, 8, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="pool_out",
                shape=[1, 4, 4, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="flat_out",
                shape=[1, 128],
                dtype="INT8",
                scales=[0.03],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="fc_w",
                shape=[4, 128],
                dtype="INT8",
                scales=[0.01],
                zero_points=[0],
                buffer_bytes=bytes([1] * 512),
            ),
            FlatBufferTensorSpec(
                name="logits",
                shape=[1, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                version=3,
                builtin_options_type="Conv2DOptions",
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 1,
                    "stride_h": 1,
                    "dilation_w_factor": 1,
                    "dilation_h_factor": 1,
                    "fused_activation_function": "RELU",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="DEPTHWISE_CONV_2D",
                inputs=[3, 4, -1],
                outputs=[5],
                version=3,
                builtin_options_type="DepthwiseConv2DOptions",
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 1,
                    "stride_h": 1,
                    "depth_multiplier": 1,
                    "dilation_w_factor": 1,
                    "dilation_h_factor": 1,
                    "fused_activation_function": "RELU6",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="MAX_POOL_2D",
                inputs=[5],
                outputs=[6],
                version=2,
                builtin_options_type="Pool2DOptions",
                builtin_options={
                    "padding": "VALID",
                    "stride_w": 2,
                    "stride_h": 2,
                    "filter_width": 2,
                    "filter_height": 2,
                    "fused_activation_function": "NONE",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="RESHAPE",
                inputs=[6],
                outputs=[7],
                version=1,
                builtin_options_type="ReshapeOptions",
                builtin_options={"new_shape": [1, 128]},
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[7, 8, -1],
                outputs=[9],
                version=4,
                builtin_options_type="FullyConnectedOptions",
                builtin_options={
                    "fused_activation_function": "NONE",
                    "keep_num_dims": False,
                },
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[9],
        description="cnn_options_and_optional_bias",
    )


def build_custom_and_extended_ops_bytes() -> bytes:
    """Build fixture with extended opcodes (>= 127), BatchMatMulOptions, and CUSTOM ops."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="x", shape=[1, 4, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="h_gelu", shape=[1, 4, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="h_cumsum", shape=[1, 4, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="rhs",
                shape=[1, 4, 8],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * 128),
            ),
            FlatBufferTensorSpec(name="bmm_out", shape=[1, 4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="custom_named_out", shape=[1, 4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="custom_unnamed_out", shape=[1, 4, 4], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="GELU", inputs=[0], outputs=[1], version=2),
            FlatBufferOperatorSpec(opcode_name="CUMSUM", inputs=[1], outputs=[2], version=1),
            FlatBufferOperatorSpec(
                opcode_name="BATCH_MATMUL",
                inputs=[2, 3],
                outputs=[4],
                version=4,
                builtin_options_type="BatchMatMulOptions",
                builtin_options={
                    "adj_x": False,
                    "adj_y": True,
                    "asymmetric_quantize_inputs": True,
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="CUSTOM",
                custom_code="EdgeForgeCustomNorm",
                inputs=[4],
                outputs=[5],
                version=2,
            ),
            FlatBufferOperatorSpec(
                opcode_name="CUSTOM",
                custom_code="",
                inputs=[5],
                outputs=[6],
                version=1,
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[6],
        description="custom_and_extended_ops",
    )


def build_variable_tensor_model_bytes() -> bytes:
    """Build fixture containing a persistent variable tensor (is_variable=True)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="x", shape=[1, 32], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="state",
                shape=[1, 32],
                dtype="FLOAT32",
                is_variable=True,
            ),
            FlatBufferTensorSpec(name="out", shape=[1, 32], dtype="FLOAT32"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
        description="variable_tensor_model",
    )


def build_scalar_and_dynamic_shape_model_bytes() -> bytes:
    """Build fixture combining a dynamic (-1) tensor with a 0-D scalar ([]) tensor."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="dyn_in", shape=[-1, 16], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="scalar_bias", shape=[], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="dyn_out", shape=[-1, 16], dtype="FLOAT32"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0, 1],
        subgraph_outputs=[2],
        description="scalar_and_dynamic_shape",
    )


def build_zero_op_passthrough_bytes() -> bytes:
    """Build valid zero-operator pass-through model fixture."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="pass",
                shape=[1, 24],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[],
        subgraph_inputs=[0],
        subgraph_outputs=[0],
        description="zero_op_passthrough",
    )


def _pack_i32_vector(
    start_fn: Callable[[flatbuffers.Builder, int], int],
    builder: flatbuffers.Builder,
    values: list[int],
) -> int:
    start_fn(builder, len(values))
    for val in reversed(values):
        builder.PrependInt32(int(val))
    return int(builder.EndVector())


def _pack_uoffset_vector(
    start_fn: Callable[[flatbuffers.Builder, int], int],
    builder: flatbuffers.Builder,
    offsets: list[int],
) -> int:
    start_fn(builder, len(offsets))
    for off in reversed(offsets):
        builder.PrependUOffsetTRelative(off)
    return int(builder.EndVector())


def _build_add_subgraph(
    builder: flatbuffers.Builder,
    *,
    subgraph_name: str,
    prefix: str,
    width: int,
    const_buf_idx: int,
) -> int:
    tensor_specs = [
        (f"{prefix}_in", [1, width], 0),
        (f"{prefix}_const", [width], const_buf_idx),
        (f"{prefix}_out", [1, width], 0),
    ]
    t_offsets: list[int] = []
    for name, shape, buf_idx in tensor_specs:
        name_off = int(builder.CreateString(name))
        shape_off = _pack_i32_vector(TensorStartShapeVector, builder, shape)
        QuantizationParametersStartScaleVector(builder, 1)
        builder.PrependFloat32(0.05)
        sc_off = int(builder.EndVector())
        QuantizationParametersStartZeroPointVector(builder, 1)
        builder.PrependInt64(0)
        zp_off = int(builder.EndVector())
        QuantizationParametersStart(builder)
        QuantizationParametersAddScale(builder, sc_off)
        QuantizationParametersAddZeroPoint(builder, zp_off)
        QuantizationParametersAddQuantizedDimension(builder, 0)
        q_off = QuantizationParametersEnd(builder)

        TensorStart(builder)
        TensorAddShape(builder, shape_off)
        TensorAddType(builder, TensorType.INT8)
        TensorAddBuffer(builder, buf_idx)
        TensorAddName(builder, name_off)
        TensorAddQuantization(builder, q_off)
        t_offsets.append(TensorEnd(builder))
    tensors_vec = _pack_uoffset_vector(SubGraphStartTensorsVector, builder, t_offsets)
    in_vec = _pack_i32_vector(SubGraphStartInputsVector, builder, [0])
    out_vec = _pack_i32_vector(SubGraphStartOutputsVector, builder, [2])

    op_in = _pack_i32_vector(OperatorStartInputsVector, builder, [0, 1])
    op_out = _pack_i32_vector(OperatorStartOutputsVector, builder, [2])
    OperatorStart(builder)
    OperatorAddOpcodeIndex(builder, 0)
    OperatorAddInputs(builder, op_in)
    OperatorAddOutputs(builder, op_out)
    op_off = OperatorEnd(builder)
    ops_vec = _pack_uoffset_vector(SubGraphStartOperatorsVector, builder, [op_off])

    sg_name_off = int(builder.CreateString(subgraph_name))
    SubGraphStart(builder)
    SubGraphAddTensors(builder, tensors_vec)
    SubGraphAddInputs(builder, in_vec)
    SubGraphAddOutputs(builder, out_vec)
    SubGraphAddOperators(builder, ops_vec)
    SubGraphAddName(builder, sg_name_off)
    return int(SubGraphEnd(builder))


def build_multi_subgraph_model_bytes() -> bytes:
    """Build a valid 2-subgraph TFLite FlatBuffer fixture testing primary-subgraph boundaries."""
    builder = flatbuffers.Builder(1024)

    OperatorCodeStart(builder)
    OperatorCodeAddDeprecatedBuiltinCode(builder, BuiltinOperator.ADD)
    OperatorCodeAddVersion(builder, 1)
    OperatorCodeAddBuiltinCode(builder, BuiltinOperator.ADD)
    oc_off = OperatorCodeEnd(builder)
    oc_vec = _pack_uoffset_vector(ModelStartOperatorCodesVector, builder, [oc_off])

    buf_offsets: list[int] = []
    for raw in (b"", bytes([1] * 16), bytes([2] * 8)):
        data_off = int(builder.CreateByteVector(raw)) if raw else 0
        BufferStart(builder)
        if data_off:
            BufferAddData(builder, data_off)
        buf_offsets.append(BufferEnd(builder))
    buf_vec = _pack_uoffset_vector(ModelStartBuffersVector, builder, buf_offsets)

    sg0_off = _build_add_subgraph(
        builder,
        subgraph_name="main",
        prefix="main",
        width=16,
        const_buf_idx=1,
    )
    sg1_off = _build_add_subgraph(
        builder,
        subgraph_name="aux_branch",
        prefix="aux",
        width=8,
        const_buf_idx=2,
    )
    ModelStartSubgraphsVector(builder, 2)
    builder.PrependUOffsetTRelative(sg1_off)
    builder.PrependUOffsetTRelative(sg0_off)
    sgs_vec = int(builder.EndVector())

    desc_off = int(builder.CreateString("multi_subgraph_fixture"))
    ModelStart(builder)
    ModelAddVersion(builder, 3)
    ModelAddOperatorCodes(builder, oc_vec)
    ModelAddSubgraphs(builder, sgs_vec)
    ModelAddDescription(builder, desc_off)
    ModelAddBuffers(builder, buf_vec)
    root_off = ModelEnd(builder)
    FinishModelBuffer(builder, root_off)
    return bytes(builder.Output())


def build_sized_target_model_bytes(
    activation_bytes: int,
    weight_bytes: int = 0,
    *,
    persistent_bytes: int = 0,
) -> bytes:
    """Build a sized INT8 TFLite fixture for Flash/SRAM boundary and target divergence tests."""
    if activation_bytes < 1:
        raise ValueError("activation_bytes must be >= 1")
    if weight_bytes < 0:
        raise ValueError("weight_bytes must be >= 0")
    if persistent_bytes < 0:
        raise ValueError("persistent_bytes must be >= 0")

    tensors: list[FlatBufferTensorSpec] = [
        FlatBufferTensorSpec(
            name="t_in",
            shape=[1, activation_bytes],
            dtype="INT8",
            scales=[0.05],
            zero_points=[0],
        ),
        FlatBufferTensorSpec(
            name="t_out",
            shape=[1, activation_bytes],
            dtype="INT8",
            scales=[0.05],
            zero_points=[0],
        ),
    ]
    if weight_bytes > 0:
        tensors.append(
            FlatBufferTensorSpec(
                name="t_const",
                shape=[weight_bytes],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
                buffer_bytes=bytes([1]) * weight_bytes,
            )
        )
        operators = [FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 2], outputs=[1])]
    else:
        operators = [FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1])]

    if persistent_bytes > 0:
        tensors.append(
            FlatBufferTensorSpec(
                name="t_var",
                shape=[persistent_bytes],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
                is_variable=True,
            )
        )

    return build_minimal_tflite_flatbuffer(
        tensors=tensors,
        operators=operators,
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="sized_target_fixture",
    )


def build_cmsis_nn_optimized_int8_bytes() -> bytes:
    """Build symmetric per-channel INT8 CNN exercising CMSIS-NN OPTIMIZED kernels."""
    conv_scales = [0.01 * (i + 1) for i in range(8)]
    conv_bias_scales = [0.0001 * (i + 1) for i in range(8)]
    dw_scales = [0.02 * (i + 1) for i in range(8)]
    dw_bias_scales = [0.0004 * (i + 1) for i in range(8)]
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 8, 8, 3],
                dtype="INT8",
                scales=[1.0 / 128.0],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="conv_w",
                shape=[8, 3, 3, 3],
                dtype="INT8",
                scales=conv_scales,
                zero_points=[0] * 8,
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 216),
            ),
            FlatBufferTensorSpec(
                name="conv_b",
                shape=[8],
                dtype="INT32",
                scales=conv_bias_scales,
                zero_points=[0] * 8,
                buffer_bytes=bytes(32),
            ),
            FlatBufferTensorSpec(
                name="conv_out",
                shape=[1, 8, 8, 8],
                dtype="INT8",
                scales=[0.02],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="dw_w",
                shape=[1, 3, 3, 8],
                dtype="INT8",
                scales=dw_scales,
                zero_points=[0] * 8,
                quantized_dimension=3,
                buffer_bytes=bytes([2] * 72),
            ),
            FlatBufferTensorSpec(
                name="dw_b",
                shape=[8],
                dtype="INT32",
                scales=dw_bias_scales,
                zero_points=[0] * 8,
                buffer_bytes=bytes(32),
            ),
            FlatBufferTensorSpec(
                name="dw_out",
                shape=[1, 8, 8, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="pool_out",
                shape=[1, 1, 1, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="fc_w",
                shape=[4, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[0],
                buffer_bytes=bytes([1] * 32),
            ),
            FlatBufferTensorSpec(
                name="fc_b",
                shape=[4],
                dtype="INT32",
                scales=[0.0009],
                zero_points=[0],
                buffer_bytes=bytes(16),
            ),
            FlatBufferTensorSpec(
                name="logits",
                shape=[1, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 1,
                    "stride_h": 1,
                    "fused_activation_function": "RELU",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="DEPTHWISE_CONV_2D",
                inputs=[3, 4, 5],
                outputs=[6],
                builtin_options_type="DepthwiseConv2DOptions",
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 1,
                    "stride_h": 1,
                    "depth_multiplier": 1,
                    "fused_activation_function": "RELU6",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="AVERAGE_POOL_2D",
                inputs=[6],
                outputs=[7],
                builtin_options_type="Pool2DOptions",
                builtin_options={
                    "padding": "VALID",
                    "stride_w": 8,
                    "stride_h": 8,
                    "filter_width": 8,
                    "filter_height": 8,
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[7, 8, 9],
                outputs=[10],
                builtin_options_type="FullyConnectedOptions",
                builtin_options={"fused_activation_function": "NONE", "keep_num_dims": False},
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[10],
        description="cmsis_nn_optimized_int8",
    )


def build_reference_only_ops_bytes() -> bytes:
    """Build TFLM-supported INT8 fixture whose ops lack CMSIS-NN kernels (REFERENCE)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="x", shape=[1, 4, 4], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="reshaped", shape=[1, 16], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="relued", shape=[1, 16], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="joined", shape=[1, 32], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="RESHAPE",
                inputs=[0],
                outputs=[1],
                builtin_options_type="ReshapeOptions",
                builtin_options={"new_shape": [1, 16]},
            ),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[1], outputs=[2]),
            FlatBufferOperatorSpec(
                opcode_name="CONCATENATION",
                inputs=[2, 1],
                outputs=[3],
                builtin_options_type="ConcatenationOptions",
                builtin_options={"axis": 1, "fused_activation_function": "NONE"},
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="reference_only_ops",
    )


def build_unsupported_builtin_op_bytes() -> bytes:
    """Build fixture containing a builtin operator absent from TFLM (NON_MAX_SUPPRESSION_V4)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="boxes", shape=[4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="scores", shape=[4], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="max_output_size", shape=[], dtype="INT32", buffer_bytes=bytes(4)
            ),
            FlatBufferTensorSpec(
                name="iou_threshold", shape=[], dtype="FLOAT32", buffer_bytes=bytes(4)
            ),
            FlatBufferTensorSpec(
                name="score_threshold", shape=[], dtype="FLOAT32", buffer_bytes=bytes(4)
            ),
            FlatBufferTensorSpec(name="selected_indices", shape=[2], dtype="INT32"),
            FlatBufferTensorSpec(name="selected_scores", shape=[2], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="valid_outputs", shape=[1], dtype="INT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="NON_MAX_SUPPRESSION_V4",
                inputs=[0, 1, 2, 3, 4],
                outputs=[5, 6, 7],
            )
        ],
        subgraph_inputs=[0, 1],
        subgraph_outputs=[5, 6, 7],
        description="unsupported_builtin_nms_v4",
    )


def build_custom_op_bytes() -> bytes:
    """Build fixture containing a CUSTOM operator (EdgeForgeCustomNorm)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in_q", shape=[1, 16], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="out_q", shape=[1, 16], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CUSTOM",
                custom_code="EdgeForgeCustomNorm",
                inputs=[0],
                outputs=[1],
            )
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="custom_op_fixture",
    )


def build_int8_float_leak_bytes() -> bytes:
    """Build INT8 model containing internal DEQUANTIZE -> FLOAT32 SOFTMAX -> QUANTIZE leak."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in_q",
                shape=[1, 4, 4, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="conv_w",
                shape=[4, 3, 3, 3],
                dtype="INT8",
                scales=[0.02] * 4,
                zero_points=[0] * 4,
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 108),
            ),
            FlatBufferTensorSpec(
                name="conv_b",
                shape=[4],
                dtype="INT32",
                scales=[0.001] * 4,
                zero_points=[0] * 4,
                buffer_bytes=bytes(16),
            ),
            FlatBufferTensorSpec(
                name="conv_q",
                shape=[1, 4, 4, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(name="leak_f32_in", shape=[1, 4, 4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="leak_f32_out", shape=[1, 4, 4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="re_q",
                shape=[1, 4, 4, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="out_q",
                shape=[1, 4, 4, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={"padding": "SAME", "stride_w": 1, "stride_h": 1},
            ),
            FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[3], outputs=[4]),
            FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[4], outputs=[5]),
            FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[5], outputs=[6]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[6], outputs=[7]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[7],
        description="int8_float_leak",
    )


def build_tensor_64bit_bytes() -> bytes:
    """Build fixture containing INT64 and FLOAT64 tensors flagged as 64-bit hazards."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="lhs_i64", shape=[1, 8], dtype="INT64"),
            FlatBufferTensorSpec(name="rhs_i64", shape=[8], dtype="INT64", buffer_bytes=bytes(64)),
            FlatBufferTensorSpec(name="out_i64", shape=[1, 8], dtype="INT64"),
            FlatBufferTensorSpec(name="in_f64", shape=[1, 8], dtype="FLOAT64"),
            FlatBufferTensorSpec(name="out_f64", shape=[1, 8], dtype="FLOAT64"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[3], outputs=[4]),
        ],
        subgraph_inputs=[0, 3],
        subgraph_outputs=[2, 4],
        description="tensor_64bit_fixture",
    )


def build_unsupported_dtype_combo_bytes() -> bytes:
    """Build fixture with mismatched INT8/FLOAT32 CONV_2D and unsupported FLOAT16 CONV_2D."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in_q", shape=[1, 4, 4, 3], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="w_f32",
                shape=[4, 3, 3, 3],
                dtype="FLOAT32",
                buffer_bytes=bytes(432),
            ),
            FlatBufferTensorSpec(
                name="out_q", shape=[1, 4, 4, 4], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(name="in_f16", shape=[1, 4, 4, 3], dtype="FLOAT16"),
            FlatBufferTensorSpec(
                name="w_f16",
                shape=[4, 3, 3, 3],
                dtype="FLOAT16",
                buffer_bytes=bytes(216),
            ),
            FlatBufferTensorSpec(name="out_f16", shape=[1, 4, 4, 4], dtype="FLOAT16"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1, -1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[3, 4, -1], outputs=[5]),
        ],
        subgraph_inputs=[0, 3],
        subgraph_outputs=[2, 5],
        description="unsupported_dtype_combo",
    )


def build_dynamic_shape_compat_bytes() -> bytes:
    """Build INT8 CONV_2D fixture with dynamic batch dimension (-1)."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="dyn_in",
                shape=[-1, 8, 8, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="conv_w",
                shape=[4, 3, 3, 3],
                dtype="INT8",
                scales=[0.02] * 4,
                zero_points=[0] * 4,
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 108),
            ),
            FlatBufferTensorSpec(
                name="conv_b",
                shape=[4],
                dtype="INT32",
                scales=[0.001] * 4,
                zero_points=[0] * 4,
                buffer_bytes=bytes(16),
            ),
            FlatBufferTensorSpec(
                name="dyn_out",
                shape=[-1, 8, 8, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={"padding": "SAME", "stride_w": 1, "stride_h": 1},
            )
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="dynamic_shape_compat",
    )


def build_unknown_opcode_bytes() -> bytes:
    """Build synthetic .tflite FlatBuffer with an unmapped extended builtin opcode (9999)."""
    builder = flatbuffers.Builder(1024)

    OperatorCodeStart(builder)
    OperatorCodeAddDeprecatedBuiltinCode(builder, BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES)
    OperatorCodeAddVersion(builder, 1)
    OperatorCodeAddBuiltinCode(builder, 9999)
    oc_off = OperatorCodeEnd(builder)
    oc_vec = _pack_uoffset_vector(ModelStartOperatorCodesVector, builder, [oc_off])

    BufferStart(builder)
    buf0 = BufferEnd(builder)
    buf_vec = _pack_uoffset_vector(ModelStartBuffersVector, builder, [buf0])

    t_offsets: list[int] = []
    for name in ("u_in", "u_out"):
        name_off = int(builder.CreateString(name))
        shape_off = _pack_i32_vector(TensorStartShapeVector, builder, [1, 8])
        QuantizationParametersStartScaleVector(builder, 1)
        builder.PrependFloat32(0.05)
        sc_off = int(builder.EndVector())
        QuantizationParametersStartZeroPointVector(builder, 1)
        builder.PrependInt64(0)
        zp_off = int(builder.EndVector())
        QuantizationParametersStart(builder)
        QuantizationParametersAddScale(builder, sc_off)
        QuantizationParametersAddZeroPoint(builder, zp_off)
        QuantizationParametersAddQuantizedDimension(builder, 0)
        q_off = QuantizationParametersEnd(builder)

        TensorStart(builder)
        TensorAddShape(builder, shape_off)
        TensorAddType(builder, TensorType.INT8)
        TensorAddBuffer(builder, 0)
        TensorAddName(builder, name_off)
        TensorAddQuantization(builder, q_off)
        t_offsets.append(TensorEnd(builder))
    t_vec = _pack_uoffset_vector(SubGraphStartTensorsVector, builder, t_offsets)
    sg_in = _pack_i32_vector(SubGraphStartInputsVector, builder, [0])
    sg_out = _pack_i32_vector(SubGraphStartOutputsVector, builder, [1])

    op_in = _pack_i32_vector(OperatorStartInputsVector, builder, [0])
    op_out = _pack_i32_vector(OperatorStartOutputsVector, builder, [1])
    OperatorStart(builder)
    OperatorAddOpcodeIndex(builder, 0)
    OperatorAddInputs(builder, op_in)
    OperatorAddOutputs(builder, op_out)
    op_off = OperatorEnd(builder)
    ops_vec = _pack_uoffset_vector(SubGraphStartOperatorsVector, builder, [op_off])

    sg_name = int(builder.CreateString("main"))
    SubGraphStart(builder)
    SubGraphAddTensors(builder, t_vec)
    SubGraphAddInputs(builder, sg_in)
    SubGraphAddOutputs(builder, sg_out)
    SubGraphAddOperators(builder, ops_vec)
    SubGraphAddName(builder, sg_name)
    sg_off = SubGraphEnd(builder)
    sgs_vec = _pack_uoffset_vector(ModelStartSubgraphsVector, builder, [sg_off])

    desc_off = int(builder.CreateString("unknown_opcode_9999"))
    ModelStart(builder)
    ModelAddVersion(builder, 3)
    ModelAddOperatorCodes(builder, oc_vec)
    ModelAddSubgraphs(builder, sgs_vec)
    ModelAddDescription(builder, desc_off)
    ModelAddBuffers(builder, buf_vec)
    root_off = ModelEnd(builder)
    FinishModelBuffer(builder, root_off)
    return bytes(builder.Output())
