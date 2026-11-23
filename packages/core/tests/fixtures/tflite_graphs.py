"""Synthetic .tflite FlatBuffer fixture builders for static parsing and arena tests."""

from __future__ import annotations

from pathlib import Path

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
