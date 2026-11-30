"""Static TFLite v3 FlatBuffer parser, fixture builder, and quantization verifier (zero TF)."""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import flatbuffers
from flatbuffers import number_types, table
from pydantic import BaseModel, ConfigDict, Field, model_validator

from edgeforge_core._tflite_schema import (
    BUILTIN_OPERATOR_CC_TO_NAME,
    BUILTIN_OPERATOR_NAME_TO_CC,
    TENSOR_TYPE_CC_TO_NAME,
    TENSOR_TYPE_NAME_TO_CC,
    TFLITE_FILE_IDENTIFIER,
    ActivationFunctionType,
    BatchMatMulOptions,
    BatchMatMulOptionsAddAdjX,
    BatchMatMulOptionsAddAdjY,
    BatchMatMulOptionsAddAsymmetricQuantizeInputs,
    BatchMatMulOptionsEnd,
    BatchMatMulOptionsStart,
    BufferAddData,
    BufferEnd,
    BufferStart,
    BuiltinOperator,
    BuiltinOptions,
    ConcatenationOptions,
    ConcatenationOptionsAddAxis,
    ConcatenationOptionsAddFusedActivationFunction,
    ConcatenationOptionsEnd,
    ConcatenationOptionsStart,
    Conv2DOptions,
    Conv2DOptionsAddDilationHFactor,
    Conv2DOptionsAddDilationWFactor,
    Conv2DOptionsAddFusedActivationFunction,
    Conv2DOptionsAddPadding,
    Conv2DOptionsAddQuantizedBiasType,
    Conv2DOptionsAddStrideH,
    Conv2DOptionsAddStrideW,
    Conv2DOptionsEnd,
    Conv2DOptionsStart,
    DepthwiseConv2DOptions,
    DepthwiseConv2DOptionsAddDepthMultiplier,
    DepthwiseConv2DOptionsAddDilationHFactor,
    DepthwiseConv2DOptionsAddDilationWFactor,
    DepthwiseConv2DOptionsAddFusedActivationFunction,
    DepthwiseConv2DOptionsAddPadding,
    DepthwiseConv2DOptionsAddStrideH,
    DepthwiseConv2DOptionsAddStrideW,
    DepthwiseConv2DOptionsEnd,
    DepthwiseConv2DOptionsStart,
    FinishModelBuffer,
    FullyConnectedOptions,
    FullyConnectedOptionsAddAsymmetricQuantizeInputs,
    FullyConnectedOptionsAddFusedActivationFunction,
    FullyConnectedOptionsAddKeepNumDims,
    FullyConnectedOptionsAddQuantizedBiasType,
    FullyConnectedOptionsAddWeightsFormat,
    FullyConnectedOptionsEnd,
    FullyConnectedOptionsStart,
    Model,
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
    OperatorAddBuiltinOptions,
    OperatorAddBuiltinOptionsType,
    OperatorAddInputs,
    OperatorAddOpcodeIndex,
    OperatorAddOutputs,
    OperatorCodeAddBuiltinCode,
    OperatorCodeAddCustomCode,
    OperatorCodeAddDeprecatedBuiltinCode,
    OperatorCodeAddVersion,
    OperatorCodeEnd,
    OperatorCodeStart,
    OperatorEnd,
    OperatorStart,
    OperatorStartInputsVector,
    OperatorStartOutputsVector,
    Padding,
    Pool2DOptions,
    Pool2DOptionsAddFilterHeight,
    Pool2DOptionsAddFilterWidth,
    Pool2DOptionsAddFusedActivationFunction,
    Pool2DOptionsAddPadding,
    Pool2DOptionsAddStrideH,
    Pool2DOptionsAddStrideW,
    Pool2DOptionsEnd,
    Pool2DOptionsStart,
    QuantizationParametersAddQuantizedDimension,
    QuantizationParametersAddScale,
    QuantizationParametersAddZeroPoint,
    QuantizationParametersEnd,
    QuantizationParametersStart,
    QuantizationParametersStartScaleVector,
    QuantizationParametersStartZeroPointVector,
    ReshapeOptions,
    ReshapeOptionsAddNewShape,
    ReshapeOptionsEnd,
    ReshapeOptionsStart,
    ReshapeOptionsStartNewShapeVector,
    SubGraph,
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
    Tensor,
    TensorAddBuffer,
    TensorAddIsVariable,
    TensorAddName,
    TensorAddQuantization,
    TensorAddShape,
    TensorAddShapeSignature,
    TensorAddType,
    TensorEnd,
    TensorStart,
    TensorStartShapeSignatureVector,
    TensorStartShapeVector,
    TransposeConvOptions,
    TransposeConvOptionsAddFusedActivationFunction,
    TransposeConvOptionsAddPadding,
    TransposeConvOptionsAddQuantizedBiasType,
    TransposeConvOptionsAddStrideH,
    TransposeConvOptionsAddStrideW,
    TransposeConvOptionsEnd,
    TransposeConvOptionsStart,
    tensor_type_name,
)
from edgeforge_core.provenance import (
    IoType,
    LeakPolicy,
    QuantizationCheckReport,
    QuantizeMode,
)

TFLITE_MAGIC = TFLITE_FILE_IDENTIFIER

TENSOR_TYPE_NAMES: dict[int, str] = dict(TENSOR_TYPE_CC_TO_NAME)
TENSOR_NAME_TO_CODE: dict[str, int] = dict(TENSOR_TYPE_NAME_TO_CC)

TENSOR_DTYPE_BYTE_WIDTHS: dict[str, int] = {
    "FLOAT32": 4,
    "FLOAT16": 2,
    "INT32": 4,
    "UINT8": 1,
    "INT64": 8,
    "STRING": 0,
    "BOOL": 1,
    "INT16": 2,
    "COMPLEX64": 8,
    "INT8": 1,
    "FLOAT64": 8,
    "COMPLEX128": 16,
    "UINT64": 8,
    "RESOURCE": 4,
    "VARIANT": 0,
    "UINT32": 4,
    "UINT16": 2,
    "BFLOAT16": 2,
}

FLOAT_TENSOR_TYPES: frozenset[str] = frozenset({"FLOAT32", "FLOAT16", "FLOAT64", "BFLOAT16"})
QUANTIZED_INTEGER_TYPES: frozenset[str] = frozenset({"INT8", "UINT8", "INT16"})

BUILTIN_OPERATOR_NAMES: dict[int, str] = dict(BUILTIN_OPERATOR_CC_TO_NAME)
BUILTIN_NAME_TO_CODE: dict[str, int] = dict(BUILTIN_OPERATOR_NAME_TO_CC)

_PADDING_CC_TO_NAME: dict[int, str] = {
    Padding.SAME: "SAME",
    Padding.VALID: "VALID",
}
_PADDING_NAME_TO_CC: dict[str, int] = {v: k for k, v in _PADDING_CC_TO_NAME.items()}

_ACTIVATION_CC_TO_NAME: dict[int, str] = {
    ActivationFunctionType.NONE: "NONE",
    ActivationFunctionType.RELU: "RELU",
    ActivationFunctionType.RELU_N1_TO_1: "RELU_N1_TO_1",
    ActivationFunctionType.RELU6: "RELU6",
    ActivationFunctionType.TANH: "TANH",
    ActivationFunctionType.SIGN_BIT: "SIGN_BIT",
}
_ACTIVATION_NAME_TO_CC: dict[str, int] = {v: k for k, v in _ACTIVATION_CC_TO_NAME.items()}

_BUILTIN_OPTIONS_CC_TO_NAME: dict[int, str] = {
    value: name
    for name, value in vars(BuiltinOptions).items()
    if isinstance(value, int) and not name.startswith("_")
}

_OPCODE_TO_DEFAULT_OPTION_TYPE: dict[str, str] = {
    "CONV_2D": "Conv2DOptions",
    "DEPTHWISE_CONV_2D": "DepthwiseConv2DOptions",
    "AVERAGE_POOL_2D": "Pool2DOptions",
    "MAX_POOL_2D": "Pool2DOptions",
    "L2_POOL_2D": "Pool2DOptions",
    "FULLY_CONNECTED": "FullyConnectedOptions",
    "CONCATENATION": "ConcatenationOptions",
    "RESHAPE": "ReshapeOptions",
    "TRANSPOSE_CONV": "TransposeConvOptions",
    "BATCH_MATMUL": "BatchMatMulOptions",
}


def dtype_byte_width(dtype: str) -> int:
    """Return byte width per scalar element for unpacked TFLite dtypes (0 if non-fixed)."""
    return TENSOR_DTYPE_BYTE_WIDTHS.get(dtype.upper(), 0)


def compute_tensor_element_count(shape: list[int]) -> int:
    """Compute element count for a tensor shape (0-D scalar [] -> 1; dims <= 0 clamp to 1)."""
    if not shape:
        return 1
    total = 1
    for dim in shape:
        total *= dim if dim > 0 else 1
    return total


def compute_tensor_byte_size(dtype: str, element_count: int) -> int:
    """Compute statically allocatable tensor byte size handling INT4 sub-byte packing."""
    if element_count <= 0:
        return 0
    upper = dtype.upper()
    if upper == "INT4":
        return (element_count + 1) // 2
    return element_count * dtype_byte_width(upper)


class FlatBufferQuantParams(BaseModel):
    """Quantization parameters decoded directly from a TFLite Tensor table."""

    model_config = ConfigDict(extra="forbid")

    scales: list[float]
    zero_points: list[int]
    quantized_dimension: int = 0
    per_channel: bool = False

    @model_validator(mode="after")
    def _sync_per_channel(self) -> FlatBufferQuantParams:
        if len(self.scales) > 1 or len(self.zero_points) > 1:
            self.per_channel = True
        return self


class FlatBufferTensorInfo(BaseModel):
    """Tensor metadata decoded directly from a TFLite SubGraph table."""

    model_config = ConfigDict(extra="forbid")

    index: int
    name: str
    shape: list[int]
    dtype: str
    buffer_index: int
    buffer_size_bytes: int
    quantization: FlatBufferQuantParams | None = None
    is_variable: bool = False
    is_constant: bool = False
    has_dynamic_shape: bool = False
    element_count: int = 0
    byte_size: int = 0


class FlatBufferOperatorInfo(BaseModel):
    """Operator metadata decoded directly from a TFLite SubGraph table."""

    model_config = ConfigDict(extra="forbid")

    index: int
    opcode_name: str
    is_custom: bool
    input_indices: list[int]
    output_indices: list[int]
    input_dtypes: list[str]
    output_dtypes: list[str]
    has_float_tensor: bool
    builtin_code: str = ""
    version: int = 1
    custom_op_name: str | None = None
    raw_input_indices: list[int] = Field(default_factory=list)
    builtin_options: dict[str, Any] = Field(default_factory=dict)


class TfliteModelInspection(BaseModel):
    """Complete TensorFlow-free static inspection result for a .tflite FlatBuffer binary."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    subgraph_count: int
    inputs: list[FlatBufferTensorInfo]
    outputs: list[FlatBufferTensorInfo]
    tensors: list[FlatBufferTensorInfo]
    operators: list[FlatBufferOperatorInfo]
    float_operator_names: list[str]
    internal_float_operator_names: list[str]
    flex_operator_names: list[str] = Field(default_factory=list)
    has_fp16_weights: bool
    has_quantized_weights: bool
    file_size_bytes: int = 0
    model_sha256: str = ""
    subgraph_input_indices: list[int] = Field(default_factory=list)
    subgraph_output_indices: list[int] = Field(default_factory=list)
    primary_subgraph_tensors: list[FlatBufferTensorInfo] = Field(default_factory=list)
    primary_subgraph_operators: list[FlatBufferOperatorInfo] = Field(default_factory=list)
    total_buffer_bytes: int = 0
    parameter_count: int = 0


# ---------------------------------------------------------------------------
# Bounds-checked FlatBuffers verification helpers (protecting untrusted binary reads)
# ---------------------------------------------------------------------------


def _check_table_bounds(tab: table.Table, buf_len: int, label: str) -> None:
    """Validate FlatBuffer table vtable pointer, object size, and every non-zero field slot."""
    pos = int(tab.Pos)
    if pos < 4 or pos + 4 > buf_len:
        raise ValueError(f"Corrupted TFLite FlatBuffer: {label} table position {pos} out of bounds")
    soffset = int(tab.Get(number_types.SOffsetTFlags, pos))
    vtable_pos = pos - soffset
    if vtable_pos < 0 or vtable_pos + 4 > buf_len:
        raise ValueError(
            f"Corrupted TFLite FlatBuffer: {label} vtable position {vtable_pos} out of bounds"
        )
    vtable_len = int(tab.Get(number_types.VOffsetTFlags, vtable_pos))
    obj_len = int(tab.Get(number_types.VOffsetTFlags, vtable_pos + 2))
    if vtable_len < 4 or vtable_len % 2 != 0 or vtable_pos + vtable_len > buf_len:
        raise ValueError(
            f"Corrupted TFLite FlatBuffer: {label} vtable size {vtable_len} out of bounds"
        )
    if obj_len < 4 or pos + obj_len > buf_len:
        raise ValueError(
            f"Corrupted TFLite FlatBuffer: {label} object size {obj_len} out of bounds"
        )
    for slot_off in range(4, vtable_len, 2):
        field_rel = int(tab.Get(number_types.VOffsetTFlags, vtable_pos + slot_off))
        if field_rel != 0 and (field_rel < 4 or field_rel >= obj_len or pos + field_rel >= buf_len):
            raise ValueError(
                f"Corrupted TFLite FlatBuffer: {label} field offset {field_rel} out of bounds"
            )


def _check_vector_bounds(
    tab: table.Table,
    vtable_offset: int,
    elem_size: int,
    buf_len: int,
    label: str,
) -> int | None:
    """Validate FlatBuffer vector/string header and byte span, returning element count or None."""
    field_rel = int(tab.Offset(vtable_offset))
    if field_rel == 0:
        return None
    pos = int(tab.Pos)
    slot_pos = pos + field_rel
    if slot_pos + 4 > buf_len:
        raise ValueError(f"Corrupted TFLite FlatBuffer: {label} vector offset truncated")
    rel_uoff = int(tab.Get(number_types.UOffsetTFlags, slot_pos))
    vec_pos = slot_pos + rel_uoff
    if vec_pos < 0 or vec_pos + 4 > buf_len:
        raise ValueError(f"Corrupted TFLite FlatBuffer: {label} vector header out of bounds")
    count = int(tab.Get(number_types.Uint32Flags, vec_pos))
    payload_start = vec_pos + 4
    step = max(1, elem_size)
    if count > (buf_len - payload_start) // step:
        raise ValueError(
            f"Corrupted TFLite FlatBuffer: {label} vector count {count} exceeds file bounds"
        )
    return count


def _check_indirect_table_field(
    tab: table.Table,
    vtable_offset: int,
    buf_len: int,
    label: str,
) -> bool:
    """Validate an optional indirect table/union uoffset slot before resolving the child table."""
    field_rel = int(tab.Offset(vtable_offset))
    if field_rel == 0:
        return False
    pos = int(tab.Pos)
    slot_pos = pos + field_rel
    if slot_pos + 4 > buf_len:
        raise ValueError(f"Corrupted TFLite FlatBuffer: {label} offset truncated")
    rel_uoff = int(tab.Get(number_types.UOffsetTFlags, slot_pos))
    target = slot_pos + rel_uoff
    if target < 4 or target + 4 > buf_len:
        raise ValueError(f"Corrupted TFLite FlatBuffer: {label} target {target} out of bounds")
    return True


def _decode_string(
    tab: table.Table,
    vtable_offset: int,
    getter: Callable[[], bytes | None],
    buf_len: int,
    label: str,
    default: str = "",
) -> str:
    """Safely validate string bounds and decode UTF-8 text."""
    str_len = _check_vector_bounds(tab, vtable_offset, 1, buf_len, label)
    if str_len is None:
        return default
    raw = getter()
    if raw is None:
        return default
    return raw.decode("utf-8", errors="replace")


def _decode_builtin_options(
    opt_type: int,
    opt_tab: table.Table | None,
    buf_len: int,
    op_idx: int,
) -> dict[str, Any]:
    """Decode supported TFLite BuiltinOptions union tables into plain dictionaries."""
    if opt_type == BuiltinOptions.NONE or opt_tab is None:
        return {}

    _check_table_bounds(opt_tab, buf_len, f"Operator[{op_idx}].BuiltinOptions")

    if opt_type == BuiltinOptions.Conv2DOptions:
        conv_opt = Conv2DOptions()
        conv_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_c = conv_opt.FusedActivationFunction()
        pad_c = conv_opt.Padding()
        return {
            "options_type": "Conv2DOptions",
            "padding": _PADDING_CC_TO_NAME.get(pad_c, str(pad_c)),
            "stride_w": conv_opt.StrideW(),
            "stride_h": conv_opt.StrideH(),
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_c, str(act_c)),
            "dilation_w_factor": conv_opt.DilationWFactor(),
            "dilation_h_factor": conv_opt.DilationHFactor(),
            "quantized_bias_type": tensor_type_name(conv_opt.QuantizedBiasType()),
        }

    if opt_type == BuiltinOptions.DepthwiseConv2DOptions:
        dw_opt = DepthwiseConv2DOptions()
        dw_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_dw = dw_opt.FusedActivationFunction()
        pad_dw = dw_opt.Padding()
        return {
            "options_type": "DepthwiseConv2DOptions",
            "padding": _PADDING_CC_TO_NAME.get(pad_dw, str(pad_dw)),
            "stride_w": dw_opt.StrideW(),
            "stride_h": dw_opt.StrideH(),
            "depth_multiplier": dw_opt.DepthMultiplier(),
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_dw, str(act_dw)),
            "dilation_w_factor": dw_opt.DilationWFactor(),
            "dilation_h_factor": dw_opt.DilationHFactor(),
        }

    if opt_type == BuiltinOptions.Pool2DOptions:
        pool_opt = Pool2DOptions()
        pool_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_p = pool_opt.FusedActivationFunction()
        pad_p = pool_opt.Padding()
        return {
            "options_type": "Pool2DOptions",
            "padding": _PADDING_CC_TO_NAME.get(pad_p, str(pad_p)),
            "stride_w": pool_opt.StrideW(),
            "stride_h": pool_opt.StrideH(),
            "filter_width": pool_opt.FilterWidth(),
            "filter_height": pool_opt.FilterHeight(),
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_p, str(act_p)),
        }

    if opt_type == BuiltinOptions.FullyConnectedOptions:
        fc_opt = FullyConnectedOptions()
        fc_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_fc = fc_opt.FusedActivationFunction()
        return {
            "options_type": "FullyConnectedOptions",
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_fc, str(act_fc)),
            "weights_format": fc_opt.WeightsFormat(),
            "keep_num_dims": fc_opt.KeepNumDims(),
            "asymmetric_quantize_inputs": fc_opt.AsymmetricQuantizeInputs(),
            "quantized_bias_type": tensor_type_name(fc_opt.QuantizedBiasType()),
        }

    if opt_type == BuiltinOptions.ConcatenationOptions:
        cat_opt = ConcatenationOptions()
        cat_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_cat = cat_opt.FusedActivationFunction()
        return {
            "options_type": "ConcatenationOptions",
            "axis": cat_opt.Axis(),
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_cat, str(act_cat)),
        }

    if opt_type == BuiltinOptions.ReshapeOptions:
        r_opt = ReshapeOptions()
        r_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        _check_vector_bounds(r_opt._tab, 4, 4, buf_len, f"Operator[{op_idx}].Reshape.NewShape")
        new_shape = [r_opt.NewShape(i) for i in range(r_opt.NewShapeLength())]
        return {
            "options_type": "ReshapeOptions",
            "new_shape": new_shape,
        }

    if opt_type == BuiltinOptions.TransposeConvOptions:
        tc_opt = TransposeConvOptions()
        tc_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        act_tc = tc_opt.FusedActivationFunction()
        pad_tc = tc_opt.Padding()
        return {
            "options_type": "TransposeConvOptions",
            "padding": _PADDING_CC_TO_NAME.get(pad_tc, str(pad_tc)),
            "stride_w": tc_opt.StrideW(),
            "stride_h": tc_opt.StrideH(),
            "fused_activation_function": _ACTIVATION_CC_TO_NAME.get(act_tc, str(act_tc)),
            "quantized_bias_type": tensor_type_name(tc_opt.QuantizedBiasType()),
        }

    if opt_type == BuiltinOptions.BatchMatMulOptions:
        bmm_opt = BatchMatMulOptions()
        bmm_opt.Init(opt_tab.Bytes, opt_tab.Pos)
        return {
            "options_type": "BatchMatMulOptions",
            "adj_x": bmm_opt.AdjX(),
            "adj_y": bmm_opt.AdjY(),
            "asymmetric_quantize_inputs": bmm_opt.AsymmetricQuantizeInputs(),
        }

    return {"options_type": _BUILTIN_OPTIONS_CC_TO_NAME.get(opt_type, f"OPTIONS_{opt_type}")}


def _decode_quant_params(
    t: Tensor,
    buf_len: int,
    label: str,
) -> FlatBufferQuantParams | None:
    if not _check_indirect_table_field(t._tab, 12, buf_len, f"{label}.Quantization"):
        return None
    q = t.Quantization()
    if q is None:
        return None
    _check_table_bounds(q._tab, buf_len, f"{label}.Quantization")
    _check_vector_bounds(q._tab, 8, 4, buf_len, f"{label}.Quantization.Scale")
    _check_vector_bounds(q._tab, 10, 8, buf_len, f"{label}.Quantization.ZeroPoint")
    scales = [q.Scale(i) for i in range(q.ScaleLength())]
    zero_points = [q.ZeroPoint(i) for i in range(q.ZeroPointLength())]
    if not scales and not zero_points:
        return None
    return FlatBufferQuantParams(
        scales=scales,
        zero_points=zero_points,
        quantized_dimension=q.QuantizedDimension(),
        per_channel=len(scales) > 1 or len(zero_points) > 1,
    )


def _decode_subgraph_tensors(
    sg: SubGraph,
    sg_idx: int,
    buffer_sizes: list[int],
    buf_len: int,
) -> tuple[list[FlatBufferTensorInfo], bool, bool]:
    _check_vector_bounds(sg._tab, 4, 4, buf_len, f"SubGraph[{sg_idx}].Tensors")
    sg_tensors: list[FlatBufferTensorInfo] = []
    has_fp16 = False
    has_quant = False

    for t_idx in range(sg.TensorsLength()):
        t = sg.Tensors(t_idx)
        if t is None:
            raise ValueError(f"Corrupted TFLite FlatBuffer: missing SubGraph[{sg_idx}] tensor")
        t_label = f"SubGraph[{sg_idx}].Tensor[{t_idx}]"
        _check_table_bounds(t._tab, buf_len, t_label)
        _check_vector_bounds(t._tab, 4, 4, buf_len, f"{t_label}.Shape")
        _check_vector_bounds(t._tab, 18, 4, buf_len, f"{t_label}.ShapeSignature")

        shape = [t.Shape(i) for i in range(t.ShapeLength())]
        shape_sig = [t.ShapeSignature(i) for i in range(t.ShapeSignatureLength())]
        dtype_name = tensor_type_name(t.Type())
        buf_idx = t.Buffer()
        if buffer_sizes and buf_idx >= len(buffer_sizes):
            raise ValueError(
                f"Corrupted TFLite FlatBuffer: {t_label} buffer index {buf_idx} out of range"
            )
        t_buf_len = buffer_sizes[buf_idx] if buf_idx < len(buffer_sizes) else 0
        name = _decode_string(
            t._tab,
            10,
            t.Name,
            buf_len,
            f"{t_label}.Name",
            default=f"tensor_{t_idx}",
        )
        q_params = _decode_quant_params(t, buf_len, t_label)
        is_var = t.IsVariable()
        is_const = t_buf_len > 0
        has_dyn = any(d <= 0 for d in shape) or any(d <= 0 for d in shape_sig)
        elem_count = compute_tensor_element_count(shape)
        byte_sz = compute_tensor_byte_size(dtype_name, elem_count)

        sg_tensors.append(
            FlatBufferTensorInfo(
                index=t_idx,
                name=name,
                shape=shape,
                dtype=dtype_name,
                buffer_index=buf_idx,
                buffer_size_bytes=t_buf_len,
                quantization=q_params,
                is_variable=is_var,
                is_constant=is_const,
                has_dynamic_shape=has_dyn,
                element_count=elem_count,
                byte_size=byte_sz,
            )
        )
        if is_const and dtype_name == "FLOAT16":
            has_fp16 = True
        if is_const and dtype_name in QUANTIZED_INTEGER_TYPES:
            has_quant = True

    return sg_tensors, has_fp16, has_quant


def _inspect_tflite_bytes_impl(data: bytes) -> TfliteModelInspection:
    buf_len = len(data)
    if buf_len < 12 or data[4:8] != TFLITE_MAGIC or not Model.ModelBufferHasIdentifier(data, 0):
        raise ValueError("Invalid TFLite binary: missing 'TFL3' FlatBuffer file identifier.")

    root_pos = int(struct.unpack_from("<I", data, 0)[0])
    if root_pos < 8 or root_pos > buf_len - 4:
        raise ValueError(f"Corrupted TFLite FlatBuffer: root offset {root_pos} out of bounds.")

    model = Model.GetRootAs(data, 0)
    _check_table_bounds(model._tab, buf_len, "Model")
    _decode_string(model._tab, 10, model.Description, buf_len, "Model.Description", default="")

    schema_version = model.Version()

    # Decode OperatorCode entries: (opcode_name, is_custom, builtin_code, version, custom_op_name)
    _check_vector_bounds(model._tab, 6, 4, buf_len, "Model.OperatorCodes")
    opcodes: list[tuple[str, bool, str, int, str | None]] = []
    for oc_idx in range(model.OperatorCodesLength()):
        oc = model.OperatorCodes(oc_idx)
        if oc is None:
            raise ValueError(f"Corrupted TFLite FlatBuffer: missing OperatorCode[{oc_idx}]")
        _check_table_bounds(oc._tab, buf_len, f"OperatorCode[{oc_idx}]")
        dep_code = oc.DeprecatedBuiltinCode()
        ext_code = oc.BuiltinCode()
        eff_code = ext_code if (dep_code == 127 or ext_code > 0) else (dep_code & 0xFF)
        op_version = max(1, oc.Version())
        custom_code = _decode_string(
            oc._tab, 6, oc.CustomCode, buf_len, f"OperatorCode[{oc_idx}].CustomCode", default=""
        )
        if eff_code == BuiltinOperator.CUSTOM:
            legacy_name = f"CUSTOM:{custom_code}" if custom_code else "CUSTOM"
            opcodes.append((legacy_name, True, "CUSTOM", op_version, custom_code))
        else:
            canonical = BUILTIN_OPERATOR_CC_TO_NAME.get(eff_code, f"BUILTIN_{eff_code}")
            opcodes.append((canonical, False, canonical, op_version, None))

    # Decode Buffer lengths
    _check_vector_bounds(model._tab, 12, 4, buf_len, "Model.Buffers")
    buffer_sizes: list[int] = []
    for b_idx in range(model.BuffersLength()):
        buf_entry = model.Buffers(b_idx)
        if buf_entry is None:
            raise ValueError(f"Corrupted TFLite FlatBuffer: missing Buffer[{b_idx}]")
        _check_table_bounds(buf_entry._tab, buf_len, f"Buffer[{b_idx}]")
        data_len = _check_vector_bounds(buf_entry._tab, 4, 1, buf_len, f"Buffer[{b_idx}].Data")
        if data_len is not None and data_len > 0:
            buffer_sizes.append(data_len)
        else:
            ext_size = buf_entry.Size()
            buffer_sizes.append(ext_size if ext_size > 0 else 0)

    total_buffer_bytes = sum(buffer_sizes)

    # Decode SubGraphs (primary subgraph is index 0)
    _check_vector_bounds(model._tab, 8, 4, buf_len, "Model.Subgraphs")
    sg_count = model.SubgraphsLength()
    if sg_count <= 0:
        raise ValueError("Invalid TFLite FlatBuffer: model contains zero subgraphs.")

    all_inputs: list[FlatBufferTensorInfo] = []
    all_outputs: list[FlatBufferTensorInfo] = []
    all_tensors: list[FlatBufferTensorInfo] = []
    all_operators: list[FlatBufferOperatorInfo] = []
    primary_tensors: list[FlatBufferTensorInfo] = []
    primary_operators: list[FlatBufferOperatorInfo] = []
    primary_in_indices: list[int] = []
    primary_out_indices: list[int] = []
    float_op_set: set[str] = set()
    internal_float_op_set: set[str] = set()
    flex_op_set: set[str] = set()
    has_fp16_weights = False
    has_quantized_weights = False

    for sg_idx in range(sg_count):
        sg = model.Subgraphs(sg_idx)
        if sg is None:
            raise ValueError(f"Corrupted TFLite FlatBuffer: missing SubGraph[{sg_idx}]")
        _check_table_bounds(sg._tab, buf_len, f"SubGraph[{sg_idx}]")
        _decode_string(sg._tab, 12, sg.Name, buf_len, f"SubGraph[{sg_idx}].Name", default="")

        sg_tensors, sg_has_fp16, sg_has_quant = _decode_subgraph_tensors(
            sg, sg_idx, buffer_sizes, buf_len
        )
        has_fp16_weights = has_fp16_weights or sg_has_fp16
        has_quantized_weights = has_quantized_weights or sg_has_quant

        _check_vector_bounds(sg._tab, 6, 4, buf_len, f"SubGraph[{sg_idx}].Inputs")
        _check_vector_bounds(sg._tab, 8, 4, buf_len, f"SubGraph[{sg_idx}].Outputs")
        sg_input_indices = [sg.Inputs(i) for i in range(sg.InputsLength())]
        sg_output_indices = [sg.Outputs(i) for i in range(sg.OutputsLength())]
        for idx in sg_input_indices:
            if idx < 0 or idx >= len(sg_tensors):
                raise ValueError(
                    f"Corrupted TFLite FlatBuffer: SubGraph[{sg_idx}] input index {idx} invalid"
                )
        for idx in sg_output_indices:
            if idx < 0 or idx >= len(sg_tensors):
                raise ValueError(
                    f"Corrupted TFLite FlatBuffer: SubGraph[{sg_idx}] output index {idx} invalid"
                )

        sg_input_set = set(sg_input_indices)
        sg_output_set = set(sg_output_indices)

        _check_vector_bounds(sg._tab, 10, 4, buf_len, f"SubGraph[{sg_idx}].Operators")
        sg_operators: list[FlatBufferOperatorInfo] = []
        for op_idx in range(sg.OperatorsLength()):
            op = sg.Operators(op_idx)
            if op is None:
                raise ValueError(
                    f"Corrupted TFLite FlatBuffer: missing SubGraph[{sg_idx}].Operator[{op_idx}]"
                )
            op_label = f"SubGraph[{sg_idx}].Operator[{op_idx}]"
            _check_table_bounds(op._tab, buf_len, op_label)

            oc_idx = op.OpcodeIndex()
            if opcodes and oc_idx >= len(opcodes):
                raise ValueError(
                    f"Corrupted TFLite FlatBuffer: {op_label} opcode_index {oc_idx} out of range"
                )
            opcode_name, is_custom, builtin_code, op_version, custom_op_name = (
                opcodes[oc_idx]
                if oc_idx < len(opcodes)
                else (f"OPCODE_{oc_idx}", False, f"OPCODE_{oc_idx}", 1, None)
            )

            _check_vector_bounds(op._tab, 6, 4, buf_len, f"{op_label}.Inputs")
            _check_vector_bounds(op._tab, 8, 4, buf_len, f"{op_label}.Outputs")
            raw_inputs = [op.Inputs(i) for i in range(op.InputsLength())]
            raw_outputs = [op.Outputs(i) for i in range(op.OutputsLength())]
            for idx in raw_inputs:
                if idx != -1 and (idx < 0 or idx >= len(sg_tensors)):
                    raise ValueError(
                        f"Corrupted TFLite FlatBuffer: {op_label} input tensor {idx} out of range"
                    )
            for idx in raw_outputs:
                if idx != -1 and (idx < 0 or idx >= len(sg_tensors)):
                    raise ValueError(
                        f"Corrupted TFLite FlatBuffer: {op_label} output tensor {idx} out of range"
                    )

            in_indices = [i for i in raw_inputs if i >= 0]
            out_indices = [i for i in raw_outputs if i >= 0]
            in_dtypes = [sg_tensors[i].dtype for i in in_indices]
            out_dtypes = [sg_tensors[i].dtype for i in out_indices]

            opt_tab: table.Table | None = None
            if _check_indirect_table_field(op._tab, 12, buf_len, f"{op_label}.BuiltinOptions"):
                opt_tab = op.BuiltinOptions()
            decoded_opts = _decode_builtin_options(
                op.BuiltinOptionsType(), opt_tab, buf_len, op_idx
            )

            float_in_indices = [i for i in in_indices if sg_tensors[i].dtype in FLOAT_TENSOR_TYPES]
            float_out_indices = [
                i for i in out_indices if sg_tensors[i].dtype in FLOAT_TENSOR_TYPES
            ]
            has_float = bool(float_in_indices or float_out_indices)
            op_info = FlatBufferOperatorInfo(
                index=op_idx,
                opcode_name=opcode_name,
                is_custom=is_custom,
                input_indices=in_indices,
                output_indices=out_indices,
                input_dtypes=in_dtypes,
                output_dtypes=out_dtypes,
                has_float_tensor=has_float,
                builtin_code=builtin_code,
                version=op_version,
                custom_op_name=custom_op_name,
                raw_input_indices=raw_inputs,
                builtin_options=decoded_opts,
            )
            sg_operators.append(op_info)

            if is_custom and custom_op_name and custom_op_name.startswith("Flex"):
                flex_op_set.add(custom_op_name)

            if has_float:
                float_op_set.add(opcode_name)
                is_boundary_input_quant = (
                    opcode_name == "QUANTIZE"
                    and not float_out_indices
                    and bool(float_in_indices)
                    and all(i in sg_input_set for i in float_in_indices)
                )
                is_boundary_output_dequant = (
                    opcode_name == "DEQUANTIZE"
                    and not float_in_indices
                    and bool(float_out_indices)
                    and all(i in sg_output_set for i in float_out_indices)
                )
                if not is_boundary_input_quant and not is_boundary_output_dequant:
                    internal_float_op_set.add(opcode_name)

        if sg_idx == 0:
            all_inputs = [sg_tensors[i] for i in sg_input_indices]
            all_outputs = [sg_tensors[i] for i in sg_output_indices]
            primary_tensors = list(sg_tensors)
            primary_operators = list(sg_operators)
            primary_in_indices = list(sg_input_indices)
            primary_out_indices = list(sg_output_indices)
        all_tensors.extend(sg_tensors)
        all_operators.extend(sg_operators)

    parameter_count = sum(t.element_count for t in all_tensors if t.is_constant)
    model_sha256 = hashlib.sha256(data).hexdigest()

    return TfliteModelInspection(
        schema_version=schema_version,
        subgraph_count=sg_count,
        inputs=all_inputs,
        outputs=all_outputs,
        tensors=all_tensors,
        operators=all_operators,
        float_operator_names=sorted(float_op_set),
        internal_float_operator_names=sorted(internal_float_op_set),
        flex_operator_names=sorted(flex_op_set),
        has_fp16_weights=has_fp16_weights,
        has_quantized_weights=has_quantized_weights,
        file_size_bytes=buf_len,
        model_sha256=model_sha256,
        subgraph_input_indices=primary_in_indices,
        subgraph_output_indices=primary_out_indices,
        primary_subgraph_tensors=primary_tensors,
        primary_subgraph_operators=primary_operators,
        total_buffer_bytes=total_buffer_bytes,
        parameter_count=parameter_count,
    )


def inspect_tflite_bytes(data: bytes) -> TfliteModelInspection:
    """Parse TFLite v3 FlatBuffer bytes directly without TensorFlow."""
    try:
        return _inspect_tflite_bytes_impl(data)
    except ValueError:
        raise
    except (struct.error, TypeError, IndexError, OverflowError, MemoryError) as exc:
        raise ValueError(f"Corrupted or truncated TFLite FlatBuffer: {exc}") from exc


def inspect_tflite_flatbuffer(path: Path) -> TfliteModelInspection:
    """Read and inspect a .tflite FlatBuffer file without TensorFlow."""
    return inspect_tflite_bytes(path.read_bytes())


def primary_offending_float_op(float_ops: list[str]) -> str | None:
    """Select the most informative offending float operator name (preferring compute ops)."""
    if not float_ops:
        return None
    non_adapters = [op for op in float_ops if op not in ("QUANTIZE", "DEQUANTIZE")]
    return non_adapters[0] if non_adapters else float_ops[0]


def _check_tensor_quant_params(
    tensor: FlatBufferTensorInfo,
    violations: list[str],
    *,
    required: bool,
) -> None:
    q = tensor.quantization
    if q is None or (not q.scales and not q.zero_points):
        if required:
            violations.append(
                f"tensor {tensor.name!r} ({tensor.dtype}) missing required quantization parameters"
            )
        return

    if not q.scales or not q.zero_points:
        violations.append(
            f"tensor {tensor.name!r} ({tensor.dtype}) has incomplete quantization parameters "
            f"(scales={len(q.scales)}, zero_points={len(q.zero_points)})"
        )
        return

    if len(q.scales) != len(q.zero_points):
        violations.append(
            f"tensor {tensor.name!r} ({tensor.dtype}) scale/zero_point count mismatch "
            f"({len(q.scales)} vs {len(q.zero_points)})"
        )

    for idx, scale in enumerate(q.scales):
        if not math.isfinite(scale) or scale <= 0.0:
            violations.append(
                f"tensor {tensor.name!r} ({tensor.dtype}) has invalid scale[{idx}]={scale!r} "
                "(must be finite and > 0)"
            )
            break

    bounds: dict[str, tuple[int, int]] = {
        "INT8": (-128, 127),
        "UINT8": (0, 255),
        "INT16": (-32768, 32767),
        "INT32": (-2147483648, 2147483647),
    }
    if tensor.dtype in bounds:
        lo, hi = bounds[tensor.dtype]
        for idx, zp in enumerate(q.zero_points):
            if zp < lo or zp > hi:
                violations.append(
                    f"tensor {tensor.name!r} ({tensor.dtype}) has out-of-range "
                    f"zero_point[{idx}]={zp} (expected [{lo}, {hi}])"
                )
                break


def verify_quantized_tflite(
    tflite_path: Path,
    *,
    mode: QuantizeMode,
    manifest_io_type: IoType,
    leak_policy: LeakPolicy = "flag",
) -> QuantizationCheckReport:
    """Verify output dtype, quantization params, and float-op leaks directly from FlatBuffer."""
    insp = inspect_tflite_flatbuffer(tflite_path)
    expected_io: IoType = manifest_io_type if mode == "int8_full" else "float32"
    expected_tensor_type = expected_io.upper()

    actual_in_dtypes = [t.dtype for t in insp.inputs]
    actual_out_dtypes = [t.dtype for t in insp.outputs]
    io_dtype_valid = (
        bool(actual_in_dtypes)
        and bool(actual_out_dtypes)
        and all(dt == expected_tensor_type for dt in (*actual_in_dtypes, *actual_out_dtypes))
    )

    violations: list[str] = []
    io_requires_quant = expected_tensor_type in ("INT8", "UINT8")
    io_tensor_ids = {id(t) for t in (*insp.inputs, *insp.outputs)}
    for t in (*insp.inputs, *insp.outputs):
        _check_tensor_quant_params(t, violations, required=io_requires_quant)
    for t in insp.tensors:
        if id(t) in io_tensor_ids:
            continue
        if t.dtype in ("INT8", "UINT8"):
            _check_tensor_quant_params(t, violations, required=True)
        elif t.quantization is not None:
            _check_tensor_quant_params(t, violations, required=False)

    quant_params_valid = len(violations) == 0
    flex_ops = insp.flex_operator_names

    if not io_dtype_valid or not quant_params_valid:
        reason_parts: list[str] = []
        if not io_dtype_valid:
            reason_parts.append(
                f"I/O dtype mismatch (expected {expected_tensor_type}, "
                f"got inputs={actual_in_dtypes}, outputs={actual_out_dtypes})"
            )
        if not quant_params_valid:
            reason_parts.append("; ".join(violations[:3]))
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=io_dtype_valid,
            quant_params_valid=quant_params_valid,
            quant_param_violations=violations,
            float_ops_detected=insp.float_operator_names,
            flex_ops_detected=flex_ops,
            leak_policy=leak_policy,
            status="failed",
            mcu_deployable=False,
            mcu_deployable_reason="; ".join(reason_parts),
        )

    if mode == "fp16":
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=True,
            quant_params_valid=True,
            quant_param_violations=[],
            float_ops_detected=insp.float_operator_names,
            flex_ops_detected=flex_ops,
            leak_policy=leak_policy,
            status="passed",
            mcu_deployable=False,
            mcu_deployable_reason=(
                "FP16 weights dequantized to float at runtime; contains float ops"
            ),
        )

    if mode == "int8_dynamic":
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=True,
            quant_params_valid=True,
            quant_param_violations=[],
            float_ops_detected=insp.float_operator_names,
            flex_ops_detected=flex_ops,
            leak_policy=leak_policy,
            status="passed",
            mcu_deployable=False,
            mcu_deployable_reason=(
                "hybrid dynamic-range quantization with float activations requires float kernels"
            ),
        )

    if mode == "int8_full_floatio" or (mode == "int8_full" and expected_io == "float32"):
        leaked_internal = insp.internal_float_operator_names
        if leaked_internal or flex_ops:
            status: str = "failed" if leak_policy == "fail" else "flagged"
            reasons_fi: list[str] = []
            if leaked_internal:
                reasons_fi.append(f"contains internal float ops: {', '.join(leaked_internal)}")
            if flex_ops:
                reasons_fi.append(f"contains Flex ops: {', '.join(flex_ops)}")
            return QuantizationCheckReport(
                mode=mode,
                expected_io_dtype=expected_io,
                actual_input_dtypes=actual_in_dtypes,
                actual_output_dtypes=actual_out_dtypes,
                io_dtype_valid=True,
                quant_params_valid=True,
                quant_param_violations=[],
                float_ops_detected=leaked_internal,
                flex_ops_detected=flex_ops,
                leak_policy=leak_policy,
                status="failed" if status == "failed" else "flagged",
                mcu_deployable=False,
                mcu_deployable_reason="; ".join(reasons_fi),
            )
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=True,
            quant_params_valid=True,
            quant_param_violations=[],
            float_ops_detected=[],
            flex_ops_detected=[],
            leak_policy=leak_policy,
            status="passed",
            mcu_deployable=False,
            mcu_deployable_reason="partial MCU suitability: integer internals with float32 I/O",
        )

    # mode == "int8_full" with integer I/O (int8 or uint8)
    leaked_ops = insp.float_operator_names
    if leaked_ops or flex_ops:
        reasons_int: list[str] = []
        if leaked_ops:
            reasons_int.append(f"contains float ops: {', '.join(leaked_ops)}")
        if flex_ops:
            reasons_int.append(f"contains Flex ops: {', '.join(flex_ops)}")
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=True,
            quant_params_valid=True,
            quant_param_violations=[],
            float_ops_detected=leaked_ops,
            flex_ops_detected=flex_ops,
            leak_policy=leak_policy,
            status="failed" if leak_policy == "fail" else "flagged",
            mcu_deployable=False,
            mcu_deployable_reason="; ".join(reasons_int),
        )

    reason = "all ops INT8" if expected_io == "int8" else "all ops INT8 (uint8 I/O)"
    return QuantizationCheckReport(
        mode=mode,
        expected_io_dtype=expected_io,
        actual_input_dtypes=actual_in_dtypes,
        actual_output_dtypes=actual_out_dtypes,
        io_dtype_valid=True,
        quant_params_valid=True,
        quant_param_violations=[],
        float_ops_detected=[],
        flex_ops_detected=[],
        leak_policy=leak_policy,
        status="passed",
        mcu_deployable=True,
        mcu_deployable_reason=reason,
    )


# ---------------------------------------------------------------------------
# Spec-compliant TFLite v3 FlatBuffer binary writer via flatbuffers + _tflite_schema
# ---------------------------------------------------------------------------


@dataclass
class FlatBufferTensorSpec:
    """Declarative tensor specification for building a valid TFLite v3 FlatBuffer fixture."""

    name: str
    shape: list[int]
    dtype: str
    scales: list[float] = field(default_factory=list)
    zero_points: list[int] = field(default_factory=list)
    quantized_dimension: int = 0
    buffer_bytes: bytes = b""
    is_variable: bool = False
    shape_signature: list[int] | None = None


@dataclass
class FlatBufferOperatorSpec:
    """Declarative operator specification for building a valid TFLite v3 FlatBuffer fixture."""

    opcode_name: str
    inputs: list[int]
    outputs: list[int]
    custom_code: str = ""
    version: int = 1
    builtin_options_type: str | None = None
    builtin_options: dict[str, Any] = field(default_factory=dict)


def _padding_code(value: str | int) -> int:
    if isinstance(value, int):
        return value
    return _PADDING_NAME_TO_CC.get(value.upper(), Padding.SAME)


def _activation_code(value: str | int) -> int:
    if isinstance(value, int):
        return value
    return _ACTIVATION_NAME_TO_CC.get(value.upper(), ActivationFunctionType.NONE)


def _tensor_type_code(value: object) -> int:
    if isinstance(value, int):
        return value
    return TENSOR_NAME_TO_CODE.get(str(value).upper(), 0)


def _build_builtin_options(
    builder: flatbuffers.Builder,
    op_spec: FlatBufferOperatorSpec,
) -> tuple[int, int]:
    """Serialize supported BuiltinOptions sub-tables returning (BuiltinOptions enum, offset)."""
    opt_type_name = op_spec.builtin_options_type
    opts = op_spec.builtin_options
    if opt_type_name is None and opts:
        opt_type_name = _OPCODE_TO_DEFAULT_OPTION_TYPE.get(op_spec.opcode_name.upper())
    if not opt_type_name:
        return BuiltinOptions.NONE, 0

    if opt_type_name == "Conv2DOptions":
        Conv2DOptionsStart(builder)
        Conv2DOptionsAddPadding(builder, _padding_code(opts.get("padding", "SAME")))
        Conv2DOptionsAddStrideW(builder, int(opts.get("stride_w", 1)))
        Conv2DOptionsAddStrideH(builder, int(opts.get("stride_h", 1)))
        Conv2DOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        Conv2DOptionsAddDilationWFactor(builder, int(opts.get("dilation_w_factor", 1)))
        Conv2DOptionsAddDilationHFactor(builder, int(opts.get("dilation_h_factor", 1)))
        if "quantized_bias_type" in opts:
            Conv2DOptionsAddQuantizedBiasType(
                builder, _tensor_type_code(opts["quantized_bias_type"])
            )
        return BuiltinOptions.Conv2DOptions, Conv2DOptionsEnd(builder)

    if opt_type_name == "DepthwiseConv2DOptions":
        DepthwiseConv2DOptionsStart(builder)
        DepthwiseConv2DOptionsAddPadding(builder, _padding_code(opts.get("padding", "SAME")))
        DepthwiseConv2DOptionsAddStrideW(builder, int(opts.get("stride_w", 1)))
        DepthwiseConv2DOptionsAddStrideH(builder, int(opts.get("stride_h", 1)))
        DepthwiseConv2DOptionsAddDepthMultiplier(builder, int(opts.get("depth_multiplier", 1)))
        DepthwiseConv2DOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        DepthwiseConv2DOptionsAddDilationWFactor(builder, int(opts.get("dilation_w_factor", 1)))
        DepthwiseConv2DOptionsAddDilationHFactor(builder, int(opts.get("dilation_h_factor", 1)))
        return BuiltinOptions.DepthwiseConv2DOptions, DepthwiseConv2DOptionsEnd(builder)

    if opt_type_name == "Pool2DOptions":
        Pool2DOptionsStart(builder)
        Pool2DOptionsAddPadding(builder, _padding_code(opts.get("padding", "VALID")))
        Pool2DOptionsAddStrideW(builder, int(opts.get("stride_w", 1)))
        Pool2DOptionsAddStrideH(builder, int(opts.get("stride_h", 1)))
        Pool2DOptionsAddFilterWidth(builder, int(opts.get("filter_width", 2)))
        Pool2DOptionsAddFilterHeight(builder, int(opts.get("filter_height", 2)))
        Pool2DOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        return BuiltinOptions.Pool2DOptions, Pool2DOptionsEnd(builder)

    if opt_type_name == "FullyConnectedOptions":
        FullyConnectedOptionsStart(builder)
        FullyConnectedOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        FullyConnectedOptionsAddWeightsFormat(builder, int(opts.get("weights_format", 0)))
        FullyConnectedOptionsAddKeepNumDims(builder, bool(opts.get("keep_num_dims", False)))
        FullyConnectedOptionsAddAsymmetricQuantizeInputs(
            builder, bool(opts.get("asymmetric_quantize_inputs", False))
        )
        if "quantized_bias_type" in opts:
            FullyConnectedOptionsAddQuantizedBiasType(
                builder, _tensor_type_code(opts["quantized_bias_type"])
            )
        return BuiltinOptions.FullyConnectedOptions, FullyConnectedOptionsEnd(builder)

    if opt_type_name == "ConcatenationOptions":
        ConcatenationOptionsStart(builder)
        ConcatenationOptionsAddAxis(builder, int(opts.get("axis", 0)))
        ConcatenationOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        return BuiltinOptions.ConcatenationOptions, ConcatenationOptionsEnd(builder)

    if opt_type_name == "ReshapeOptions":
        new_shape = [int(d) for d in opts.get("new_shape", [])]
        ns_off = 0
        if new_shape:
            ReshapeOptionsStartNewShapeVector(builder, len(new_shape))
            for dim in reversed(new_shape):
                builder.PrependInt32(dim)
            ns_off = int(builder.EndVector())
        ReshapeOptionsStart(builder)
        if ns_off:
            ReshapeOptionsAddNewShape(builder, ns_off)
        return BuiltinOptions.ReshapeOptions, ReshapeOptionsEnd(builder)

    if opt_type_name == "TransposeConvOptions":
        TransposeConvOptionsStart(builder)
        TransposeConvOptionsAddPadding(builder, _padding_code(opts.get("padding", "SAME")))
        TransposeConvOptionsAddStrideW(builder, int(opts.get("stride_w", 1)))
        TransposeConvOptionsAddStrideH(builder, int(opts.get("stride_h", 1)))
        TransposeConvOptionsAddFusedActivationFunction(
            builder, _activation_code(opts.get("fused_activation_function", "NONE"))
        )
        if "quantized_bias_type" in opts:
            TransposeConvOptionsAddQuantizedBiasType(
                builder, _tensor_type_code(opts["quantized_bias_type"])
            )
        return BuiltinOptions.TransposeConvOptions, TransposeConvOptionsEnd(builder)

    if opt_type_name == "BatchMatMulOptions":
        BatchMatMulOptionsStart(builder)
        BatchMatMulOptionsAddAdjX(builder, bool(opts.get("adj_x", False)))
        BatchMatMulOptionsAddAdjY(builder, bool(opts.get("adj_y", False)))
        BatchMatMulOptionsAddAsymmetricQuantizeInputs(
            builder, bool(opts.get("asymmetric_quantize_inputs", False))
        )
        return BuiltinOptions.BatchMatMulOptions, BatchMatMulOptionsEnd(builder)

    return BuiltinOptions.NONE, 0


def _build_i32_vector(
    start_fn: Callable[[flatbuffers.Builder, int], int],
    builder: flatbuffers.Builder,
    values: list[int],
) -> int:
    start_fn(builder, len(values))
    for val in reversed(values):
        builder.PrependInt32(int(val))
    return int(builder.EndVector())


def _build_uoffset_vector(
    start_fn: Callable[[flatbuffers.Builder, int], int],
    builder: flatbuffers.Builder,
    offsets: list[int],
) -> int:
    start_fn(builder, len(offsets))
    for off in reversed(offsets):
        builder.PrependUOffsetTRelative(off)
    return int(builder.EndVector())


def build_minimal_tflite_flatbuffer(
    *,
    tensors: list[FlatBufferTensorSpec],
    operators: list[FlatBufferOperatorSpec],
    subgraph_inputs: list[int],
    subgraph_outputs: list[int],
    schema_version: int = 3,
    description: str = "edgeforge_fixture",
) -> bytes:
    """Build a valid TFLite v3 FlatBuffer binary using flatbuffers + vendored _tflite_schema."""
    builder = flatbuffers.Builder(1024)

    # Deduplicate operator codes preserving order across (opcode, custom_code, version)
    opcode_list: list[tuple[str, str, int]] = []
    opcode_to_idx: dict[tuple[str, str, int], int] = {}
    for op in operators:
        key = (op.opcode_name, op.custom_code, max(1, op.version))
        if key not in opcode_to_idx:
            opcode_to_idx[key] = len(opcode_list)
            opcode_list.append(key)

    oc_offsets: list[int] = []
    for op_name, custom_code, op_version in opcode_list:
        is_custom = op_name == "CUSTOM" or op_name.startswith("CUSTOM:") or bool(custom_code)
        if op_name.startswith("CUSTOM:") and not custom_code:
            resolved_custom = op_name.split(":", 1)[1]
        else:
            resolved_custom = custom_code
        code = BuiltinOperator.CUSTOM if is_custom else BUILTIN_NAME_TO_CODE.get(op_name, 0)
        dep = code if code < 127 else BuiltinOperator.PLACEHOLDER_FOR_GREATER_OP_CODES
        custom_off = int(builder.CreateString(resolved_custom)) if resolved_custom else 0
        OperatorCodeStart(builder)
        OperatorCodeAddDeprecatedBuiltinCode(builder, dep)
        if custom_off:
            OperatorCodeAddCustomCode(builder, custom_off)
        OperatorCodeAddVersion(builder, op_version)
        OperatorCodeAddBuiltinCode(builder, code)
        oc_offsets.append(OperatorCodeEnd(builder))
    oc_vec_off = _build_uoffset_vector(ModelStartOperatorCodesVector, builder, oc_offsets)

    # Buffer 0 is always empty in TFLite; subsequent buffers correspond to tensor buffer_bytes
    buffers: list[bytes] = [b""]
    tensor_buf_indices: list[int] = []
    for t_spec in tensors:
        if t_spec.buffer_bytes:
            tensor_buf_indices.append(len(buffers))
            buffers.append(t_spec.buffer_bytes)
        else:
            tensor_buf_indices.append(0)

    buf_offsets: list[int] = []
    for raw_bytes in buffers:
        data_off = int(builder.CreateByteVector(raw_bytes)) if raw_bytes else 0
        BufferStart(builder)
        if data_off:
            BufferAddData(builder, data_off)
        buf_offsets.append(BufferEnd(builder))
    buf_vec_off = _build_uoffset_vector(ModelStartBuffersVector, builder, buf_offsets)

    # Serialize tensors bottom-up
    tensor_offsets: list[int] = []
    for t_spec, buf_idx in zip(tensors, tensor_buf_indices, strict=True):
        dtype_code = TENSOR_NAME_TO_CODE.get(t_spec.dtype.upper(), 0)
        name_off = int(builder.CreateString(t_spec.name))
        shape_off = _build_i32_vector(TensorStartShapeVector, builder, t_spec.shape)
        sig_off = (
            _build_i32_vector(TensorStartShapeSignatureVector, builder, t_spec.shape_signature)
            if t_spec.shape_signature is not None
            else 0
        )
        q_off = 0
        if t_spec.scales or t_spec.zero_points:
            sc_off = 0
            if t_spec.scales:
                QuantizationParametersStartScaleVector(builder, len(t_spec.scales))
                for scale in reversed(t_spec.scales):
                    builder.PrependFloat32(float(scale))
                sc_off = int(builder.EndVector())
            zp_off = 0
            if t_spec.zero_points:
                QuantizationParametersStartZeroPointVector(builder, len(t_spec.zero_points))
                for zp in reversed(t_spec.zero_points):
                    builder.PrependInt64(int(zp))
                zp_off = int(builder.EndVector())
            QuantizationParametersStart(builder)
            if sc_off:
                QuantizationParametersAddScale(builder, sc_off)
            if zp_off:
                QuantizationParametersAddZeroPoint(builder, zp_off)
            QuantizationParametersAddQuantizedDimension(builder, t_spec.quantized_dimension)
            q_off = QuantizationParametersEnd(builder)

        TensorStart(builder)
        TensorAddShape(builder, shape_off)
        TensorAddType(builder, dtype_code)
        TensorAddBuffer(builder, buf_idx)
        TensorAddName(builder, name_off)
        if q_off:
            TensorAddQuantization(builder, q_off)
        if t_spec.is_variable:
            TensorAddIsVariable(builder, True)
        if sig_off:
            TensorAddShapeSignature(builder, sig_off)
        tensor_offsets.append(TensorEnd(builder))
    tensors_vec_off = _build_uoffset_vector(SubGraphStartTensorsVector, builder, tensor_offsets)

    sg_in_off = _build_i32_vector(SubGraphStartInputsVector, builder, subgraph_inputs)
    sg_out_off = _build_i32_vector(SubGraphStartOutputsVector, builder, subgraph_outputs)

    # Serialize operators bottom-up
    op_offsets: list[int] = []
    for op_spec in operators:
        op_key = (op_spec.opcode_name, op_spec.custom_code, max(1, op_spec.version))
        oc_idx = opcode_to_idx[op_key]
        in_off = _build_i32_vector(OperatorStartInputsVector, builder, op_spec.inputs)
        out_off = _build_i32_vector(OperatorStartOutputsVector, builder, op_spec.outputs)
        opt_type_code, opt_off = _build_builtin_options(builder, op_spec)
        OperatorStart(builder)
        OperatorAddOpcodeIndex(builder, oc_idx)
        OperatorAddInputs(builder, in_off)
        OperatorAddOutputs(builder, out_off)
        if opt_type_code != BuiltinOptions.NONE and opt_off:
            OperatorAddBuiltinOptionsType(builder, opt_type_code)
            OperatorAddBuiltinOptions(builder, opt_off)
        op_offsets.append(OperatorEnd(builder))
    ops_vec_off = _build_uoffset_vector(SubGraphStartOperatorsVector, builder, op_offsets)

    sg_name_off = int(builder.CreateString("main"))
    SubGraphStart(builder)
    SubGraphAddTensors(builder, tensors_vec_off)
    SubGraphAddInputs(builder, sg_in_off)
    SubGraphAddOutputs(builder, sg_out_off)
    SubGraphAddOperators(builder, ops_vec_off)
    SubGraphAddName(builder, sg_name_off)
    sg_off = SubGraphEnd(builder)
    sgs_vec_off = _build_uoffset_vector(ModelStartSubgraphsVector, builder, [sg_off])

    desc_off = int(builder.CreateString(description))
    ModelStart(builder)
    ModelAddVersion(builder, schema_version)
    ModelAddOperatorCodes(builder, oc_vec_off)
    ModelAddSubgraphs(builder, sgs_vec_off)
    ModelAddDescription(builder, desc_off)
    ModelAddBuffers(builder, buf_vec_off)
    root_off = ModelEnd(builder)
    FinishModelBuffer(builder, root_off)
    return bytes(builder.Output())
