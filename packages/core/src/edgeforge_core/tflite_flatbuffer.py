"""Pure-Python TFLite v3 FlatBuffer reader, fixture builder, and quantization verifier (zero TF)."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from edgeforge_core.provenance import (
    IoType,
    LeakPolicy,
    QuantizationCheckReport,
    QuantizeMode,
)

TFLITE_MAGIC = b"TFL3"

TENSOR_TYPE_NAMES: dict[int, str] = {
    0: "FLOAT32",
    1: "FLOAT16",
    2: "INT32",
    3: "UINT8",
    4: "INT64",
    5: "STRING",
    6: "BOOL",
    7: "INT16",
    8: "COMPLEX64",
    9: "INT8",
    10: "FLOAT64",
    11: "COMPLEX128",
    12: "UINT64",
    13: "RESOURCE",
    14: "VARIANT",
    15: "UINT32",
    16: "UINT16",
    17: "INT4",
    18: "BFLOAT16",
}
TENSOR_NAME_TO_CODE: dict[str, int] = {v: k for k, v in TENSOR_TYPE_NAMES.items()}

FLOAT_TENSOR_TYPES: frozenset[str] = frozenset({"FLOAT32", "FLOAT16", "FLOAT64", "BFLOAT16"})
QUANTIZED_INTEGER_TYPES: frozenset[str] = frozenset({"INT8", "UINT8", "INT16"})

BUILTIN_OPERATOR_NAMES: dict[int, str] = {
    0: "ADD",
    1: "AVERAGE_POOL_2D",
    2: "CONCATENATION",
    3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D",
    5: "DEPTH_TO_SPACE",
    6: "DEQUANTIZE",
    7: "EMBEDDING_LOOKUP",
    8: "FLOOR",
    9: "FULLY_CONNECTED",
    10: "HASHTABLE_LOOKUP",
    11: "L2_NORMALIZATION",
    12: "L2_POOL_2D",
    13: "LOCAL_RESPONSE_NORMALIZATION",
    14: "LOGISTIC",
    15: "LSH_PROJECTION",
    16: "LSTM",
    17: "MAX_POOL_2D",
    18: "MUL",
    19: "RELU",
    20: "RELU_N1_TO_1",
    21: "RELU6",
    22: "RESHAPE",
    23: "RESIZE_BILINEAR",
    24: "RNN",
    25: "SOFTMAX",
    26: "SPACE_TO_DEPTH",
    27: "SVDF",
    28: "TANH",
    29: "CONCAT_EMBEDDINGS",
    30: "SKIP_GRAM",
    31: "CALL",
    32: "CUSTOM",
    33: "EMBEDDING_LOOKUP_SPARSE",
    34: "PAD",
    35: "UNIDIRECTIONAL_SEQUENCE_RNN",
    36: "GATHER",
    37: "BATCH_TO_SPACE_ND",
    38: "SPACE_TO_BATCH_ND",
    39: "TRANSPOSE",
    40: "MEAN",
    41: "SUB",
    42: "DIV",
    43: "SQUEEZE",
    44: "UNIDIRECTIONAL_SEQUENCE_LSTM",
    45: "STRIDED_SLICE",
    46: "BIDIRECTIONAL_SEQUENCE_RNN",
    47: "EXP",
    48: "TOPK_V2",
    49: "SPLIT",
    50: "LOG_SOFTMAX",
    51: "DELEGATE",
    52: "BIDIRECTIONAL_SEQUENCE_LSTM",
    53: "CAST",
    54: "PRELU",
    55: "MAXIMUM",
    56: "ARG_MAX",
    57: "MINIMUM",
    58: "LESS",
    59: "NEG",
    60: "PADV2",
    61: "GREATER",
    62: "GREATER_EQUAL",
    63: "LESS_EQUAL",
    64: "SELECT",
    65: "SLICE",
    66: "SIN",
    67: "TRANSPOSE_CONV",
    68: "SPARSE_TO_DENSE",
    69: "TILE",
    70: "EXPAND_DIMS",
    71: "EQUAL",
    72: "NOT_EQUAL",
    73: "LOG",
    74: "SUM",
    75: "SQRT",
    76: "RSQRT",
    77: "SHAPE",
    78: "POW",
    79: "ARG_MIN",
    80: "FAKE_QUANT",
    81: "REDUCE_PROD",
    82: "REDUCE_MAX",
    83: "PACK",
    84: "LOGICAL_OR",
    85: "ONE_HOT",
    86: "LOGICAL_AND",
    87: "LOGICAL_NOT",
    88: "UNPACK",
    89: "REDUCE_MIN",
    90: "FLOOR_DIV",
    91: "REDUCE_ANY",
    92: "SQUARE",
    93: "ZEROS_LIKE",
    94: "FILL",
    95: "FLOOR_MOD",
    96: "RANGE",
    97: "RESIZE_NEAREST_NEIGHBOR",
    98: "LEAKY_RELU",
    99: "SQUARED_DIFFERENCE",
    100: "MIRROR_PAD",
    101: "ABS",
    102: "SPLIT_V",
    103: "UNIQUE",
    104: "CEIL",
    105: "REVERSE_V2",
    106: "ADD_N",
    107: "GATHER_ND",
    108: "COS",
    109: "WHERE",
    110: "RANK",
    111: "ELU",
    112: "REVERSE_SEQUENCE",
    113: "MATRIX_DIAG",
    114: "QUANTIZE",
    115: "MATRIX_SET_DIAG",
    116: "ROUND",
    117: "HARD_SWISH",
    118: "IF",
    119: "WHILE",
    120: "NON_MAX_SUPPRESSION_V4",
    121: "NON_MAX_SUPPRESSION_V5",
    122: "SCATTER_ND",
    123: "SELECT_V2",
    124: "DENSIFY",
    125: "SEGMENT_SUM",
    126: "BATCH_MATMUL",
    127: "PLACEHOLDER_FOR_GREATER_OP_CODES",
    128: "CUMSUM",
    129: "CALL_ONCE",
    130: "BROADCAST_TO",
    131: "RFFT2D",
    132: "CONV_3D",
    133: "IMAG",
    134: "REAL",
    135: "COMPLEX_ABS",
    136: "HASHTABLE",
    137: "HASHTABLE_FIND",
    138: "HASHTABLE_IMPORT",
    139: "HASHTABLE_SIZE",
    140: "REDUCE_ALL",
    141: "CONV_3D_TRANSPOSE",
    142: "VAR_HANDLE",
    143: "READ_VARIABLE",
    144: "ASSIGN_VARIABLE",
    145: "BROADCAST_ARGS",
    146: "RANDOM_STANDARD_NORMAL",
    147: "BUCKETIZE",
    148: "RANDOM_UNIFORM",
    149: "MULTINOMIAL",
    150: "GELU",
    151: "DYNAMIC_UPDATE_SLICE",
    152: "RELU_0_TO_1",
    153: "UNSORTED_SEGMENT_PROD",
    154: "UNSORTED_SEGMENT_MAX",
    155: "UNSORTED_SEGMENT_SUM",
    156: "ATAN2",
    157: "UNSORTED_SEGMENT_MIN",
    158: "SIGN",
    159: "BITCAST",
    160: "BITWISE_XOR",
    161: "RIGHT_SHIFT",
}
BUILTIN_NAME_TO_CODE: dict[str, int] = {v: k for k, v in BUILTIN_OPERATOR_NAMES.items()}


class FlatBufferQuantParams(BaseModel):
    """Quantization parameters decoded directly from a TFLite Tensor table."""

    model_config = ConfigDict(extra="forbid")

    scales: list[float]
    zero_points: list[int]
    quantized_dimension: int = 0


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
    has_fp16_weights: bool
    has_quantized_weights: bool


class _FlatBufferReader:
    """Minimal bounds-checked reader for little-endian FlatBuffers tables and vectors."""

    def __init__(self, data: bytes) -> None:
        self._buf = data
        self._len = len(data)

    def _u16(self, pos: int) -> int:
        if pos < 0 or pos + 2 > self._len:
            raise ValueError(f"FlatBuffer u16 read out of bounds at {pos}")
        return int(struct.unpack_from("<H", self._buf, pos)[0])

    def _i8(self, pos: int) -> int:
        if pos < 0 or pos + 1 > self._len:
            raise ValueError(f"FlatBuffer i8 read out of bounds at {pos}")
        return int(struct.unpack_from("<b", self._buf, pos)[0])

    def _u8(self, pos: int) -> int:
        if pos < 0 or pos + 1 > self._len:
            raise ValueError(f"FlatBuffer u8 read out of bounds at {pos}")
        return int(struct.unpack_from("<B", self._buf, pos)[0])

    def _i32(self, pos: int) -> int:
        if pos < 0 or pos + 4 > self._len:
            raise ValueError(f"FlatBuffer i32 read out of bounds at {pos}")
        return int(struct.unpack_from("<i", self._buf, pos)[0])

    def _u32(self, pos: int) -> int:
        if pos < 0 or pos + 4 > self._len:
            raise ValueError(f"FlatBuffer u32 read out of bounds at {pos}")
        return int(struct.unpack_from("<I", self._buf, pos)[0])

    def _i64(self, pos: int) -> int:
        if pos < 0 or pos + 8 > self._len:
            raise ValueError(f"FlatBuffer i64 read out of bounds at {pos}")
        return int(struct.unpack_from("<q", self._buf, pos)[0])

    def _f32(self, pos: int) -> float:
        if pos < 0 or pos + 4 > self._len:
            raise ValueError(f"FlatBuffer f32 read out of bounds at {pos}")
        return float(struct.unpack_from("<f", self._buf, pos)[0])

    def field_pos(self, table_pos: int, field_idx: int) -> int | None:
        soffset = self._i32(table_pos)
        vtable_pos = table_pos - soffset
        vtable_size = self._u16(vtable_pos)
        slot = 4 + 2 * field_idx
        if slot + 2 > vtable_size:
            return None
        rel = self._u16(vtable_pos + slot)
        if rel == 0:
            return None
        return table_pos + rel

    def indirect(self, pos: int) -> int:
        return pos + self._u32(pos)

    def string(self, table_pos: int, field_idx: int, default: str = "") -> str:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return default
        spos = self.indirect(fpos)
        length = self._u32(spos)
        start = spos + 4
        end = start + length
        if end > self._len:
            raise ValueError(f"FlatBuffer string out of bounds at {spos}")
        return self._buf[start:end].decode("utf-8", errors="replace")

    def table_field(self, table_pos: int, field_idx: int) -> int | None:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return None
        return self.indirect(fpos)

    def vector_tables(self, table_pos: int, field_idx: int) -> list[int]:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return []
        vpos = self.indirect(fpos)
        count = self._u32(vpos)
        base = vpos + 4
        return [self.indirect(base + 4 * i) for i in range(count)]

    def vector_i32(self, table_pos: int, field_idx: int) -> list[int]:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return []
        vpos = self.indirect(fpos)
        count = self._u32(vpos)
        base = vpos + 4
        return [self._i32(base + 4 * i) for i in range(count)]

    def vector_f32(self, table_pos: int, field_idx: int) -> list[float]:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return []
        vpos = self.indirect(fpos)
        count = self._u32(vpos)
        base = vpos + 4
        return [self._f32(base + 4 * i) for i in range(count)]

    def vector_i64(self, table_pos: int, field_idx: int) -> list[int]:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return []
        vpos = self.indirect(fpos)
        count = self._u32(vpos)
        base = vpos + 4
        return [self._i64(base + 8 * i) for i in range(count)]

    def vector_byte_len(self, table_pos: int, field_idx: int) -> int:
        fpos = self.field_pos(table_pos, field_idx)
        if fpos is None:
            return 0
        vpos = self.indirect(fpos)
        return self._u32(vpos)

    def scalar_u32(self, table_pos: int, field_idx: int, default: int = 0) -> int:
        fpos = self.field_pos(table_pos, field_idx)
        return default if fpos is None else self._u32(fpos)

    def scalar_i32(self, table_pos: int, field_idx: int, default: int = 0) -> int:
        fpos = self.field_pos(table_pos, field_idx)
        return default if fpos is None else self._i32(fpos)

    def scalar_i8(self, table_pos: int, field_idx: int, default: int = 0) -> int:
        fpos = self.field_pos(table_pos, field_idx)
        return default if fpos is None else self._i8(fpos)

    def scalar_u8(self, table_pos: int, field_idx: int, default: int = 0) -> int:
        fpos = self.field_pos(table_pos, field_idx)
        return default if fpos is None else self._u8(fpos)


def inspect_tflite_bytes(data: bytes) -> TfliteModelInspection:
    """Parse TFLite v3 FlatBuffer bytes directly without TensorFlow."""
    if len(data) < 12 or data[4:8] != TFLITE_MAGIC:
        raise ValueError("Invalid TFLite binary: missing 'TFL3' FlatBuffer file identifier.")

    reader = _FlatBufferReader(data)
    root_pos = reader._u32(0)
    schema_version = reader.scalar_u32(root_pos, 0, default=0)

    # OperatorCode table: 0=deprecated_builtin_code(i8), 1=custom_code(str), 3=builtin_code(i32)
    opcodes: list[tuple[str, bool]] = []
    for oc_pos in reader.vector_tables(root_pos, 1):
        dep_code = reader.scalar_i8(oc_pos, 0, default=0)
        custom_code = reader.string(oc_pos, 1, default="")
        ext_code = reader.scalar_i32(oc_pos, 3, default=0)
        eff_code = ext_code if (dep_code == 127 or ext_code > 0) else (dep_code & 0xFF)
        if eff_code == 32:
            name = f"CUSTOM:{custom_code}" if custom_code else "CUSTOM"
            opcodes.append((name, True))
        else:
            opcodes.append((BUILTIN_OPERATOR_NAMES.get(eff_code, f"BUILTIN_{eff_code}"), False))

    # Buffer table: 0=data(vector<uint8>)
    buffer_sizes = [reader.vector_byte_len(b_pos, 0) for b_pos in reader.vector_tables(root_pos, 4)]

    # SubGraph table: 0=tensors, 1=inputs, 2=outputs, 3=operators
    subgraph_tables = reader.vector_tables(root_pos, 2)
    if not subgraph_tables:
        raise ValueError("Invalid TFLite FlatBuffer: model contains zero subgraphs.")

    all_inputs: list[FlatBufferTensorInfo] = []
    all_outputs: list[FlatBufferTensorInfo] = []
    all_tensors: list[FlatBufferTensorInfo] = []
    all_operators: list[FlatBufferOperatorInfo] = []
    float_op_set: set[str] = set()
    internal_float_op_set: set[str] = set()
    has_fp16_weights = False
    has_quantized_weights = False

    for sg_idx, sg_pos in enumerate(subgraph_tables):
        sg_tensors: list[FlatBufferTensorInfo] = []
        for t_idx, t_pos in enumerate(reader.vector_tables(sg_pos, 0)):
            shape = reader.vector_i32(t_pos, 0)
            dtype_code = reader.scalar_i8(t_pos, 1, default=0)
            dtype_name = TENSOR_TYPE_NAMES.get(dtype_code, f"UNKNOWN_{dtype_code}")
            buf_idx = reader.scalar_u32(t_pos, 2, default=0)
            buf_len = buffer_sizes[buf_idx] if 0 <= buf_idx < len(buffer_sizes) else 0
            name = reader.string(t_pos, 3, default=f"tensor_{t_idx}")
            q_pos = reader.table_field(t_pos, 4)
            q_params: FlatBufferQuantParams | None = None
            if q_pos is not None:
                scales = reader.vector_f32(q_pos, 2)
                zero_points = reader.vector_i64(q_pos, 3)
                q_dim = reader.scalar_i32(q_pos, 6, default=0)
                if scales or zero_points:
                    q_params = FlatBufferQuantParams(
                        scales=scales,
                        zero_points=zero_points,
                        quantized_dimension=q_dim,
                    )
            info = FlatBufferTensorInfo(
                index=t_idx,
                name=name,
                shape=shape,
                dtype=dtype_name,
                buffer_index=buf_idx,
                buffer_size_bytes=buf_len,
                quantization=q_params,
            )
            sg_tensors.append(info)
            if buf_len > 0 and dtype_name == "FLOAT16":
                has_fp16_weights = True
            if buf_len > 0 and dtype_name in QUANTIZED_INTEGER_TYPES:
                has_quantized_weights = True

        sg_input_indices = reader.vector_i32(sg_pos, 1)
        sg_output_indices = reader.vector_i32(sg_pos, 2)
        sg_input_set = set(sg_input_indices)
        sg_output_set = set(sg_output_indices)

        if sg_idx == 0:
            all_inputs = [sg_tensors[i] for i in sg_input_indices if 0 <= i < len(sg_tensors)]
            all_outputs = [sg_tensors[i] for i in sg_output_indices if 0 <= i < len(sg_tensors)]
        all_tensors.extend(sg_tensors)

        for op_idx, op_pos in enumerate(reader.vector_tables(sg_pos, 3)):
            opcode_index = reader.scalar_u32(op_pos, 0, default=0)
            opcode_name, is_custom = (
                opcodes[opcode_index]
                if 0 <= opcode_index < len(opcodes)
                else (f"OPCODE_{opcode_index}", False)
            )
            in_indices = [i for i in reader.vector_i32(op_pos, 1) if i >= 0]
            out_indices = [i for i in reader.vector_i32(op_pos, 2) if i >= 0]
            in_dtypes = [sg_tensors[i].dtype for i in in_indices if i < len(sg_tensors)]
            out_dtypes = [sg_tensors[i].dtype for i in out_indices if i < len(sg_tensors)]
            float_in_indices = [
                i
                for i in in_indices
                if i < len(sg_tensors) and sg_tensors[i].dtype in FLOAT_TENSOR_TYPES
            ]
            float_out_indices = [
                i
                for i in out_indices
                if i < len(sg_tensors) and sg_tensors[i].dtype in FLOAT_TENSOR_TYPES
            ]
            has_float = bool(float_in_indices or float_out_indices)
            all_operators.append(
                FlatBufferOperatorInfo(
                    index=op_idx,
                    opcode_name=opcode_name,
                    is_custom=is_custom,
                    input_indices=in_indices,
                    output_indices=out_indices,
                    input_dtypes=in_dtypes,
                    output_dtypes=out_dtypes,
                    has_float_tensor=has_float,
                )
            )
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

    return TfliteModelInspection(
        schema_version=schema_version,
        subgraph_count=len(subgraph_tables),
        inputs=all_inputs,
        outputs=all_outputs,
        tensors=all_tensors,
        operators=all_operators,
        float_operator_names=sorted(float_op_set),
        internal_float_operator_names=sorted(internal_float_op_set),
        has_fp16_weights=has_fp16_weights,
        has_quantized_weights=has_quantized_weights,
    )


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
            leak_policy=leak_policy,
            status="passed",
            mcu_deployable=False,
            mcu_deployable_reason=(
                "hybrid dynamic-range quantization with float activations requires float kernels"
            ),
        )

    if mode == "int8_full_floatio" or (mode == "int8_full" and expected_io == "float32"):
        leaked_internal = insp.internal_float_operator_names
        if leaked_internal:
            status: str = "failed" if leak_policy == "fail" else "flagged"
            return QuantizationCheckReport(
                mode=mode,
                expected_io_dtype=expected_io,
                actual_input_dtypes=actual_in_dtypes,
                actual_output_dtypes=actual_out_dtypes,
                io_dtype_valid=True,
                quant_params_valid=True,
                quant_param_violations=[],
                float_ops_detected=leaked_internal,
                leak_policy=leak_policy,
                status="failed" if status == "failed" else "flagged",
                mcu_deployable=False,
                mcu_deployable_reason=(
                    f"contains internal float ops: {', '.join(leaked_internal)}"
                ),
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
            leak_policy=leak_policy,
            status="passed",
            mcu_deployable=False,
            mcu_deployable_reason="partial MCU suitability: integer internals with float32 I/O",
        )

    # mode == "int8_full" with integer I/O (int8 or uint8)
    leaked_ops = insp.float_operator_names
    if leaked_ops:
        return QuantizationCheckReport(
            mode=mode,
            expected_io_dtype=expected_io,
            actual_input_dtypes=actual_in_dtypes,
            actual_output_dtypes=actual_out_dtypes,
            io_dtype_valid=True,
            quant_params_valid=True,
            quant_param_violations=[],
            float_ops_detected=leaked_ops,
            leak_policy=leak_policy,
            status="failed" if leak_policy == "fail" else "flagged",
            mcu_deployable=False,
            mcu_deployable_reason=f"contains float ops: {', '.join(leaked_ops)}",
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
        leak_policy=leak_policy,
        status="passed",
        mcu_deployable=True,
        mcu_deployable_reason=reason,
    )


# ---------------------------------------------------------------------------
# Minimal spec-compliant TFLite v3 FlatBuffer binary writer for unit/CI tests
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


@dataclass
class FlatBufferOperatorSpec:
    """Declarative operator specification for building a valid TFLite v3 FlatBuffer fixture."""

    opcode_name: str
    inputs: list[int]
    outputs: list[int]
    custom_code: str = ""


class _ForwardFlatBufferBuilder:
    """Simple forward-allocated FlatBuffers binary writer producing spec-compliant TFL3 bytes."""

    def __init__(self) -> None:
        self.buf = bytearray(8)  # bytes 0..4 root uoffset, bytes 4..8 'TFL3'
        self.buf[4:8] = TFLITE_MAGIC

    def _align(self, alignment: int) -> None:
        rem = len(self.buf) % alignment
        if rem:
            self.buf.extend(b"\x00" * (alignment - rem))

    def patch_u32(self, pos: int, value: int) -> None:
        struct.pack_into("<I", self.buf, pos, value)

    def write_string(self, text: str) -> int:
        self._align(4)
        pos = len(self.buf)
        raw = text.encode("utf-8")
        self.buf.extend(struct.pack("<I", len(raw)))
        self.buf.extend(raw)
        self.buf.append(0)
        return pos

    def write_bytes_vector(self, raw: bytes) -> int:
        self._align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(raw)))
        self.buf.extend(raw)
        return pos

    def write_i32_vector(self, values: list[int]) -> int:
        self._align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(values)))
        for v in values:
            self.buf.extend(struct.pack("<i", v))
        return pos

    def write_f32_vector(self, values: list[float]) -> int:
        self._align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(values)))
        for v in values:
            self.buf.extend(struct.pack("<f", v))
        return pos

    def write_i64_vector(self, values: list[int]) -> int:
        self._align(8)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", len(values)))
        # Ensure 8-byte alignment for i64 elements? FlatBuffers aligns vector elements after len
        for v in values:
            self.buf.extend(struct.pack("<q", v))
        return pos

    def write_table_vector_slots(self, count: int) -> tuple[int, list[int]]:
        self._align(4)
        pos = len(self.buf)
        self.buf.extend(struct.pack("<I", count))
        slots: list[int] = []
        for _ in range(count):
            slots.append(len(self.buf))
            self.buf.extend(b"\x00\x00\x00\x00")
        return pos, slots

    def write_table(
        self,
        num_fields: int,
        field_specs: dict[int, tuple[str, int]],
    ) -> tuple[int, dict[int, int]]:
        """Write vtable + table body; field_specs maps field_idx -> (struct_fmt, value)."""
        self._align(4)
        vtable_pos = len(self.buf)
        vtable_size = 4 + 2 * num_fields
        vtable_entries = [0] * num_fields

        body = bytearray(4)  # soffset placeholder at offset 0
        field_rel_offsets: dict[int, int] = {}
        for idx in sorted(field_specs.keys()):
            fmt, val = field_specs[idx]
            size = struct.calcsize(fmt)
            rem = len(body) % size
            if rem:
                body.extend(b"\x00" * (size - rem))
            rel = len(body)
            vtable_entries[idx] = rel
            field_rel_offsets[idx] = rel
            body.extend(struct.pack(fmt, val))

        object_size = len(body)
        self.buf.extend(struct.pack("<HH", vtable_size, object_size))
        for entry in vtable_entries:
            self.buf.extend(struct.pack("<H", entry))

        self._align(4)
        table_pos = len(self.buf)
        soffset = table_pos - vtable_pos
        struct.pack_into("<i", body, 0, soffset)
        self.buf.extend(body)

        abs_positions = {idx: table_pos + rel for idx, rel in field_rel_offsets.items()}
        return table_pos, abs_positions


def build_minimal_tflite_flatbuffer(
    *,
    tensors: list[FlatBufferTensorSpec],
    operators: list[FlatBufferOperatorSpec],
    subgraph_inputs: list[int],
    subgraph_outputs: list[int],
    schema_version: int = 3,
    description: str = "edgeforge_fixture",
) -> bytes:
    """Build a valid TFLite v3 FlatBuffer binary directly with Python stdlib struct."""
    b = _ForwardFlatBufferBuilder()

    # Deduplicate operator codes preserving first-seen order
    opcode_list: list[tuple[str, str]] = []
    opcode_to_idx: dict[tuple[str, str], int] = {}
    for op in operators:
        key = (op.opcode_name, op.custom_code)
        if key not in opcode_to_idx:
            opcode_to_idx[key] = len(opcode_list)
            opcode_list.append(key)

    # Buffer 0 is always empty in TFLite; subsequent buffers correspond to tensor buffer_bytes
    buffers: list[bytes] = [b""]
    tensor_buf_indices: list[int] = []
    for t in tensors:
        if t.buffer_bytes:
            tensor_buf_indices.append(len(buffers))
            buffers.append(t.buffer_bytes)
        else:
            tensor_buf_indices.append(0)

    # Root Model table: 0=version, 1=operator_codes, 2=subgraphs, 3=description, 4=buffers
    root_pos, root_fields = b.write_table(
        5,
        {0: ("<I", schema_version), 1: ("<I", 0), 2: ("<I", 0), 3: ("<I", 0), 4: ("<I", 0)},
    )
    b.patch_u32(0, root_pos)

    desc_pos = b.write_string(description)
    b.patch_u32(root_fields[3], desc_pos - root_fields[3])

    # OperatorCodes vector
    oc_vec_pos, oc_slots = b.write_table_vector_slots(len(opcode_list))
    b.patch_u32(root_fields[1], oc_vec_pos - root_fields[1])
    for slot, (op_name, custom_code) in zip(oc_slots, opcode_list, strict=True):
        code = 32 if (op_name == "CUSTOM" or custom_code) else BUILTIN_NAME_TO_CODE.get(op_name, 0)
        dep = code if code < 127 else 127
        oc_specs: dict[int, tuple[str, int]] = {0: ("<b", dep), 2: ("<i", 1), 3: ("<i", code)}
        if custom_code:
            oc_specs[1] = ("<I", 0)
        oc_pos, oc_f = b.write_table(4, oc_specs)
        b.patch_u32(slot, oc_pos - slot)
        if custom_code:
            cpos = b.write_string(custom_code)
            b.patch_u32(oc_f[1], cpos - oc_f[1])

    # Buffers vector
    buf_vec_pos, buf_slots = b.write_table_vector_slots(len(buffers))
    b.patch_u32(root_fields[4], buf_vec_pos - root_fields[4])
    for slot, raw_bytes in zip(buf_slots, buffers, strict=True):
        if raw_bytes:
            bt_pos, bt_f = b.write_table(1, {0: ("<I", 0)})
            b.patch_u32(slot, bt_pos - slot)
            dpos = b.write_bytes_vector(raw_bytes)
            b.patch_u32(bt_f[0], dpos - bt_f[0])
        else:
            bt_pos, _ = b.write_table(1, {})
            b.patch_u32(slot, bt_pos - slot)

    # SubGraphs vector (1 subgraph)
    sg_vec_pos, sg_slots = b.write_table_vector_slots(1)
    b.patch_u32(root_fields[2], sg_vec_pos - root_fields[2])
    sg_pos, sg_f = b.write_table(
        5,
        {0: ("<I", 0), 1: ("<I", 0), 2: ("<I", 0), 3: ("<I", 0), 4: ("<I", 0)},
    )
    b.patch_u32(sg_slots[0], sg_pos - sg_slots[0])

    sg_name_pos = b.write_string("main")
    b.patch_u32(sg_f[4], sg_name_pos - sg_f[4])

    in_vec_pos = b.write_i32_vector(subgraph_inputs)
    b.patch_u32(sg_f[1], in_vec_pos - sg_f[1])
    out_vec_pos = b.write_i32_vector(subgraph_outputs)
    b.patch_u32(sg_f[2], out_vec_pos - sg_f[2])

    # Tensors vector
    t_vec_pos, t_slots = b.write_table_vector_slots(len(tensors))
    b.patch_u32(sg_f[0], t_vec_pos - sg_f[0])
    for slot, t_spec, buf_idx in zip(t_slots, tensors, tensor_buf_indices, strict=True):
        dtype_code = TENSOR_NAME_TO_CODE.get(t_spec.dtype.upper(), 0)
        has_q = bool(t_spec.scales or t_spec.zero_points)
        t_fields: dict[int, tuple[str, int]] = {
            0: ("<I", 0),
            1: ("<b", dtype_code),
            2: ("<I", buf_idx),
            3: ("<I", 0),
        }
        if has_q:
            t_fields[4] = ("<I", 0)
        t_pos, t_f = b.write_table(5, t_fields)
        b.patch_u32(slot, t_pos - slot)

        shp_pos = b.write_i32_vector(t_spec.shape)
        b.patch_u32(t_f[0], shp_pos - t_f[0])
        name_pos = b.write_string(t_spec.name)
        b.patch_u32(t_f[3], name_pos - t_f[3])

        if has_q:
            q_fields: dict[int, tuple[str, int]] = {6: ("<i", t_spec.quantized_dimension)}
            if t_spec.scales:
                q_fields[2] = ("<I", 0)
            if t_spec.zero_points:
                q_fields[3] = ("<I", 0)
            q_pos, q_f = b.write_table(7, q_fields)
            b.patch_u32(t_f[4], q_pos - t_f[4])
            if t_spec.scales:
                sc_pos = b.write_f32_vector(t_spec.scales)
                b.patch_u32(q_f[2], sc_pos - q_f[2])
            if t_spec.zero_points:
                zp_pos = b.write_i64_vector(t_spec.zero_points)
                b.patch_u32(q_f[3], zp_pos - q_f[3])

    # Operators vector
    op_vec_pos, op_slots = b.write_table_vector_slots(len(operators))
    b.patch_u32(sg_f[3], op_vec_pos - sg_f[3])
    for slot, op_spec in zip(op_slots, operators, strict=True):
        oc_idx = opcode_to_idx[(op_spec.opcode_name, op_spec.custom_code)]
        op_pos, op_f = b.write_table(3, {0: ("<I", oc_idx), 1: ("<I", 0), 2: ("<I", 0)})
        b.patch_u32(slot, op_pos - slot)
        in_pos = b.write_i32_vector(op_spec.inputs)
        b.patch_u32(op_f[1], in_pos - op_f[1])
        out_pos = b.write_i32_vector(op_spec.outputs)
        b.patch_u32(op_f[2], out_pos - op_f[2])

    return bytes(b.buf)
