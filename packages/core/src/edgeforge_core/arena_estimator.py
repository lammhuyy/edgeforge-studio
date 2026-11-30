"""Pure-Python static activation liveness, arena memory planner, and analytical MACs/FLOPs."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator

from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorInfo,
    FlatBufferTensorInfo,
    TfliteModelInspection,
)

ARENA_ALIGNMENT_BYTES = 16
PER_TENSOR_OVERHEAD_BYTES = 16

_POOLING_OPS: frozenset[str] = frozenset(
    {
        "AVERAGE_POOL_2D",
        "MAX_POOL_2D",
        "L2_POOL_2D",
    }
)

_REDUCTION_OPS: frozenset[str] = frozenset(
    {
        "MEAN",
        "SUM",
        "REDUCE_PROD",
        "REDUCE_MAX",
        "REDUCE_MIN",
        "REDUCE_ANY",
        "REDUCE_ALL",
    }
)

_ELEMENTWISE_FLOP_OPS: frozenset[str] = frozenset(
    {
        "ADD",
        "SUB",
        "MUL",
        "DIV",
        "FLOOR_DIV",
        "FLOOR_MOD",
        "POW",
        "MAXIMUM",
        "MINIMUM",
        "ABS",
        "NEG",
        "EXP",
        "LOG",
        "SQRT",
        "RSQRT",
        "SQUARE",
        "SIN",
        "COS",
        "CEIL",
        "FLOOR",
        "ROUND",
        "RELU",
        "RELU6",
        "RELU_N1_TO_1",
        "RELU_0_TO_1",
        "LEAKY_RELU",
        "PRELU",
        "ELU",
        "LOGISTIC",
        "TANH",
        "SOFTMAX",
        "LOG_SOFTMAX",
        "HARD_SWISH",
        "GELU",
        "L2_NORMALIZATION",
        "LOCAL_RESPONSE_NORMALIZATION",
        "CUMSUM",
        "SQUARED_DIFFERENCE",
        "SELECT",
        "SELECT_V2",
        "ADD_N",
        "SIGN",
        "EQUAL",
        "NOT_EQUAL",
        "LESS",
        "LESS_EQUAL",
        "GREATER",
        "GREATER_EQUAL",
        "LOGICAL_OR",
        "LOGICAL_AND",
        "LOGICAL_NOT",
    }
)


def align_up(size_bytes: int, alignment: int = ARENA_ALIGNMENT_BYTES) -> int:
    """Round byte size upward to the next multiple of alignment."""
    if size_bytes <= 0:
        return 0
    return ((size_bytes + alignment - 1) // alignment) * alignment


class TensorLiveness(BaseModel):
    """Activation lifetime interval and greedy-planned SRAM offset for a single tensor."""

    model_config = ConfigDict(extra="forbid")

    tensor_index: int
    name: str
    raw_bytes: int
    aligned_bytes: int
    first_live_step: int
    last_live_step: int
    offset_bytes: int

    @model_validator(mode="after")
    def _validate_alignment_and_interval(self) -> TensorLiveness:
        if self.raw_bytes < 0 or self.aligned_bytes < self.raw_bytes:
            raise ValueError("aligned_bytes must be >= raw_bytes >= 0")
        if self.aligned_bytes % ARENA_ALIGNMENT_BYTES != 0:
            raise ValueError(f"aligned_bytes must be a multiple of {ARENA_ALIGNMENT_BYTES}")
        if self.offset_bytes < 0 or self.offset_bytes % ARENA_ALIGNMENT_BYTES != 0:
            raise ValueError(f"offset_bytes must be non-negative and {ARENA_ALIGNMENT_BYTES}B")
        if self.first_live_step > self.last_live_step:
            raise ValueError("first_live_step must be <= last_live_step")
        return self


class OperatorStepEstimate(BaseModel):
    """Per-operator execution-step memory and compute metrics."""

    model_config = ConfigDict(extra="forbid")

    index: int
    builtin_code: str
    version: int
    custom_op_name: str | None = None
    output_size_bytes: int
    live_set_bytes: int
    macs: int
    flops: int
    is_peak: bool = False


class ArenaEstimateResult(BaseModel):
    """Complete static arena estimate bundle enforcing lower_bound <= planned_bytes."""

    model_config = ConfigDict(extra="forbid")

    lower_bound_bytes: int
    planned_bytes: int
    packed_activation_bytes: int
    per_tensor_overhead_bytes: int = PER_TENSOR_OVERHEAD_BYTES
    overhead_bytes: int
    alignment_bytes: int = ARENA_ALIGNMENT_BYTES
    persistent_buffers_bytes: int = 0
    scratch_buffers_estimate_bytes: int = 0
    peak_operator_index: int | None = None
    total_macs: int = 0
    total_flops: int = 0
    has_dynamic_shapes: bool = False
    liveness: list[TensorLiveness] = Field(default_factory=list)
    operator_steps: list[OperatorStepEstimate] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_invariants(self) -> ArenaEstimateResult:
        if self.alignment_bytes != ARENA_ALIGNMENT_BYTES:
            raise ValueError(f"alignment_bytes must be {ARENA_ALIGNMENT_BYTES}")
        if self.per_tensor_overhead_bytes != PER_TENSOR_OVERHEAD_BYTES:
            raise ValueError(f"per_tensor_overhead_bytes must be {PER_TENSOR_OVERHEAD_BYTES}")
        if self.planned_bytes != self.packed_activation_bytes + self.overhead_bytes:
            raise ValueError("planned_bytes must equal packed_activation_bytes + overhead_bytes")
        if not (self.lower_bound_bytes <= self.packed_activation_bytes <= self.planned_bytes):
            raise ValueError(
                "Arena monotonicity violated: require "
                "lower_bound_bytes <= packed_activation_bytes <= planned_bytes"
            )
        return self


def _norm_shape(tensor: FlatBufferTensorInfo) -> list[int]:
    return [dim if dim > 0 else 1 for dim in tensor.shape]


def _tensor_at_raw(
    op: FlatBufferOperatorInfo,
    slot: int,
    tensors_by_index: dict[int, FlatBufferTensorInfo],
) -> FlatBufferTensorInfo | None:
    if slot < 0 or slot >= len(op.raw_input_indices):
        return None
    tensor_idx = op.raw_input_indices[slot]
    if tensor_idx < 0:
        return None
    return tensors_by_index.get(tensor_idx)


def _first_output(
    op: FlatBufferOperatorInfo,
    tensors_by_index: dict[int, FlatBufferTensorInfo],
) -> FlatBufferTensorInfo | None:
    for tensor_idx in op.output_indices:
        found = tensors_by_index.get(tensor_idx)
        if found is not None:
            return found
    return None


def compute_operator_macs_flops(
    op: FlatBufferOperatorInfo,
    tensors_by_index: dict[int, FlatBufferTensorInfo],
) -> tuple[int, int]:
    """Compute analytical static (MACs, FLOPs) from operator type, options, and tensor shapes."""
    out_t = _first_output(op, tensors_by_index)
    if out_t is None:
        return 0, 0

    out_elems = max(0, out_t.element_count)
    out_shape = _norm_shape(out_t)
    code = op.builtin_code.upper()

    if code == "CONV_2D":
        flt_t = _tensor_at_raw(op, 1, tensors_by_index)
        if flt_t is not None and len(out_shape) >= 4:
            flt_s = _norm_shape(flt_t)
            if len(flt_s) >= 4:
                macs = out_elems * flt_s[1] * flt_s[2] * flt_s[3]
                return macs, 2 * macs

    if code == "DEPTHWISE_CONV_2D":
        flt_t = _tensor_at_raw(op, 1, tensors_by_index)
        if flt_t is not None and len(out_shape) >= 4:
            flt_s = _norm_shape(flt_t)
            if len(flt_s) >= 4:
                macs = out_elems * flt_s[1] * flt_s[2]
                return macs, 2 * macs

    if code == "TRANSPOSE_CONV":
        flt_t = _tensor_at_raw(op, 1, tensors_by_index)
        in_t = _tensor_at_raw(op, 2, tensors_by_index)
        if flt_t is not None and in_t is not None:
            flt_s = _norm_shape(flt_t)
            if len(flt_s) >= 4:
                macs = max(0, in_t.element_count) * flt_s[1] * flt_s[2] * flt_s[0]
                return macs, 2 * macs

    if code == "FULLY_CONNECTED":
        w_t = _tensor_at_raw(op, 1, tensors_by_index)
        if w_t is not None:
            w_s = _norm_shape(w_t)
            if len(w_s) >= 2:
                macs = out_elems * w_s[1]
                return macs, 2 * macs

    if code == "BATCH_MATMUL":
        lhs_t = _tensor_at_raw(op, 0, tensors_by_index)
        rhs_t = _tensor_at_raw(op, 1, tensors_by_index)
        if lhs_t is not None and rhs_t is not None:
            lhs_s = _norm_shape(lhs_t)
            rhs_s = _norm_shape(rhs_t)
            if len(lhs_s) >= 2 and len(rhs_s) >= 2:
                adj_x = bool(op.builtin_options.get("adj_x", False))
                adj_y = bool(op.builtin_options.get("adj_y", False))
                m_dim = lhs_s[-1] if adj_x else lhs_s[-2]
                k_dim = lhs_s[-2] if adj_x else lhs_s[-1]
                n_dim = rhs_s[-2] if adj_y else rhs_s[-1]
                batch = math.prod(out_shape[:-2]) if len(out_shape) > 2 else 1
                macs = batch * m_dim * n_dim * k_dim
                return macs, 2 * macs

    if code in _POOLING_OPS:
        fw = max(1, int(op.builtin_options.get("filter_width", 1)))
        fh = max(1, int(op.builtin_options.get("filter_height", 1)))
        return 0, out_elems * fw * fh

    if code in _REDUCTION_OPS:
        in_t = _tensor_at_raw(op, 0, tensors_by_index)
        return 0, max(0, in_t.element_count) if in_t is not None else out_elems

    if code in _ELEMENTWISE_FLOP_OPS:
        return 0, out_elems

    return 0, 0


def _compute_activation_liveness_bounds(
    inspection: TfliteModelInspection,
    tensors_by_index: dict[int, FlatBufferTensorInfo],
) -> dict[int, tuple[int, int]]:
    bounds: dict[int, tuple[int, int]] = {}

    def _record(tensor_idx: int, step: int) -> None:
        info = tensors_by_index.get(tensor_idx)
        if info is None or info.is_constant or info.is_variable:
            return
        if tensor_idx not in bounds:
            bounds[tensor_idx] = (step, step)
        else:
            prev_first, prev_last = bounds[tensor_idx]
            bounds[tensor_idx] = (min(prev_first, step), max(prev_last, step))

    operators = inspection.primary_subgraph_operators
    if not operators:
        for idx in (*inspection.subgraph_input_indices, *inspection.subgraph_output_indices):
            _record(idx, 0)
        return bounds

    last_step = len(operators) - 1
    for idx in inspection.subgraph_input_indices:
        _record(idx, 0)
    for step, op in enumerate(operators):
        for idx in op.input_indices:
            _record(idx, step)
        for idx in op.output_indices:
            _record(idx, step)
    for idx in inspection.subgraph_output_indices:
        _record(idx, last_step)

    return bounds


def _greedy_pack_activations(
    bounds: dict[int, tuple[int, int]],
    tensors_by_index: dict[int, FlatBufferTensorInfo],
) -> tuple[list[TensorLiveness], int]:
    """Place transient activations using TFLM-style greedy-by-size 16-byte-aligned packing."""
    candidates: list[tuple[int, str, int, int, int, int]] = []
    for tensor_idx, (first, last) in bounds.items():
        info = tensors_by_index[tensor_idx]
        raw_bytes = max(0, info.byte_size)
        aligned_bytes = align_up(raw_bytes)
        candidates.append((tensor_idx, info.name, raw_bytes, aligned_bytes, first, last))

    candidates.sort(key=lambda item: (-item[3], -(item[5] - item[4]), item[4], item[0]))

    placed_spans: list[tuple[int, int, int, int]] = []
    placements: list[TensorLiveness] = []
    max_end = 0

    for tensor_idx, name, raw_bytes, aligned_bytes, first, last in candidates:
        collisions = sorted(
            (p_start, p_end)
            for p_first, p_last, p_start, p_end in placed_spans
            if p_first <= last and first <= p_last
        )
        offset = 0
        for used_start, used_end in collisions:
            if offset + aligned_bytes <= used_start:
                break
            if used_end > offset:
                offset = align_up(used_end)

        end_offset = offset + aligned_bytes
        placed_spans.append((first, last, offset, end_offset))
        max_end = max(max_end, end_offset)
        placements.append(
            TensorLiveness(
                tensor_index=tensor_idx,
                name=name,
                raw_bytes=raw_bytes,
                aligned_bytes=aligned_bytes,
                first_live_step=first,
                last_live_step=last,
                offset_bytes=offset,
            )
        )

    placements.sort(key=lambda item: item.tensor_index)
    return placements, max_end


def estimate_tensor_arena(inspection: TfliteModelInspection) -> ArenaEstimateResult:
    """Compute dual static arena estimates, persistent buffers, and per-op compute/live metrics."""
    primary_tensors = inspection.primary_subgraph_tensors
    primary_ops = inspection.primary_subgraph_operators
    tensors_by_index = {t.index: t for t in primary_tensors}

    has_dynamic_shapes = any(t.has_dynamic_shape for t in primary_tensors)
    persistent_buffers_bytes = sum(
        align_up(max(0, t.byte_size))
        for t in primary_tensors
        if not t.is_constant and t.is_variable
    )

    bounds = _compute_activation_liveness_bounds(inspection, tensors_by_index)
    liveness, packed_activation_bytes = _greedy_pack_activations(bounds, tensors_by_index)

    overhead_bytes = len(primary_tensors) * PER_TENSOR_OVERHEAD_BYTES
    planned_bytes = packed_activation_bytes + overhead_bytes

    if not primary_ops:
        lower_bound_bytes = sum(item.raw_bytes for item in liveness)
        return ArenaEstimateResult(
            lower_bound_bytes=lower_bound_bytes,
            planned_bytes=planned_bytes,
            packed_activation_bytes=packed_activation_bytes,
            per_tensor_overhead_bytes=PER_TENSOR_OVERHEAD_BYTES,
            overhead_bytes=overhead_bytes,
            alignment_bytes=ARENA_ALIGNMENT_BYTES,
            persistent_buffers_bytes=persistent_buffers_bytes,
            scratch_buffers_estimate_bytes=0,
            peak_operator_index=None,
            total_macs=0,
            total_flops=0,
            has_dynamic_shapes=has_dynamic_shapes,
            liveness=liveness,
            operator_steps=[],
        )

    raw_steps: list[tuple[int, FlatBufferOperatorInfo, int, int, int, int]] = []
    max_live_bytes = -1
    peak_op_idx = 0
    total_macs = 0
    total_flops = 0

    for step, op in enumerate(primary_ops):
        out_size = sum(
            max(0, tensors_by_index[idx].byte_size)
            for idx in op.output_indices
            if idx in tensors_by_index and not tensors_by_index[idx].is_constant
        )
        live_bytes = sum(
            item.raw_bytes
            for item in liveness
            if item.first_live_step <= step <= item.last_live_step
        )
        macs, flops = compute_operator_macs_flops(op, tensors_by_index)
        total_macs += macs
        total_flops += flops
        if live_bytes > max_live_bytes:
            max_live_bytes = live_bytes
            peak_op_idx = op.index
        raw_steps.append((step, op, out_size, live_bytes, macs, flops))

    lower_bound_bytes = max(0, max_live_bytes)
    operator_steps = [
        OperatorStepEstimate(
            index=op.index,
            builtin_code=op.builtin_code or op.opcode_name,
            version=op.version,
            custom_op_name=op.custom_op_name,
            output_size_bytes=out_size,
            live_set_bytes=live_bytes,
            macs=macs,
            flops=flops,
            is_peak=(op.index == peak_op_idx),
        )
        for _step, op, out_size, live_bytes, macs, flops in raw_steps
    ]

    return ArenaEstimateResult(
        lower_bound_bytes=lower_bound_bytes,
        planned_bytes=planned_bytes,
        packed_activation_bytes=packed_activation_bytes,
        per_tensor_overhead_bytes=PER_TENSOR_OVERHEAD_BYTES,
        overhead_bytes=overhead_bytes,
        alignment_bytes=ARENA_ALIGNMENT_BYTES,
        persistent_buffers_bytes=persistent_buffers_bytes,
        scratch_buffers_estimate_bytes=0,
        peak_operator_index=peak_op_idx,
        total_macs=total_macs,
        total_flops=total_flops,
        has_dynamic_shapes=has_dynamic_shapes,
        liveness=liveness,
        operator_steps=operator_steps,
    )
