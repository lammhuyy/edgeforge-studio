"""Data-driven TFLite Micro operator compatibility analyzer and hazard detector."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from edgeforge_core._tflite_schema.BuiltinOperator import BUILTIN_OPERATOR_NAME_TO_CC
from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.mcu_targets import McuTargetProfile
from edgeforge_core.provenance import (
    SEMVER_PATTERN,
    SHA256_PATTERN,
    OperatorClassification,
    ProfileVariantName,
)
from edgeforge_core.store import compute_sha256
from edgeforge_core.tflite_flatbuffer import (
    FLOAT_TENSOR_TYPES,
    QUANTIZED_INTEGER_TYPES,
    FlatBufferOperatorInfo,
    FlatBufferTensorInfo,
    TfliteModelInspection,
)

DEFAULT_DATA_DIR: Final[Path] = Path(__file__).resolve().parent / "data"

DTYPE_64BIT: Final[frozenset[str]] = frozenset({"INT64", "FLOAT64", "UINT64", "COMPLEX128"})
CONVERSION_OPS: Final[frozenset[str]] = frozenset({"QUANTIZE", "DEQUANTIZE", "CAST"})

# TFLite v3 FlatBuffer operand-slot layouts (schema semantics only; op support comes from catalog).
# Mapping: opcode -> (activation_slot, weight_slot, optional_bias_slot, int32_param_slots)
_WEIGHTED_OP_SLOTS: Final[dict[str, tuple[int, int, int | None, tuple[int, ...]]]] = {
    "CONV_2D": (0, 1, 2, ()),
    "DEPTHWISE_CONV_2D": (0, 1, 2, ()),
    "FULLY_CONNECTED": (0, 1, 2, ()),
    "TRANSPOSE_CONV": (2, 1, 3, (0,)),
    "BATCH_MATMUL": (0, 1, None, ()),
    "SVDF": (0, 1, 3, ()),
    "UNIDIRECTIONAL_SEQUENCE_LSTM": (0, 1, None, ()),
}

_INT32_PARAM_INPUT_SLOTS: Final[dict[str, tuple[int, ...]]] = {
    "TRANSPOSE": (1,),
    "BATCH_TO_SPACE_ND": (1, 2),
    "SPACE_TO_BATCH_ND": (1, 2),
    "PAD": (1,),
    "PADV2": (1,),
    "MIRROR_PAD": (1,),
    "MEAN": (1,),
    "SUM": (1,),
    "REDUCE_MAX": (1,),
    "REDUCE_MIN": (1,),
    "REDUCE_ALL": (1,),
    "REDUCE_PROD": (1,),
    "REDUCE_ANY": (1,),
    "ARG_MAX": (1,),
    "ARG_MIN": (1,),
    "CUMSUM": (1,),
    "EXPAND_DIMS": (1,),
    "GATHER": (1,),
    "GATHER_ND": (1,),
    "EMBEDDING_LOOKUP": (0,),
    "RESIZE_BILINEAR": (1,),
    "RESIZE_NEAREST_NEIGHBOR": (1,),
    "REVERSE_V2": (1,),
    "SLICE": (1, 2),
    "STRIDED_SLICE": (1, 2, 3),
    "DYNAMIC_UPDATE_SLICE": (2,),
    "SPLIT": (0,),
    "SPLIT_V": (1, 2),
    "FILL": (0,),
    "RESHAPE": (1,),
    "BROADCAST_TO": (1,),
    "TILE": (1,),
}

_CONTROL_INPUT_SLOTS: Final[dict[str, tuple[int, ...]]] = {
    "READ_VARIABLE": (0,),
    "ASSIGN_VARIABLE": (0,),
    "IF": (0,),
    "SELECT": (0,),
    "SELECT_V2": (0,),
}

_OUTPUT_DTYPE_AGNOSTIC_OPS: Final[frozenset[str]] = frozenset(
    {"READ_VARIABLE", "ASSIGN_VARIABLE", "IF"}
)

_OUTPUT_FIXED_DTYPES: Final[dict[str, frozenset[str]]] = {
    "EQUAL": frozenset({"BOOL"}),
    "NOT_EQUAL": frozenset({"BOOL"}),
    "LESS": frozenset({"BOOL"}),
    "LESS_EQUAL": frozenset({"BOOL"}),
    "GREATER": frozenset({"BOOL"}),
    "GREATER_EQUAL": frozenset({"BOOL"}),
    "ARG_MAX": frozenset({"INT32"}),
    "ARG_MIN": frozenset({"INT32"}),
    "SHAPE": frozenset({"INT32"}),
}


@dataclass(frozen=True)
class _OperandSlots:
    """Resolved semantic roles for an operator's FlatBuffer input/output tensors."""

    data_inputs: list[FlatBufferTensorInfo]
    weight_tensor: FlatBufferTensorInfo | None
    bias_tensor: FlatBufferTensorInfo | None
    int_param_inputs: list[FlatBufferTensorInfo]
    control_inputs: list[FlatBufferTensorInfo]
    data_outputs: list[FlatBufferTensorInfo]
    output_dtype_agnostic: bool = False
    output_fixed_dtypes: frozenset[str] | None = None


WarningCode = Literal[
    "unsupported_builtin",
    "unknown_opcode",
    "custom_op",
    "quantization_leak",
    "tensor_64bit",
    "unsupported_dtype_combo",
    "dynamic_shape",
    "cmsis_nn_unavailable",
    "cmsis_nn_constraint_unmet",
]
WarningSeverity = Literal["error", "warning", "info"]


class TflmOpEntry(BaseModel):
    """Single TFLite Micro builtin operator capability parsed from C++ sources."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    builtin_code: str = Field(pattern=r"^[A-Z0-9_]+$")
    resolver_method: str = Field(pattern=r"^Add[A-Za-z0-9_]+$")
    registration_symbol: str = Field(pattern=r"^Register_[A-Za-z0-9_]+$")
    supported_dtypes: list[str]
    reference_source: str = Field(min_length=1)


class CmsisNnKernelEntry(BaseModel):
    """CMSIS-NN optimized kernel metadata extracted from TFLM kernels/cmsis_nn/*.cc."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    builtin_code: str = Field(pattern=r"^[A-Z0-9_]+$")
    kernel_source: str = Field(min_length=1)
    cmsis_nn_apis: list[str] = Field(min_length=1)
    supported_dtypes: list[str] = Field(min_length=1)
    supported_weight_dtypes: list[str]
    supported_bias_dtypes: list[str]
    requires_dsp: bool
    requires_symmetric_weights: bool
    constraint_notes: list[str] = Field(min_length=1)


class TflmOpsCatalog(BaseModel):
    """Script-generated, versioned TFLM + CMSIS-NN operator catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    tflm_version: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    tflm_commit: str = Field(min_length=1)
    tflm_source_url: str = Field(min_length=1)
    generator_script: str = Field(min_length=1)
    source_files_sha256: str = Field(pattern=SHA256_PATTERN)
    tflm_supported_ops: dict[str, TflmOpEntry] = Field(min_length=1)
    cmsis_nn_ops: dict[str, CmsisNnKernelEntry]

    @model_validator(mode="after")
    def _validate_catalog_consistency(self) -> TflmOpsCatalog:
        for key, entry in self.tflm_supported_ops.items():
            if key != entry.builtin_code:
                raise ValueError(
                    f"tflm_supported_ops key {key!r} does not match builtin_code "
                    f"{entry.builtin_code!r}."
                )
        for key, cmsis_entry in self.cmsis_nn_ops.items():
            if key != cmsis_entry.builtin_code:
                raise ValueError(
                    f"cmsis_nn_ops key {key!r} does not match builtin_code "
                    f"{cmsis_entry.builtin_code!r}."
                )
            if key not in self.tflm_supported_ops:
                raise ValueError(
                    f"cmsis_nn_ops entry {key!r} is not present in tflm_supported_ops."
                )
        return self


class CompatibilityWarning(BaseModel):
    """Actionable operator- or model-level compatibility diagnostic."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: WarningCode
    severity: WarningSeverity
    operator_index: int | None = Field(default=None, ge=0)
    message: str = Field(min_length=1)
    remediation: str = Field(min_length=1)

    @field_validator("message", "remediation")
    @classmethod
    def _require_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("CompatibilityWarning text fields must be non-empty.")
        return value


class OperatorCompatibilityDecision(BaseModel):
    """Per-operator compatibility classification and attached diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    classification: OperatorClassification
    warnings: list[CompatibilityWarning] = Field(default_factory=list)


class ModelCompatibilitySummary(BaseModel):
    """Full model compatibility assessment anchored to a pinned TFLM catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tflm_ops_list_version: str = Field(min_length=1)
    catalog_sha256: str = Field(pattern=SHA256_PATTERN)
    decisions: list[OperatorCompatibilityDecision]
    model_level_warnings: list[CompatibilityWarning] = Field(default_factory=list)
    counts_by_classification: dict[OperatorClassification, int]


def discover_default_catalog_path(data_dir: Path | None = None) -> Path:
    """Locate the single bundled tflm_ops_<version>.json catalog inside data_dir."""
    directory = (data_dir or DEFAULT_DATA_DIR).resolve()
    candidates = sorted(p for p in directory.glob("tflm_ops_*.json") if p.is_file())
    if not candidates:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"No TFLM operator catalog matching 'tflm_ops_*.json' found in {directory}."
                ),
                remediation=(
                    "Run scripts/generate_tflm_ops.py against a TFLite Micro checkout "
                    "to generate the bundled operator catalog JSON."
                ),
            )
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Multiple TFLM operator catalogs found in {directory}: {names}.",
                remediation=(
                    "Keep a single pinned tflm_ops_<version>.json file or pass "
                    "an explicit catalog_path."
                ),
            )
        )
    return candidates[0]


def load_tflm_ops_catalog(catalog_path: Path | None = None) -> tuple[TflmOpsCatalog, str]:
    """Load, validate, and SHA-256 hash a generated TFLM operator catalog JSON."""
    target_path = (
        catalog_path.resolve() if catalog_path is not None else discover_default_catalog_path()
    )
    try:
        raw_text = target_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Failed to read TFLM operator catalog at {target_path}: {exc}",
                raw_log=f"{type(exc).__name__}: {exc}",
                remediation=(
                    "Regenerate the catalog JSON cleanly with scripts/generate_tflm_ops.py "
                    "and ensure the file is readable valid UTF-8 JSON."
                ),
            )
        ) from exc

    try:
        catalog = TflmOpsCatalog.model_validate(payload)
    except ValidationError as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Invalid TFLM operator catalog schema at {target_path}.",
                raw_log=str(exc),
                remediation=(
                    "Regenerate the catalog JSON using scripts/generate_tflm_ops.py so it "
                    "matches the required TflmOpsCatalog schema."
                ),
            )
        ) from exc

    return catalog, compute_sha256(target_path)


def format_remediation_hint(warnings: Sequence[CompatibilityWarning]) -> str | None:
    """Format compatibility warnings deterministically for profile.json remediation_hint."""
    if not warnings:
        return None
    return "; ".join(f"[{w.code}] {w.message} Remediation: {w.remediation}" for w in warnings)


def _tensor_at(tensors: Sequence[FlatBufferTensorInfo], index: int) -> FlatBufferTensorInfo | None:
    if 0 <= index < len(tensors):
        return tensors[index]
    return None


def _unique_op_tensors(
    op: FlatBufferOperatorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
) -> list[FlatBufferTensorInfo]:
    seen: set[int] = set()
    collected: list[FlatBufferTensorInfo] = []
    for idx in (*op.input_indices, *op.output_indices):
        if idx not in seen:
            tensor = _tensor_at(tensors, idx)
            if tensor is not None:
                seen.add(idx)
                collected.append(tensor)
    return collected


def _is_unknown_builtin(op: FlatBufferOperatorInfo) -> bool:
    if op.is_custom or op.opcode_name == "CUSTOM":
        return False
    if op.opcode_name.startswith(("UNKNOWN_BUILTIN_", "BUILTIN_")):
        return True
    return op.opcode_name not in BUILTIN_OPERATOR_NAME_TO_CC


def _resolve_leak_policy(
    tensors: Sequence[FlatBufferTensorInfo],
    inspection: TfliteModelInspection,
    variant: ProfileVariantName | None,
) -> tuple[bool, bool]:
    """Return (leak_check_active, allow_boundary_floatio) for quantization leak analysis."""
    if variant in {"fp32", "fp16"}:
        return False, False
    if variant == "int8_full_floatio":
        return True, True
    if variant in {"int8_full", "int8_dynamic"}:
        return True, False

    has_quant_int = any(
        t.dtype in QUANTIZED_INTEGER_TYPES and t.quantization is not None for t in tensors
    )
    if not has_quant_int:
        return False, False

    sg_in_float = any(
        (t := _tensor_at(tensors, idx)) is not None and t.dtype in FLOAT_TENSOR_TYPES
        for idx in inspection.subgraph_input_indices
    )
    sg_out_float = any(
        (t := _tensor_at(tensors, idx)) is not None and t.dtype in FLOAT_TENSOR_TYPES
        for idx in inspection.subgraph_output_indices
    )
    return True, (sg_in_float or sg_out_float)


def _is_exempt_boundary_floatio(
    op: FlatBufferOperatorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
    inspection: TfliteModelInspection,
) -> bool:
    sg_inputs = set(inspection.subgraph_input_indices)
    sg_outputs = set(inspection.subgraph_output_indices)
    in_tensors = [t for idx in op.input_indices if (t := _tensor_at(tensors, idx)) is not None]
    out_tensors = [t for idx in op.output_indices if (t := _tensor_at(tensors, idx)) is not None]

    if op.opcode_name == "QUANTIZE":
        float_ins = [t for t in in_tensors if t.dtype in FLOAT_TENSOR_TYPES]
        float_outs = [t for t in out_tensors if t.dtype in FLOAT_TENSOR_TYPES]
        return bool(float_ins) and not float_outs and all(t.index in sg_inputs for t in float_ins)

    if op.opcode_name == "DEQUANTIZE":
        float_ins = [t for t in in_tensors if t.dtype in FLOAT_TENSOR_TYPES]
        float_outs = [t for t in out_tensors if t.dtype in FLOAT_TENSOR_TYPES]
        return bool(float_outs) and not float_ins and all(t.index in sg_outputs for t in float_outs)

    return False


def _extract_operand_slots(
    op: FlatBufferOperatorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
) -> _OperandSlots:
    """Resolve data, weight, bias, integer parameter, control, and output tensor roles."""
    raw_inputs = op.raw_input_indices if op.raw_input_indices else op.input_indices

    def _slot_tensor(slot_idx: int) -> FlatBufferTensorInfo | None:
        if 0 <= slot_idx < len(raw_inputs):
            t_idx = raw_inputs[slot_idx]
            if t_idx >= 0:
                return _tensor_at(tensors, t_idx)
        return None

    out_tensors = [t for idx in op.output_indices if (t := _tensor_at(tensors, idx)) is not None]

    weighted_spec = _WEIGHTED_OP_SLOTS.get(op.opcode_name)
    if weighted_spec is not None:
        act_slot, weight_slot, bias_slot, param_slots = weighted_spec
        act_t = _slot_tensor(act_slot)
        data_inputs = [act_t] if act_t is not None else []
        weight_t = _slot_tensor(weight_slot)
        bias_t = _slot_tensor(bias_slot) if bias_slot is not None else None
        int_params = [t for s in param_slots if (t := _slot_tensor(s)) is not None]
        return _OperandSlots(
            data_inputs=data_inputs,
            weight_tensor=weight_t,
            bias_tensor=bias_t,
            int_param_inputs=int_params,
            control_inputs=[],
            data_outputs=out_tensors,
        )

    param_set = set(_INT32_PARAM_INPUT_SLOTS.get(op.opcode_name, ()))
    ctrl_set = set(_CONTROL_INPUT_SLOTS.get(op.opcode_name, ()))
    is_agnostic = op.opcode_name in _OUTPUT_DTYPE_AGNOSTIC_OPS

    data_inputs_list: list[FlatBufferTensorInfo] = []
    int_params_list: list[FlatBufferTensorInfo] = []
    control_inputs_list: list[FlatBufferTensorInfo] = []

    for slot_idx, raw_idx in enumerate(raw_inputs):
        if raw_idx < 0:
            continue
        tensor = _tensor_at(tensors, raw_idx)
        if tensor is None:
            continue
        if slot_idx in ctrl_set:
            control_inputs_list.append(tensor)
        elif slot_idx in param_set:
            int_params_list.append(tensor)
        elif not is_agnostic:
            data_inputs_list.append(tensor)

    return _OperandSlots(
        data_inputs=data_inputs_list,
        weight_tensor=None,
        bias_tensor=None,
        int_param_inputs=int_params_list,
        control_inputs=control_inputs_list,
        data_outputs=out_tensors,
        output_dtype_agnostic=is_agnostic,
        output_fixed_dtypes=_OUTPUT_FIXED_DTYPES.get(op.opcode_name),
    )


def _is_permitted_16x8_int64_bias(
    op: FlatBufferOperatorInfo,
    tensor: FlatBufferTensorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
    cmsis_entry: CmsisNnKernelEntry | None,
) -> bool:
    if tensor.dtype != "INT64" or cmsis_entry is None:
        return False
    if "INT64" not in cmsis_entry.supported_bias_dtypes:
        return False
    slots = _extract_operand_slots(op, tensors)
    if slots.bias_tensor is None or slots.bias_tensor.index != tensor.index:
        return False
    return bool(slots.data_inputs) and slots.data_inputs[0].dtype == "INT16"


def _check_dtype_compatibility(
    op: FlatBufferOperatorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
    tflm_entry: TflmOpEntry,
) -> list[str]:
    """Return human-readable dtype or dtype-combo mismatch reasons against reference kernel."""
    issues: list[str] = []
    supported = set(tflm_entry.supported_dtypes)
    slots = _extract_operand_slots(op, tensors)

    for p_t in slots.int_param_inputs:
        if p_t.dtype not in DTYPE_64BIT and p_t.dtype != "INT32":
            issues.append(
                f"integer parameter tensor '{p_t.name}' has dtype {p_t.dtype}; "
                f"{op.opcode_name} expects INT32"
            )

    if supported:
        for ctrl_t in slots.control_inputs:
            if ctrl_t.dtype not in DTYPE_64BIT and ctrl_t.dtype not in supported:
                issues.append(
                    f"control input dtype {ctrl_t.dtype} (tensor '{ctrl_t.name}') is not "
                    f"supported by {op.opcode_name} "
                    f"(supported: {', '.join(tflm_entry.supported_dtypes)})"
                )
        for in_t in slots.data_inputs:
            if in_t.dtype not in DTYPE_64BIT and in_t.dtype not in supported:
                issues.append(
                    f"activation dtype {in_t.dtype} (tensor '{in_t.name}') is not supported by "
                    f"{op.opcode_name} (supported: {', '.join(tflm_entry.supported_dtypes)})"
                )
        if (
            slots.weight_tensor is not None
            and slots.weight_tensor.dtype not in DTYPE_64BIT
            and slots.weight_tensor.dtype not in supported
        ):
            issues.append(
                f"weight dtype {slots.weight_tensor.dtype} (tensor '{slots.weight_tensor.name}') "
                f"is not supported by {op.opcode_name} "
                f"(supported: {', '.join(tflm_entry.supported_dtypes)})"
            )
        if not slots.output_dtype_agnostic:
            for out_t in slots.data_outputs:
                if out_t.dtype in DTYPE_64BIT:
                    continue
                if slots.output_fixed_dtypes is not None:
                    if out_t.dtype not in slots.output_fixed_dtypes:
                        expected_out = ", ".join(sorted(slots.output_fixed_dtypes))
                        issues.append(
                            f"output dtype {out_t.dtype} (tensor '{out_t.name}') is not "
                            f"supported by {op.opcode_name} (expected: {expected_out})"
                        )
                elif out_t.dtype not in supported:
                    issues.append(
                        f"output dtype {out_t.dtype} (tensor '{out_t.name}') is not supported by "
                        f"{op.opcode_name} (supported: {', '.join(tflm_entry.supported_dtypes)})"
                    )
    elif slots.output_fixed_dtypes is not None and not slots.output_dtype_agnostic:
        expected_out = ", ".join(sorted(slots.output_fixed_dtypes))
        for out_t in slots.data_outputs:
            if out_t.dtype not in DTYPE_64BIT and out_t.dtype not in slots.output_fixed_dtypes:
                issues.append(
                    f"output dtype {out_t.dtype} (tensor '{out_t.name}') is not supported by "
                    f"{op.opcode_name} (expected: {expected_out})"
                )

    if (
        op.opcode_name not in CONVERSION_OPS
        and not slots.output_dtype_agnostic
        and slots.data_inputs
    ):
        act_t = slots.data_inputs[0]
        if act_t.dtype not in DTYPE_64BIT:
            act_is_float = act_t.dtype in FLOAT_TENSOR_TYPES
            act_is_qint = act_t.dtype in QUANTIZED_INTEGER_TYPES

            for other_t in slots.data_inputs[1:]:
                if other_t.dtype not in DTYPE_64BIT and other_t.dtype != act_t.dtype:
                    issues.append(
                        f"mismatched input dtypes {act_t.dtype} and {other_t.dtype} "
                        f"(tensor '{other_t.name}') on {op.opcode_name}"
                    )

            if (w_t := slots.weight_tensor) is not None and w_t.dtype not in DTYPE_64BIT:
                if (act_is_qint and w_t.dtype in FLOAT_TENSOR_TYPES) or (
                    act_is_float and (w_t.dtype in QUANTIZED_INTEGER_TYPES or w_t.dtype == "INT4")
                ):
                    issues.append(
                        f"hybrid {act_t.dtype} activation + {w_t.dtype} weight combo on "
                        f"{op.opcode_name} is unsupported on TFLM"
                    )
                elif act_t.dtype == "INT8" and w_t.dtype == "INT16":
                    issues.append(
                        f"unsupported {act_t.dtype} activation + {w_t.dtype} weight combo on "
                        f"{op.opcode_name}"
                    )
                elif act_is_float and w_t.dtype in FLOAT_TENSOR_TYPES and w_t.dtype != act_t.dtype:
                    issues.append(
                        f"mismatched float {act_t.dtype} activation + {w_t.dtype} weight combo on "
                        f"{op.opcode_name}"
                    )

            if (b_t := slots.bias_tensor) is not None and b_t.dtype not in DTYPE_64BIT:
                if act_is_qint and b_t.dtype != "INT32":
                    issues.append(
                        f"quantized {act_t.dtype} {op.opcode_name} cannot pair with "
                        f"{b_t.dtype} bias"
                    )
                elif act_is_float and b_t.dtype != act_t.dtype:
                    issues.append(
                        f"floating-point {act_t.dtype} {op.opcode_name} cannot pair with "
                        f"{b_t.dtype} bias"
                    )

            if slots.output_fixed_dtypes is None:
                for out_t in slots.data_outputs:
                    if out_t.dtype in DTYPE_64BIT:
                        continue
                    if (act_is_qint and out_t.dtype in FLOAT_TENSOR_TYPES) or (
                        act_is_float and out_t.dtype in QUANTIZED_INTEGER_TYPES
                    ):
                        issues.append(
                            f"mixed {act_t.dtype} input -> {out_t.dtype} output on "
                            f"non-conversion op {op.opcode_name}"
                        )
                    elif (
                        act_is_qint
                        and out_t.dtype in QUANTIZED_INTEGER_TYPES
                        and out_t.dtype != act_t.dtype
                    ):
                        issues.append(
                            f"mismatched quantized precision {act_t.dtype} input -> "
                            f"{out_t.dtype} output on non-conversion op {op.opcode_name}"
                        )
                    elif (
                        act_is_float
                        and out_t.dtype in FLOAT_TENSOR_TYPES
                        and out_t.dtype != act_t.dtype
                    ):
                        issues.append(
                            f"mismatched float precision {act_t.dtype} input -> "
                            f"{out_t.dtype} output on non-conversion op {op.opcode_name}"
                        )

    return issues


def _check_cmsis_nn_constraints(
    op: FlatBufferOperatorInfo,
    tensors: Sequence[FlatBufferTensorInfo],
    cmsis_entry: CmsisNnKernelEntry,
) -> list[str]:
    """Validate activation, weight, bias, and symmetry preconditions for CMSIS-NN fast path."""
    unmet: list[str] = []
    act_supported = set(cmsis_entry.supported_dtypes)
    slots = _extract_operand_slots(op, tensors)

    for in_t in slots.data_inputs:
        if in_t.dtype not in act_supported:
            unmet.append(
                f"input dtype {in_t.dtype} (tensor '{in_t.name}') not in CMSIS-NN dtypes "
                f"{cmsis_entry.supported_dtypes}"
            )
    if len(slots.data_inputs) >= 2:
        primary_dtype = slots.data_inputs[0].dtype
        for other_t in slots.data_inputs[1:]:
            if other_t.dtype != primary_dtype:
                unmet.append(
                    f"secondary input dtype {other_t.dtype} does not match primary input dtype "
                    f"{primary_dtype}"
                )

    for out_t in slots.data_outputs:
        if out_t.dtype not in act_supported:
            unmet.append(
                f"output dtype {out_t.dtype} not in CMSIS-NN dtypes {cmsis_entry.supported_dtypes}"
            )
        elif slots.data_inputs and out_t.dtype != slots.data_inputs[0].dtype:
            unmet.append(
                f"output dtype {out_t.dtype} does not match input dtype "
                f"{slots.data_inputs[0].dtype}"
            )

    if cmsis_entry.supported_weight_dtypes and slots.weight_tensor is not None:
        w_t = slots.weight_tensor
        if w_t.dtype not in set(cmsis_entry.supported_weight_dtypes):
            unmet.append(
                f"weight dtype {w_t.dtype} not in CMSIS-NN weight dtypes "
                f"{cmsis_entry.supported_weight_dtypes}"
            )
        if cmsis_entry.requires_symmetric_weights:
            if w_t.quantization is None:
                unmet.append(
                    f"weight tensor '{w_t.name}' missing symmetric zero_point quantization "
                    "parameters"
                )
            elif any(zp != 0 for zp in w_t.quantization.zero_points):
                unmet.append(
                    f"weight tensor '{w_t.name}' has non-zero zero_point values; "
                    f"{cmsis_entry.kernel_source} requires symmetric weights (zero_point == 0)"
                )

    if cmsis_entry.supported_bias_dtypes and slots.bias_tensor is not None:
        b_t = slots.bias_tensor
        if b_t.dtype not in set(cmsis_entry.supported_bias_dtypes):
            unmet.append(
                f"bias dtype {b_t.dtype} not in CMSIS-NN bias dtypes "
                f"{cmsis_entry.supported_bias_dtypes}"
            )

    return unmet


def analyze_model_compatibility(
    inspection: TfliteModelInspection,
    *,
    catalog: TflmOpsCatalog | None = None,
    catalog_sha256: str | None = None,
    catalog_path: Path | None = None,
    targets: Sequence[McuTargetProfile] | None = None,
    variant: ProfileVariantName | None = None,
) -> ModelCompatibilitySummary:
    """Classify every subgraph operator against a pinned TFLM catalog and MCU target list."""
    if catalog is None:
        loaded_catalog, loaded_sha256 = load_tflm_ops_catalog(catalog_path)
    else:
        loaded_catalog = catalog
        loaded_sha256 = (
            catalog_sha256 if catalog_sha256 is not None else loaded_catalog.source_files_sha256
        )

    tensors = inspection.primary_subgraph_tensors
    operators = inspection.primary_subgraph_operators

    has_targets = bool(targets)
    if targets:
        cmsis_enabled = all(t.cmsis_nn_available for t in targets)
        dsp_enabled = all(t.dsp_available for t in targets)
        target_names = ", ".join(t.name for t in targets)
        cmsis_lacking = [t.name for t in targets if not t.cmsis_nn_available]
        dsp_lacking = [t.name for t in targets if not t.dsp_available]
    else:
        cmsis_enabled = False
        dsp_enabled = False
        target_names = ""
        cmsis_lacking = []
        dsp_lacking = []

    leak_active, allow_boundary_floatio = _resolve_leak_policy(tensors, inspection, variant)

    model_level_warnings: list[CompatibilityWarning] = []
    if not operators:
        for tensor in tensors:
            if tensor.has_dynamic_shape:
                model_level_warnings.append(
                    CompatibilityWarning(
                        code="dynamic_shape",
                        severity="warning",
                        operator_index=None,
                        message=(
                            f"Zero-operator model tensor '{tensor.name}' has dynamic shape "
                            f"{tensor.shape}."
                        ),
                        remediation=(
                            "Re-export with fixed input shape so static arena planning succeeds."
                        ),
                    )
                )
            if tensor.dtype in DTYPE_64BIT:
                model_level_warnings.append(
                    CompatibilityWarning(
                        code="tensor_64bit",
                        severity="warning",
                        operator_index=None,
                        message=(
                            f"Zero-operator model tensor '{tensor.name}' uses 64-bit dtype "
                            f"{tensor.dtype}."
                        ),
                        remediation=(
                            "Cast 64-bit model tensors to 32-bit equivalents at export time."
                        ),
                    )
                )

    decisions: list[OperatorCompatibilityDecision] = []
    counts: dict[OperatorClassification, int] = {
        "OPTIMIZED": 0,
        "REFERENCE": 0,
        "UNSUPPORTED": 0,
        "UNKNOWN": 0,
    }

    for op in operators:
        warnings: list[CompatibilityWarning] = []
        op_tensors = _unique_op_tensors(op, tensors)
        tflm_entry = loaded_catalog.tflm_supported_ops.get(op.opcode_name)
        cmsis_entry = loaded_catalog.cmsis_nn_ops.get(op.opcode_name)

        is_unknown = _is_unknown_builtin(op)
        is_custom = op.is_custom or op.opcode_name == "CUSTOM"
        is_unsupported = False
        force_reference = False

        if is_unknown:
            warnings.append(
                CompatibilityWarning(
                    code="unknown_opcode",
                    severity="error",
                    operator_index=op.index,
                    message=(
                        f"Operator #{op.index} has unmapped builtin opcode '{op.opcode_name}' "
                        f"(numeric code {op.builtin_code})."
                    ),
                    remediation=(
                        "Update the EdgeForge TFLite FlatBuffer schema bindings and regenerate the "
                        f"TFLM catalog via {loaded_catalog.generator_script}, or re-export with "
                        "standard TFLite builtins."
                    ),
                )
            )
        elif is_custom:
            is_unsupported = True
            custom_label = op.custom_op_name or "unnamed_custom_op"
            warnings.append(
                CompatibilityWarning(
                    code="custom_op",
                    severity="error",
                    operator_index=op.index,
                    message=(
                        f"Operator #{op.index} uses custom operator '{custom_label}', absent "
                        f"from standard TFLM builtins ({loaded_catalog.tflm_version})."
                    ),
                    remediation=(
                        f"Replace custom op '{custom_label}' with standard TFLM builtins at "
                        "export time, or register a custom TFLM kernel on firmware target builds."
                    ),
                )
            )
        elif tflm_entry is None:
            is_unsupported = True
            warnings.append(
                CompatibilityWarning(
                    code="unsupported_builtin",
                    severity="error",
                    operator_index=op.index,
                    message=(
                        f"Builtin operator '{op.opcode_name}' (#{op.index}) is not registered in "
                        f"TFLite Micro {loaded_catalog.tflm_version}."
                    ),
                    remediation=(
                        f"Replace '{op.opcode_name}' with TFLM-supported primitives at export time "
                        "or move post-processing / unsupported layers out of the TFLite graph."
                    ),
                )
            )

        # Check tensor and op hazards without short-circuiting so all diagnostics surface.
        for tensor in op_tensors:
            if tensor.dtype in DTYPE_64BIT:
                if _is_permitted_16x8_int64_bias(op, tensor, tensors, cmsis_entry):
                    warnings.append(
                        CompatibilityWarning(
                            code="tensor_64bit",
                            severity="info",
                            operator_index=op.index,
                            message=(
                                f"Operator #{op.index} ({op.opcode_name}) uses permitted 64-bit "
                                f"INT64 bias tensor '{tensor.name}' for 16x8 execution."
                            ),
                            remediation=(
                                "No action needed for 16x8 TFLM/CMSIS-NN targets with "
                                "INT64 bias accumulators."
                            ),
                        )
                    )
                else:
                    is_unsupported = True
                    warnings.append(
                        CompatibilityWarning(
                            code="tensor_64bit",
                            severity="error",
                            operator_index=op.index,
                            message=(
                                f"Operator #{op.index} ({op.opcode_name}) references 64-bit tensor "
                                f"'{tensor.name}' ({tensor.dtype}), unsupported on MCU targets."
                            ),
                            remediation=(
                                f"Cast tensor '{tensor.name}' from {tensor.dtype} to a 32-bit type "
                                "(INT32/FLOAT32) or 8-bit quantized equivalent at export time."
                            ),
                        )
                    )

        if tflm_entry is not None and not is_unknown and not is_custom:
            dtype_issues = _check_dtype_compatibility(op, tensors, tflm_entry)
            if dtype_issues:
                is_unsupported = True
                supported_label = ", ".join(tflm_entry.supported_dtypes) or "INT8/FLOAT32"
                warnings.append(
                    CompatibilityWarning(
                        code="unsupported_dtype_combo",
                        severity="error",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) has incompatible dtypes: "
                            + "; ".join(dtype_issues)
                            + "."
                        ),
                        remediation=(
                            f"Re-quantize or re-export '{op.opcode_name}' with consistent "
                            f"TFLM-supported dtypes ({supported_label})."
                        ),
                    )
                )

        for tensor in op_tensors:
            if tensor.has_dynamic_shape:
                force_reference = True
                warnings.append(
                    CompatibilityWarning(
                        code="dynamic_shape",
                        severity="warning",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) has dynamic-shape tensor "
                            f"'{tensor.name}' {tensor.shape}."
                        ),
                        remediation=(
                            "Re-export with fixed input shape so TFLM static tensor arena "
                            "allocation and kernel scheduling remain bounded."
                        ),
                    )
                )

        if (
            leak_active
            and op.has_float_tensor
            and not (
                allow_boundary_floatio and _is_exempt_boundary_floatio(op, tensors, inspection)
            )
        ):
            force_reference = True
            warnings.append(
                CompatibilityWarning(
                    code="quantization_leak",
                    severity="warning",
                    operator_index=op.index,
                    message=(
                        f"Quantization leak on operator #{op.index} ({op.opcode_name}): executes "
                        "with floating-point tensors inside a quantized INT8 graph."
                    ),
                    remediation=(
                        f"Provide representative INT8 calibration covering '{op.opcode_name}' "
                        "inputs or replace it with an integer-quantizable op at export time."
                    ),
                )
            )

        classification: OperatorClassification
        if is_unknown:
            classification = "UNKNOWN"
        elif is_unsupported:
            classification = "UNSUPPORTED"
        else:
            # Evaluate CMSIS-NN fast-path eligibility strictly from parsed catalog & target caps.
            if cmsis_entry is None:
                ref_src = tflm_entry.reference_source if tflm_entry else "reference"
                classification = "REFERENCE"
                warnings.append(
                    CompatibilityWarning(
                        code="cmsis_nn_unavailable",
                        severity="info",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) uses TFLM portable "
                            f"reference kernel ({ref_src}); no CMSIS-NN kernel exists."
                        ),
                        remediation=(
                            f"Acceptable for non-bottleneck layers; if '{op.opcode_name}' slows "
                            "inference, rewrite at export time using CMSIS-NN ops."
                        ),
                    )
                )
            elif not has_targets:
                classification = "REFERENCE"
                warnings.append(
                    CompatibilityWarning(
                        code="cmsis_nn_unavailable",
                        severity="info",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) classified conservatively as "
                            "REFERENCE because no MCU --target profile was supplied."
                        ),
                        remediation=(
                            "Specify --target <mcu_target> with CMSIS-NN/DSP support enabled to "
                            "verify OPTIMIZED kernel dispatch."
                        ),
                    )
                )
            elif not cmsis_enabled:
                classification = "REFERENCE"
                warnings.append(
                    CompatibilityWarning(
                        code="cmsis_nn_unavailable",
                        severity="warning",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) falls back to REFERENCE "
                            f"because target(s) [{', '.join(cmsis_lacking)}] disable CMSIS-NN."
                        ),
                        remediation=(
                            f"Enable cmsis_nn_available on [{target_names}] or select a CMSIS-NN "
                            "target profile for accelerated integer execution."
                        ),
                    )
                )
            elif cmsis_entry.requires_dsp and not dsp_enabled:
                classification = "REFERENCE"
                warnings.append(
                    CompatibilityWarning(
                        code="cmsis_nn_unavailable",
                        severity="warning",
                        operator_index=op.index,
                        message=(
                            f"Operator #{op.index} ({op.opcode_name}) falls back to REFERENCE "
                            f"because target(s) [{', '.join(dsp_lacking)}] lack DSP SIMD required "
                            f"by {cmsis_entry.kernel_source}."
                        ),
                        remediation=(
                            "Deploy to a DSP-capable target (Cortex-M4/M7/M33 with "
                            "dsp_available=true) to unlock CMSIS-NN SIMD kernels."
                        ),
                    )
                )
            else:
                cmsis_unmet = _check_cmsis_nn_constraints(op, tensors, cmsis_entry)
                if cmsis_unmet:
                    classification = "REFERENCE"
                    warnings.append(
                        CompatibilityWarning(
                            code="cmsis_nn_constraint_unmet",
                            severity="warning",
                            operator_index=op.index,
                            message=(
                                f"Operator #{op.index} ({op.opcode_name}) degrades from CMSIS-NN "
                                f"to REFERENCE: {'; '.join(cmsis_unmet)}."
                            ),
                            remediation=(
                                f"Re-quantize '{op.opcode_name}' with symmetric INT8 per-channel "
                                "weights (zero_point == 0) and INT32 biases (or 16x8 INT16/INT64) "
                                "to match CMSIS-NN kernel constraints."
                            ),
                        )
                    )
                elif force_reference:
                    classification = "REFERENCE"
                else:
                    classification = "OPTIMIZED"

        counts[classification] += 1
        decisions.append(
            OperatorCompatibilityDecision(
                index=op.index,
                classification=classification,
                warnings=warnings,
            )
        )

    return ModelCompatibilitySummary(
        tflm_ops_list_version=loaded_catalog.tflm_version,
        catalog_sha256=loaded_sha256,
        decisions=decisions,
        model_level_warnings=model_level_warnings,
        counts_by_classification=counts,
    )
