"""Pydantic schemas and builders for firmware bundle model_metadata.json (v1.1.0)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from edgeforge_core.export_codegen import (
    build_model_symbol_name,
    build_operator_resolver_snippet,
)
from edgeforge_core.provenance import (
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    SHA256_PATTERN,
    LimitingResource,
    OperatorClassification,
    ProfileReport,
    TargetVerdictStatus,
    VariantName,
)
from edgeforge_core.tflite_flatbuffer import FlatBufferTensorInfo, TfliteModelInspection

if TYPE_CHECKING:
    from edgeforge_core.manifest import ZooModelManifest
    from edgeforge_core.ops_compat import TflmOpsCatalog

C_IDENTIFIER_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
McuReadyStatus = Literal["MCU-READY", "NOT MCU-READY"]
DTYPE_64BIT: frozenset[str] = frozenset({"INT64", "FLOAT64", "UINT64", "COMPLEX128"})


class ModelMetadataTensor(BaseModel):
    """Input/output tensor descriptor conforming to model-metadata $defs/io_tensor."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    shape: list[int] = Field(min_length=1)
    dtype: str = Field(min_length=1)
    scale: list[float] | None = None
    zero_point: list[int] | None = None
    per_channel: bool = False

    @field_validator("shape")
    @classmethod
    def _validate_shape_dims(cls, value: list[int]) -> list[int]:
        if any(dim < -1 for dim in value):
            raise ValueError("tensor shape dimensions must all be integers >= -1")
        return value

    @field_validator("scale")
    @classmethod
    def _validate_scale(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("tensor scale array must contain at least one positive finite float")
        if any(not math.isfinite(item) or item <= 0.0 for item in value):
            raise ValueError("tensor scale values must all be finite floats > 0")
        return value

    @field_validator("zero_point")
    @classmethod
    def _validate_zero_point(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if len(value) == 0:
            raise ValueError("tensor zero_point array must contain at least one integer")
        return value


class ModelMetadataPreprocess(BaseModel):
    """Single-source-of-truth preprocessing specification from zoo manifest."""

    model_config = ConfigDict(extra="forbid")

    resize_mode: Literal["bilinear", "letterbox", "nearest", "none"]
    keep_aspect: bool
    color_order: Literal["RGB", "BGR", "GRAY", "NONE"]
    mean: list[float] = Field(min_length=1)
    std: list[float] = Field(min_length=1)
    scale: float = Field(gt=0.0, allow_inf_nan=False)

    @field_validator("mean")
    @classmethod
    def _validate_finite_mean(cls, value: list[float]) -> list[float]:
        if any(not math.isfinite(item) for item in value):
            raise ValueError("preprocess.mean values must all be finite floats")
        return value

    @field_validator("std")
    @classmethod
    def _validate_positive_std(cls, value: list[float]) -> list[float]:
        if any(not math.isfinite(item) or item <= 0.0 for item in value):
            raise ValueError("preprocess.std values must all be finite floats > 0")
        return value


class ModelMetadataOperator(BaseModel):
    """Per-operator compatibility and resolver entry in model_metadata.json."""

    model_config = ConfigDict(extra="forbid")

    builtin_code: str = Field(min_length=1)
    version: int = Field(ge=1)
    custom_op_name: str | None = None
    classification: OperatorClassification
    resolver_method: str | None = None
    remediation_hint: str | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_unset_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if "resolver_method" not in self.model_fields_set and data.get("resolver_method") is None:
            data.pop("resolver_method", None)
        if "remediation_hint" not in self.model_fields_set and data.get("remediation_hint") is None:
            data.pop("remediation_hint", None)
        return data


class ModelMetadataArenaEstimates(BaseModel):
    """Segregated static tensor arena estimates labeled as estimate."""

    model_config = ConfigDict(extra="forbid")

    lower_bound_bytes: int = Field(ge=0)
    planned_estimate_bytes: int = Field(ge=0)
    label: Literal["estimate"] = "estimate"
    alignment_bytes: Literal[16] = 16


class ModelMetadataFlashEstimate(BaseModel):
    """Segregated Flash footprint estimate never folded into SRAM arena."""

    model_config = ConfigDict(extra="forbid")

    bytes: int = Field(ge=1)
    label: Literal["estimate"] = "estimate"
    folded_into_arena: Literal[False] = False


class ModelMetadataTargetVerdict(BaseModel):
    """Per-target static MCU fit verdict summary in model_metadata.json."""

    model_config = ConfigDict(extra="forbid")

    target_name: str = Field(pattern=SAFE_ID_PATTERN)
    verdict: TargetVerdictStatus
    verdict_label: str = Field(min_length=1)
    margin_pct: float = Field(allow_inf_nan=False)
    limiting_resource: LimitingResource


class ModelMetadataReport(BaseModel):
    """Firmware bundle model_metadata.json conforming to model-metadata v1.1.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.1.0", pattern=SEMVER_PATTERN)
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    variant: VariantName
    model_sha256: str = Field(pattern=SHA256_PATTERN)
    model_filename: str | None = Field(default=None, min_length=1)
    model_size_bytes: int | None = Field(default=None, ge=1)
    c_symbol_name: str | None = Field(default=None, pattern=C_IDENTIFIER_PATTERN)
    c_length_symbol: str | None = Field(default=None, pattern=C_IDENTIFIER_PATTERN)
    tool_version: str | None = Field(default=None, min_length=1)
    tflm_ops_list_version: str | None = Field(default=None, min_length=1)
    generated_at_utc: str | None = Field(default=None, min_length=1)
    analysis_mode: Literal["static_analysis_only"] = "static_analysis_only"
    estimate_disclaimer: str | None = Field(default=None, min_length=1)
    inputs: list[ModelMetadataTensor] = Field(min_length=1)
    outputs: list[ModelMetadataTensor] = Field(min_length=1)
    preprocess: ModelMetadataPreprocess
    labels: list[str]
    operators: list[ModelMetadataOperator]
    arena_estimates: ModelMetadataArenaEstimates
    flash_estimate: ModelMetadataFlashEstimate
    target_verdicts: list[ModelMetadataTargetVerdict] = Field(default_factory=list)
    operator_resolver_snippet: str = Field(min_length=1)
    mcu_ready: bool
    mcu_ready_status: McuReadyStatus | None = None
    mcu_ready_reasons: list[str]

    @field_validator("labels")
    @classmethod
    def _validate_nonempty_labels(cls, value: list[str]) -> list[str]:
        if any(not item for item in value):
            raise ValueError("labels entries must be non-empty strings")
        return value

    @field_validator("mcu_ready_reasons")
    @classmethod
    def _validate_nonempty_reasons(cls, value: list[str]) -> list[str]:
        if any(not item for item in value):
            raise ValueError("mcu_ready_reasons entries must be non-empty strings")
        return value

    @model_validator(mode="after")
    def _validate_invariants(self) -> ModelMetadataReport:
        has_unsupported = any(
            op.classification in ("UNSUPPORTED", "UNKNOWN") for op in self.operators
        )
        if has_unsupported and self.mcu_ready:
            raise ValueError("mcu_ready must be False when any operator is UNSUPPORTED or UNKNOWN")
        if not self.mcu_ready and not self.mcu_ready_reasons:
            raise ValueError("mcu_ready_reasons must be non-empty when mcu_ready is False")
        if self.mcu_ready_status is not None:
            expected_status: McuReadyStatus = "MCU-READY" if self.mcu_ready else "NOT MCU-READY"
            if self.mcu_ready_status != expected_status:
                raise ValueError(
                    f"mcu_ready_status must be {expected_status!r} when mcu_ready={self.mcu_ready}"
                )
        if (
            self.c_symbol_name is not None
            and self.c_length_symbol is not None
            and self.c_length_symbol != f"{self.c_symbol_name}_len"
        ):
            raise ValueError(
                f"c_length_symbol must equal '{self.c_symbol_name}_len', "
                f"got {self.c_length_symbol!r}"
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "model_filename",
            "model_size_bytes",
            "c_symbol_name",
            "c_length_symbol",
            "tool_version",
            "tflm_ops_list_version",
            "generated_at_utc",
            "estimate_disclaimer",
            "mcu_ready_status",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


def extract_io_tensors(tensors: Sequence[FlatBufferTensorInfo]) -> list[ModelMetadataTensor]:
    """Convert FlatBuffer tensor metadata to ModelMetadataTensor descriptors."""
    result: list[ModelMetadataTensor] = []
    for tensor in tensors:
        quant = tensor.quantization
        if quant is not None and quant.scales:
            scales: list[float] | None = list(quant.scales)
            zero_points: list[int] | None = (
                list(quant.zero_points) if quant.zero_points else [0] * len(quant.scales)
            )
            per_channel = bool(quant.per_channel)
        else:
            scales = None
            zero_points = None
            per_channel = False

        shape = list(tensor.shape) if tensor.shape else [1]
        result.append(
            ModelMetadataTensor(
                name=tensor.name or f"tensor_{tensor.index}",
                shape=shape,
                dtype=tensor.dtype.lower(),
                scale=scales,
                zero_point=zero_points,
                per_channel=per_channel,
            )
        )
    return result


def evaluate_mcu_readiness(
    *,
    profile: ProfileReport,
    inspection: TfliteModelInspection,
    catalog: TflmOpsCatalog | None = None,
) -> tuple[bool, McuReadyStatus, list[str]]:
    """Determine MCU-READY vs NOT MCU-READY status and explicit reasons."""
    reasons: list[str] = []

    for op in profile.operators:
        if op.classification in ("UNSUPPORTED", "UNKNOWN"):
            if op.builtin_code == "CUSTOM" and op.custom_op_name:
                op_label = f"CUSTOM ({op.custom_op_name})"
            else:
                op_label = op.custom_op_name or op.builtin_code
            hint_suffix = f" ({op.remediation_hint})" if op.remediation_hint else ""
            reasons.append(
                f"Operator #{op.index} {op_label} is {op.classification} in TFLite Micro"
                f"{hint_suffix}."
            )
        elif catalog is not None:
            cat_entry = catalog.tflm_supported_ops.get(op.builtin_code)
            if cat_entry is None or not cat_entry.resolver_method:
                reasons.append(
                    f"Operator #{op.index} {op.builtin_code} has no TFLite Micro resolver "
                    f"method in catalog {catalog.tflm_version}."
                )

    subgraph_tensors = inspection.primary_subgraph_tensors or inspection.tensors
    dynamic_names = [
        tensor.name or f"tensor_{tensor.index}"
        for tensor in subgraph_tensors
        if tensor.has_dynamic_shape
    ]
    if dynamic_names:
        joined = ", ".join(dynamic_names[:5])
        suffix = f" (+{len(dynamic_names) - 5} more)" if len(dynamic_names) > 5 else ""
        reasons.append(f"Model contains dynamic-shape tensor(s): {joined}{suffix}.")

    tensors_64bit = [
        f"{tensor.name or f'tensor_{tensor.index}'} ({tensor.dtype})"
        for tensor in subgraph_tensors
        if tensor.dtype.upper() in DTYPE_64BIT
    ]
    if tensors_64bit:
        joined_64 = ", ".join(tensors_64bit[:5])
        suffix_64 = f" (+{len(tensors_64bit) - 5} more)" if len(tensors_64bit) > 5 else ""
        reasons.append(
            f"Model contains 64-bit tensor(s) unsupported on typical MCUs: {joined_64}{suffix_64}."
        )

    if profile.target_verdicts and all(
        verdict.verdict == "DOES_NOT_FIT" for verdict in profile.target_verdicts
    ):
        target_notes = ", ".join(
            f"{v.target_name} ({v.limiting_resource})" for v in profile.target_verdicts
        )
        reasons.append(f"Static estimates do not fit any evaluated target: {target_notes}.")

    if reasons:
        return False, "NOT MCU-READY", reasons

    op_count = len(profile.operators)
    tflm_ver = profile.tflm_ops_list_version
    fitting = [v.target_name for v in profile.target_verdicts if v.verdict != "DOES_NOT_FIT"]
    targets_note = f"; fits target(s): {', '.join(fitting)}" if fitting else ""
    ready_reason = (
        f"All {op_count} operator(s) are supported by TFLite Micro ({tflm_ver}){targets_note}."
    )
    return True, "MCU-READY", [ready_reason]


def build_model_metadata(
    *,
    inspection: TfliteModelInspection,
    profile: ProfileReport,
    manifest: ZooModelManifest,
    catalog: TflmOpsCatalog,
    generated_at_utc: str,
    tool_version: str,
) -> ModelMetadataReport:
    """Assemble contract-valid ModelMetadataReport from FlatBuffer inspection and ProfileReport."""
    if profile.variant == "unknown":
        raise ValueError("Cannot build model_metadata.json for variant 'unknown'")
    if inspection.model_sha256 and profile.model_sha256 != inspection.model_sha256:
        raise ValueError(
            "Profile model_sha256 does not match inspected .tflite binary "
            f"({profile.model_sha256[:12]} != {inspection.model_sha256[:12]})"
        )
    variant: VariantName = profile.variant

    inputs = extract_io_tensors(inspection.inputs)
    outputs = extract_io_tensors(inspection.outputs)
    if not inputs or not outputs:
        raise ValueError("Model must declare at least one subgraph input and one output tensor")

    operators: list[ModelMetadataOperator] = []
    for op in profile.operators:
        resolver_method: str | None = None
        if op.classification in ("OPTIMIZED", "REFERENCE"):
            cat_entry = catalog.tflm_supported_ops.get(op.builtin_code)
            if cat_entry is not None:
                resolver_method = cat_entry.resolver_method
        operators.append(
            ModelMetadataOperator(
                builtin_code=op.builtin_code,
                version=op.version,
                custom_op_name=op.custom_op_name,
                classification=op.classification,
                resolver_method=resolver_method,
                remediation_hint=op.remediation_hint,
            )
        )

    c_symbol_name = build_model_symbol_name(profile.model_id, variant)
    c_length_symbol = f"{c_symbol_name}_len"
    model_filename = f"model_{profile.model_id}_{variant}.tflite"
    snippet = build_operator_resolver_snippet(operators)
    mcu_ready, mcu_ready_status, mcu_ready_reasons = evaluate_mcu_readiness(
        profile=profile,
        inspection=inspection,
        catalog=catalog,
    )

    return ModelMetadataReport(
        schema_version="1.1.0",
        model_id=profile.model_id,
        run_id=profile.run_id,
        variant=variant,
        model_sha256=profile.model_sha256,
        model_filename=model_filename,
        model_size_bytes=profile.model_file_size_bytes,
        c_symbol_name=c_symbol_name,
        c_length_symbol=c_length_symbol,
        tool_version=tool_version,
        tflm_ops_list_version=profile.tflm_ops_list_version,
        generated_at_utc=generated_at_utc,
        analysis_mode="static_analysis_only",
        estimate_disclaimer=profile.estimate_disclaimer,
        inputs=inputs,
        outputs=outputs,
        preprocess=ModelMetadataPreprocess(
            resize_mode=manifest.preprocess.resize_mode,
            keep_aspect=manifest.preprocess.keep_aspect,
            color_order=manifest.preprocess.color_order,
            mean=list(manifest.preprocess.mean),
            std=list(manifest.preprocess.std),
            scale=manifest.preprocess.scale,
        ),
        labels=list(manifest.output.labels),
        operators=operators,
        arena_estimates=ModelMetadataArenaEstimates(
            lower_bound_bytes=profile.arena_estimates.lower_bound.bytes,
            planned_estimate_bytes=profile.arena_estimates.planned_estimate.bytes,
            label="estimate",
            alignment_bytes=16,
        ),
        flash_estimate=ModelMetadataFlashEstimate(
            bytes=profile.flash_estimate.bytes,
            label="estimate",
            folded_into_arena=False,
        ),
        target_verdicts=[
            ModelMetadataTargetVerdict(
                target_name=v.target_name,
                verdict=v.verdict,
                verdict_label=v.verdict_label,
                margin_pct=v.margin_pct,
                limiting_resource=v.limiting_resource,
            )
            for v in profile.target_verdicts
        ],
        operator_resolver_snippet=snippet,
        mcu_ready=mcu_ready,
        mcu_ready_status=mcu_ready_status,
        mcu_ready_reasons=mcu_ready_reasons,
    )
