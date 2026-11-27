"""Pydantic schemas for firmware bundle model_metadata.json (model-metadata v1.1.0)."""

from __future__ import annotations

import math
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from edgeforge_core.provenance import (
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    SHA256_PATTERN,
    LimitingResource,
    OperatorClassification,
    TargetVerdictStatus,
    VariantName,
)

C_IDENTIFIER_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]*$"
McuReadyStatus = Literal["MCU-READY", "NOT MCU-READY"]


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
        has_unsupported = any(op.classification == "UNSUPPORTED" for op in self.operators)
        if has_unsupported and self.mcu_ready:
            raise ValueError("mcu_ready must be False when any operator is UNSUPPORTED")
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
