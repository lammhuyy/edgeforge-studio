"""Provenance models, toolchain lock loading, and stage manifest utilities."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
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

SAFE_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$"
SHA256_PATTERN = r"^[a-f0-9]{64}$"
SEMVER_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+$"
GIT_SHA_PATTERN = r"^[a-f0-9]{7,40}$"

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOOLCHAIN_LOCK_PATH = PACKAGE_ROOT / "toolchain.lock"

QuantizeMode = Literal["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
QuantizeStageName = Literal[
    "quantize_fp16",
    "quantize_int8_dynamic",
    "quantize_int8_full",
    "quantize_int8_full_floatio",
]
VariantName = Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
ProfileVariantName = Literal[
    "fp32",
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
    "unknown",
]
OperatorClassification = Literal["OPTIMIZED", "REFERENCE", "UNSUPPORTED", "UNKNOWN"]
TargetVerdictStatus = Literal["FITS", "FITS_WITH_MARGIN", "DOES_NOT_FIT"]
LimitingResource = Literal["Flash", "SRAM"]
IoType = Literal["int8", "uint8", "float32"]
LeakPolicy = Literal["flag", "fail"]
SourceFramework = Literal["pytorch", "keras", "onnx"]
SourceExecutionDevice = Literal["cuda", "cpu"]
MetricName = Literal["top1", "top5", "mAP@50", "audio_top1"]

StageName = Literal[
    "source_to_onnx",
    "onnx_to_tflite_fp32",
    "convert",
    "quantize",
    "quantize_fp16",
    "quantize_int8_dynamic",
    "quantize_int8_full",
    "quantize_int8_full_floatio",
    "evaluate",
    "profile",
    "export",
    "pipeline",
    "bench_import",
    "report",
]


class EnvironmentLockSpec(BaseModel):
    """Pinned runtime specification for an isolated Python environment."""

    model_config = ConfigDict(extra="forbid")

    python_version: str = Field(min_length=1)
    packages: dict[str, str] = Field(min_length=1)


class ToolchainLock(BaseModel):
    """Pinned versions across core, torch-export, and tf-convert environments."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    environments: dict[Literal["core", "torch-export", "tf-convert"], EnvironmentLockSpec]

    @model_validator(mode="after")
    def _require_all_three_envs(self) -> ToolchainLock:
        required = {"core", "torch-export", "tf-convert"}
        missing = sorted(required - set(self.environments.keys()))
        if missing:
            raise ValueError(f"toolchain.lock missing required environments: {', '.join(missing)}")
        return self


class ArtifactDigest(BaseModel):
    """Content digest metadata for a stage input or output artifact."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    path_rel: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)
    size_bytes: int = Field(ge=0)


class GitProvenance(BaseModel):
    """Git repository state captured for a stage run."""

    model_config = ConfigDict(extra="forbid")

    commit_sha: str = Field(pattern=GIT_SHA_PATTERN)
    dirty: bool


class RerunComparison(BaseModel):
    """Comparison of output artifact SHA-256 digests against a prior run."""

    model_config = ConfigDict(extra="forbid")

    reference_run_id: str = Field(pattern=SAFE_ID_PATTERN)
    output_hashes_matched: bool
    mismatched_files: list[str]

    @model_validator(mode="after")
    def _validate_mismatch_consistency(self) -> RerunComparison:
        for item in self.mismatched_files:
            if not item:
                raise ValueError("mismatched_files entries must be non-empty strings")
        if self.output_hashes_matched and self.mismatched_files:
            raise ValueError("mismatched_files must be empty when output_hashes_matched is True")
        if not self.output_hashes_matched and not self.mismatched_files:
            raise ValueError(
                "mismatched_files must be non-empty when output_hashes_matched is False"
            )
        return self


class ParityReport(BaseModel):
    """16-sample numerical parity verification record across a conversion boundary."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    boundary: Literal["source_vs_onnx", "onnx_vs_tflite_fp32"]
    seed: int = Field(ge=0)
    sample_count: int = Field(default=16, ge=16, le=16)
    layout_compared: Literal["NHWC", "NCHW", "LOGITS"]
    max_abs_diff: float = Field(ge=0.0, allow_inf_nan=False)
    mean_abs_diff: float = Field(ge=0.0, allow_inf_nan=False)
    threshold_atol: float = Field(gt=0.0, allow_inf_nan=False)
    all_finite: bool
    passed: bool
    failing_sample_indices: list[int]

    @model_validator(mode="after")
    def _validate_parity_invariants(self) -> ParityReport:
        if len(set(self.failing_sample_indices)) != len(self.failing_sample_indices):
            raise ValueError("failing_sample_indices entries must be unique")
        for idx in self.failing_sample_indices:
            if idx < 0 or idx >= self.sample_count:
                raise ValueError(
                    f"failing_sample_indices entry {idx} must be in 0..{self.sample_count - 1}"
                )
        expected_passed = (
            self.all_finite
            and self.max_abs_diff <= self.threshold_atol
            and len(self.failing_sample_indices) == 0
        )
        if self.passed != expected_passed:
            raise ValueError(
                f"ParityReport.passed ({self.passed}) is inconsistent with parity metrics "
                f"(expected {expected_passed})"
            )
        return self


class CorrelationSanitySummary(BaseModel):
    """Compact sanity-correlation summary embedded in variant records."""

    model_config = ConfigDict(extra="forbid")

    metric: Literal["pearson_r"] = "pearson_r"
    correlation: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    threshold_min: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    passed: bool
    disclaimer: Literal["sanity_check_only_not_accuracy_claim"] = (
        "sanity_check_only_not_accuracy_claim"
    )


class CorrelationSanityReport(BaseModel):
    """Deterministic INT8-vs-FP32 output correlation sanity report (not an accuracy claim)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    mode: QuantizeMode
    disclaimer: Literal["sanity_check_only_not_accuracy_claim"] = (
        "sanity_check_only_not_accuracy_claim"
    )
    seed: int = Field(ge=0)
    sample_count: int = Field(default=16, ge=1)
    metric: Literal["pearson_r"] = "pearson_r"
    correlation: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    threshold_min: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    all_finite: bool
    non_degenerate: bool
    passed: bool

    @model_validator(mode="after")
    def _validate_sanity_invariants(self) -> CorrelationSanityReport:
        expected_passed = (
            self.all_finite and self.non_degenerate and self.correlation >= self.threshold_min
        )
        if self.passed != expected_passed:
            raise ValueError(
                f"CorrelationSanityReport.passed ({self.passed}) is inconsistent with "
                f"sanity metrics (expected {expected_passed})"
            )
        return self

    def to_summary(self) -> CorrelationSanitySummary:
        """Convert full correlation report to compact variant record summary."""
        return CorrelationSanitySummary(
            metric=self.metric,
            correlation=self.correlation,
            threshold_min=self.threshold_min,
            passed=self.passed,
            disclaimer=self.disclaimer,
        )


class QuantizationCheckReport(BaseModel):
    """TensorFlow-free FlatBuffer verification report emitted per quantized variant."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    mode: QuantizeMode
    expected_io_dtype: IoType
    actual_input_dtypes: list[str]
    actual_output_dtypes: list[str]
    io_dtype_valid: bool
    quant_params_valid: bool
    quant_param_violations: list[str]
    float_ops_detected: list[str]
    flex_ops_detected: list[str] = Field(default_factory=list)
    leak_policy: LeakPolicy
    status: Literal["passed", "flagged", "failed"]
    mcu_deployable: bool
    mcu_deployable_reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_param_violations_consistency(self) -> QuantizationCheckReport:
        if self.quant_params_valid and self.quant_param_violations:
            raise ValueError("quant_param_violations must be empty when quant_params_valid is True")
        if not self.quant_params_valid and not self.quant_param_violations:
            raise ValueError(
                "quant_param_violations must be non-empty when quant_params_valid is False"
            )
        return self


class QuantizedVariantRecord(BaseModel):
    """Per-variant quantization summary shared by run-record and core-facade v1.2.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    variant: VariantName
    tflite_path_rel: str = Field(min_length=1)
    model_sha256: str = Field(pattern=SHA256_PATTERN)
    file_size_bytes: int = Field(ge=1)
    compression_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    mcu_deployable: bool
    mcu_deployable_reason: str = Field(min_length=1)
    io_type: IoType
    float_ops_detected: list[str] = Field(default_factory=list)
    correlation_sanity: CorrelationSanitySummary | None = None

    @field_validator("float_ops_detected")
    @classmethod
    def _validate_nonempty_op_names(cls, value: list[str]) -> list[str]:
        if any(not op for op in value):
            raise ValueError("float_ops_detected entries must be non-empty strings")
        return value


class OutputTensorQuantizationReport(BaseModel):
    """Per-output quantization parameters, bin-collapse check, and FP32 comparison stats."""

    model_config = ConfigDict(extra="forbid")

    tensor_name: str = Field(min_length=1)
    role: Literal["boxes_norm", "class_scores", "logits", "probabilities"] | None = None
    shape: list[int] = Field(default_factory=list)
    dtype: Literal["float32", "float16", "int8", "uint8"]
    scale: float | None = Field(default=None, allow_inf_nan=False)
    zero_point: int | None = None
    quant_params_valid: bool
    unique_quantized_values: int | None = Field(default=None, ge=0)
    min_unique_bins_required: int | None = Field(default=None, ge=1)
    collapsed: bool
    collapse_reason: str | None = None
    max_abs_diff: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    mean_abs_diff: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    rmse: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    pearson_r: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    all_finite: bool

    @field_validator("shape")
    @classmethod
    def _validate_positive_shape(cls, value: list[int]) -> list[int]:
        if any(dim < 1 for dim in value):
            raise ValueError("OutputTensorQuantizationReport.shape dimensions must be >= 1")
        return value

    @model_validator(mode="after")
    def _validate_collapse_and_quant_invariants(self) -> OutputTensorQuantizationReport:
        if self.collapsed and (
            not isinstance(self.collapse_reason, str) or not self.collapse_reason.strip()
        ):
            raise ValueError("collapse_reason must be a non-empty string when collapsed is True")
        if self.quant_params_valid and self.dtype in ("int8", "uint8"):
            if self.scale is None or not math.isfinite(self.scale) or self.scale <= 0.0:
                raise ValueError(
                    "scale must be finite and > 0 when quant_params_valid is True for int8/uint8"
                )
            if self.zero_point is None:
                raise ValueError(
                    "zero_point must be set when quant_params_valid is True for int8/uint8"
                )
            if self.dtype == "int8" and not (-128 <= self.zero_point <= 127):
                raise ValueError(f"int8 zero_point {self.zero_point} outside [-128, 127]")
            if self.dtype == "uint8" and not (0 <= self.zero_point <= 255):
                raise ValueError(f"uint8 zero_point {self.zero_point} outside [0, 255]")
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "role",
            "scale",
            "zero_point",
            "unique_quantized_values",
            "min_unique_bins_required",
            "collapse_reason",
            "max_abs_diff",
            "mean_abs_diff",
            "rmse",
            "pearson_r",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class DatasetProvenance(BaseModel):
    """Dataset metadata embedded in evaluation.json per run-record v1.5.0."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    split: str = Field(min_length=1)
    sample_count: int = Field(ge=1)
    is_fallback_dataset: bool
    fallback_label: str | None = None
    seed: int | None = Field(default=None, ge=0)
    dataset_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    is_subset: bool | None = None
    subset_label: str | None = None

    @model_validator(mode="after")
    def _validate_fallback_label(self) -> DatasetProvenance:
        if self.is_fallback_dataset and (
            not isinstance(self.fallback_label, str) or not self.fallback_label.strip()
        ):
            raise ValueError(
                "fallback_label must be a non-empty string when is_fallback_dataset is True"
            )
        if self.is_subset is True and (
            not isinstance(self.subset_label, str) or not self.subset_label.strip()
        ):
            raise ValueError("subset_label must be a non-empty string when is_subset is True")
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("seed", "dataset_sha256", "is_subset", "subset_label"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ClassificationMetrics(BaseModel):
    """Classification accuracy percentages (Top-1 and Top-5) in [0.0, 100.0]."""

    model_config = ConfigDict(extra="forbid")

    top1: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)
    top5: float = Field(ge=0.0, le=100.0, allow_inf_nan=False)


class DetectionMetrics(BaseModel):
    """Object detection mAP@50 percentage in [0.0, 100.0]."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    map50: float = Field(alias="mAP@50", ge=0.0, le=100.0, allow_inf_nan=False)

    @model_serializer
    def _serialize_alias(self) -> dict[str, float]:
        return {"mAP@50": self.map50}


MetricsMap = ClassificationMetrics | DetectionMetrics


class ConversionLossRecord(BaseModel):
    """Accuracy gap between source-framework FP32 and CPU TFLite FP32 baselines."""

    model_config = ConfigDict(extra="forbid")

    source_framework: SourceFramework
    metric_name: MetricName = "top1"
    source_fp32_value: float = Field(allow_inf_nan=False)
    tflite_fp32_value: float = Field(allow_inf_nan=False)
    absolute_drop_pp: float = Field(allow_inf_nan=False)
    relative_drop_pct: float = Field(allow_inf_nan=False)
    source_execution_device: SourceExecutionDevice | None = None
    source_eval_wall_time_sec: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    source_metrics: MetricsMap | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("source_execution_device", "source_eval_wall_time_sec", "source_metrics"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class QuantizationLossRecord(BaseModel):
    """Accuracy gap between CPU TFLite FP32 baseline and a precision variant."""

    model_config = ConfigDict(extra="forbid")

    baseline_variant: Literal["fp32"] = "fp32"
    absolute_drop_pp: float = Field(allow_inf_nan=False)
    relative_drop_pct: float = Field(allow_inf_nan=False)


class VariantEvaluationRecord(BaseModel):
    """Per-variant accuracy, size, compression, deployability, and per-output collapse record."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    variant: VariantName
    model_sha256: str = Field(pattern=SHA256_PATTERN)
    metrics: MetricsMap
    primary_metric_name: Literal["top1", "mAP@50"] = "top1"
    quantization_loss: QuantizationLossRecord
    file_size_bytes: int = Field(ge=1)
    compression_ratio: float = Field(gt=0.0, allow_inf_nan=False)
    eval_wall_time_sec: float = Field(ge=0.0, allow_inf_nan=False)
    mcu_deployable: bool
    mcu_deployable_reason: str = Field(min_length=1)
    output_tensors: list[OutputTensorQuantizationReport] | None = Field(default=None, min_length=1)
    collapse_detected: bool | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("output_tensors", "collapse_detected"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class EvaluationReport(BaseModel):
    """Machine-readable evaluation.json report conforming to run-record v1.5.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.3.0", pattern=SEMVER_PATTERN)
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    task: Literal["classification", "detection"] = "classification"
    execution_device: Literal["cpu"] = "cpu"
    dataset_provenance: DatasetProvenance
    conversion_loss: ConversionLossRecord
    variants: list[VariantEvaluationRecord] = Field(min_length=1)
    recommended_variant: VariantName | None = None
    recommended_variant_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_variant_ordering_and_uniqueness(self) -> EvaluationReport:
        if self.variants[0].variant != "fp32":
            raise ValueError("EvaluationReport.variants must begin with the 'fp32' baseline")
        names = [item.variant for item in self.variants]
        if len(set(names)) != len(names):
            raise ValueError("EvaluationReport.variants must not contain duplicate variant names")
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("recommended_variant", "recommended_variant_reason"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class TensorQuantizationEntry(BaseModel):
    """Per-tensor or per-channel affine quantization parameters in profile.json."""

    model_config = ConfigDict(extra="forbid")

    scale: list[float] = Field(min_length=1)
    zero_point: list[int] = Field(min_length=1)
    per_channel: bool

    @field_validator("scale")
    @classmethod
    def _validate_positive_finite_scales(cls, value: list[float]) -> list[float]:
        for idx, scale in enumerate(value):
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError(f"scale[{idx}] must be finite and > 0, got {scale!r}")
        return value


class ProfileTensorEntry(BaseModel):
    """Static tensor metadata row conforming to profile.schema.json v1.4.0."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    name: str = Field(min_length=1)
    shape: list[int] = Field(default_factory=list)
    dtype: str = Field(min_length=1)
    quantization: TensorQuantizationEntry | None = None
    buffer_size_bytes: int = Field(ge=0)
    is_variable: bool | None = None
    is_constant: bool | None = None
    byte_size: int | None = Field(default=None, ge=0)

    @field_validator("shape")
    @classmethod
    def _validate_shape_dims(cls, value: list[int]) -> list[int]:
        for idx, dim in enumerate(value):
            if dim < -1:
                raise ValueError(f"shape[{idx}] must be >= -1, got {dim}")
        return value

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("is_variable", "is_constant", "byte_size"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ProfileOperatorEntry(BaseModel):
    """Execution-ordered operator telemetry row conforming to profile.schema.json v1.4.0."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    builtin_code: str = Field(min_length=1)
    version: int = Field(ge=1)
    custom_op_name: str | None = None
    classification: OperatorClassification = "UNKNOWN"
    remediation_hint: str | None = None
    output_size_bytes: int = Field(ge=0)
    live_set_bytes: int = Field(ge=0)
    macs: int = Field(ge=0)
    flops: int | None = Field(default=None, ge=0)
    is_peak: bool | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("flops", "is_peak"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ArenaLowerBoundEstimate(BaseModel):
    """Theoretical lower-bound tensor arena estimate (max live activation sum)."""

    model_config = ConfigDict(extra="forbid")

    label: Literal["estimate"] = "estimate"
    method: Literal["max_live_activation_sum"] = "max_live_activation_sum"
    bytes: int = Field(ge=0)


class ArenaPlannedEstimate(BaseModel):
    """Greedy-by-size 16-byte aligned planned tensor arena estimate."""

    model_config = ConfigDict(extra="forbid")

    label: Literal["estimate"] = "estimate"
    method: Literal["greedy_by_size"] = "greedy_by_size"
    alignment_bytes: Literal[16] = 16
    bytes: int = Field(ge=0)
    packed_activation_bytes: int | None = Field(default=None, ge=0)
    per_tensor_overhead_bytes: int | None = Field(default=None, ge=0)
    overhead_bytes: int | None = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "packed_activation_bytes",
            "per_tensor_overhead_bytes",
            "overhead_bytes",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ArenaEstimatesSection(BaseModel):
    """Dual labeled SRAM arena estimates with explicit non-captured scratch disclosure."""

    model_config = ConfigDict(extra="forbid")

    lower_bound: ArenaLowerBoundEstimate
    planned_estimate: ArenaPlannedEstimate
    scratch_and_interpreter_captured: Literal[False] = False
    persistent_buffers_bytes: int | None = Field(default=None, ge=0)
    scratch_buffers_estimate_bytes: int | None = Field(default=None, ge=0)
    persistent_and_scratch_note: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ArenaEstimatesSection:
        if self.lower_bound.bytes > self.planned_estimate.bytes:
            raise ValueError(
                f"lower_bound.bytes ({self.lower_bound.bytes}) must be <= "
                f"planned_estimate.bytes ({self.planned_estimate.bytes})"
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "persistent_buffers_bytes",
            "scratch_buffers_estimate_bytes",
            "persistent_and_scratch_note",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class FlashEstimateSection(BaseModel):
    """Flash model size estimate segregated from SRAM tensor arena."""

    model_config = ConfigDict(extra="forbid")

    label: Literal["estimate"] = "estimate"
    bytes: int = Field(ge=1)
    folded_into_arena: Literal[False] = False


class TargetVerdictEntry(BaseModel):
    """MCU target fit verdict entry conforming to profile.schema.json."""

    model_config = ConfigDict(extra="forbid")

    target_name: str = Field(pattern=SAFE_ID_PATTERN)
    verdict: TargetVerdictStatus
    verdict_label: str = Field(min_length=1)
    margin_pct: float = Field(allow_inf_nan=False)
    margin_threshold_pct: float = Field(gt=0.0, allow_inf_nan=False)
    limiting_resource: LimitingResource
    flash_used_bytes: int = Field(ge=0)
    flash_budget_bytes: int = Field(ge=1)
    sram_used_bytes: int = Field(ge=0)
    sram_available_bytes: int = Field(ge=1)


class ProfileReport(BaseModel):
    """Machine-readable profile.json report conforming to run-record v1.4.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.4.0", pattern=SEMVER_PATTERN)
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    variant: ProfileVariantName
    model_sha256: str = Field(pattern=SHA256_PATTERN)
    analysis_mode: Literal["static_analysis_only"] = "static_analysis_only"
    estimate_disclaimer: str = Field(min_length=1)
    tflm_ops_list_version: str = Field(default="not_evaluated", min_length=1)
    model_file_size_bytes: int = Field(ge=1)
    parameter_count: int = Field(ge=0)
    total_buffer_bytes: int = Field(ge=0)
    subgraph_inputs: list[int] | None = None
    subgraph_outputs: list[int] | None = None
    peak_operator_index: int | None = Field(default=None, ge=0)
    total_macs: int | None = Field(default=None, ge=0)
    total_flops: int | None = Field(default=None, ge=0)
    operators: list[ProfileOperatorEntry]
    tensors: list[ProfileTensorEntry] = Field(min_length=1)
    arena_estimates: ArenaEstimatesSection
    flash_estimate: FlashEstimateSection
    target_verdicts: list[TargetVerdictEntry] = Field(default_factory=list)

    @field_validator("subgraph_inputs", "subgraph_outputs")
    @classmethod
    def _validate_non_negative_indices(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        for idx, tensor_index in enumerate(value):
            if tensor_index < 0:
                raise ValueError(f"subgraph tensor index [{idx}] must be >= 0, got {tensor_index}")
        return value

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "subgraph_inputs",
            "subgraph_outputs",
            "peak_operator_index",
            "total_macs",
            "total_flops",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class RunStageManifest(BaseModel):
    """Stage provenance manifest conforming to contracts/run-record/schemas/manifest.schema.json."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.2.0", pattern=SEMVER_PATTERN)
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    stage: StageName
    inputs: list[ArtifactDigest] = Field(min_length=1)
    outputs: list[ArtifactDigest]
    tool_versions: dict[str, str] = Field(min_length=1)
    parameters: dict[str, Any]
    seed: int = Field(ge=0)
    git: GitProvenance
    timestamp_utc: str = Field(min_length=1)
    duration_sec: float = Field(ge=0.0)
    rerun_comparison: RerunComparison | None = None
    variants: list[QuantizedVariantRecord] | None = Field(default=None, min_length=1)
    output_tensors: list[OutputTensorQuantizationReport] | None = Field(default=None, min_length=1)
    collapse_detected: bool | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_variants(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("variants", "output_tensors", "collapse_detected"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as RFC 3339 / ISO-8601 Z."""
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def generate_run_id() -> str:
    """Generate a unique safe run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:6]
    return f"run_{stamp}_{suffix}"


def load_toolchain_lock(path: Path | None = None) -> ToolchainLock:
    """Load and validate toolchain.lock."""
    lock_path = path or DEFAULT_TOOLCHAIN_LOCK_PATH
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    return ToolchainLock.model_validate(payload)


def _find_git_root(start: Path) -> Path | None:
    cur = start.resolve()
    while True:
        if (cur / ".git").exists():
            return cur
        if cur.parent == cur:
            return None
        cur = cur.parent


def detect_git_provenance(cwd: Path | None = None) -> GitProvenance:
    """Detect current git commit SHA and dirty state, falling back cleanly if unavailable."""
    search_dir = (cwd or PACKAGE_ROOT).resolve()
    git_root = _find_git_root(search_dir) or search_dir
    env = dict(os.environ)
    env["GIT_DISCOVERY_ACROSS_FILESYSTEM"] = "1"
    git_exe = shutil.which("git")
    if git_exe:
        try:
            sha_res = subprocess.run(  # noqa: S603 - explicit git executable + arg list
                [git_exe, "-C", str(git_root), "rev-parse", "HEAD"],
                shell=False,
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if sha_res.returncode == 0:
                commit_sha = sha_res.stdout.strip().lower()
                if len(commit_sha) >= 7:
                    status_res = subprocess.run(  # noqa: S603 - explicit git executable + arg list
                        [git_exe, "-C", str(git_root), "status", "--porcelain"],
                        shell=False,
                        capture_output=True,
                        text=True,
                        env=env,
                        check=False,
                    )
                    dirty = bool(status_res.stdout.strip()) if status_res.returncode == 0 else True
                    return GitProvenance(commit_sha=commit_sha, dirty=dirty)
        except OSError:
            pass
    fallback_sha = hashlib.sha256(str(search_dir).encode("utf-8")).hexdigest()[:40]
    return GitProvenance(commit_sha=fallback_sha, dirty=True)


def compute_rerun_comparison(
    current_outputs: list[ArtifactDigest],
    prior_manifest_path: Path | None,
) -> RerunComparison | None:
    """Compare current stage outputs against a prior run's stage manifest."""
    if prior_manifest_path is None or not prior_manifest_path.is_file():
        return None
    prior_data = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
    prior = RunStageManifest.model_validate(prior_data)
    prior_by_name = {item.name: item.sha256 for item in prior.outputs}
    current_by_name = {item.name: item.sha256 for item in current_outputs}

    mismatched: list[str] = []
    for name in sorted(set(prior_by_name) | set(current_by_name)):
        if prior_by_name.get(name) != current_by_name.get(name):
            mismatched.append(name)

    return RerunComparison(
        reference_run_id=prior.run_id,
        output_hashes_matched=len(mismatched) == 0,
        mismatched_files=mismatched,
    )
