"""Golden-vectors affine quantization helpers and numerical sanity utilities."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from edgeforge_core.provenance import (
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    CorrelationSanityReport,
    QuantizeMode,
)

RoundingMode = Literal["round_half_to_even", "round_half_away_from_zero"]


class GoldenQuantizeVector(BaseModel):
    """Golden affine INT8 quantization parity vector matching quantize-vector.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    vector_id: str = Field(pattern=SAFE_ID_PATTERN)
    description: str = Field(min_length=1)
    scale: float = Field(gt=0.0, allow_inf_nan=False)
    zero_point: int = Field(ge=-128, le=127)
    input_float: list[float] = Field(min_length=1)
    expected_int8: list[int] = Field(min_length=1)
    rounding_mode: RoundingMode

    @field_validator("expected_int8")
    @classmethod
    def _validate_int8_bounds(cls, value: list[int]) -> list[int]:
        for item in value:
            if item < -128 or item > 127:
                raise ValueError(f"expected_int8 entry {item} outside int8 range [-128, 127]")
        return value

    @model_validator(mode="after")
    def _validate_matching_lengths(self) -> GoldenQuantizeVector:
        if len(self.input_float) != len(self.expected_int8):
            raise ValueError(
                f"expected_int8 length ({len(self.expected_int8)}) must match "
                f"input_float length ({len(self.input_float)})"
            )
        return self


def load_golden_quantize_vector(path: Path) -> GoldenQuantizeVector:
    """Load and validate a golden affine quantization vector JSON fixture."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GoldenQuantizeVector.model_validate(payload)


class GoldenYoloBoxesTensor(BaseModel):
    """Split-head normalized boxes tensor descriptor in yolo-postprocess-vector."""

    model_config = ConfigDict(extra="forbid")

    shape: list[int] = Field(min_length=3, max_length=3)
    layout: Literal["cxcywh_norm"]
    data: list[Any] = Field(min_length=1)


class GoldenYoloScoresTensor(BaseModel):
    """Split-head class scores tensor descriptor in yolo-postprocess-vector."""

    model_config = ConfigDict(extra="forbid")

    shape: list[int] = Field(min_length=3, max_length=3)
    layout: Literal["class_probs"]
    data: list[Any] = Field(min_length=1)


class GoldenYoloPostprocessParams(BaseModel):
    """Postprocessing geometry and threshold parameters in yolo-postprocess-vector."""

    model_config = ConfigDict(extra="forbid")

    conf_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    iou_threshold: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    max_detections: int = Field(ge=1)
    input_width: int = Field(ge=1)
    input_height: int = Field(ge=1)
    orig_width: int = Field(ge=1)
    orig_height: int = Field(ge=1)
    resize_mode: Literal["letterbox", "bilinear", "none"]


class GoldenExpectedBox(BaseModel):
    """Expected post-NMS rescaled box entry in yolo-postprocess-vector."""

    model_config = ConfigDict(extra="forbid")

    xyxy: list[float] = Field(min_length=4, max_length=4)
    class_id: int = Field(ge=0)
    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class GoldenPostprocessTolerance(BaseModel):
    """Coordinate and score parity tolerances in yolo-postprocess-vector."""

    model_config = ConfigDict(extra="forbid")

    coord_atol: float = Field(ge=0.0, allow_inf_nan=False)
    score_atol: float = Field(ge=0.0, allow_inf_nan=False)


class GoldenYoloPostprocessVector(BaseModel):
    """Golden detection postprocess vector matching yolo-postprocess-vector.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    vector_id: str = Field(pattern=SAFE_ID_PATTERN)
    description: str = Field(min_length=1)
    boxes_norm: GoldenYoloBoxesTensor
    class_scores: GoldenYoloScoresTensor
    params: GoldenYoloPostprocessParams
    expected_boxes: list[GoldenExpectedBox]
    tolerance: GoldenPostprocessTolerance


def load_golden_yolo_postprocess_vector(path: Path) -> GoldenYoloPostprocessVector:
    """Load and validate a golden split-head detection postprocess vector JSON fixture."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GoldenYoloPostprocessVector.model_validate(payload)


def quantize_affine_int8(
    values: Sequence[float] | NDArray[Any],
    *,
    scale: float,
    zero_point: int,
    rounding_mode: RoundingMode = "round_half_to_even",
) -> list[int]:
    """Quantize floating-point values to saturated INT8 [-128, 127] via affine scaling."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    if zero_point < -128 or zero_point > 127:
        raise ValueError(f"zero_point must be in [-128, 127], got {zero_point!r}")

    flat = (
        [float(x) for x in values.reshape(-1).tolist()]
        if isinstance(values, np.ndarray)
        else [float(x) for x in values]
    )
    dec_rounding = ROUND_HALF_EVEN if rounding_mode == "round_half_to_even" else ROUND_HALF_UP
    dec_scale = Decimal(str(scale))
    dec_zp = Decimal(zero_point)

    out: list[int] = []
    for val in flat:
        if not math.isfinite(val):
            raise ValueError(f"Cannot quantize non-finite float value: {val!r}")
        raw = (Decimal(str(val)) / dec_scale) + dec_zp
        rounded = int(raw.quantize(Decimal("1"), rounding=dec_rounding))
        clipped = max(-128, min(127, rounded))
        out.append(clipped)
    return out


def dequantize_affine(
    values: Sequence[int] | NDArray[Any],
    *,
    scale: float,
    zero_point: int,
) -> list[float]:
    """Dequantize affine integer values via (q - zero_point) * scale."""
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be finite and > 0, got {scale!r}")
    flat = (
        [int(x) for x in values.reshape(-1).tolist()]
        if isinstance(values, np.ndarray)
        else [int(x) for x in values]
    )
    return [(q - zero_point) * scale for q in flat]


def compute_output_correlation(
    fp32_outputs: Sequence[float] | NDArray[Any],
    variant_outputs: Sequence[float] | NDArray[Any],
    *,
    mode: QuantizeMode,
    seed: int,
    threshold_min: float = 0.90,
) -> CorrelationSanityReport:
    """Compute Pearson correlation between FP32 and dequantized INT8 outputs (sanity check only)."""
    fp32_arr = np.asarray(fp32_outputs, dtype=np.float64)
    var_arr = np.asarray(variant_outputs, dtype=np.float64)
    sample_count = int(fp32_arr.shape[0]) if fp32_arr.ndim >= 1 and fp32_arr.shape[0] > 0 else 1

    fp32_flat = fp32_arr.reshape(-1)
    var_flat = var_arr.reshape(-1)
    if fp32_flat.size == 0 or fp32_flat.size != var_flat.size:
        raise ValueError(
            f"Correlation outputs must be non-empty with equal size "
            f"(got {fp32_flat.size} vs {var_flat.size})"
        )

    all_finite = bool(np.all(np.isfinite(fp32_flat)) and np.all(np.isfinite(var_flat)))
    if not all_finite:
        return CorrelationSanityReport(
            mode=mode,
            seed=seed,
            sample_count=sample_count,
            correlation=0.0,
            threshold_min=threshold_min,
            all_finite=False,
            non_degenerate=False,
            passed=False,
        )

    fp32_std = float(np.std(fp32_flat))
    var_std = float(np.std(var_flat))
    non_degenerate = fp32_std > 1e-12 and var_std > 1e-12
    if not non_degenerate:
        return CorrelationSanityReport(
            mode=mode,
            seed=seed,
            sample_count=sample_count,
            correlation=0.0,
            threshold_min=threshold_min,
            all_finite=True,
            non_degenerate=False,
            passed=False,
        )

    raw_r = float(np.corrcoef(fp32_flat, var_flat)[0, 1])
    if not math.isfinite(raw_r):
        return CorrelationSanityReport(
            mode=mode,
            seed=seed,
            sample_count=sample_count,
            correlation=0.0,
            threshold_min=threshold_min,
            all_finite=True,
            non_degenerate=False,
            passed=False,
        )
    clamped_r = max(-1.0, min(1.0, raw_r))
    return CorrelationSanityReport(
        mode=mode,
        seed=seed,
        sample_count=sample_count,
        correlation=round(clamped_r, 6),
        threshold_min=threshold_min,
        all_finite=True,
        non_degenerate=True,
        passed=clamped_r >= threshold_min,
    )
