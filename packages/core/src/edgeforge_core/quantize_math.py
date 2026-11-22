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

from edgeforge_core.provenance import SAFE_ID_PATTERN, SEMVER_PATTERN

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
