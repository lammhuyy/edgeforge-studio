"""Unit tests for affine quantization math and FP32-vs-INT8 sanity correlation checks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from edgeforge_core.quantize_math import (
    compute_output_correlation,
    dequantize_affine,
    quantize_affine_int8,
)


def test_quantize_affine_rounding_modes_and_saturation() -> None:
    """Verify round_half_to_even vs round_half_away_from_zero and int8 clipping."""
    vals = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -500.0, 500.0]
    even = quantize_affine_int8(vals, scale=1.0, zero_point=0, rounding_mode="round_half_to_even")
    away = quantize_affine_int8(
        vals, scale=1.0, zero_point=0, rounding_mode="round_half_away_from_zero"
    )
    assert even == [-2, -2, 0, 0, 2, 2, -128, 127]
    assert away == [-3, -2, -1, 1, 2, 3, -128, 127]

    with pytest.raises(ValueError, match="scale"):
        quantize_affine_int8([0.0], scale=0.0, zero_point=0)
    with pytest.raises(ValueError, match="zero_point"):
        quantize_affine_int8([0.0], scale=0.1, zero_point=200)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_affine_int8([math.nan], scale=0.1, zero_point=0)

    deq = dequantize_affine([-128, 0, 127], scale=0.5, zero_point=0)
    assert deq == pytest.approx([-64.0, 0.0, 63.5])


def test_compute_output_correlation_pass_threshold_nan_and_constant() -> None:
    """Validate Pearson correlation sanity pass, threshold failure, NaN/Inf, and zero-variance."""
    rng = np.random.default_rng(123)
    fp32 = rng.normal(0.0, 1.0, size=(16, 4)).astype(np.float32)
    near_int8 = (fp32 + rng.normal(0.0, 0.05, size=(16, 4))).astype(np.float32)

    ok_report = compute_output_correlation(
        fp32,
        near_int8,
        mode="int8_full",
        seed=42,
        threshold_min=0.90,
    )
    assert ok_report.passed is True
    assert ok_report.all_finite is True
    assert ok_report.non_degenerate is True
    assert ok_report.correlation >= 0.90
    assert ok_report.metric == "pearson_r"
    assert ok_report.disclaimer == "sanity_check_only_not_accuracy_claim"
    assert ok_report.sample_count == 16

    # Below threshold (negated outputs -> r = -1.0)
    neg_report = compute_output_correlation(
        fp32,
        -fp32,
        mode="int8_full",
        seed=42,
        threshold_min=0.90,
    )
    assert neg_report.passed is False
    assert neg_report.all_finite is True
    assert neg_report.non_degenerate is True
    assert neg_report.correlation == pytest.approx(-1.0)

    # Non-finite output -> fails cleanly without NaN correlation
    nan_arr = fp32.copy()
    nan_arr[0, 0] = np.nan
    nan_report = compute_output_correlation(
        fp32,
        nan_arr,
        mode="int8_dynamic",
        seed=42,
        threshold_min=0.90,
    )
    assert nan_report.passed is False
    assert nan_report.all_finite is False
    assert math.isfinite(nan_report.correlation)

    # Constant / zero-variance output -> non_degenerate=False, passed=False
    const_arr = np.ones_like(fp32)
    const_report = compute_output_correlation(
        fp32,
        const_arr,
        mode="int8_full_floatio",
        seed=42,
        threshold_min=0.90,
    )
    assert const_report.passed is False
    assert const_report.all_finite is True
    assert const_report.non_degenerate is False
    assert const_report.correlation == 0.0
