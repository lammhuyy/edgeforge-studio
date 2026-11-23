"""Unit tests for deterministic classification metrics, drop arithmetic, and summary rendering."""

from __future__ import annotations

import numpy as np
import pytest

from edgeforge_core.eval_metrics import (
    compute_accuracy_loss,
    compute_classification_metrics,
    format_evaluation_summary,
    format_size_human,
)
from edgeforge_core.provenance import (
    ClassificationMetrics,
    ConversionLossRecord,
    DatasetProvenance,
    EvaluationReport,
    QuantizationLossRecord,
    VariantEvaluationRecord,
)


def test_top1_top5_nontrivial_ten_class_accuracy() -> None:
    """Computes exact Top-1 and Top-5 percentages when num_classes >= 6 (Top-5 < 100%)."""
    # 4 samples, 10 classes:
    # sample 0: true=3, top-1 is 3 (hit top1 & top5)
    # sample 1: true=7, rank is 4th highest (miss top1, hit top5)
    # sample 2: true=9, rank is 7th highest (miss top1 & top5)
    # sample 3: true=0, top-1 is 0 (hit top1 & top5)
    logits = np.array(
        [
            [0.0, 0.1, 0.2, 5.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            [9.0, 8.0, 7.0, 1.0, 2.0, 3.0, 4.0, 6.0, 5.0, 0.5],
            [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.1],
            [4.5, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        ],
        dtype=np.float32,
    )
    labels = np.array([3, 7, 9, 0], dtype=np.int64)
    metrics = compute_classification_metrics(logits, labels)
    assert metrics.top1 == 50.0
    assert metrics.top5 == 75.0


def test_tie_breaking_is_deterministic_lowest_class_index() -> None:
    """Equal logits break ties stably in favor of the lowest class index."""
    logits = np.array(
        [
            [1.0, 1.0, 1.0, 0.0],
            [2.0, 2.0, 2.0, 2.0],
        ],
        dtype=np.float32,
    )
    labels = np.array([0, 1], dtype=np.int64)
    metrics = compute_classification_metrics(logits, labels)
    # Sample 0: tie -> class 0 wins (hit). Sample 1: tie -> class 0 wins (miss).
    assert metrics.top1 == 50.0
    # With 4 classes, k = min(5, 4) = 4 so Top-5 is 100.0 without crashing.
    assert metrics.top5 == 100.0


def test_classification_metrics_reject_non_finite_and_invalid_shapes() -> None:
    """Non-finite logits, mismatched lengths, or invalid labels raise ValueError."""
    bad_nan = np.array([[0.1, float("nan"), 0.3]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        compute_classification_metrics(bad_nan, np.array([0], dtype=np.int64))

    bad_inf = np.array([[0.1, float("inf"), 0.3]], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        compute_classification_metrics(bad_inf, np.array([0], dtype=np.int64))

    with pytest.raises(ValueError, match="shape"):
        compute_classification_metrics(
            np.zeros((2, 4), dtype=np.float32),
            np.array([0], dtype=np.int64),
        )

    with pytest.raises(ValueError, match="range"):
        compute_classification_metrics(
            np.zeros((1, 4), dtype=np.float32),
            np.array([4], dtype=np.int64),
        )


def test_accuracy_loss_arithmetic_and_edge_cases() -> None:
    """Verifies signed conversion/quantization drop math, gains, and zero-baseline safeguard."""
    # Positive drop (accuracy decreased)
    abs_drop, rel_drop = compute_accuracy_loss(84.2, 84.0)
    assert abs_drop == 0.2
    assert rel_drop == 0.2375

    # Exact zero drop (baseline vs self)
    assert compute_accuracy_loss(84.0, 84.0) == (0.0, 0.0)

    # Signed negative drop (quantized variant outperformed FP32)
    neg_abs, neg_rel = compute_accuracy_loss(80.0, 82.0)
    assert neg_abs == -2.0
    assert neg_rel == -2.5

    # Zero baseline safeguard: avoids division by zero / NaN / Inf
    assert compute_accuracy_loss(0.0, 0.0) == (0.0, 0.0)
    assert compute_accuracy_loss(0.0, 25.0) == (-25.0, -100.0)


def test_format_size_human_kb_and_mb() -> None:
    """Formats file sizes clearly in KB and MB for human-readable tables."""
    assert format_size_human(512) == "0.50 KB"
    assert format_size_human(1024) == "1.00 KB"
    assert format_size_human(512 * 1024) == "512.00 KB"
    assert format_size_human(1024 * 1024) == "1.00 MB"
    assert format_size_human(1_712_640) == "1.63 MB"


def test_format_evaluation_summary_labels_fallback_cpu_and_losses() -> None:
    """Summary clearly renders fallback banner, CPU-only TFLite notice, and both losses."""
    report = EvaluationReport(
        model_id="mobilenetv2_035_96",
        run_id="run_summary_001",
        dataset_provenance=DatasetProvenance(
            name="imagenette2",
            split="val",
            sample_count=500,
            is_fallback_dataset=True,
            fallback_label="Fallback dataset: Imagenette2 validation split",
            seed=42,
            dataset_sha256="a" * 64,
        ),
        conversion_loss=ConversionLossRecord(
            source_framework="pytorch",
            metric_name="top1",
            source_fp32_value=84.2,
            tflite_fp32_value=84.0,
            absolute_drop_pp=0.2,
            relative_drop_pct=0.2375,
            source_execution_device="cuda",
            source_eval_wall_time_sec=0.42,
            source_metrics=ClassificationMetrics(top1=84.2, top5=98.4),
        ),
        variants=[
            VariantEvaluationRecord(
                variant="fp32",
                model_sha256="1" * 64,
                metrics=ClassificationMetrics(top1=84.0, top5=98.2),
                quantization_loss=QuantizationLossRecord(
                    absolute_drop_pp=0.0,
                    relative_drop_pct=0.0,
                ),
                file_size_bytes=6_524_928,
                compression_ratio=1.0,
                eval_wall_time_sec=4.15,
                mcu_deployable=False,
                mcu_deployable_reason="FP32 baseline uses float ops",
            ),
            VariantEvaluationRecord(
                variant="int8_full",
                model_sha256="4" * 64,
                metrics=ClassificationMetrics(top1=82.8, top5=97.6),
                quantization_loss=QuantizationLossRecord(
                    absolute_drop_pp=1.2,
                    relative_drop_pct=1.4286,
                ),
                file_size_bytes=1_712_640,
                compression_ratio=3.8099,
                eval_wall_time_sec=3.12,
                mcu_deployable=True,
                mcu_deployable_reason="all ops INT8",
            ),
        ],
    )
    summary = format_evaluation_summary(report)
    assert "mobilenetv2_035_96" in summary
    assert "imagenette2" in summary
    assert "FALLBACK" in summary.upper()
    assert "Fallback dataset: Imagenette2 validation split" in summary
    assert "CPU only" in summary
    assert "GPU accelerated" not in summary
    assert "Conversion Loss" in summary
    assert "Quantization Loss" in summary
    assert "6.22 MB" in summary
    assert "1.63 MB" in summary
    assert "3.81x" in summary
    assert "all ops INT8" in summary
