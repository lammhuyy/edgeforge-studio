"""Deterministic classification metrics, loss arithmetic, and readable summary rendering."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.provenance import ClassificationMetrics, DetectionMetrics, EvaluationReport


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def compute_classification_metrics(
    logits: NDArray[np.floating[Any]],
    labels: NDArray[np.integer[Any]],
) -> ClassificationMetrics:
    """Compute deterministic Top-1 and Top-5 percentages using stable lowest-index tie-breaking."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    if logits_arr.ndim != 2 or logits_arr.shape[0] < 1 or logits_arr.shape[1] < 1:
        raise ValueError(
            f"Expected 2D non-empty logits array [N, C], got shape {tuple(logits_arr.shape)}."
        )
    if labels_arr.ndim != 1 or labels_arr.shape[0] != logits_arr.shape[0]:
        raise ValueError(
            f"Labels shape {tuple(labels_arr.shape)} does not match logits batch size "
            f"{logits_arr.shape[0]}."
        )
    if not bool(np.all(np.isfinite(logits_arr))):
        raise ValueError("Logits contain non-finite (NaN or Inf) values.")

    num_classes = int(logits_arr.shape[1])
    if int(np.min(labels_arr)) < 0 or int(np.max(labels_arr)) >= num_classes:
        raise ValueError(
            f"Labels out of valid class range [0, {num_classes - 1}]: "
            f"min={int(np.min(labels_arr))}, max={int(np.max(labels_arr))}."
        )

    # Negate logits and use stable argsort so equal logits deterministically prefer lower class IDs
    ranked = np.argsort(-logits_arr, axis=1, kind="stable")
    top1_hits = ranked[:, 0] == labels_arr
    k = min(5, num_classes)
    top5_hits = np.any(ranked[:, :k] == labels_arr[:, np.newaxis], axis=1)

    top1_pct = _normalize_zero(round(float(np.mean(top1_hits)) * 100.0, 4))
    top5_pct = _normalize_zero(round(float(np.mean(top5_hits)) * 100.0, 4))
    return ClassificationMetrics(top1=top1_pct, top5=top5_pct)


def compute_accuracy_loss(baseline_value: float, candidate_value: float) -> tuple[float, float]:
    """Compute signed (absolute_drop_pp, relative_drop_pct) with zero-baseline safeguard.

    Positive values represent an accuracy drop relative to baseline; negative values represent
    an accuracy gain. When baseline_value == 0.0, returns (0.0, 0.0) if candidate_value == 0.0
    or (round(-candidate_value, 4), -100.0) if candidate_value > 0.0.
    """
    abs_drop = _normalize_zero(round(float(baseline_value) - float(candidate_value), 4))
    if baseline_value > 0.0:
        rel_drop = _normalize_zero(round((abs_drop / float(baseline_value)) * 100.0, 4))
    elif candidate_value == 0.0:
        rel_drop = 0.0
    else:
        rel_drop = -100.0
    return abs_drop, rel_drop


def format_size_human(size_bytes: int) -> str:
    """Format byte counts in human-readable KB or MB."""
    mb_threshold = 1024 * 1024
    if size_bytes >= mb_threshold:
        return f"{size_bytes / mb_threshold:.2f} MB"
    return f"{size_bytes / 1024:.2f} KB"


def format_evaluation_summary(report: EvaluationReport) -> str:
    """Render a human-readable Markdown evaluation summary separating conversion vs quant loss."""
    dp = report.dataset_provenance
    cl = report.conversion_loss

    lines: list[str] = [
        f"# Evaluation Summary: {report.model_id} (`{report.run_id}`)",
        "",
        f"- **Task**: `{report.task}`",
        f"- **Dataset**: `{dp.name}` (split=`{dp.split}`, samples={dp.sample_count}"
        + (f", seed={dp.seed}" if dp.seed is not None else "")
        + ")",
        "- **TFLite Execution**: CPU only (never GPU-accelerated)",
    ]
    if dp.is_fallback_dataset and dp.fallback_label:
        lines.extend(
            [
                "",
                f"> **[FALLBACK DATASET]** {dp.fallback_label}",
            ]
        )
    if dp.is_subset and dp.subset_label:
        lines.extend(
            [
                "",
                f"> **[SUBSET EVALUATION]** {dp.subset_label}",
            ]
        )

    src_dev = cl.source_execution_device or "cpu"
    if report.task == "detection":
        lines.extend(
            [
                "",
                "## Conversion Loss (Source FP32 vs. CPU TFLite FP32)",
                "",
                f"- **Source Framework**: `{cl.source_framework}` (device=`{src_dev}`"
                + (
                    f", wall={cl.source_eval_wall_time_sec:.2f}s"
                    if cl.source_eval_wall_time_sec is not None
                    else ""
                )
                + ")",
                f"- **Source FP32**: {cl.metric_name} = {cl.source_fp32_value:.2f}%",
                f"- **TFLite FP32 (CPU)**: {cl.metric_name} = {cl.tflite_fp32_value:.2f}%",
                f"- **Conversion Drop ({cl.metric_name})**: "
                f"{cl.absolute_drop_pp:+.4f} pp ({cl.relative_drop_pct:+.2f}% relative)",
                "",
                "## Quantization Loss & Variant Comparison (vs. CPU TFLite FP32)",
                "",
                "| Variant | mAP@50 (%) | Collapse | Abs Drop (pp) | Rel Drop (%) | "
                "Size | Compression | Wall (s) | MCU Deployable | Reason |",
                "|---------|------------|----------|---------------|--------------|"
                "------|-------------|----------|----------------|--------|",
            ]
        )
        for v in report.variants:
            mcu_str = "YES" if v.mcu_deployable else "NO"
            collapse_str = "COLLAPSED" if v.collapse_detected else "OK"
            map_str = f"{v.metrics.map50:.2f}" if isinstance(v.metrics, DetectionMetrics) else "n/a"
            lines.append(
                f"| `{v.variant}` | {map_str} | {collapse_str} | "
                f"{v.quantization_loss.absolute_drop_pp:+.4f} | "
                f"{v.quantization_loss.relative_drop_pct:+.2f}% | "
                f"{format_size_human(v.file_size_bytes)} | {v.compression_ratio:.2f}x | "
                f"{v.eval_wall_time_sec:.3f} | {mcu_str} | {v.mcu_deployable_reason} |"
            )

        if any(v.output_tensors for v in report.variants):
            lines.extend(
                [
                    "",
                    "## Per-Output Quantization & Collapse Diagnostics",
                    "",
                    "| Variant | Tensor | Role | Dtype | Scale | ZP | Unique Bins | "
                    "Max Abs Diff | RMSE | Pearson r | Status |",
                    "|---------|--------|------|-------|-------|----|-------------|"
                    "--------------|------|-----------|--------|",
                ]
            )
            for v in report.variants:
                for ot in v.output_tensors or []:
                    role_str = ot.role or "n/a"
                    scale_str = f"{ot.scale:.6g}" if ot.scale is not None else "n/a"
                    zp_str = str(ot.zero_point) if ot.zero_point is not None else "n/a"
                    bins_str = (
                        str(ot.unique_quantized_values)
                        if ot.unique_quantized_values is not None
                        else "n/a"
                    )
                    max_d_str = f"{ot.max_abs_diff:.6g}" if ot.max_abs_diff is not None else "n/a"
                    rmse_str = f"{ot.rmse:.6g}" if ot.rmse is not None else "n/a"
                    r_str = f"{ot.pearson_r:.4f}" if ot.pearson_r is not None else "n/a"
                    status_str = f"COLLAPSED ({ot.collapse_reason})" if ot.collapsed else "OK"
                    lines.append(
                        f"| `{v.variant}` | `{ot.tensor_name}` | `{role_str}` | `{ot.dtype}` | "
                        f"{scale_str} | {zp_str} | {bins_str} | {max_d_str} | "
                        f"{rmse_str} | {r_str} | {status_str} |"
                    )

        if report.recommended_variant is not None:
            lines.extend(
                [
                    "",
                    "## Recommended Variant",
                    "",
                    f"- **Recommended**: `{report.recommended_variant}`",
                ]
            )
            if report.recommended_variant_reason:
                lines.append(f"- **Reason**: {report.recommended_variant_reason}")

        return "\n".join(lines) + "\n"

    src_top5 = (
        f"{cl.source_metrics.top5:.2f}%"
        if isinstance(cl.source_metrics, ClassificationMetrics)
        else "n/a"
    )
    fp32_var = report.variants[0]
    fp32_top5 = (
        f"{fp32_var.metrics.top5:.2f}%"
        if isinstance(fp32_var.metrics, ClassificationMetrics)
        else "n/a"
    )
    lines.extend(
        [
            "",
            "## Conversion Loss (Source FP32 vs. CPU TFLite FP32)",
            "",
            f"- **Source Framework**: `{cl.source_framework}` (device=`{src_dev}`"
            + (
                f", wall={cl.source_eval_wall_time_sec:.2f}s"
                if cl.source_eval_wall_time_sec is not None
                else ""
            )
            + ")",
            f"- **Source FP32**: Top-1 = {cl.source_fp32_value:.2f}%, Top-5 = {src_top5}",
            f"- **TFLite FP32 (CPU)**: Top-1 = {cl.tflite_fp32_value:.2f}%, Top-5 = {fp32_top5}",
            f"- **Conversion Drop ({cl.metric_name})**: "
            f"{cl.absolute_drop_pp:+.4f} pp ({cl.relative_drop_pct:+.2f}% relative)",
            "",
            "## Quantization Loss & Variant Comparison (vs. CPU TFLite FP32)",
            "",
            "| Variant | Top-1 (%) | Top-5 (%) | Abs Drop (pp) | Rel Drop (%) | "
            "Size | Compression | Wall (s) | MCU Deployable | Reason |",
            "|---------|-----------|-----------|---------------|--------------|"
            "------|-------------|----------|----------------|--------|",
        ]
    )

    for v in report.variants:
        mcu_str = "YES" if v.mcu_deployable else "NO"
        if isinstance(v.metrics, ClassificationMetrics):
            primary_str = f"{v.metrics.top1:.2f}"
            secondary_str = f"{v.metrics.top5:.2f}"
        elif isinstance(v.metrics, DetectionMetrics):
            primary_str = f"{v.metrics.map50:.2f}"
            secondary_str = "n/a"
        else:
            primary_str = "n/a"
            secondary_str = "n/a"
        lines.append(
            f"| `{v.variant}` | {primary_str} | {secondary_str} | "
            f"{v.quantization_loss.absolute_drop_pp:+.4f} | "
            f"{v.quantization_loss.relative_drop_pct:+.2f}% | "
            f"{format_size_human(v.file_size_bytes)} | {v.compression_ratio:.2f}x | "
            f"{v.eval_wall_time_sec:.3f} | {mcu_str} | {v.mcu_deployable_reason} |"
        )

    return "\n".join(lines) + "\n"
