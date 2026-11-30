"""Static ProfileReport builder and human-readable markdown/terminal formatter."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from edgeforge_core.arena_estimator import ArenaEstimateResult
from edgeforge_core.mcu_targets import McuTargetProfile
from edgeforge_core.ops_compat import (
    ModelCompatibilitySummary,
    analyze_model_compatibility,
    format_remediation_hint,
)
from edgeforge_core.provenance import (
    SAFE_ID_PATTERN,
    ArenaEstimatesSection,
    ArenaLowerBoundEstimate,
    ArenaPlannedEstimate,
    FlashEstimateSection,
    OperatorClassification,
    ProfileOperatorEntry,
    ProfileReport,
    ProfileTensorEntry,
    ProfileVariantName,
    TargetVerdictEntry,
    TensorQuantizationEntry,
)
from edgeforge_core.tflite_flatbuffer import TfliteModelInspection
from edgeforge_core.verdict import evaluate_targets

STATIC_PROFILE_DISCLAIMER = (
    "All memory, compute, and MCU target fit verdict figures are static-analysis-only "
    "estimates. Neither TensorFlow nor a TFLite Micro interpreter was executed. Kernel "
    "scratch buffers (for example, CMSIS-NN) and TFLite Micro interpreter overhead are not "
    "captured."
)

DYNAMIC_SHAPE_DISCLAIMER_NOTE = (
    "Model contains dynamic tensor dimensions (<= 0), which were clamped to 1 for static sizing; "
    "actual runtime memory depends on concrete input shapes."
)

MULTI_SUBGRAPH_DISCLAIMER_NOTE = (
    "Model contains multiple subgraphs; static activation liveness and operator telemetry reflect "
    "the primary subgraph (index 0)."
)

CUSTOM_OP_DISCLAIMER_NOTE = (
    "Model contains CUSTOM operators whose compute (MACs/FLOPs) is unestimated and "
    "reported deterministically as 0."
)

PERSISTENT_AND_SCRATCH_NOTE = (
    "Persistent/variable buffers are reported separately from transient activation packing. "
    "Runtime kernel scratch buffers (for example, from CMSIS-NN) and TFLite Micro interpreter "
    "overhead are not fully captured."
)


def sanitize_safe_id(raw: str, *, fallback: str = "model") -> str:
    """Normalize an arbitrary string or filename stem into a contract-valid SAFE_ID."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).lstrip("._-")
    candidate = cleaned[:128]
    if candidate and re.match(SAFE_ID_PATTERN, candidate):
        return candidate
    if fallback and re.match(SAFE_ID_PATTERN, fallback):
        return fallback
    return "model"


def infer_variant_from_inspection(inspection: TfliteModelInspection) -> ProfileVariantName:
    """Heuristically infer a profile variant label from tensor dtypes and float ops."""
    tensors = inspection.primary_subgraph_tensors or inspection.tensors
    if not tensors:
        return "unknown"

    has_fp16 = inspection.has_fp16_weights or any(
        t.dtype == "FLOAT16" for t in tensors if t.is_constant
    )
    has_int_quant = any(t.dtype in ("INT8", "UINT8") for t in tensors)

    if has_fp16 and not has_int_quant:
        return "fp16"

    io_tensors = [*inspection.inputs, *inspection.outputs]
    if inspection.has_quantized_weights:
        if io_tensors and all(t.dtype in ("INT8", "UINT8") for t in io_tensors):
            return "int8_full"
        has_float_io = any(t.dtype == "FLOAT32" for t in io_tensors)
        if has_float_io:
            if inspection.internal_float_operator_names:
                return "int8_dynamic"
            io_indices = {t.index for t in io_tensors}
            has_internal_float_act = any(
                not t.is_constant and t.index not in io_indices and t.dtype == "FLOAT32"
                for t in tensors
            )
            return "int8_dynamic" if has_internal_float_act else "int8_full_floatio"
        return "int8_full"

    if has_int_quant:
        return "int8_full"

    if any(t.dtype in ("FLOAT32", "FLOAT16") for t in tensors):
        return "fp32"

    return "unknown"


def _build_tensor_quant_entry(
    scales: list[float],
    zero_points: list[int],
    per_channel: bool,
) -> TensorQuantizationEntry | None:
    if not scales:
        return None
    if any(not math.isfinite(s) or s <= 0.0 for s in scales):
        return None
    normalized_zp = zero_points if zero_points else [0] * len(scales)
    return TensorQuantizationEntry(
        scale=list(scales),
        zero_point=list(normalized_zp),
        per_channel=bool(per_channel or len(scales) > 1 or len(normalized_zp) > 1),
    )


def build_profile_report(
    inspection: TfliteModelInspection,
    arena: ArenaEstimateResult,
    *,
    model_id: str,
    run_id: str,
    variant: ProfileVariantName | None = None,
    compatibility: ModelCompatibilitySummary | None = None,
    target_verdicts: Sequence[TargetVerdictEntry] | None = None,
    targets: Sequence[McuTargetProfile] | None = None,
) -> ProfileReport:
    """Assemble a contract-valid ProfileReport (run-record v1.4.0) with compatibility & verdicts."""
    resolved_variant = variant or infer_variant_from_inspection(inspection)
    primary_tensors = inspection.primary_subgraph_tensors or inspection.tensors
    target_list = list(targets) if targets else []

    resolved_compat = (
        compatibility
        if compatibility is not None
        else analyze_model_compatibility(
            inspection,
            targets=target_list or None,
            variant=resolved_variant,
        )
    )
    flash_bytes = max(1, inspection.file_size_bytes)
    resolved_verdicts = (
        list(target_verdicts)
        if target_verdicts is not None
        else (
            evaluate_targets(target_list, flash_used_bytes=flash_bytes, arena=arena)
            if target_list
            else []
        )
    )

    disclaimer_parts = [STATIC_PROFILE_DISCLAIMER]
    if arena.has_dynamic_shapes:
        disclaimer_parts.append(DYNAMIC_SHAPE_DISCLAIMER_NOTE)
    if inspection.subgraph_count > 1:
        disclaimer_parts.append(MULTI_SUBGRAPH_DISCLAIMER_NOTE)
    if any(step.builtin_code == "CUSTOM" for step in arena.operator_steps):
        disclaimer_parts.append(CUSTOM_OP_DISCLAIMER_NOTE)
    if resolved_compat.model_level_warnings:
        model_warn_text = format_remediation_hint(resolved_compat.model_level_warnings)
        if model_warn_text:
            disclaimer_parts.append(f"Model-level hazards: {model_warn_text}")
    disclaimer = " ".join(disclaimer_parts)

    decisions_by_index = {d.index: d for d in resolved_compat.decisions}
    operator_entries: list[ProfileOperatorEntry] = []
    for step in arena.operator_steps:
        decision = decisions_by_index.get(step.index)
        classification: OperatorClassification = (
            decision.classification if decision is not None else "UNKNOWN"
        )
        remediation_hint = (
            format_remediation_hint(decision.warnings) if decision is not None else None
        )
        operator_entries.append(
            ProfileOperatorEntry(
                index=step.index,
                builtin_code=step.builtin_code,
                version=step.version,
                custom_op_name=step.custom_op_name,
                classification=classification,
                remediation_hint=remediation_hint,
                output_size_bytes=step.output_size_bytes,
                live_set_bytes=step.live_set_bytes,
                macs=step.macs,
                flops=step.flops,
                is_peak=step.is_peak,
            )
        )

    tensor_entries = [
        ProfileTensorEntry(
            index=t.index,
            name=t.name or f"tensor_{t.index}",
            shape=list(t.shape),
            dtype=t.dtype,
            quantization=(
                _build_tensor_quant_entry(
                    t.quantization.scales,
                    t.quantization.zero_points,
                    t.quantization.per_channel,
                )
                if t.quantization is not None
                else None
            ),
            buffer_size_bytes=t.buffer_size_bytes,
            is_variable=t.is_variable,
            is_constant=t.is_constant,
            byte_size=t.byte_size,
        )
        for t in primary_tensors
    ]

    arena_section = ArenaEstimatesSection(
        lower_bound=ArenaLowerBoundEstimate(bytes=arena.lower_bound_bytes),
        planned_estimate=ArenaPlannedEstimate(
            bytes=arena.planned_bytes,
            packed_activation_bytes=arena.packed_activation_bytes,
            per_tensor_overhead_bytes=arena.per_tensor_overhead_bytes,
            overhead_bytes=arena.overhead_bytes,
        ),
        scratch_and_interpreter_captured=False,
        persistent_buffers_bytes=arena.persistent_buffers_bytes,
        scratch_buffers_estimate_bytes=arena.scratch_buffers_estimate_bytes,
        persistent_and_scratch_note=PERSISTENT_AND_SCRATCH_NOTE,
    )

    flash_section = FlashEstimateSection(bytes=flash_bytes)

    return ProfileReport(
        schema_version="1.4.0",
        model_id=model_id,
        run_id=run_id,
        variant=resolved_variant,
        model_sha256=inspection.model_sha256,
        analysis_mode="static_analysis_only",
        estimate_disclaimer=disclaimer,
        tflm_ops_list_version=resolved_compat.tflm_ops_list_version,
        model_file_size_bytes=flash_bytes,
        parameter_count=inspection.parameter_count,
        total_buffer_bytes=inspection.total_buffer_bytes,
        subgraph_inputs=list(inspection.subgraph_input_indices),
        subgraph_outputs=list(inspection.subgraph_output_indices),
        peak_operator_index=arena.peak_operator_index,
        total_macs=arena.total_macs,
        total_flops=arena.total_flops,
        operators=operator_entries,
        tensors=tensor_entries,
        arena_estimates=arena_section,
        flash_estimate=flash_section,
        target_verdicts=resolved_verdicts,
    )


def _format_quant_cell(quant: TensorQuantizationEntry | None) -> str:
    if quant is None:
        return "none"
    if quant.per_channel:
        return (
            f"per-channel ({len(quant.scale)}ch, "
            f"scale[0]={quant.scale[0]:.4g}, zp[0]={quant.zero_point[0]})"
        )
    return f"per-tensor (scale={quant.scale[0]:.4g}, zp={quant.zero_point[0]})"


def _tensor_role(tensor: ProfileTensorEntry) -> str:
    if tensor.is_constant:
        return "constant"
    if tensor.is_variable:
        return "variable"
    return "activation"


def format_profile_summary(report: ProfileReport) -> str:
    """Render a clean Markdown/terminal static profile summary with dual arena estimates."""
    ae = report.arena_estimates
    pe = ae.planned_estimate
    lb = ae.lower_bound

    lines: list[str] = [
        f"# EdgeForge Static TFLite Profile: `{report.model_id}` (`{report.variant}`)",
        "",
        f"- Run ID: `{report.run_id}`",
        f"- Model SHA-256: `{report.model_sha256}`",
        f"- Analysis Mode: `{report.analysis_mode}`",
        f"- TFLM Ops Catalog Version: `{report.tflm_ops_list_version}`",
        f"- Subgraph Inputs: `{report.subgraph_inputs or []}`",
        f"- Subgraph Outputs: `{report.subgraph_outputs or []}`",
        f"- Parameter Count (constants): `{report.parameter_count:,}`",
        f"- Total Buffer Bytes: `{report.total_buffer_bytes:,}` B",
        f"- Estimated Total MACs / FLOPs: `{report.total_macs or 0:,}` / "
        f"`{report.total_flops or 0:,}`",
        "",
        "## Memory Footprint Estimates (Flash Separated from SRAM Arena)",
        "",
        "| Metric | Value (B) | Label | Notes |",
        "|---|---:|---|---|",
        f"| Flash Size ({report.flash_estimate.label}) | {report.flash_estimate.bytes:,} | "
        f"{report.flash_estimate.label} | Model file size on disk; folded_into_arena=False |",
        f"| SRAM Lower Bound ({lb.label}) | {lb.bytes:,} | {lb.label} | method={lb.method} |",
        f"| SRAM Planned Arena ({pe.label}) | {pe.bytes:,} | {pe.label} | "
        f"method={pe.method}, alignment={pe.alignment_bytes}B, "
        f"packed={pe.packed_activation_bytes or 0:,}B + overhead={pe.overhead_bytes or 0:,}B "
        f"({pe.per_tensor_overhead_bytes or 0}B/tensor) |",
        f"| Persistent Variable Buffers (estimate) | "
        f"{ae.persistent_buffers_bytes or 0:,} | estimate | "
        f"Separately reported variable tensors |",
        f"| Kernel Scratch Buffers Captured (estimate) | "
        f"{ae.scratch_buffers_estimate_bytes or 0:,} | estimate | "
        f"scratch_and_interpreter_captured={ae.scratch_and_interpreter_captured} |",
        "",
        "## Disclaimers & Scope",
        "",
        f"- **Estimate Disclaimer**: {report.estimate_disclaimer}",
    ]
    if ae.persistent_and_scratch_note:
        lines.append(f"- **Persistent & Scratch Buffers**: {ae.persistent_and_scratch_note}")
    if not report.target_verdicts:
        lines.append(
            "- **MCU Target Evaluation**: `target_verdicts=[]` (no `--target` profile supplied; "
            "operators classified conservatively without target CMSIS-NN/DSP acceleration)."
        )

    lines.extend(["", "## MCU Target Fit Verdicts (Static-Analysis Estimates)", ""])
    if not report.target_verdicts:
        lines.append(
            "_No MCU targets evaluated (pass `--target <name>` to evaluate Flash/SRAM verdicts)._"
        )
    else:
        lines.extend(
            [
                "_All target verdicts and Flash/SRAM headroom values below are "
                "static-analysis-only estimates._",
                "",
                "| Target | Verdict (estimate) | Limiting Resource | Margin % (Threshold) | "
                "Flash Used / Budget (B) | SRAM Used / Avail (B) |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for tv in report.target_verdicts:
            lines.append(
                f"| `{tv.target_name}` | **{tv.verdict_label}** | {tv.limiting_resource} | "
                f"{tv.margin_pct:.2f}% (<{tv.margin_threshold_pct:g}%) | "
                f"{tv.flash_used_bytes:,} / {tv.flash_budget_bytes:,} | "
                f"{tv.sram_used_bytes:,} / {tv.sram_available_bytes:,} |"
            )

    lines.extend(["", "## Operators (Execution Order)", ""])

    if not report.operators:
        lines.append("_No operators in primary subgraph (pass-through graph)._")
    else:
        lines.extend(
            [
                "| Index | Builtin Code | Version | Custom Op | Classification | "
                "Output (B) | Live Set (B) | MACs (est.) | FLOPs (est.) | Peak |",
                "|---:|---|---:|---|---|---:|---:|---:|---:|---|",
            ]
        )
        for op in report.operators:
            custom_str = op.custom_op_name if op.custom_op_name is not None else "-"
            if op.custom_op_name == "":
                custom_str = '""'
            peak_marker = "PEAK" if op.is_peak else "-"
            flops_val = op.flops if op.flops is not None else 0
            lines.append(
                f"| {op.index} | `{op.builtin_code}` | {op.version} | {custom_str} | "
                f"`{op.classification}` | {op.output_size_bytes:,} | "
                f"{op.live_set_bytes:,} | {op.macs:,} | {flops_val:,} | {peak_marker} |"
            )

    class_counts: dict[OperatorClassification, int] = {
        "OPTIMIZED": 0,
        "REFERENCE": 0,
        "UNSUPPORTED": 0,
        "UNKNOWN": 0,
    }
    for op in report.operators:
        class_counts[op.classification] += 1

    lines.extend(
        [
            "",
            "## Operator Compatibility Summary & Warnings",
            "",
            f"- Catalog Version: `{report.tflm_ops_list_version}`",
            "- Classification Counts: "
            f"OPTIMIZED={class_counts['OPTIMIZED']}, "
            f"REFERENCE={class_counts['REFERENCE']}, "
            f"UNSUPPORTED={class_counts['UNSUPPORTED']}, "
            f"UNKNOWN={class_counts['UNKNOWN']}",
            "",
        ]
    )
    warn_ops = [op for op in report.operators if op.remediation_hint is not None]
    if not warn_ops:
        lines.append("_No operator compatibility warnings._")
    else:
        lines.extend(
            [
                "| Index | Builtin Code | Classification | Diagnostics & Remediation |",
                "|---:|---|---|---|",
            ]
        )
        for op in warn_ops:
            safe_hint = (op.remediation_hint or "").replace("|", "/")
            lines.append(
                f"| {op.index} | `{op.builtin_code}` | `{op.classification}` | {safe_hint} |"
            )

    lines.extend(
        [
            "",
            "## Tensors (Primary Subgraph)",
            "",
            "| Index | Name | Shape | Dtype | Role | Byte Size (est.) | "
            "Buffer Size (B) | Quantization |",
            "|---:|---|---|---|---|---:|---:|---|",
        ]
    )
    for tensor in report.tensors:
        byte_sz = tensor.byte_size if tensor.byte_size is not None else 0
        q_str = _format_quant_cell(tensor.quantization)
        lines.append(
            f"| {tensor.index} | `{tensor.name}` | `{tensor.shape}` | `{tensor.dtype}` | "
            f"{_tensor_role(tensor)} | {byte_sz:,} | {tensor.buffer_size_bytes:,} | {q_str} |"
        )

    return "\n".join(lines) + "\n"
