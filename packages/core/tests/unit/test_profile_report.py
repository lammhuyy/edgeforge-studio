"""Unit tests for ProfileReport honesty, estimate labeling, tables, and arena docs."""

from __future__ import annotations

from edgeforge_core.arena_estimator import estimate_tensor_arena
from edgeforge_core.mcu_targets import load_mcu_target_by_name
from edgeforge_core.ops_compat import load_tflm_ops_catalog
from edgeforge_core.profile_report import (
    CUSTOM_OP_DISCLAIMER_NOTE,
    MULTI_SUBGRAPH_DISCLAIMER_NOTE,
    build_profile_report,
    format_profile_summary,
)
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_bytes,
)
from tests.conftest import REPO_ROOT
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_cnn_with_options_and_optional_bias_bytes,
    build_custom_and_extended_ops_bytes,
    build_multi_subgraph_model_bytes,
    build_scalar_and_dynamic_shape_model_bytes,
    build_variable_tensor_model_bytes,
    build_zero_op_passthrough_bytes,
)


def test_profile_report_estimate_labels_honesty_and_segregation() -> None:
    """Reports label every memory number 'estimate', separate Flash, and disclose limits."""
    insp = inspect_tflite_bytes(build_cnn_with_options_and_optional_bias_bytes())
    arena = estimate_tensor_arena(insp)
    report = build_profile_report(
        insp,
        arena,
        model_id="cnn_test",
        run_id="run_unit_001",
    )

    expected_catalog, _ = load_tflm_ops_catalog()
    assert report.schema_version == "1.4.0"
    assert report.variant == "int8_full"
    assert report.analysis_mode == "static_analysis_only"
    assert CUSTOM_OP_DISCLAIMER_NOTE not in report.estimate_disclaimer
    assert report.tflm_ops_list_version == expected_catalog.tflm_version
    assert report.target_verdicts == []
    assert report.flash_estimate.label == "estimate"
    assert report.flash_estimate.bytes == insp.file_size_bytes
    assert report.flash_estimate.folded_into_arena is False

    ae = report.arena_estimates
    assert ae.lower_bound.label == "estimate"
    assert ae.lower_bound.method == "max_live_activation_sum"
    assert ae.planned_estimate.label == "estimate"
    assert ae.planned_estimate.method == "greedy_by_size"
    assert ae.planned_estimate.alignment_bytes == 16
    assert ae.lower_bound.bytes <= ae.planned_estimate.bytes
    assert ae.scratch_and_interpreter_captured is False
    assert ae.persistent_buffers_bytes == 0
    assert ae.scratch_buffers_estimate_bytes == 0
    assert ae.persistent_and_scratch_note is not None
    assert "cmsis-nn" in ae.persistent_and_scratch_note.lower()
    assert "interpreter" in ae.persistent_and_scratch_note.lower()

    assert all(op.classification == "REFERENCE" for op in report.operators)
    assert all(op.remediation_hint is not None for op in report.operators)
    peak_ops = [op for op in report.operators if op.is_peak]
    assert len(peak_ops) == 1
    assert peak_ops[0].index == report.peak_operator_index

    per_channel_flags = [
        t.quantization.per_channel for t in report.tensors if t.quantization is not None
    ]
    assert True in per_channel_flags
    assert False in per_channel_flags

    summary = format_profile_summary(report)
    summary_low = summary.lower()
    assert "flash" in summary_low
    assert "estimate" in summary_low
    assert "lower bound" in summary_low
    assert "planned" in summary_low
    assert "cmsis-nn" in summary_low
    assert "interpreter" in summary_low
    assert "peak" in summary_low
    assert "per-channel" in summary_low

    # Variable tensor model reports non-zero persistent buffers separately
    var_insp = inspect_tflite_bytes(build_variable_tensor_model_bytes())
    var_arena = estimate_tensor_arena(var_insp)
    var_report = build_profile_report(
        var_insp,
        var_arena,
        model_id="var_test",
        run_id="run_unit_002",
    )
    assert var_report.arena_estimates.persistent_buffers_bytes == 128
    assert var_report.arena_estimates.scratch_buffers_estimate_bytes == 0
    var_summary = format_profile_summary(var_report)
    assert "128" in var_summary


def test_profile_report_dynamic_shape_scalar_and_zero_op_models() -> None:
    """Dynamic-shape caveats, 0-D scalars, and 0-op pass-through models render honestly."""
    sd_insp = inspect_tflite_bytes(build_scalar_and_dynamic_shape_model_bytes())
    sd_arena = estimate_tensor_arena(sd_insp)
    sd_report = build_profile_report(
        sd_insp,
        sd_arena,
        model_id="scalar_dyn",
        run_id="run_unit_003",
    )
    assert "dynamic" in sd_report.estimate_disclaimer.lower()
    scalar_tensor = next(t for t in sd_report.tensors if t.name == "scalar_bias")
    assert scalar_tensor.shape == []
    assert scalar_tensor.quantization is None

    z_insp = inspect_tflite_bytes(build_zero_op_passthrough_bytes())
    z_arena = estimate_tensor_arena(z_insp)
    z_report = build_profile_report(
        z_insp,
        z_arena,
        model_id="zero_op",
        run_id="run_unit_004",
    )
    assert z_report.operators == []
    assert z_report.peak_operator_index is None
    z_summary = format_profile_summary(z_report)
    assert "no operators" in z_summary.lower()


def test_docs_arena_estimator_documents_all_required_assumptions() -> None:
    """docs/ARENA_ESTIMATOR.md exists and documents every estimator formula and limitation."""
    doc_path = REPO_ROOT / "docs" / "ARENA_ESTIMATOR.md"
    assert doc_path.is_file(), f"Missing estimator documentation at {doc_path}"
    text = doc_path.read_text(encoding="utf-8")
    low = text.lower()

    for expected_term in (
        "first_live_step",
        "last_live_step",
        "max_live_activation_sum",
        "greedy_by_size",
        "16-byte",
        "tfliteevaltensor",
    ):
        assert expected_term in low

    for required_topic in (
        "tie-break",
        "per-tensor",
        "persistent",
        "cmsis-nn",
        "interpreter",
        "folded_into_arena",
        "conv_2d",
        "depthwise_conv_2d",
        "fully_connected",
        "batch_matmul",
        "transpose_conv",
        "50",
        "144",
        "256",
        "336",
        "480",
        "560",
    ):
        assert required_topic in low, f"docs/ARENA_ESTIMATOR.md missing topic {required_topic!r}"


def test_profile_report_custom_op_and_multi_subgraph_disclosures() -> None:
    """CUSTOM operators and multi-subgraph models emit explicit honesty caveats."""
    custom_insp = inspect_tflite_bytes(build_custom_and_extended_ops_bytes())
    custom_arena = estimate_tensor_arena(custom_insp)
    custom_report = build_profile_report(
        custom_insp,
        custom_arena,
        model_id="custom_ext",
        run_id="run_unit_005",
    )
    custom_ops = [op for op in custom_report.operators if op.builtin_code == "CUSTOM"]
    assert [(op.custom_op_name, op.macs, op.flops) for op in custom_ops] == [
        ("EdgeForgeCustomNorm", 0, 0),
        ("", 0, 0),
    ]
    assert CUSTOM_OP_DISCLAIMER_NOTE in custom_report.estimate_disclaimer
    assert "unestimated" in format_profile_summary(custom_report).lower()

    multi_insp = inspect_tflite_bytes(build_multi_subgraph_model_bytes())
    multi_arena = estimate_tensor_arena(multi_insp)
    multi_report = build_profile_report(
        multi_insp,
        multi_arena,
        model_id="multi_sg",
        run_id="run_unit_006",
    )
    assert len(multi_report.tensors) == 3
    assert len(multi_report.operators) == 1
    assert multi_report.parameter_count == 24
    assert multi_report.total_buffer_bytes == 24
    assert multi_report.arena_estimates.lower_bound.bytes == 32
    assert multi_report.arena_estimates.planned_estimate.bytes == 80
    assert MULTI_SUBGRAPH_DISCLAIMER_NOTE in multi_report.estimate_disclaimer
    assert "multiple subgraphs" in format_profile_summary(multi_report).lower()


def test_profile_report_with_targets_populates_verdicts_and_summary_tables() -> None:
    """Passing MCU targets populates target_verdicts, OPTIMIZED ops, and verdict tables."""
    t_m7, _ = load_mcu_target_by_name("cortex_m7_512k")
    t_at32, _ = load_mcu_target_by_name("at32f435zmt7")
    expected_catalog, _ = load_tflm_ops_catalog()

    insp = inspect_tflite_bytes(build_cmsis_nn_optimized_int8_bytes())
    arena = estimate_tensor_arena(insp)
    report = build_profile_report(
        insp,
        arena,
        model_id="opt_cnn",
        run_id="run_unit_007",
        targets=[t_m7, t_at32],
    )

    assert report.tflm_ops_list_version == expected_catalog.tflm_version
    assert [tv.target_name for tv in report.target_verdicts] == ["cortex_m7_512k", "at32f435zmt7"]
    assert all(tv.verdict == "FITS" for tv in report.target_verdicts)
    assert [op.classification for op in report.operators] == ["OPTIMIZED"] * 4
    assert all(op.remediation_hint is None for op in report.operators)
    assert "verdict" in report.estimate_disclaimer.lower()
    assert "static-analysis-only" in report.estimate_disclaimer.lower()
    assert "estimate" in report.estimate_disclaimer.lower()

    summary = format_profile_summary(report)
    assert "## MCU Target Fit Verdicts (Static-Analysis Estimates)" in summary
    assert "Verdict (estimate)" in summary
    assert "static-analysis-only estimates" in summary.lower()
    assert "## Operator Compatibility Summary & Warnings" in summary
    assert expected_catalog.tflm_version in summary
    assert "cortex_m7_512k" in summary
    assert "at32f435zmt7" in summary
    assert "No operator compatibility warnings." in summary
    assert "Flash Size (estimate)" in summary
    assert "SRAM Planned Arena (estimate)" in summary


def test_zero_op_model_with_target_and_model_level_hazards() -> None:
    """Zero-op pass-through models with targets still compute verdicts and surface hazards."""
    target_m7, _ = load_mcu_target_by_name("cortex_m7_512k")
    expected_catalog, _ = load_tflm_ops_catalog()

    zero_op_bytes = build_minimal_tflite_flatbuffer(
        tensors=[FlatBufferTensorSpec(name="dyn_i64", shape=[-1, 8], dtype="INT64")],
        operators=[],
        subgraph_inputs=[0],
        subgraph_outputs=[0],
        description="zero_op_hazards",
    )
    insp = inspect_tflite_bytes(zero_op_bytes)
    arena = estimate_tensor_arena(insp)
    report = build_profile_report(
        insp,
        arena,
        model_id="zero_op_hazards",
        run_id="run_unit_008",
        targets=[target_m7],
    )

    assert report.operators == []
    assert report.peak_operator_index is None
    assert report.tflm_ops_list_version == expected_catalog.tflm_version
    assert len(report.target_verdicts) == 1
    assert report.target_verdicts[0].target_name == "cortex_m7_512k"
    assert report.target_verdicts[0].verdict == "FITS"
    assert "Model-level hazards:" in report.estimate_disclaimer
    assert "[dynamic_shape]" in report.estimate_disclaimer
    assert "[tensor_64bit]" in report.estimate_disclaimer

    summary = format_profile_summary(report)
    assert "cortex_m7_512k" in summary
    assert expected_catalog.tflm_version in summary
    assert "MCU Target Fit Verdicts" in summary
    assert "Model-level hazards:" in summary
    assert "[dynamic_shape]" in summary
    assert "[tensor_64bit]" in summary
    assert "no operators" in summary.lower()
