"""Unit tests for model_metadata.json builder, resolver header, and README guide (US1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from referencing import Registry

from edgeforge_core.arena_estimator import estimate_tensor_arena
from edgeforge_core.export_codegen import (
    build_operator_resolver_snippet,
    render_ops_resolver_h,
    render_readme_integration_md,
)
from edgeforge_core.export_metadata import (
    ModelMetadataReport,
    build_model_metadata,
    evaluate_mcu_readiness,
)
from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.mcu_targets import load_mcu_target_by_name
from edgeforge_core.ops_compat import (
    analyze_model_compatibility,
    discover_default_catalog_path,
    load_tflm_ops_catalog,
)
from edgeforge_core.profile_report import build_profile_report
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_flatbuffer,
)
from edgeforge_core.verdict import evaluate_targets
from tests.conftest import validate_against_contract_schema
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_custom_op_bytes,
    build_dynamic_shape_compat_bytes,
    build_sized_target_model_bytes,
    build_tensor_64bit_bytes,
    build_unknown_opcode_bytes,
    build_unsupported_builtin_op_bytes,
    build_zero_op_passthrough_bytes,
)


def _build_quantized_cnn_fixture(tmp_path: Path) -> Path:
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="serving_default_input:0",
                shape=[1, 16, 16, 3],
                dtype="INT8",
                scales=[0.007843137718737125],
                zero_points=[-1],
            ),
            FlatBufferTensorSpec(
                name="conv_weight",
                shape=[4, 3, 3, 3],
                dtype="INT8",
                buffer_bytes=bytes([1] * (4 * 3 * 3 * 3)),
                scales=[0.01, 0.02, 0.03, 0.04],
                zero_points=[0, 0, 0, 0],
                quantized_dimension=0,
            ),
            FlatBufferTensorSpec(
                name="conv_bias",
                shape=[4],
                dtype="INT32",
                buffer_bytes=bytes([0] * 16),
                scales=[0.0001, 0.0002, 0.0003, 0.0004],
                zero_points=[0, 0, 0, 0],
                quantized_dimension=0,
            ),
            FlatBufferTensorSpec(
                name="conv_out",
                shape=[1, 14, 14, 4],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="logits",
                shape=[1, 14, 14, 4],
                dtype="INT8",
                scales=[0.00390625],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1, 2], outputs=[3]),
            FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[3], outputs=[4]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[4],
        description="us1_quantized_cnn",
    )
    path = tmp_path / "quantized_cnn.tflite"
    path.write_bytes(raw)
    return path


def _build_fp32_fixture(tmp_path: Path) -> Path:
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="float_input", shape=[1, 8, 8, 3], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="float_output", shape=[1, 8, 8, 3], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="us1_fp32_relu",
    )
    path = tmp_path / "fp32_relu.tflite"
    path.write_bytes(raw)
    return path


def test_build_model_metadata_populates_all_required_fields_and_estimates(tmp_path: Path) -> None:
    """build_model_metadata extracts tensors, preprocess, labels, ops, estimates, and verdicts."""
    tflite_path = _build_quantized_cnn_fixture(tmp_path)
    inspection = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(inspection)
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    compat = analyze_model_compatibility(
        inspection,
        catalog=catalog,
        catalog_sha256=catalog_sha256,
        variant="int8_full",
        targets=[target],
    )
    verdicts = evaluate_targets(
        [target],
        flash_used_bytes=inspection.file_size_bytes,
        arena=arena,
    )
    profile = build_profile_report(
        inspection=inspection,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id="run_unit_001",
        variant="int8_full",
        compatibility=compat,
        target_verdicts=verdicts,
    )
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    metadata = build_model_metadata(
        inspection=inspection,
        profile=profile,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )

    assert metadata.schema_version == "1.1.0"
    assert metadata.model_id == "mobilenetv2_035_96"
    assert metadata.run_id == "run_unit_001"
    assert metadata.variant == "int8_full"
    assert metadata.model_filename == "model_mobilenetv2_035_96_int8_full.tflite"
    assert metadata.c_symbol_name == "model_mobilenetv2_035_96_int8_full_data"
    assert metadata.c_length_symbol == "model_mobilenetv2_035_96_int8_full_data_len"
    assert metadata.analysis_mode == "static_analysis_only"
    assert metadata.tflm_ops_list_version == catalog.tflm_version

    # Inputs & outputs quantization parameters extracted directly from FlatBuffer
    assert len(metadata.inputs) == 1
    assert metadata.inputs[0].name == "serving_default_input:0"
    assert metadata.inputs[0].shape == [1, 16, 16, 3]
    assert metadata.inputs[0].dtype == "int8"
    assert metadata.inputs[0].scale == [0.007843137718737125]
    assert metadata.inputs[0].zero_point == [-1]
    assert metadata.inputs[0].per_channel is False

    assert len(metadata.outputs) == 1
    assert metadata.outputs[0].name == "logits"
    assert metadata.outputs[0].scale == [0.00390625]
    assert metadata.outputs[0].zero_point == [-128]

    # Manifest preprocessing & labels
    assert metadata.preprocess.resize_mode == manifest.preprocess.resize_mode
    assert metadata.preprocess.color_order == manifest.preprocess.color_order
    assert metadata.labels == list(manifest.output.labels)

    # Segregated arena and Flash estimates
    assert metadata.arena_estimates.label == "estimate"
    assert metadata.arena_estimates.alignment_bytes == 16
    assert metadata.arena_estimates.lower_bound_bytes == profile.arena_estimates.lower_bound.bytes
    assert (
        metadata.arena_estimates.planned_estimate_bytes
        == profile.arena_estimates.planned_estimate.bytes
    )
    assert metadata.flash_estimate.label == "estimate"
    assert metadata.flash_estimate.folded_into_arena is False
    assert metadata.flash_estimate.bytes == profile.flash_estimate.bytes

    # Operators, verdicts, snippet, and readiness
    assert [op.builtin_code for op in metadata.operators] == ["CONV_2D", "SOFTMAX"]
    assert [op.resolver_method for op in metadata.operators] == ["AddConv2D", "AddSoftmax"]
    assert len(metadata.target_verdicts) == 1
    assert metadata.target_verdicts[0].target_name == "cortex_m7_512k"
    assert "MicroMutableOpResolver<2>" in metadata.operator_resolver_snippet
    assert "resolver.AddConv2D();" in metadata.operator_resolver_snippet
    assert "resolver.AddSoftmax();" in metadata.operator_resolver_snippet
    assert metadata.mcu_ready is True
    assert metadata.mcu_ready_status == "MCU-READY"


def test_ops_resolver_header_and_readme_for_quantized_and_fp32_models(tmp_path: Path) -> None:
    """render_ops_resolver_h lists exact ops; README uses scale/zp for INT8 and float for FP32."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    # 1) Quantized INT8 model
    q_path = _build_quantized_cnn_fixture(tmp_path)
    q_insp = inspect_tflite_flatbuffer(q_path)
    q_arena = estimate_tensor_arena(q_insp)
    q_compat = analyze_model_compatibility(
        q_insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    q_prof = build_profile_report(
        inspection=q_insp,
        arena=q_arena,
        model_id="mobilenetv2_035_96",
        run_id="run_q_001",
        variant="int8_full",
        compatibility=q_compat,
    )
    q_meta = build_model_metadata(
        inspection=q_insp,
        profile=q_prof,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )

    snippet = build_operator_resolver_snippet(q_meta.operators)
    assert "MicroMutableOpResolver<2>" in snippet
    resolver_h = render_ops_resolver_h(q_meta)
    assert "#ifndef EDGEFORGE_MODEL_OPS_RESOLVER_H_" in resolver_h
    assert "tflite::MicroMutableOpResolver<2>" in resolver_h
    assert "resolver.AddConv2D();" in resolver_h
    assert "resolver.AddSoftmax();" in resolver_h
    assert q_meta.model_sha256 in resolver_h

    readme_q = render_readme_integration_md(q_meta)
    assert "MCU-READY" in readme_q
    assert "0.007843137718737125" in readme_q
    assert "-1" in readme_q
    assert "constexpr size_t kInputElementCount = 768u;" in readme_q
    assert "kTensorArenaSize" in readme_q
    assert "estimate" in readme_q.lower()
    assert "model_data.h" in readme_q
    assert "model_ops_resolver.h" in readme_q

    # 2) FP32 model (null scale/zero_point)
    f_path = _build_fp32_fixture(tmp_path)
    f_insp = inspect_tflite_flatbuffer(f_path)
    f_arena = estimate_tensor_arena(f_insp)
    f_compat = analyze_model_compatibility(
        f_insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="fp32"
    )
    f_prof = build_profile_report(
        inspection=f_insp,
        arena=f_arena,
        model_id="mobilenetv2_035_96",
        run_id="run_f_001",
        variant="fp32",
        compatibility=f_compat,
    )
    f_meta = build_model_metadata(
        inspection=f_insp,
        profile=f_prof,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    assert f_meta.inputs[0].scale is None
    assert f_meta.inputs[0].zero_point is None
    readme_f = render_readme_integration_md(f_meta)
    assert "float" in readme_f.lower()
    assert "input->data.f" in readme_f
    assert "constexpr size_t kInputElementCount = 192u;" in readme_f


def _build_profile_from_bytes(
    tmp_path: Path,
    name: str,
    raw_bytes: bytes,
    *,
    target_names: list[str] | None = None,
) -> tuple[Path, Path]:
    path = tmp_path / f"{name}.tflite"
    path.write_bytes(raw_bytes)
    return path, tmp_path


def test_evaluate_mcu_readiness_covers_all_blocking_and_ready_cases(tmp_path: Path) -> None:
    """evaluate_mcu_readiness rejects unsupported/custom/unknown/dynamic/64bit/non-fit cases."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    def _run_case(
        case_name: str,
        raw_bytes: bytes,
        *,
        target_names: list[str] | None = None,
    ) -> tuple[bool, str, list[str], str, str]:
        tflite_path = tmp_path / f"{case_name}.tflite"
        tflite_path.write_bytes(raw_bytes)
        inspection = inspect_tflite_flatbuffer(tflite_path)
        arena = estimate_tensor_arena(inspection)
        targets = [load_mcu_target_by_name(t)[0] for t in target_names] if target_names else None
        compat = analyze_model_compatibility(
            inspection,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            variant="int8_full",
            targets=targets,
        )
        verdicts = (
            evaluate_targets(
                targets,
                flash_used_bytes=inspection.file_size_bytes,
                arena=arena,
            )
            if targets
            else []
        )
        profile = build_profile_report(
            inspection=inspection,
            arena=arena,
            model_id="mobilenetv2_035_96",
            run_id=f"run_{case_name}",
            variant="int8_full",
            compatibility=compat,
            target_verdicts=verdicts,
        )
        ready, status, reasons = evaluate_mcu_readiness(profile=profile, inspection=inspection)
        meta = build_model_metadata(
            inspection=inspection,
            profile=profile,
            manifest=manifest,
            catalog=catalog,
            generated_at_utc="2026-11-27T16:00:00Z",
            tool_version="0.1.0",
        )
        assert meta.mcu_ready is ready
        assert meta.mcu_ready_status == status
        assert meta.mcu_ready_reasons == reasons
        return (
            ready,
            status,
            reasons,
            render_ops_resolver_h(meta),
            render_readme_integration_md(meta),
        )

    # 1. UNSUPPORTED builtin op
    r1, s1, reasons1, res_h1, readme1 = _run_case(
        "unsupported_builtin", build_unsupported_builtin_op_bytes()
    )
    assert r1 is False
    assert s1 == "NOT MCU-READY"
    assert any("UNSUPPORTED" in msg for msg in reasons1)
    assert "NOT MCU-READY" in res_h1
    assert "cannot be registered" in res_h1
    assert "WARNING: NOT MCU-READY" in readme1

    # 2. CUSTOM op
    r2, s2, reasons2, res_h2, _ = _run_case("custom_op", build_custom_op_bytes())
    assert r2 is False
    assert s2 == "NOT MCU-READY"
    assert any("CUSTOM" in msg and "EdgeForgeCustomNorm" in msg for msg in reasons2)
    assert "EdgeForgeCustomNorm" in res_h2
    assert "AddEdgeForgeCustomNorm" not in res_h2

    # 3. UNKNOWN opcode
    r3, s3, reasons3, _, _ = _run_case("unknown_op", build_unknown_opcode_bytes())
    assert r3 is False
    assert s3 == "NOT MCU-READY"
    assert any("UNKNOWN" in msg for msg in reasons3)

    # 4. Dynamic-shape tensor
    r4, s4, reasons4, _, _ = _run_case("dynamic_shape", build_dynamic_shape_compat_bytes())
    assert r4 is False
    assert s4 == "NOT MCU-READY"
    assert any("dynamic-shape" in msg for msg in reasons4)

    # 5. 64-bit tensor
    r5, s5, reasons5, _, _ = _run_case("tensor_64bit", build_tensor_64bit_bytes())
    assert r5 is False
    assert s5 == "NOT MCU-READY"
    assert any("64-bit" in msg and "INT64" in msg for msg in reasons5)

    # 6. All DOES_NOT_FIT target verdicts
    oversized_bytes = build_sized_target_model_bytes(activation_bytes=60_000, weight_bytes=120_000)
    r6, s6, reasons6, _, _ = _run_case(
        "does_not_fit", oversized_bytes, target_names=["cortex_m4_64k"]
    )
    assert r6 is False
    assert s6 == "NOT MCU-READY"
    assert any("cortex_m4_64k" in msg and "do not fit" in msg for msg in reasons6)

    # 7. MCU-READY pass case
    r7, s7, reasons7, res_h7, readme7 = _run_case(
        "cmsis_ready",
        build_cmsis_nn_optimized_int8_bytes(),
        target_names=["cortex_m7_512k"],
    )
    assert r7 is True
    assert s7 == "MCU-READY"
    assert any("supported by TFLite Micro" in msg and "cortex_m7_512k" in msg for msg in reasons7)
    assert "WARNING: NOT MCU-READY" not in res_h7
    assert "WARNING: NOT MCU-READY" not in readme7


def test_model_metadata_rejects_unknown_op_marked_mcu_ready(tmp_path: Path) -> None:
    """ModelMetadataReport invariant rejects mcu_ready=True when any op is UNKNOWN."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")
    tflite_path = _build_fp32_fixture(tmp_path)
    insp = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(insp)
    compat = analyze_model_compatibility(
        insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="fp32"
    )
    prof = build_profile_report(
        inspection=insp,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id="run_unknown_inv",
        variant="fp32",
        compatibility=compat,
    )
    meta = build_model_metadata(
        inspection=insp,
        profile=prof,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    payload = meta.model_dump(mode="json")
    payload["operators"][0]["classification"] = "UNKNOWN"
    payload["mcu_ready"] = True
    payload["mcu_ready_status"] = "MCU-READY"
    with pytest.raises(ValidationError, match="UNKNOWN"):
        ModelMetadataReport.model_validate(payload)


def test_missing_resolver_method_and_sha_mismatch_enforced(tmp_path: Path) -> None:
    """Missing catalog resolver_method marks NOT MCU-READY; SHA mismatch raises ValueError."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")
    tflite_path = _build_fp32_fixture(tmp_path)
    insp = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(insp)
    compat = analyze_model_compatibility(
        insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="fp32"
    )
    prof = build_profile_report(
        inspection=insp,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id="run_cat_gap",
        variant="fp32",
        compatibility=compat,
    )

    pruned_ops = {k: v for k, v in catalog.tflm_supported_ops.items() if k != "RELU"}
    pruned_catalog = catalog.model_copy(update={"tflm_supported_ops": pruned_ops})
    ready, status, reasons = evaluate_mcu_readiness(
        profile=prof,
        inspection=insp,
        catalog=pruned_catalog,
    )
    assert ready is False
    assert status == "NOT MCU-READY"
    assert any("resolver method" in reason for reason in reasons)

    pruned_meta = build_model_metadata(
        inspection=insp,
        profile=prof,
        manifest=manifest,
        catalog=pruned_catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    assert pruned_meta.mcu_ready is False
    assert pruned_meta.mcu_ready_status == "NOT MCU-READY"

    mismatched_insp = insp.model_copy(update={"model_sha256": "0" * 64})
    with pytest.raises(ValueError, match="model_sha256"):
        build_model_metadata(
            inspection=mismatched_insp,
            profile=prof,
            manifest=manifest,
            catalog=catalog,
            generated_at_utc="2026-11-27T16:00:00Z",
            tool_version="0.1.0",
        )


def test_readme_dynamic_shape_and_zero_arena_floor(tmp_path: Path) -> None:
    """README defines dynamic kInputElementCount from input->bytes and floors zero-byte arena."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    dyn_int8_raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="dyn_in",
                shape=[-1, 8, 8, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="dyn_out",
                shape=[-1, 8, 8, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1])],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="dyn_int8_readme",
    )
    dyn_path = tmp_path / "dyn_int8.tflite"
    dyn_path.write_bytes(dyn_int8_raw)
    dyn_insp = inspect_tflite_flatbuffer(dyn_path)
    dyn_arena = estimate_tensor_arena(dyn_insp)
    dyn_compat = analyze_model_compatibility(
        dyn_insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    dyn_prof = build_profile_report(
        inspection=dyn_insp,
        arena=dyn_arena,
        model_id="mobilenetv2_035_96",
        run_id="run_dyn_readme",
        variant="int8_full",
        compatibility=dyn_compat,
    )
    dyn_meta = build_model_metadata(
        inspection=dyn_insp,
        profile=dyn_prof,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    readme_dyn = render_readme_integration_md(dyn_meta)
    assert "const size_t kInputElementCount = input->bytes / sizeof(int8_t);" in readme_dyn

    zero_arena_meta = dyn_meta.model_copy(
        update={
            "arena_estimates": dyn_meta.arena_estimates.model_copy(
                update={"lower_bound_bytes": 0, "planned_estimate_bytes": 0}
            )
        }
    )
    readme_zero = render_readme_integration_md(zero_arena_meta)
    assert "constexpr size_t kTensorArenaSize = 16;" in readme_zero
    assert "uint8_t tensor_arena[0];" not in readme_zero
    assert "| Tensor Arena (Planned Estimate) | 0 |" in readme_zero


def test_zero_op_multi_io_per_channel_and_empty_labels_edge_cases(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Zero-op resolver, multi-I/O per-channel tensors, and empty labels validate cleanly."""
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    # 1) Zero-op pass-through resolver header comment
    zero_path = tmp_path / "zero_op.tflite"
    zero_path.write_bytes(build_zero_op_passthrough_bytes())
    z_insp = inspect_tflite_flatbuffer(zero_path)
    z_arena = estimate_tensor_arena(z_insp)
    z_compat = analyze_model_compatibility(
        z_insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    z_prof = build_profile_report(
        inspection=z_insp,
        arena=z_arena,
        model_id="mobilenetv2_035_96",
        run_id="run_zero_op",
        variant="int8_full",
        compatibility=z_compat,
    )
    z_meta = build_model_metadata(
        inspection=z_insp,
        profile=z_prof,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    resolver_h = render_ops_resolver_h(z_meta)
    assert "MicroMutableOpResolver<1>" in resolver_h
    assert "floored to 1" in resolver_h
    validate_against_contract_schema(
        z_meta.model_dump(mode="json"),
        "model-metadata/schemas/model-metadata.schema.json",
        contracts_registry,
    )

    # 2) Multi-input / multi-output with per-channel quantization and empty labels=[]
    multi_raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in_a",
                shape=[1, 4, 4, 3],
                dtype="INT8",
                scales=[0.01, 0.02, 0.03],
                zero_points=[-1, 0, 1],
                quantized_dimension=3,
            ),
            FlatBufferTensorSpec(
                name="in_b",
                shape=[1, 4, 4, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="out_sum",
                shape=[1, 4, 4, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="out_relu",
                shape=[1, 4, 4, 3],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0, 1],
        subgraph_outputs=[2, 3],
        description="multi_io_per_channel",
    )
    multi_path = tmp_path / "multi_io.tflite"
    multi_path.write_bytes(multi_raw)
    m_insp = inspect_tflite_flatbuffer(multi_path)
    m_arena = estimate_tensor_arena(m_insp)
    m_compat = analyze_model_compatibility(
        m_insp, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    m_prof = build_profile_report(
        inspection=m_insp,
        arena=m_arena,
        model_id="mobilenetv2_035_96",
        run_id="run_multi_io",
        variant="int8_full",
        compatibility=m_compat,
    )
    empty_labels_manifest = manifest.model_copy(
        update={"output": manifest.output.model_copy(update={"labels": []})}
    )
    m_meta = build_model_metadata(
        inspection=m_insp,
        profile=m_prof,
        manifest=empty_labels_manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    assert [t.name for t in m_meta.inputs] == ["in_a", "in_b"]
    assert [t.name for t in m_meta.outputs] == ["out_sum", "out_relu"]
    assert m_meta.inputs[0].per_channel is True
    assert m_meta.inputs[0].scale == pytest.approx([0.01, 0.02, 0.03], rel=1e-6)
    assert m_meta.inputs[0].zero_point == [-1, 0, 1]
    assert m_meta.labels == []
    validate_against_contract_schema(
        m_meta.model_dump(mode="json"),
        "model-metadata/schemas/model-metadata.schema.json",
        contracts_registry,
    )
    readme_multi = render_readme_integration_md(m_meta)
    assert m_meta.inputs[0].scale is not None
    assert str(m_meta.inputs[0].scale[0]) in readme_multi
    assert "-1" in readme_multi
