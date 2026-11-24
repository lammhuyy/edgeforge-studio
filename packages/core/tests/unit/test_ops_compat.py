"""Unit tests for data-driven TFLM operator compatibility classification and hazards."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.generate_tflm_ops import generate_catalog_from_tflm_tree

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.mcu_targets import McuTargetProfile, load_mcu_target_by_name
from edgeforge_core.ops_compat import (
    TflmOpsCatalog,
    analyze_model_compatibility,
    format_remediation_hint,
    load_tflm_ops_catalog,
)
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_bytes,
)
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_custom_op_bytes,
    build_dynamic_shape_compat_bytes,
    build_int8_float_leak_bytes,
    build_reference_only_ops_bytes,
    build_tensor_64bit_bytes,
    build_unknown_opcode_bytes,
    build_unsupported_builtin_op_bytes,
    build_unsupported_dtype_combo_bytes,
)

TESTS_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_TFLM_ROOT = TESTS_ROOT / "fixtures" / "tflm_tree"


def _make_target(
    name: str,
    *,
    cmsis_nn_available: bool,
    dsp_available: bool,
) -> McuTargetProfile:
    return McuTargetProfile(
        schema_version="1.3.0",
        name=name,
        core="M4",
        total_flash_bytes=1_048_576,
        total_sram_bytes=262_144,
        reserved_sram_pct=20.0,
        cmsis_nn_available=cmsis_nn_available,
        dsp_available=dsp_available,
    )


def _load_fixture_catalog() -> tuple[TflmOpsCatalog, str]:
    payload = generate_catalog_from_tflm_tree(FIXTURE_TFLM_ROOT)
    catalog = TflmOpsCatalog.model_validate(payload)
    return catalog, catalog.source_files_sha256


def test_cmsis_nn_optimized_int8_classifications() -> None:
    """Clean symmetric INT8 CNN ops classify OPTIMIZED on CMSIS-NN+DSP targets."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    catalog, catalog_sha256 = load_tflm_ops_catalog()
    inspection = inspect_tflite_bytes(build_cmsis_nn_optimized_int8_bytes())

    summary = analyze_model_compatibility(
        inspection,
        catalog=catalog,
        catalog_sha256=catalog_sha256,
        targets=[target],
        variant="int8_full",
    )

    assert summary.tflm_ops_list_version == catalog.tflm_version
    assert summary.catalog_sha256 == catalog_sha256
    assert summary.model_level_warnings == []
    assert summary.counts_by_classification == {
        "OPTIMIZED": 4,
        "REFERENCE": 0,
        "UNSUPPORTED": 0,
        "UNKNOWN": 0,
    }
    for decision in summary.decisions:
        assert decision.classification == "OPTIMIZED"
        assert decision.warnings == []
        assert format_remediation_hint(decision.warnings) is None


def test_target_degradation_and_multi_target_intersection() -> None:
    """Missing CMSIS-NN, missing DSP, targetless mode, or multi-target bottleneck degrades."""
    target_opt, _ = load_mcu_target_by_name("at32f435zmt7")
    target_no_cmsis = _make_target("no_cmsis", cmsis_nn_available=False, dsp_available=True)
    target_no_dsp = _make_target("no_dsp", cmsis_nn_available=True, dsp_available=False)
    catalog, catalog_sha256 = load_tflm_ops_catalog()
    inspection = inspect_tflite_bytes(build_cmsis_nn_optimized_int8_bytes())

    targetless = analyze_model_compatibility(
        inspection,
        catalog=catalog,
        catalog_sha256=catalog_sha256,
        targets=None,
    )
    assert targetless.counts_by_classification["REFERENCE"] == 4
    assert all(d.warnings[0].code == "cmsis_nn_unavailable" for d in targetless.decisions)
    assert all(d.warnings[0].severity == "info" for d in targetless.decisions)

    for restricted_targets in (
        [target_no_cmsis],
        [target_no_dsp],
        [target_opt, target_no_cmsis],
        [target_opt, target_no_dsp],
    ):
        summary = analyze_model_compatibility(
            inspection,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            targets=restricted_targets,
            variant="int8_full",
        )
        assert summary.counts_by_classification["REFERENCE"] == 4
        assert summary.counts_by_classification["OPTIMIZED"] == 0
        for decision in summary.decisions:
            assert decision.warnings[0].code == "cmsis_nn_unavailable"
            assert decision.warnings[0].severity == "warning"
            hint = format_remediation_hint(decision.warnings)
            assert hint is not None and "[cmsis_nn_unavailable]" in hint


def test_reference_only_ops_classify_as_reference() -> None:
    """TFLM-supported ops without CMSIS-NN implementations classify as REFERENCE."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    inspection = inspect_tflite_bytes(build_reference_only_ops_bytes())
    summary = analyze_model_compatibility(inspection, targets=[target], variant="int8_full")

    assert summary.counts_by_classification == {
        "OPTIMIZED": 0,
        "REFERENCE": 3,
        "UNSUPPORTED": 0,
        "UNKNOWN": 0,
    }
    for decision in summary.decisions:
        assert decision.classification == "REFERENCE"
        assert decision.warnings[0].code == "cmsis_nn_unavailable"
        assert format_remediation_hint(decision.warnings) is not None


def test_asymmetric_weight_behavior_driven_by_catalog_metadata() -> None:
    """Asymmetric weights degrade CONV_2D to REFERENCE and drive FULLY_CONNECTED via catalog."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    upstream_catalog, upstream_sha = load_tflm_ops_catalog()
    fixture_catalog, fixture_sha = _load_fixture_catalog()

    asym_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in_q", shape=[1, 4, 4, 2], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="conv_w_asym",
                shape=[2, 3, 3, 2],
                dtype="INT8",
                scales=[0.02, 0.02],
                zero_points=[3, -2],
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 36),
            ),
            FlatBufferTensorSpec(
                name="conv_b",
                shape=[2],
                dtype="INT32",
                scales=[0.001, 0.001],
                zero_points=[0, 0],
                buffer_bytes=bytes(8),
            ),
            FlatBufferTensorSpec(
                name="mid_q", shape=[1, 4, 4, 2], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="fc_w_asym",
                shape=[2, 32],
                dtype="INT8",
                scales=[0.02],
                zero_points=[5],
                buffer_bytes=bytes([1] * 64),
            ),
            FlatBufferTensorSpec(
                name="fc_b",
                shape=[2],
                dtype="INT32",
                scales=[0.001],
                zero_points=[0],
                buffer_bytes=bytes(8),
            ),
            FlatBufferTensorSpec(
                name="out_q", shape=[1, 2], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={"padding": "SAME", "stride_w": 1, "stride_h": 1},
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[3, 4, 5],
                outputs=[6],
                builtin_options_type="FullyConnectedOptions",
                builtin_options={"fused_activation_function": "NONE", "keep_num_dims": False},
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[6],
        description="asymmetric_weights_test",
    )
    inspection = inspect_tflite_bytes(asym_graph)

    # Upstream FULLY_CONNECTED supports filter_offset != 0; CONV_2D needs zero_point == 0.
    up_summary = analyze_model_compatibility(
        inspection,
        catalog=upstream_catalog,
        catalog_sha256=upstream_sha,
        targets=[target],
        variant="int8_full",
    )
    assert up_summary.decisions[0].classification == "REFERENCE"
    assert up_summary.decisions[0].warnings[0].code == "cmsis_nn_constraint_unmet"
    assert up_summary.decisions[1].classification == "OPTIMIZED"

    # Fixture FULLY_CONNECTED explicitly guards zero_point == 0, proving catalog-driven behavior.
    fx_summary = analyze_model_compatibility(
        inspection,
        catalog=fixture_catalog,
        catalog_sha256=fixture_sha,
        targets=[target],
        variant="int8_full",
    )
    assert fx_summary.decisions[0].classification == "REFERENCE"
    assert fx_summary.decisions[1].classification == "REFERENCE"
    assert fx_summary.decisions[1].warnings[0].code == "cmsis_nn_constraint_unmet"


def test_unsupported_builtin_custom_and_unknown_opcode_fixtures() -> None:
    """Unsupported builtins, custom ops, and unmapped extended opcodes classify correctly."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")

    nms_summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_unsupported_builtin_op_bytes()),
        targets=[target],
        variant="fp32",
    )
    assert nms_summary.counts_by_classification["UNSUPPORTED"] == 1
    nms_w = nms_summary.decisions[0].warnings[0]
    assert nms_w.code == "unsupported_builtin"
    assert nms_w.severity == "error"
    assert "NON_MAX_SUPPRESSION_V4" in nms_w.remediation

    custom_summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_custom_op_bytes()),
        targets=[target],
        variant="int8_full",
    )
    assert custom_summary.counts_by_classification["UNSUPPORTED"] == 1
    custom_w = custom_summary.decisions[0].warnings[0]
    assert custom_w.code == "custom_op"
    assert "EdgeForgeCustomNorm" in custom_w.message
    assert "EdgeForgeCustomNorm" in custom_w.remediation

    unknown_summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_unknown_opcode_bytes()),
        targets=[target],
        variant="int8_full",
    )
    assert unknown_summary.counts_by_classification["UNKNOWN"] == 1
    unknown_w = unknown_summary.decisions[0].warnings[0]
    assert unknown_w.code == "unknown_opcode"
    assert unknown_w.severity == "error"
    assert "generate_tflm_ops.py" in unknown_w.remediation


def test_quantization_leak_and_fp32_fp16_non_leak_and_floatio() -> None:
    """Internal float leaks flag under INT8 while FP32/FP16 & boundary floatio stay clean."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")

    leak_inspection = inspect_tflite_bytes(build_int8_float_leak_bytes())
    for variant in ("int8_full", "int8_full_floatio", None):
        leak_summary = analyze_model_compatibility(
            leak_inspection,
            targets=[target],
            variant=variant,
        )
        assert leak_summary.decisions[0].classification == "OPTIMIZED"
        for idx in (1, 2, 3):
            assert leak_summary.decisions[idx].classification == "REFERENCE"
            assert any(w.code == "quantization_leak" for w in leak_summary.decisions[idx].warnings)

    floatio_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="f_in", shape=[1, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="q_in", shape=[1, 8], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="q_mid", shape=[1, 8], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(name="f_out", shape=[1, 8], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="QUANTIZE", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="DEQUANTIZE", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="valid_floatio_boundary",
    )
    floatio_inspection = inspect_tflite_bytes(floatio_graph)
    exempt_summary = analyze_model_compatibility(
        floatio_inspection,
        targets=[target],
        variant="int8_full_floatio",
    )
    assert exempt_summary.decisions[1].classification == "OPTIMIZED"
    for decision in exempt_summary.decisions:
        assert not any(w.code == "quantization_leak" for w in decision.warnings)

    strict_summary = analyze_model_compatibility(
        floatio_inspection,
        targets=[target],
        variant="int8_full",
    )
    assert any(w.code == "quantization_leak" for w in strict_summary.decisions[0].warnings)
    assert any(w.code == "quantization_leak" for w in strict_summary.decisions[2].warnings)

    # FP32 and FP16 graphs must NEVER emit quantization_leak false positives.
    fp32_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="in_f", shape=[1, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="out_f", shape=[1, 8], dtype="FLOAT32"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[0], outputs=[1])],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="pure_fp32",
    )
    fp16_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="in_f16", shape=[1, 4], dtype="FLOAT16"),
            FlatBufferTensorSpec(name="out_f16", shape=[1, 2, 2], dtype="FLOAT16"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="RESHAPE", inputs=[0], outputs=[1])],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="pure_fp16",
    )
    for raw_bytes, var_name in ((fp32_graph, "fp32"), (fp16_graph, "fp16")):
        for chosen_var in (var_name, None):
            res = analyze_model_compatibility(
                inspect_tflite_bytes(raw_bytes),
                targets=[target],
                variant=chosen_var,  # type: ignore[arg-type]
            )
            assert all(w.code != "quantization_leak" for d in res.decisions for w in d.warnings)


def test_tensor_64bit_and_permitted_16x8_int64_bias() -> None:
    """Disallowed 64-bit tensors classify UNSUPPORTED while 16x8 INT64 bias stays OPTIMIZED."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")

    bad_summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_tensor_64bit_bytes()),
        targets=[target],
        variant="fp32",
    )
    assert bad_summary.counts_by_classification["UNSUPPORTED"] == 2
    for decision in bad_summary.decisions:
        t64_warnings = [w for w in decision.warnings if w.code == "tensor_64bit"]
        assert t64_warnings and t64_warnings[0].severity == "error"

    ok_16x8_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="act_in", shape=[1, 4, 4, 2], dtype="INT16", scales=[0.01], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="filt_w",
                shape=[2, 3, 3, 2],
                dtype="INT8",
                scales=[0.02, 0.02],
                zero_points=[0, 0],
                quantized_dimension=0,
                buffer_bytes=bytes([1] * 36),
            ),
            FlatBufferTensorSpec(
                name="bias_i64",
                shape=[2],
                dtype="INT64",
                scales=[0.0002, 0.0002],
                zero_points=[0, 0],
                buffer_bytes=bytes(16),
            ),
            FlatBufferTensorSpec(
                name="act_out", shape=[1, 4, 4, 2], dtype="INT16", scales=[0.01], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={"padding": "SAME", "stride_w": 1, "stride_h": 1},
            )
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[3],
        description="int16_int64_bias",
    )
    ok_summary = analyze_model_compatibility(
        inspect_tflite_bytes(ok_16x8_graph),
        targets=[target],
        variant="int8_full",
    )
    assert ok_summary.decisions[0].classification == "OPTIMIZED"
    assert [w.code for w in ok_summary.decisions[0].warnings] == ["tensor_64bit"]
    assert ok_summary.decisions[0].warnings[0].severity == "info"


def test_unsupported_dtype_combo_fixture() -> None:
    """Hybrid quantized+float weights and unsupported float16 ops classify UNSUPPORTED."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_unsupported_dtype_combo_bytes()),
        targets=[target],
        variant="fp16",
    )
    assert summary.counts_by_classification["UNSUPPORTED"] == 2
    for decision in summary.decisions:
        combo_warnings = [w for w in decision.warnings if w.code == "unsupported_dtype_combo"]
        assert combo_warnings
        assert combo_warnings[0].severity == "error"
        assert format_remediation_hint(decision.warnings) is not None


def test_dynamic_shape_and_multi_hazard_accumulation() -> None:
    """Dynamic shapes emit fixed-shape remediation and combine with other hazards without drop."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")

    dyn_summary = analyze_model_compatibility(
        inspect_tflite_bytes(build_dynamic_shape_compat_bytes()),
        targets=[target],
        variant="int8_full",
    )
    assert dyn_summary.decisions[0].classification == "REFERENCE"
    dyn_w = [w for w in dyn_summary.decisions[0].warnings if w.code == "dynamic_shape"]
    assert len(dyn_w) == 2
    assert all("re-export with fixed input shape" in w.remediation.lower() for w in dyn_w)

    multi_hazard_graph = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="dyn_i64_a", shape=[-1, 8], dtype="INT64"),
            FlatBufferTensorSpec(
                name="dyn_i64_b", shape=[8], dtype="INT64", buffer_bytes=bytes(64)
            ),
            FlatBufferTensorSpec(name="dyn_i64_out", shape=[-1, 8], dtype="INT64"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
        description="multi_hazard_add",
    )
    multi_summary = analyze_model_compatibility(
        inspect_tflite_bytes(multi_hazard_graph),
        targets=[target],
        variant="fp32",
    )
    assert multi_summary.decisions[0].classification == "UNSUPPORTED"
    codes = {w.code for w in multi_summary.decisions[0].warnings}
    assert {"tensor_64bit", "dynamic_shape"}.issubset(codes)
    hint = format_remediation_hint(multi_summary.decisions[0].warnings)
    assert hint is not None and "[tensor_64bit]" in hint and "[dynamic_shape]" in hint


def test_zero_op_model_emits_model_level_warnings() -> None:
    """Zero-operator models surface tensor hazards via model_level_warnings."""
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    zero_op_graph = build_minimal_tflite_flatbuffer(
        tensors=[FlatBufferTensorSpec(name="dyn_tensor", shape=[-1, 8], dtype="INT64")],
        operators=[],
        subgraph_inputs=[0],
        subgraph_outputs=[0],
        description="zero_op_hazards",
    )
    summary = analyze_model_compatibility(
        inspect_tflite_bytes(zero_op_graph),
        targets=[target],
        variant="fp32",
    )
    assert summary.decisions == []
    assert {w.code for w in summary.model_level_warnings} == {"dynamic_shape", "tensor_64bit"}
    assert all(w.operator_index is None for w in summary.model_level_warnings)


def test_corrupt_or_missing_catalog_raises_structured_error(tmp_path: Path) -> None:
    """Missing, non-JSON, or schema-invalid catalogs raise EdgeForgeConvertError(stage=profile)."""
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(EdgeForgeConvertError) as missing_exc:
        load_tflm_ops_catalog(missing_path)
    assert missing_exc.value.structured_error.stage == "profile"

    bad_json = tmp_path / "tflm_ops_broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as json_exc:
        load_tflm_ops_catalog(bad_json)
    assert json_exc.value.structured_error.stage == "profile"

    bad_schema = tmp_path / "tflm_ops_badschema.json"
    bad_schema.write_text('{"schema_version": "1.0.0", "extra": true}', encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as schema_exc:
        load_tflm_ops_catalog(bad_schema)
    assert schema_exc.value.structured_error.stage == "profile"
