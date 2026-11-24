"""Contract tests for produced run-record stage manifests."""

from __future__ import annotations

import json
import sys
from typing import Any

from referencing import Registry

from edgeforge_core.ops_compat import load_tflm_ops_catalog
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.profile import run_profile_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
    TinyCnnEvaluateWorkspace,
    TinyCnnQuantizeWorkspace,
    TinyCnnWorkspace,
    validate_against_contract_schema,
)


def test_convert_emits_valid_run_record_manifests(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """First run and forced rerun emit manifests conforming to run-record/manifest.schema.json."""
    first = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_first_001",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert first.ok is True
    assert first.data is not None

    for stage_name in ("source_to_onnx", "onnx_to_tflite_fp32", "convert"):
        manifest_file = (
            tiny_cnn_env.artifacts_dir
            / tiny_cnn_env.model_id
            / "run_first_001"
            / stage_name
            / "manifest.json"
        )
        assert manifest_file.is_file(), f"Missing manifest for stage {stage_name}"
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            payload,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        assert payload["seed"] == 42
        assert payload["duration_sec"] >= 0.0
        assert payload["git"]["commit_sha"]
        assert "python" in payload["tool_versions"]
        assert payload["rerun_comparison"] is None

    # Forced rerun compares output SHA-256 hashes against run_first_001 on every stage
    second = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_second_002",
        seed=42,
        force=True,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert second.ok is True
    for stage_name in ("source_to_onnx", "onnx_to_tflite_fp32", "convert"):
        stage_manifest = json.loads(
            (
                tiny_cnn_env.artifacts_dir
                / tiny_cnn_env.model_id
                / "run_second_002"
                / stage_name
                / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        validate_against_contract_schema(
            stage_manifest,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        assert "python" in stage_manifest["tool_versions"]
        assert stage_manifest["rerun_comparison"] == {
            "reference_run_id": "run_first_001",
            "output_hashes_matched": True,
            "mismatched_files": [],
        }


def test_quantize_emits_valid_run_record_manifests(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Per-mode quantize_* and aggregate quantize manifests conform to run-record v1.2.0."""
    ws = tiny_cnn_quantize_env.base
    conv = run_convert_stage(
        ws.model_id,
        run_id="run_q_contract_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    modes = ["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
    q_env = run_quantize_stage(
        ws.model_id,
        modes=modes,
        run_id="run_q_contract_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert q_env.ok is True, q_env.error
    assert q_env.data is not None

    for mode in modes:
        stage_name = f"quantize_{mode}"
        manifest_file = (
            ws.artifacts_dir / ws.model_id / "run_q_contract_001" / stage_name / "manifest.json"
        )
        assert manifest_file.is_file(), f"Missing manifest for {stage_name}"
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            payload,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        assert payload["stage"] == stage_name
        assert payload["seed"] == 42
        assert payload["duration_sec"] >= 0.0
        assert "python" in payload["tool_versions"]
        assert len(payload["variants"]) == 1
        variant = payload["variants"][0]
        assert variant["variant"] == mode
        assert variant["compression_ratio"] > 0.0
        assert isinstance(variant["mcu_deployable"], bool)
        reason = variant["mcu_deployable_reason"]
        assert isinstance(reason, str) and reason

    agg_file = ws.artifacts_dir / ws.model_id / "run_q_contract_001" / "quantize" / "manifest.json"
    assert agg_file.is_file()
    agg_payload = json.loads(agg_file.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        agg_payload,
        "run-record/schemas/manifest.schema.json",
        contracts_registry,
    )
    assert agg_payload["stage"] == "quantize"
    assert "python" in agg_payload["tool_versions"]
    assert [v["variant"] for v in agg_payload["variants"]] == modes


def test_evaluate_emits_valid_run_record_evaluation_and_manifest(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """evaluate emits evaluation.json and manifest.json conforming to run-record v1.3.0."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_contract_001"
    conv = run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error

    quant = run_quantize_stage(
        ws.model_id,
        modes=["fp16", "int8_dynamic", "int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert quant.ok is True, quant.error

    ev = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert ev.ok is True, ev.error
    assert ev.data is not None

    eval_dir = ws.artifacts_dir / ws.model_id / run_id / "evaluate"
    eval_file = eval_dir / "evaluation.json"
    manifest_file = eval_dir / "manifest.json"
    summary_file = eval_dir / "summary.md"
    assert eval_file.is_file()
    assert manifest_file.is_file()
    assert summary_file.is_file()

    eval_payload = json.loads(eval_file.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        eval_payload,
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    assert eval_payload["schema_version"] == "1.3.0"
    assert eval_payload["execution_device"] == "cpu"
    assert eval_payload["dataset_provenance"]["is_fallback_dataset"] is True
    assert eval_payload["dataset_provenance"]["fallback_label"]
    assert eval_payload["dataset_provenance"]["seed"] == 42
    assert len(eval_payload["dataset_provenance"]["dataset_sha256"]) == 64
    assert eval_payload["conversion_loss"]["source_execution_device"] in ("cuda", "cpu")
    assert "top1" in eval_payload["conversion_loss"]["source_metrics"]
    assert "top5" in eval_payload["conversion_loss"]["source_metrics"]
    assert [v["variant"] for v in eval_payload["variants"]] == [
        "fp32",
        "fp16",
        "int8_dynamic",
        "int8_full",
    ]
    for item in eval_payload["variants"]:
        assert "top1" in item["metrics"]
        assert "top5" in item["metrics"]

    manifest_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        manifest_payload,
        "run-record/schemas/manifest.schema.json",
        contracts_registry,
    )
    assert manifest_payload["schema_version"] == "1.3.0"
    assert manifest_payload["stage"] == "evaluate"
    assert "python" in manifest_payload["tool_versions"]
    output_names = {out["name"] for out in manifest_payload["outputs"]}
    assert {"evaluation_json", "evaluation_summary"}.issubset(output_names)


def test_profile_emits_valid_run_record_profile_and_manifest(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """profile emits profile.json and manifest.json conforming to run-record v1.4.0."""
    ws = tiny_cnn_quantize_env.base
    run_id = "run_profile_contract_001"
    conv = run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    quant = run_quantize_stage(
        ws.model_id,
        modes=["int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert quant.ok is True, quant.error

    prof = run_profile_stage(
        ws.model_id,
        run_id=run_id,
        variant="int8_full",
        targets=["cortex_m7_512k", "at32f435zmt7"],
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert prof.ok is True, prof.error
    assert prof.data is not None

    profile_dir = ws.artifacts_dir / ws.model_id / run_id / "profile"
    profile_file = profile_dir / "int8_full" / "profile.json"
    summary_file = profile_dir / "int8_full" / "summary.md"
    manifest_file = profile_dir / "manifest.json"
    assert profile_file.is_file()
    assert summary_file.is_file()
    assert manifest_file.is_file()

    expected_catalog, _ = load_tflm_ops_catalog()
    profile_payload = json.loads(profile_file.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        profile_payload,
        "run-record/schemas/profile.schema.json",
        contracts_registry,
    )
    assert profile_payload["schema_version"] == "1.4.0"
    assert profile_payload["analysis_mode"] == "static_analysis_only"
    assert profile_payload["tflm_ops_list_version"] == expected_catalog.tflm_version
    assert [tv["target_name"] for tv in profile_payload["target_verdicts"]] == [
        "cortex_m7_512k",
        "at32f435zmt7",
    ]
    ae = profile_payload["arena_estimates"]
    assert ae["lower_bound"]["label"] == "estimate"
    assert ae["planned_estimate"]["label"] == "estimate"
    assert ae["planned_estimate"]["alignment_bytes"] == 16
    assert ae["lower_bound"]["bytes"] <= ae["planned_estimate"]["bytes"]
    assert ae["scratch_and_interpreter_captured"] is False
    fe = profile_payload["flash_estimate"]
    assert fe["label"] == "estimate"
    assert fe["folded_into_arena"] is False
    assert len(profile_payload["operators"]) > 0
    assert any(
        op["classification"] in ("OPTIMIZED", "REFERENCE") for op in profile_payload["operators"]
    )
    for op in profile_payload["operators"]:
        if op["classification"] != "OPTIMIZED":
            assert isinstance(op["remediation_hint"], str) and op["remediation_hint"]

    manifest_payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        manifest_payload,
        "run-record/schemas/manifest.schema.json",
        contracts_registry,
    )
    assert manifest_payload["schema_version"] == "1.4.0"
    assert manifest_payload["stage"] == "profile"
    assert manifest_payload["tool_versions"]["tflm_ops_list"] == expected_catalog.tflm_version
    assert "python" in manifest_payload["tool_versions"]
    assert "tflite_schema" in manifest_payload["tool_versions"]
    assert "core.flatbuffers" in manifest_payload["tool_versions"]
    assert "edgeforge_core" in manifest_payload["tool_versions"]
    in_names = {inp["name"] for inp in manifest_payload["inputs"]}
    assert {
        "int8_full_tflite",
        "tflm_ops_catalog",
        "mcu_target_cortex_m7_512k",
        "mcu_target_at32f435zmt7",
    }.issubset(in_names)
    out_names = {out["name"] for out in manifest_payload["outputs"]}
    assert {"profile_json", "profile_summary"}.issubset(out_names)
