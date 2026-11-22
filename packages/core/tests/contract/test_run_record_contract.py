"""Contract tests for produced run-record stage manifests."""

from __future__ import annotations

import json
from typing import Any

from referencing import Registry

from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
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
