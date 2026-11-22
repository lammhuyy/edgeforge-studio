"""Contract tests for produced core-facade Python API and CLI --json envelopes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.facade import doctor, list_models, run_stage
from tests.conftest import (
    TinyCnnQuantizeWorkspace,
    TinyCnnWorkspace,
    validate_against_contract_schema,
    write_test_manifest,
)


def test_facade_and_cli_convert_success_match_core_facade_schema(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('convert') and `edgeforge convert --json` conform to cli-convert.schema.json."""
    facade_payload = run_stage(
        tiny_cnn_env.model_id,
        "convert",
        run_id="run_facade_001",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True

    code, stdout, stderr = invoke_cli(
        [
            "convert",
            tiny_cnn_env.model_id,
            "--seed",
            "42",
            "--run-id",
            "run_cli_002",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None


def test_cli_convert_failure_emits_valid_structured_error(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Unknown model IDs and failing conversion ops emit valid structured-error envelopes."""
    code, stdout, _ = invoke_cli(
        [
            "convert",
            "nonexistent_model",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code == 1
    unknown_payload = json.loads(stdout)
    validate_against_contract_schema(
        unknown_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        unknown_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert unknown_payload["error"]["stage"] == "zoo"
    assert tiny_cnn_env.model_id in unknown_payload["error"]["message"]

    write_test_manifest(
        zoo_dir=tiny_cnn_env.zoo_dir,
        model_id="broken_tflite_op_test",
        entrypoint="edgeforge_core.zoo.entrypoints:broken_tflite_op_test",
        weights_path=tiny_cnn_env.weights_path,
    )
    code_op, stdout_op, _ = invoke_cli(
        [
            "convert",
            "broken_tflite_op_test",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code_op == 1
    op_payload = json.loads(stdout_op)
    validate_against_contract_schema(
        op_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert op_payload["ok"] is False
    assert op_payload["error"]["stage"] == "onnx_to_tflite_fp32"
    assert op_payload["error"]["op_name_if_known"] == "HardSwish"
    assert "Traceback" not in op_payload["error"]["log_excerpt"]


def test_doctor_and_zoo_list_match_core_facade_schemas(
    tiny_cnn_env: TinyCnnWorkspace,
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """doctor and zoo list (facade + CLI --json, ok + error) match core-facade schemas."""
    doc_facade = doctor()
    validate_against_contract_schema(
        doc_facade,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    assert doc_facade["ok"] is True

    code_doc, out_doc, err_doc = invoke_cli(["doctor", "--json"])
    assert code_doc == 0, err_doc
    doc_cli = json.loads(out_doc)
    validate_against_contract_schema(
        doc_cli,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    for tool_info in doc_cli["data"]["tools"].values():
        assert isinstance(tool_info["available"], bool)
        assert tool_info["version"] is None or isinstance(tool_info["version"], str)
    for chk in doc_cli["data"]["checks"]:
        assert chk["status"] in ("ok", "warn", "fail")

    missing_lock = tmp_path / "missing_toolchain.lock"
    code_bad_doc, out_bad_doc, _ = invoke_cli(
        ["doctor", "--toolchain-lock", str(missing_lock), "--json"]
    )
    assert code_bad_doc == 1
    bad_doc_payload = json.loads(out_bad_doc)
    validate_against_contract_schema(
        bad_doc_payload,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_doc_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_doc_payload["error"]["stage"] == "doctor"

    listed = list_models(zoo_root=tiny_cnn_env.zoo_dir)
    assert len(listed) == 1 and listed[0]["id"] == tiny_cnn_env.model_id

    code_zoo, out_zoo, err_zoo = invoke_cli(
        ["zoo", "list", "--zoo-dir", str(tiny_cnn_env.zoo_dir), "--json"]
    )
    assert code_zoo == 0, err_zoo
    zoo_payload = json.loads(out_zoo)
    validate_against_contract_schema(
        zoo_payload,
        "core-facade/schemas/cli-zoo-list.schema.json",
        contracts_registry,
    )

    bad_zoo_dir = tmp_path / "bad_zoo"
    bad_zoo_dir.mkdir(parents=True, exist_ok=True)
    (bad_zoo_dir / "broken.yaml").write_text("schema_version: [unclosed\n", encoding="utf-8")
    code_bad_zoo, out_bad_zoo, _ = invoke_cli(
        ["zoo", "list", "--zoo-dir", str(bad_zoo_dir), "--json"]
    )
    assert code_bad_zoo == 1
    bad_zoo_payload = json.loads(out_bad_zoo)
    validate_against_contract_schema(
        bad_zoo_payload,
        "core-facade/schemas/cli-zoo-list.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_zoo_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_zoo_payload["error"]["stage"] == "zoo"


def test_facade_and_cli_quantize_match_core_facade_schema(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('quantize') and `edgeforge quantize --json` conform to cli-quantize v1.2.0."""
    ws = tiny_cnn_quantize_env.base
    conv = run_stage(
        ws.model_id,
        "convert",
        run_id="run_q_facade_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv["ok"] is True

    facade_payload = run_stage(
        ws.model_id,
        "quantize",
        run_id="run_q_facade_001",
        modes=["fp16", "int8_dynamic", "int8_full"],
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True
    assert [v["variant"] for v in facade_payload["data"]["variants"]] == [
        "fp16",
        "int8_dynamic",
        "int8_full",
    ]

    code, stdout, stderr = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--modes",
            "fp16,int8_dynamic,int8_full,int8_full_floatio",
            "--run-id",
            "run_q_facade_001",
            "--seed",
            "42",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None
    assert [v["variant"] for v in cli_payload["data"]["variants"]] == [
        "fp16",
        "int8_dynamic",
        "int8_full",
        "int8_full_floatio",
    ]

    bad_code, bad_out, _ = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--modes",
            "fp32",
            "--run-id",
            "run_q_facade_001",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert bad_code == 1
    bad_payload = json.loads(bad_out)
    validate_against_contract_schema(
        bad_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_payload["ok"] is False
    assert bad_payload["error"]["stage"] == "quantize"
