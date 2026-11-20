"""Contract tests for produced core-facade Python API and CLI --json envelopes."""

from __future__ import annotations

import json
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.facade import run_stage
from tests.conftest import (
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
