"""Integration tests for broken-model failures, parity threshold violations, and atomic cleanup."""

from __future__ import annotations

import json
from typing import Any

import pytest
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.facade import run_stage
from tests.conftest import (
    TinyCnnWorkspace,
    validate_against_contract_schema,
    write_test_manifest,
)


@pytest.mark.parametrize(
    ("model_id", "entrypoint", "expected_stage", "expected_op", "expected_msg_part"),
    [
        (
            "broken_unsupported_op_test",
            "edgeforge_core.zoo.entrypoints:broken_unsupported_op_test",
            "source_to_onnx",
            "AtenCustomUnsupportedOp",
            "AtenCustomUnsupportedOp",
        ),
        (
            "broken_tflite_op_test",
            "edgeforge_core.zoo.entrypoints:broken_tflite_op_test",
            "onnx_to_tflite_fp32",
            "HardSwish",
            "HardSwish",
        ),
        (
            "broken_parity_mismatch_test",
            "edgeforge_core.zoo.entrypoints:broken_parity_mismatch_test",
            "onnx_to_tflite_fp32",
            None,
            "parity failed",
        ),
        (
            "broken_nan_output_test",
            "edgeforge_core.zoo.entrypoints:broken_nan_output_test",
            "onnx_to_tflite_fp32",
            None,
            "all_finite=False",
        ),
    ],
)
def test_broken_models_emit_actionable_errors_and_leave_zero_partial_artifacts(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
    model_id: str,
    entrypoint: str,
    expected_stage: str,
    expected_op: str | None,
    expected_msg_part: str,
) -> None:
    """Broken models fail with StructuredError, zero tracebacks, and zero partial blobs."""
    write_test_manifest(
        zoo_dir=tiny_cnn_env.zoo_dir,
        model_id=model_id,
        entrypoint=entrypoint,
        weights_path=tiny_cnn_env.weights_path,
    )

    run_id = f"run_fail_{model_id}"
    code, stdout, _ = invoke_cli(
        [
            "convert",
            model_id,
            "--run-id",
            run_id,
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
    envelope = json.loads(stdout)
    validate_against_contract_schema(
        envelope,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert envelope["ok"] is False
    err = envelope["error"]
    assert err["stage"] == expected_stage
    assert err["op_name_if_known"] == expected_op
    assert expected_msg_part in err["message"]
    assert "Traceback (most recent call last):" not in err["log_excerpt"]
    assert err["remediation"]

    run_dir = tiny_cnn_env.artifacts_dir / model_id / run_id
    assert (run_dir / expected_stage / "error.json").is_file()
    assert (run_dir / expected_stage / "stage.log").is_file()
    assert not (run_dir / expected_stage / "manifest.json").exists()
    assert not (run_dir / "convert" / "manifest.json").exists()
    assert not (run_dir / ".tmp").exists()
    assert list(tiny_cnn_env.artifacts_dir.rglob("*.tmp")) == []


def test_weights_sha256_mismatch_fails_before_conversion(
    tiny_cnn_env: TinyCnnWorkspace,
) -> None:
    """Corrupted weights file fails in stage='zoo' before creating any run artifacts."""
    write_test_manifest(
        zoo_dir=tiny_cnn_env.zoo_dir,
        model_id="corrupt_weights_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_env.weights_path,
        weights_sha256="f" * 64,
    )

    code, stdout, _ = invoke_cli(
        [
            "convert",
            "corrupt_weights_model",
            "--run-id",
            "run_bad_weights",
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
    envelope = json.loads(stdout)
    assert envelope["error"]["stage"] == "zoo"
    assert "SHA-256 mismatch" in envelope["error"]["message"]
    assert not (tiny_cnn_env.artifacts_dir / "corrupt_weights_model").exists()


def test_invalid_run_id_and_negative_seed_fail_with_zero_side_effects(
    tiny_cnn_env: TinyCnnWorkspace,
) -> None:
    """Path-traversal run_id and negative seed fail in stage='zoo' without creating directories."""
    bad_run_env = run_stage(
        tiny_cnn_env.model_id,
        "convert",
        run_id="../../escape_dir",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert bad_run_env["ok"] is False
    assert bad_run_env["error"]["stage"] == "zoo"
    assert not tiny_cnn_env.artifacts_dir.exists()
    assert not (tiny_cnn_env.workspace_root / "escape_dir").exists()

    code_seed, out_seed, _ = invoke_cli(
        [
            "convert",
            tiny_cnn_env.model_id,
            "--seed",
            "-1",
            "--run-id",
            "run_bad_seed",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code_seed == 1
    seed_payload = json.loads(out_seed)
    assert seed_payload["error"]["stage"] == "zoo"
    assert not tiny_cnn_env.artifacts_dir.exists()
