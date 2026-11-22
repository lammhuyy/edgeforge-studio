"""Integration tests for quantization leaks, invalid quant params, and correlation sanity fails."""

from __future__ import annotations

import json
import sys
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.provenance import QuantizationCheckReport
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.store import ArtifactStore, compute_sha256
from tests.conftest import (
    TinyCnnQuantizeWorkspace,
    validate_against_contract_schema,
    write_test_manifest,
)


def test_leaky_model_flagged_under_flag_policy(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Deliberately leaky int8_full model is flagged NOT MCU-deployable naming offending ops."""
    ws = tiny_cnn_quantize_env.base
    leaky_id = tiny_cnn_quantize_env.leaky_model_id

    conv = run_convert_stage(
        leaky_id,
        run_id="run_leaky_flag_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    q_env = run_quantize_stage(
        leaky_id,
        modes=["fp16", "int8_full"],
        run_id="run_leaky_flag_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert q_env.ok is True, q_env.error
    assert q_env.data is not None

    by_mode = {v.variant: v for v in q_env.data.variants}
    int8_full = by_mode["int8_full"]
    assert int8_full.mcu_deployable is False
    assert "SOFTMAX" in int8_full.float_ops_detected
    assert "SOFTMAX" in int8_full.mcu_deployable_reason

    check_path = (
        ws.artifacts_dir
        / leaky_id
        / "run_leaky_flag_001"
        / "quantize_int8_full"
        / "quantization_check.json"
    )
    assert check_path.is_file()
    check_report = QuantizationCheckReport.model_validate_json(
        check_path.read_text(encoding="utf-8")
    )
    assert check_report.status == "flagged"
    assert "SOFTMAX" in check_report.float_ops_detected


def test_leaky_model_fails_under_fail_policy_with_offending_op(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Deliberately leaky int8_full fails under leak_policy='fail' naming offending float op."""
    ws = tiny_cnn_quantize_env.base
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id="leaky_fail_policy_test",
        entrypoint="edgeforge_core.zoo.entrypoints:leaky_int8_op_test",
        weights_path=ws.weights_path,
        weights_sha256=None,
        calibration_path=tiny_cnn_quantize_env.dataset_root,
        evaluation_path=tiny_cnn_quantize_env.dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
        leak_policy="fail",
    )
    conv = run_convert_stage(
        "leaky_fail_policy_test",
        run_id="run_leaky_fail_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    q_env = run_quantize_stage(
        "leaky_fail_policy_test",
        modes=["int8_full"],
        run_id="run_leaky_fail_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert q_env.ok is False
    assert q_env.error is not None
    assert q_env.error.stage == "quantize_int8_full"
    assert q_env.error.op_name_if_known == "SOFTMAX"
    assert "SOFTMAX" in q_env.error.message
    assert "Traceback" not in q_env.error.log_excerpt

    stage_dir = (
        ws.artifacts_dir / "leaky_fail_policy_test" / "run_leaky_fail_001" / "quantize_int8_full"
    )
    assert not (stage_dir / "leaky_fail_policy_test_int8_full.tflite").exists()
    assert (stage_dir / "error.json").is_file()


def test_invalid_quant_params_and_correlation_sanity_failures(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Invalid quant params (scale<=0) and low INT8-vs-FP32 correlation fail cleanly."""
    ws = tiny_cnn_quantize_env.base
    for model_id, entrypoint, expected_msg in (
        (
            "broken_quant_params_test",
            "edgeforge_core.zoo.entrypoints:broken_quant_params_test",
            "scale",
        ),
        (
            "broken_corr_sanity_test",
            "edgeforge_core.zoo.entrypoints:broken_corr_sanity_test",
            "correlation",
        ),
    ):
        write_test_manifest(
            zoo_dir=ws.zoo_dir,
            model_id=model_id,
            entrypoint=entrypoint,
            weights_path=ws.weights_path,
            weights_sha256=None,
            calibration_path=tiny_cnn_quantize_env.dataset_root,
            evaluation_path=tiny_cnn_quantize_env.dataset_root,
            calibration_count=100,
            evaluation_count=20,
            default_modes=["fp32", "int8_full"],
            io_type="int8",
        )
        conv = run_convert_stage(
            model_id,
            run_id="run_fail_check_001",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
        )
        assert conv.ok is True, conv.error

        q_env = run_quantize_stage(
            model_id,
            modes=["int8_full"],
            run_id="run_fail_check_001",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
        )
        assert q_env.ok is False
        assert q_env.error is not None
        assert q_env.error.stage == "quantize_int8_full"
        assert expected_msg in q_env.error.message.lower()
        assert "Traceback" not in q_env.error.log_excerpt

        err_file = (
            ws.artifacts_dir / model_id / "run_fail_check_001" / "quantize_int8_full" / "error.json"
        )
        assert err_file.is_file()
        err_payload = json.loads(err_file.read_text(encoding="utf-8"))
        assert err_payload["stage"] == "quantize_int8_full"


def test_multi_mode_failure_isolation_preserves_siblings(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """When one mode fails mid-run, earlier & later sibling modes persist intact with valid CAS."""
    ws = tiny_cnn_quantize_env.base
    model_id = "leaky_fail_iso_test"
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id=model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:leaky_int8_op_test",
        weights_path=ws.weights_path,
        weights_sha256=None,
        calibration_path=tiny_cnn_quantize_env.dataset_root,
        evaluation_path=tiny_cnn_quantize_env.dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_full", "int8_dynamic"],
        io_type="int8",
        leak_policy="fail",
    )
    conv = run_convert_stage(
        model_id,
        run_id="run_iso_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error

    # Place failing mode (int8_full) in the middle to prove both earlier AND later modes survive
    code, stdout, stderr = invoke_cli(
        [
            "quantize",
            model_id,
            "--modes",
            "fp16,int8_full,int8_dynamic",
            "--run-id",
            "run_iso_001",
            "--seed",
            "42",
            "--workspace-dir",
            str(ws.workspace_root),
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--json",
        ]
    )
    assert code == 1
    assert "Traceback" not in stdout
    assert "Traceback" not in stderr

    payload = json.loads(stdout)
    validate_against_contract_schema(
        payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    assert payload["ok"] is False
    assert payload["data"] is None
    assert payload["error"]["stage"] == "quantize_int8_full"
    assert payload["error"]["op_name_if_known"] == "SOFTMAX"
    assert "fp16" in payload["error"]["remediation"] or "fp16" in payload["error"]["message"]
    assert (
        "int8_dynamic" in payload["error"]["remediation"]
        or "int8_dynamic" in payload["error"]["message"]
    )

    store = ArtifactStore(ws.artifacts_dir, workspace_root=ws.workspace_root)
    run_root = ws.artifacts_dir / model_id / "run_iso_001"

    # Both sibling modes (fp16 before failure, int8_dynamic after failure) must be 100% intact
    for ok_mode in ("fp16", "int8_dynamic"):
        ok_dir = run_root / f"quantize_{ok_mode}"
        tflite_file = ok_dir / f"{model_id}_{ok_mode}.tflite"
        manifest_file = ok_dir / "manifest.json"
        assert tflite_file.is_file(), f"Sibling {ok_mode} .tflite missing"
        assert manifest_file.is_file(), f"Sibling {ok_mode} manifest.json missing"
        assert (ok_dir / "quantization_check.json").is_file()
        if ok_mode == "int8_dynamic":
            assert (ok_dir / "correlation_sanity.json").is_file()
        ok_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            ok_manifest,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        # Verify CAS blob integrity for the sibling .tflite
        sha = compute_sha256(tflite_file)
        cas_blob = store.cas_blob_path(sha)
        assert cas_blob.is_file()
        assert compute_sha256(cas_blob) == sha

    # Failed mode must have error.json + stage.log, ZERO partial .tflite files, NO manifest.json
    fail_dir = run_root / "quantize_int8_full"
    assert (fail_dir / "error.json").is_file()
    assert (fail_dir / "stage.log").is_file()
    assert (fail_dir / "stage.log").stat().st_size > 0
    assert not list(fail_dir.glob("*.tflite"))
    assert not list(fail_dir.glob("*.tmp"))
    assert not (fail_dir / "manifest.json").exists()

    # Aggregate quantize directory must record error.json and NOT a bogus manifest.json
    agg_dir = run_root / "quantize"
    assert (agg_dir / "error.json").is_file()
    assert not (agg_dir / "manifest.json").exists()


def test_missing_convert_baseline_fails_fast(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Quantizing before convert (or with unknown --run-id) fails fast with actionable guidance."""
    ws = tiny_cnn_quantize_env.base
    env_missing = run_quantize_stage(
        ws.model_id,
        modes=["fp16"],
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert env_missing.ok is False
    assert env_missing.error is not None
    assert env_missing.error.stage == "quantize"
    assert "convert" in env_missing.error.remediation.lower()
    assert "Traceback" not in env_missing.error.log_excerpt

    env_unknown_run = run_quantize_stage(
        ws.model_id,
        modes=["fp16"],
        run_id="nonexistent_convert_run",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert env_unknown_run.ok is False
    assert env_unknown_run.error is not None
    assert env_unknown_run.error.stage == "quantize"
    assert "convert" in env_unknown_run.error.remediation.lower()
    assert not (
        ws.artifacts_dir / ws.model_id / "nonexistent_convert_run" / "quantize_fp16"
    ).exists()


def test_invalid_and_fp32_modes_fail_fast(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Passing fp32, unknown mode names, or empty modes list fails fast with valid mode list."""
    ws = tiny_cnn_quantize_env.base
    for bad_modes, expected_substr in (
        (["fp32"], "convert"),
        (["fp16", "fp32"], "convert"),
        (["int4_unsupported"], "unsupported"),
        ([""], "empty"),
    ):
        env = run_quantize_stage(
            ws.model_id,
            modes=bad_modes,
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
        assert env.ok is False
        assert env.error is not None
        assert env.error.stage == "quantize"
        assert expected_substr in env.error.message.lower()
        assert "int8_full" in env.error.remediation
        assert "Traceback" not in env.error.log_excerpt

