"""Integration tests for quantization leaks, invalid quant params, and correlation sanity fails."""

from __future__ import annotations

import json

from edgeforge_core.provenance import QuantizationCheckReport
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import TinyCnnQuantizeWorkspace, write_test_manifest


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
