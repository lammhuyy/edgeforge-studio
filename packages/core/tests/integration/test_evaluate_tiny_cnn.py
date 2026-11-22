"""Fast fixture integration tests for end-to-end tiny-CNN classification evaluation."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.eval_metrics import compute_accuracy_loss
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import TinyCnnEvaluateWorkspace, validate_against_contract_schema


def test_tiny_cnn_evaluate_all_variants_human_and_json(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluates fp32/fp16/int8_dynamic/int8_full, verifies drop math, fallback label & CLI."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_e2e_001"
    monkeypatch.setenv("EDGEFORGE_TORCH_EXPORT_PYTHON", sys.executable)
    monkeypatch.setenv("EDGEFORGE_TF_CONVERT_PYTHON", sys.executable)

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

    # Run via CLI --run <run_id> --json
    code, stdout, stderr = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run",
            run_id,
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
    envelope = json.loads(stdout)
    validate_against_contract_schema(
        envelope,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    assert envelope["ok"] is True

    eval_report = envelope["data"]["evaluation"]
    validate_against_contract_schema(
        eval_report,
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    assert eval_report["execution_device"] == "cpu"
    assert eval_report["dataset_provenance"]["name"] == "tiny_synth_eval"
    assert eval_report["dataset_provenance"]["is_fallback_dataset"] is True
    assert "Fallback dataset" in eval_report["dataset_provenance"]["fallback_label"]

    variants = eval_report["variants"]
    assert [v["variant"] for v in variants] == ["fp32", "fp16", "int8_dynamic", "int8_full"]

    # Verify separated conversion loss arithmetic (source FP32 vs CPU TFLite FP32)
    conv_loss = eval_report["conversion_loss"]
    fp32_var = variants[0]
    assert conv_loss["tflite_fp32_value"] == fp32_var["metrics"]["top1"]
    exp_conv_abs, exp_conv_rel = compute_accuracy_loss(
        conv_loss["source_fp32_value"],
        conv_loss["tflite_fp32_value"],
    )
    assert conv_loss["absolute_drop_pp"] == exp_conv_abs
    assert conv_loss["relative_drop_pct"] == exp_conv_rel

    # Verify per-variant quantization loss & compression ratio arithmetic vs CPU TFLite FP32
    fp32_top1 = fp32_var["metrics"]["top1"]
    fp32_size = fp32_var["file_size_bytes"]
    assert fp32_var["quantization_loss"]["absolute_drop_pp"] == 0.0
    assert fp32_var["quantization_loss"]["relative_drop_pct"] == 0.0
    assert fp32_var["compression_ratio"] == 1.0

    for item in variants:
        exp_abs, exp_rel = compute_accuracy_loss(fp32_top1, item["metrics"]["top1"])
        assert item["quantization_loss"]["baseline_variant"] == "fp32"
        assert item["quantization_loss"]["absolute_drop_pp"] == exp_abs
        assert item["quantization_loss"]["relative_drop_pct"] == exp_rel
        assert item["compression_ratio"] == round(fp32_size / item["file_size_bytes"], 4)
        assert item["eval_wall_time_sec"] >= 0.0

    # Persisted summary.md and human CLI output (--run-id alias) show dataset label & variants
    summary_path = ws.workspace_root / envelope["data"]["summary_path_rel"]
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "tiny_synth_eval" in summary_text
    assert "FALLBACK" in summary_text.upper()
    assert "CPU only" in summary_text

    h_code, h_out, _ = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run-id",
            run_id,
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
        ]
    )
    assert h_code == 0
    assert "tiny_synth_eval" in h_out
    assert "Conversion Loss" in h_out
    for name in ("fp32", "fp16", "int8_dynamic", "int8_full"):
        assert name in h_out
