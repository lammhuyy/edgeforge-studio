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
from edgeforge_core.stages.evaluate import run_evaluate_stage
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


def test_tiny_cnn_evaluate_workers_determinism_cpu_only_and_progress(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify bit-identical metrics across --workers 1 vs 2, CPU-only reporting, and progress."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_workers_002"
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

    envelopes: dict[int, dict[str, Any]] = {}
    for w_count in (1, 2):
        code, stdout, stderr = invoke_cli(
            [
                "evaluate",
                ws.model_id,
                "--run",
                run_id,
                "--workers",
                str(w_count),
                "--force",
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
        env = json.loads(stdout)
        validate_against_contract_schema(
            env,
            "core-facade/schemas/cli-evaluate.schema.json",
            contracts_registry,
        )
        validate_against_contract_schema(
            env["data"]["evaluation"],
            "run-record/schemas/evaluation.schema.json",
            contracts_registry,
        )
        assert env["data"]["manifest"]["parameters"]["workers"] == w_count
        assert env["data"]["evaluation"]["execution_device"] == "cpu"
        envelopes[w_count] = env

    ev1 = envelopes[1]["data"]["evaluation"]
    ev2 = envelopes[2]["data"]["evaluation"]
    for field in (
        "source_framework",
        "metric_name",
        "source_fp32_value",
        "tflite_fp32_value",
        "absolute_drop_pp",
        "relative_drop_pct",
        "source_execution_device",
        "source_metrics",
    ):
        assert ev1["conversion_loss"][field] == ev2["conversion_loss"][field]
    assert ev1["conversion_loss"]["source_eval_wall_time_sec"] >= 0.0
    assert ev2["conversion_loss"]["source_eval_wall_time_sec"] >= 0.0
    for v1, v2 in zip(ev1["variants"], ev2["variants"], strict=True):
        assert v1["variant"] == v2["variant"]
        assert v1["metrics"] == v2["metrics"]
        assert v1["quantization_loss"] == v2["quantization_loss"]

    eval_json_path = ws.workspace_root / envelopes[2]["data"]["evaluation_path_rel"]
    summary_path = ws.workspace_root / envelopes[2]["data"]["summary_path_rel"]
    eval_json_lower = eval_json_path.read_text(encoding="utf-8").lower()
    summary_raw = summary_path.read_text(encoding="utf-8")
    summary_no_disclaimer = summary_raw.lower().replace("never gpu-accelerated", "")
    for forbidden_claim in ("gpu accelerated", "gpu-accelerated"):
        assert forbidden_claim not in eval_json_lower
        assert forbidden_claim not in summary_no_disclaimer
    assert "CPU only (never GPU-accelerated)" in summary_raw

    h_code, h_out, h_err = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run",
            run_id,
            "--workers",
            "2",
            "--force",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
        ]
    )
    assert h_code == 0, h_err
    assert h_err.strip() != ""
    for variant_name in ("fp32", "fp16", "int8_dynamic", "int8_full"):
        assert variant_name in h_err
        assert variant_name in h_out
    assert "CPU" in h_err
    sample_count = int(ev2["dataset_provenance"]["sample_count"])
    assert sample_count > 0
    assert f"{sample_count}/{sample_count}" in h_err
    assert "CPU only" in h_out
    assert "Conversion Loss" in h_out
    combined_human = (h_out + h_err).lower().replace("never gpu-accelerated", "")
    assert "gpu accelerated" not in combined_human
    assert "gpu-accelerated" not in combined_human


def test_tiny_cnn_evaluate_partial_variant_subset_and_fp32_only(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluate fp32-only runs, partial subsets, and per-mode quantize manifests without padding."""
    ws = tiny_cnn_evaluate_env.base
    monkeypatch.setenv("EDGEFORGE_TORCH_EXPORT_PYTHON", sys.executable)
    monkeypatch.setenv("EDGEFORGE_TF_CONVERT_PYTHON", sys.executable)

    # Case 1: fp32-only (convert completed, quantize not run)
    run_fp32 = "run_subset_fp32_only"
    assert run_convert_stage(
        ws.model_id,
        run_id=run_fp32,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    ).ok
    ev_fp32 = run_evaluate_stage(
        ws.model_id,
        run_id=run_fp32,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert ev_fp32.ok is True and ev_fp32.data is not None, ev_fp32.error
    assert [v.variant for v in ev_fp32.data.evaluation.variants] == ["fp32"]
    validate_against_contract_schema(
        ev_fp32.data.evaluation.model_dump(mode="json"),
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )

    # Case 2: partial quantized subset (fp16 + int8_full, omitting int8_dynamic)
    run_two = "run_subset_two"
    assert run_convert_stage(
        ws.model_id,
        run_id=run_two,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    ).ok
    assert run_quantize_stage(
        ws.model_id,
        modes=["fp16", "int8_full"],
        run_id=run_two,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    ).ok
    ev_two = run_evaluate_stage(
        ws.model_id,
        run_id=run_two,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert ev_two.ok is True and ev_two.data is not None, ev_two.error
    assert [v.variant for v in ev_two.data.evaluation.variants] == ["fp32", "fp16", "int8_full"]
    validate_against_contract_schema(
        ev_two.data.evaluation.model_dump(mode="json"),
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )

    # Case 3: fallback to per-mode quantize_<mode>/manifest.json when aggregate manifest is absent
    (ws.artifacts_dir / ws.model_id / run_two / "quantize" / "manifest.json").unlink()
    ev_sub_fallback = run_evaluate_stage(
        ws.model_id,
        run_id=run_two,
        force=True,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert ev_sub_fallback.ok is True and ev_sub_fallback.data is not None, ev_sub_fallback.error
    assert [v.variant for v in ev_sub_fallback.data.evaluation.variants] == [
        "fp32",
        "fp16",
        "int8_full",
    ]
