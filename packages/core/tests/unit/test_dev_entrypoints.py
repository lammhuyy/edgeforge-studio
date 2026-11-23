"""Unit tests for curated vs. opt-in dev/test PyTorch model entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.stages.runner import StageWorkerRequest, TorchEvalWorkerRequest
from edgeforge_core.workers.torch_eval_worker import main as torch_eval_worker_main
from edgeforge_core.workers.torch_export_worker import main as torch_export_worker_main
from edgeforge_core.zoo.entrypoints import (
    PyTorchEntrypointError,
    mobilenetv2_035_96,
    mobilenetv2_100_224,
    resolve_pytorch_entrypoint,
    validate_and_filter_mobilenetv2_state_dict,
)
from tests.conftest import TinyCnnEvaluateWorkspace, write_test_manifest


def test_resolve_pytorch_entrypoint_curated_dev_gate_and_security(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Curated models work by default; dev models need EDGEFORGE_DEV_MODELS=1; externals blocked."""
    monkeypatch.delenv("EDGEFORGE_DEV_MODELS", raising=False)

    assert (
        resolve_pytorch_entrypoint("edgeforge_core.zoo.entrypoints:mobilenetv2_035_96")
        is mobilenetv2_035_96
    )

    with pytest.raises(PyTorchEntrypointError) as exc_disabled:
        resolve_pytorch_entrypoint("edgeforge_core.zoo.entrypoints:mobilenetv2_100_224")
    assert "dev/debug/test-only" in str(exc_disabled.value)
    assert "EDGEFORGE_DEV_MODELS=1" in exc_disabled.value.remediation

    assert (
        resolve_pytorch_entrypoint(
            "edgeforge_core.zoo.entrypoints:mobilenetv2_100_224",
            allow_dev=True,
        )
        is mobilenetv2_100_224
    )

    for truthy in ("1", "true", "YES"):
        monkeypatch.setenv("EDGEFORGE_DEV_MODELS", truthy)
        assert (
            resolve_pytorch_entrypoint("edgeforge_core.zoo.entrypoints:mobilenetv2_100_224")
            is mobilenetv2_100_224
        )
        assert (
            resolve_pytorch_entrypoint(
                "edgeforge_core.zoo.entrypoints:mobilenetv2_100_224",
                purpose="eval",
            )
            is mobilenetv2_100_224
        )

    for bad_entrypoint in (
        "os:system",
        "builtins:eval",
        "my_pkg.mod:model",
        "no_colon_here",
        "edgeforge_core.zoo.entrypoints:",
        "edgeforge_core.zoo.entrypoints:does_not_exist",
    ):
        with pytest.raises(PyTorchEntrypointError):
            resolve_pytorch_entrypoint(bad_entrypoint, allow_dev=True)

    # Export-only negative fixture trap is rejected for evaluation
    assert (
        resolve_pytorch_entrypoint(
            "edgeforge_core.zoo.entrypoints:broken_tflite_op_test",
            purpose="export",
        )
        is not None
    )
    with pytest.raises(PyTorchEntrypointError):
        resolve_pytorch_entrypoint(
            "edgeforge_core.zoo.entrypoints:broken_tflite_op_test",
            purpose="eval",
        )


def test_mobilenetv2_100_width_mult_state_dict_validation() -> None:
    """validate_and_filter_mobilenetv2_state_dict supports width_mult=1.0 cleanly."""
    model_shapes = {
        "features.0.0.weight": (32, 3, 3, 3),
        "classifier.1.weight": (1000, 1280),
        "classifier.1.bias": (1000,),
    }
    state_shapes_diff_head = {
        "features.0.0.weight": (32, 3, 3, 3),
        "classifier.1.weight": (10, 1280),
        "classifier.1.bias": (10,),
    }
    matched, skipped = validate_and_filter_mobilenetv2_state_dict(
        model_shapes,
        state_shapes_diff_head,
        width_mult=1.0,
    )
    assert matched == ["features.0.0.weight"]
    assert skipped == ["classifier.1.weight", "classifier.1.bias"]

    incompatible_backbone: dict[str, tuple[int, ...]] = {
        "features.0.0.weight": (16, 3, 3, 3),
    }
    with pytest.raises(ValueError, match="width_mult=1.0"):
        validate_and_filter_mobilenetv2_state_dict(
            model_shapes,
            incompatible_backbone,
            width_mult=1.0,
        )


def test_convert_quantize_evaluate_enforce_dev_models_gate_fail_fast(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dev-only manifest fails fast across convert/quantize/evaluate when dev flag is unset."""
    monkeypatch.delenv("EDGEFORGE_DEV_MODELS", raising=False)
    ws = tiny_cnn_evaluate_env.base
    dev_model_id = "mobilenetv2_100_224"
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id=dev_model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:mobilenetv2_100_224",
        weights_path=ws.weights_path,
        calibration_path=tiny_cnn_evaluate_env.dataset_root,
        evaluation_path=tiny_cnn_evaluate_env.dataset_root,
        calibration_count=10,
        evaluation_count=10,
    )

    def _forbid_worker(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Subprocess worker must not launch when dev models are disabled")

    monkeypatch.setattr("edgeforge_core.stages.convert.run_stage_worker", _forbid_worker)
    monkeypatch.setattr("edgeforge_core.stages.evaluate.run_torch_eval_worker", _forbid_worker)

    conv_env = run_convert_stage(
        dev_model_id,
        run_id="run_dev_gate_001",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv_env.ok is False
    assert conv_env.error is not None
    assert conv_env.error.stage == "source_to_onnx"
    assert "EDGEFORGE_DEV_MODELS=1" in conv_env.error.remediation

    quant_env = run_quantize_stage(
        dev_model_id,
        run_id="run_dev_gate_001",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert quant_env.ok is False
    assert quant_env.error is not None
    assert quant_env.error.stage == "quantize"
    assert "EDGEFORGE_DEV_MODELS=1" in quant_env.error.remediation

    eval_env = run_evaluate_stage(
        dev_model_id,
        run_id="run_dev_gate_001",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert eval_env.ok is False
    assert eval_env.error is not None
    assert eval_env.error.stage == "evaluate"
    assert "EDGEFORGE_DEV_MODELS=1" in eval_env.error.remediation


def test_workers_reject_dev_entrypoint_without_env_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """torch_export_worker and torch_eval_worker emit structured dev-gate error when disabled."""
    monkeypatch.delenv("EDGEFORGE_DEV_MODELS", raising=False)

    export_req = StageWorkerRequest(
        stage="source_to_onnx",
        model_id="mobilenetv2_100_224",
        run_id="run_worker_gate_001",
        seed=42,
        entrypoint="edgeforge_core.zoo.entrypoints:mobilenetv2_100_224",
        weights_path=str(tmp_path / "weights.pth"),
        input_shape_nhwc=[1, 224, 224, 3],
        input_dtype="float32",
        layout_source="NCHW",
        num_classes=1000,
        opset=17,
        parity_atol=1e-4,
        parity_samples_npy_path=str(tmp_path / "samples.npy"),
        reference_outputs_npy_path=str(tmp_path / "ref.npy"),
        output_artifact_path=str(tmp_path / "out.onnx"),
        parity_report_path=str(tmp_path / "parity.json"),
        log_file_path=str(tmp_path / "export.log"),
    )
    export_req_path = tmp_path / "export_req.json"
    export_req_path.write_text(export_req.model_dump_json(), encoding="utf-8")
    assert torch_export_worker_main(["--request", str(export_req_path)]) == 1
    export_evt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert export_evt["event"] == "error"
    assert "EDGEFORGE_DEV_MODELS=1" in export_evt["payload"]["remediation"]

    eval_req = TorchEvalWorkerRequest(
        model_id="mobilenetv2_100_224",
        run_id="run_worker_gate_001",
        seed=42,
        entrypoint="edgeforge_core.zoo.entrypoints:mobilenetv2_100_224",
        weights_path=str(tmp_path / "weights.pth"),
        input_shape_nhwc=[1, 224, 224, 3],
        layout_source="NCHW",
        num_classes=1000,
        samples_npy_path=str(tmp_path / "eval_samples.npy"),
        output_logits_npy_path=str(tmp_path / "logits.npy"),
        log_file_path=str(tmp_path / "eval.log"),
    )
    eval_req_path = tmp_path / "eval_req.json"
    eval_req_path.write_text(eval_req.model_dump_json(), encoding="utf-8")
    assert torch_eval_worker_main(["--request", str(eval_req_path)]) == 1
    eval_evt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert eval_evt["event"] == "error"
    assert "EDGEFORGE_DEV_MODELS=1" in eval_evt["payload"]["remediation"]
