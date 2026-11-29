"""Integration tests for evaluate pre-flight fail-fast, atomic cleanup, and structured errors."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.store import compute_sha256
from edgeforge_core.zoo.entrypoints import build_deterministic_tiny_cnn_weights
from tests.conftest import (
    TinyCnnEvaluateWorkspace,
    create_labeled_synthetic_split,
    create_overlapping_labeled_eval_datasets,
    validate_against_contract_schema,
    write_test_manifest,
)


def _assert_clean_failed_eval_dir(eval_dir: Path) -> dict[str, Any]:
    assert not (eval_dir / "evaluation.json").exists()
    assert not (eval_dir / "summary.md").exists()
    assert not (eval_dir / "manifest.json").exists()
    assert not (eval_dir.parent / ".tmp_evaluate").exists()
    err_path = eval_dir / "error.json"
    log_path = eval_dir / "stage.log"
    assert err_path.is_file()
    assert log_path.is_file()
    return dict(json.loads(err_path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("overlap_kind", ["content_hash", "sample_id"])
def test_evaluate_overlap_fail_fast_by_content_hash_and_sample_id(
    tmp_path: Path,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
    overlap_kind: Literal["content_hash", "sample_id"],
) -> None:
    """Calibration/evaluation overlap fails pre-flight before workers with zero partial files."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    dataset_root = ws / "datasets" / f"overlap_{overlap_kind}"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    weights_sha = compute_sha256(weights_path)
    create_overlapping_labeled_eval_datasets(
        dataset_root,
        overlap_kind=overlap_kind,
        cal_count=100,
        eval_count=20,
        seed=42,
    )
    model_id = f"tiny_overlap_{overlap_kind}"
    write_test_manifest(
        zoo_dir=zoo_dir,
        model_id=model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=weights_sha,
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_dynamic", "int8_full"],
        io_type="int8",
        metrics=["top1", "top5"],
    )

    conv = run_convert_stage(
        model_id,
        run_id="run_overlap_001",
        seed=42,
        workspace_root=ws,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error

    monkeypatch.setenv("EDGEFORGE_TORCH_EXPORT_PYTHON", str(ws / "nonexistent_torch_worker"))

    code, stdout, stderr = invoke_cli(
        [
            "evaluate",
            model_id,
            "--run",
            "run_overlap_001",
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(artifacts_dir),
            "--workspace-dir",
            str(ws),
            "--json",
        ]
    )
    assert code == 1
    assert stderr == ""
    assert "Traceback" not in stdout
    payload = json.loads(stdout)
    validate_against_contract_schema(
        payload,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    assert payload["ok"] is False
    err = payload["error"]
    assert err["stage"] == "evaluate"
    assert "overlap" in err["message"].lower() or "disjoint" in err["message"].lower()
    assert "Traceback" not in err["log_excerpt"]

    eval_dir = artifacts_dir / model_id / "run_overlap_001" / "evaluate"
    persisted_err = _assert_clean_failed_eval_dir(eval_dir)
    validate_against_contract_schema(
        persisted_err,
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )


def test_evaluate_unknown_run_and_missing_or_corrupted_artifacts(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Unknown --run, missing artifacts, and SHA-256 tampering fail cleanly and atomically."""
    ws = tiny_cnn_evaluate_env.base

    # (b) No completed convert/quantize run exists with run_id=None
    no_runs = run_evaluate_stage(
        ws.model_id,
        run_id=None,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert no_runs.ok is False and no_runs.error is not None
    assert no_runs.error.stage == "evaluate"
    assert "Traceback" not in no_runs.error.log_excerpt

    # (a) Unknown --run must fail without creating bogus run directory
    unknown = run_evaluate_stage(
        ws.model_id,
        run_id="run_unknown_999",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert unknown.ok is False and unknown.error is not None
    assert unknown.error.stage == "evaluate"
    assert not (ws.artifacts_dir / ws.model_id / "run_unknown_999").exists()

    # (c) Missing quantized .tflite artifact on existing run
    run_missing = "run_missing_art"
    assert run_convert_stage(
        ws.model_id,
        run_id=run_missing,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    ).ok
    q_env = run_quantize_stage(
        ws.model_id,
        modes=["fp16", "int8_dynamic", "int8_full"],
        run_id=run_missing,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert q_env.ok and q_env.data is not None
    int8_rec = next(v for v in q_env.data.variants if v.variant == "int8_full")
    (ws.workspace_root / int8_rec.tflite_path_rel).unlink()

    res_missing = run_evaluate_stage(
        ws.model_id,
        run_id=run_missing,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert res_missing.ok is False and res_missing.error is not None
    assert res_missing.error.stage == "evaluate"
    persisted_m = _assert_clean_failed_eval_dir(
        ws.artifacts_dir / ws.model_id / run_missing / "evaluate"
    )
    validate_against_contract_schema(
        persisted_m,
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )

    # (d) Corrupted FP32 .tflite SHA-256
    run_corrupt = "run_corrupt_sha"
    conv_c = run_convert_stage(
        ws.model_id,
        run_id=run_corrupt,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv_c.ok and conv_c.data is not None
    (ws.workspace_root / conv_c.data.tflite_fp32_path_rel).write_bytes(b"TAMPERED_BYTES")

    res_corrupt = run_evaluate_stage(
        ws.model_id,
        run_id=run_corrupt,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert res_corrupt.ok is False and res_corrupt.error is not None
    assert res_corrupt.error.stage == "evaluate"
    assert "sha-256" in res_corrupt.error.message.lower()
    _assert_clean_failed_eval_dir(ws.artifacts_dir / ws.model_id / run_corrupt / "evaluate")


def test_evaluate_missing_or_insufficient_evaluation_dataset(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
) -> None:
    """Missing or undersized evaluation splits fail cleanly with actionable data guidance."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_ds_err"
    assert run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    ).ok

    # (a) Missing evaluation split directory
    shutil.rmtree(tiny_cnn_evaluate_env.eval_dir)
    res_missing = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert res_missing.ok is False and res_missing.error is not None
    assert res_missing.error.stage == "evaluate"
    assert "data/README.md" in res_missing.error.remediation
    _assert_clean_failed_eval_dir(ws.artifacts_dir / ws.model_id / run_id / "evaluate")

    # (b) Insufficient labeled samples (< requested count=20)
    create_labeled_synthetic_split(
        tiny_cnn_evaluate_env.eval_dir,
        count=5,
        num_classes=4,
        seed=9999,
    )
    res_short = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert res_short.ok is False and res_short.error is not None
    assert res_short.error.stage == "evaluate"
    assert "fewer" in res_short.error.message.lower()
    _assert_clean_failed_eval_dir(ws.artifacts_dir / ws.model_id / run_id / "evaluate")


@pytest.mark.parametrize("task", ["audio_classification"])
def test_evaluate_rejects_unsupported_tasks(
    tmp_path: Path,
    contracts_registry: Registry[Any],
    task: Literal["audio_classification"],
) -> None:
    """Unsupported task manifests fail fast with structured stage='evaluate' error."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    dataset_root = ws / "datasets" / "unused"
    model_id = f"unsupported_{task}"
    write_test_manifest(
        zoo_dir=zoo_dir,
        model_id=model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=compute_sha256(weights_path),
        task=task,
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        metrics=["top1"],
    )

    env = run_evaluate_stage(
        model_id,
        workspace_root=ws,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert env.ok is False and env.error is not None
    assert env.error.stage == "evaluate"
    assert "only 'classification' and 'detection' evaluation are supported" in (
        env.error.message.lower()
    )
    assert "Traceback" not in env.error.log_excerpt
    validate_against_contract_schema(
        env.model_dump(mode="json"),
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )


def test_evaluate_rejects_incomplete_detection_manifest(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Detection manifests missing output.tensors/postprocess fail fast with stage='evaluate'."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    dataset_root = ws / "datasets" / "unused"
    write_test_manifest(
        zoo_dir=zoo_dir,
        model_id="incomplete_det",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=compute_sha256(weights_path),
        task="detection",
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        metrics=["top1"],
    )

    env = run_evaluate_stage(
        "incomplete_det",
        workspace_root=ws,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert env.ok is False and env.error is not None
    assert env.error.stage == "evaluate"
    assert "output.tensors" in env.error.message
    assert "Traceback" not in env.error.log_excerpt
    validate_against_contract_schema(
        env.model_dump(mode="json"),
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )


def test_evaluate_mid_stage_worker_failure_atomic_cleanup(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-stage worker crash cleans .tmp_evaluate, leaves zero partials, writes error.json."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_mid_crash"
    assert run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    ).ok
    assert run_quantize_stage(
        ws.model_id,
        modes=["fp16", "int8_dynamic", "int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    ).ok

    def _crash_pool(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated LiteRT crash")

    monkeypatch.setattr("edgeforge_core.stages.evaluate.evaluate_tflite_in_pool", _crash_pool)

    env = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert env.ok is False and env.error is not None
    assert env.error.stage == "evaluate"
    assert "simulated LiteRT crash" in env.error.message
    assert "Traceback" not in env.error.message
    assert "Traceback" not in env.error.log_excerpt

    persisted = _assert_clean_failed_eval_dir(ws.artifacts_dir / ws.model_id / run_id / "evaluate")
    validate_against_contract_schema(
        persisted,
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
