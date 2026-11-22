"""Integration tests for evaluate stage input-hash caching, resumability, and reruns."""

from __future__ import annotations

import json
import shutil
import sys
from typing import Any

import numpy as np
import pytest
import yaml
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.errors import EvaluateCliEnvelope
from edgeforge_core.provenance import PACKAGE_ROOT, RunStageManifest
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
    TinyCnnEvaluateWorkspace,
    TinyCnnWorkspace,
    validate_against_contract_schema,
)


def _convert_and_quantize(
    ws: TinyCnnWorkspace,
    run_id: str,
    *,
    modes: list[str] | None = None,
) -> None:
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
        modes=modes or ["fp16", "int8_dynamic", "int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert quant.ok is True, quant.error


def _require_eval_manifest(env: EvaluateCliEnvelope) -> RunStageManifest:
    assert env.ok is True and env.data is not None, env.error
    assert env.data.manifest is not None
    return env.data.manifest


def _raise_if_pool_called(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("LiteRT process pool must not execute on cache hit")


def test_evaluate_cache_hit_and_worker_count_invariance(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unchanged inputs hit CAS cache and skip workers even when --workers changes."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_cache_1"
    _convert_and_quantize(ws, run_id)

    first = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workers=1,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    m1 = _require_eval_manifest(first)
    assert m1.parameters["cache_hit"] is False
    hash_1 = m1.parameters["stage_input_hash"]
    assert isinstance(hash_1, str) and len(hash_1) == 64

    monkeypatch.setattr(
        "edgeforge_core.stages.evaluate.evaluate_tflite_in_pool",
        _raise_if_pool_called,
    )
    nonexistent_torch = str(ws.workspace_root / "nonexistent_torch_worker")

    second = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workers=2,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=nonexistent_torch,
    )
    m2 = _require_eval_manifest(second)
    assert second.data is not None
    assert m2.parameters["cache_hit"] is True
    assert m2.parameters["stage_input_hash"] == hash_1
    assert m2.parameters["workers"] == 2
    assert m2.rerun_comparison is not None
    assert m2.rerun_comparison.reference_run_id == run_id
    assert m2.rerun_comparison.output_hashes_matched is True
    assert m2.rerun_comparison.mismatched_files == []

    validate_against_contract_schema(
        second.model_dump(mode="json"),
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    eval_path = ws.artifacts_dir / ws.model_id / run_id / "evaluate" / "evaluation.json"
    manifest_path = ws.artifacts_dir / ws.model_id / run_id / "evaluate" / "manifest.json"
    validate_against_contract_schema(
        json.loads(eval_path.read_text(encoding="utf-8")),
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        json.loads(manifest_path.read_text(encoding="utf-8")),
        "run-record/schemas/manifest.schema.json",
        contracts_registry,
    )


def test_evaluate_cross_run_cache_restore_aligns_run_id_and_summary(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restoring cached evaluation across run IDs aligns evaluation.json.run_id and summary.md."""
    ws = tiny_cnn_evaluate_env.base
    _convert_and_quantize(ws, "run_x_1")
    _convert_and_quantize(ws, "run_x_2")

    env1 = run_evaluate_stage(
        ws.model_id,
        run_id="run_x_1",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    m1 = _require_eval_manifest(env1)
    assert m1.parameters["cache_hit"] is False
    hash_1 = m1.parameters["stage_input_hash"]

    monkeypatch.setattr(
        "edgeforge_core.stages.evaluate.evaluate_tflite_in_pool",
        _raise_if_pool_called,
    )
    nonexistent_torch = str(ws.workspace_root / "nonexistent_torch_worker")

    env2 = run_evaluate_stage(
        ws.model_id,
        run_id="run_x_2",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=nonexistent_torch,
    )
    m2 = _require_eval_manifest(env2)
    assert env2.data is not None
    assert m2.parameters["cache_hit"] is True
    assert m2.parameters["stage_input_hash"] == hash_1
    assert env2.data.evaluation.run_id == "run_x_2"
    assert m2.rerun_comparison is not None
    assert m2.rerun_comparison.reference_run_id == "run_x_1"

    eval2_path = ws.artifacts_dir / ws.model_id / "run_x_2" / "evaluate" / "evaluation.json"
    summary2_path = ws.artifacts_dir / ws.model_id / "run_x_2" / "evaluate" / "summary.md"
    eval2_doc = json.loads(eval2_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        eval2_doc,
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    assert eval2_doc["run_id"] == "run_x_2"

    summary2_text = summary2_path.read_text(encoding="utf-8")
    assert "run_x_2" in summary2_text
    assert "run_x_1" not in summary2_text

    eval1_path = ws.artifacts_dir / ws.model_id / "run_x_1" / "evaluate" / "evaluation.json"
    assert json.loads(eval1_path.read_text(encoding="utf-8"))["run_id"] == "run_x_1"


def test_evaluate_cache_invalidation_on_dataset_seed_model_and_toolchain(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
) -> None:
    """Dataset mutation, seed change, toolchain.lock bump, or new variant miss cache."""
    ws = tiny_cnn_evaluate_env.base
    lock_copy = ws.workspace_root / "toolchain.lock"
    shutil.copy2(PACKAGE_ROOT / "toolchain.lock", lock_copy)

    run_id = "run_inv_1"
    _convert_and_quantize(ws, run_id)

    m0 = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    assert m0.parameters["cache_hit"] is False
    h0 = m0.parameters["stage_input_hash"]

    m_hit = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    assert m_hit.parameters["cache_hit"] is True
    assert m_hit.parameters["stage_input_hash"] == h0

    # (a) Mutate an evaluation sample keeping disjointness intact
    sample_file = sorted(tiny_cnn_evaluate_env.eval_dir.glob("eval_*.npy"))[0]
    arr = np.load(sample_file, allow_pickle=False)
    arr[0, 1, 0] = np.uint8((int(arr[0, 1, 0]) + 19) % 256)
    with sample_file.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)

    m_ds = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    h_ds = m_ds.parameters["stage_input_hash"]
    assert m_ds.parameters["cache_hit"] is False
    assert h_ds != h0

    # (b) Change datasets.evaluation.seed in manifest YAML
    manifest_doc = yaml.safe_load(ws.manifest_path.read_text(encoding="utf-8"))
    manifest_doc["datasets"]["evaluation"]["seed"] = 99
    ws.manifest_path.write_text(yaml.safe_dump(manifest_doc, sort_keys=False), encoding="utf-8")

    m_seed = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    h_seed = m_seed.parameters["stage_input_hash"]
    assert m_seed.parameters["cache_hit"] is False
    assert h_seed != h_ds

    # (c1) Bump core ai-edge-litert version in toolchain.lock
    lock_doc = json.loads(lock_copy.read_text(encoding="utf-8"))
    lock_doc["environments"]["core"]["packages"]["ai-edge-litert"] = "1.4.1"
    lock_copy.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    m_litert = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    h_litert = m_litert.parameters["stage_input_hash"]
    assert m_litert.parameters["cache_hit"] is False
    assert h_litert != h_seed

    # (c2) Bump torch-export package version in toolchain.lock
    lock_doc["environments"]["torch-export"]["packages"]["torch"] = "2.4.2"
    lock_copy.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    m_torch = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    h_torch = m_torch.parameters["stage_input_hash"]
    assert m_torch.parameters["cache_hit"] is False
    assert h_torch != h_litert

    # (d) Add an extra quantized variant (int8_full_floatio)
    _convert_and_quantize(
        ws, run_id, modes=["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
    )
    m_var = _require_eval_manifest(
        run_evaluate_stage(
            ws.model_id,
            run_id=run_id,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            torch_python=sys.executable,
        )
    )
    assert m_var.parameters["cache_hit"] is False
    assert m_var.parameters["stage_input_hash"] != h_torch


def _deterministic_eval_signature(eval_doc: dict[str, Any]) -> dict[str, Any]:
    cl = eval_doc["conversion_loss"]
    return {
        "conversion_loss": {
            "source_fp32_value": cl["source_fp32_value"],
            "tflite_fp32_value": cl["tflite_fp32_value"],
            "absolute_drop_pp": cl["absolute_drop_pp"],
            "relative_drop_pct": cl["relative_drop_pct"],
        },
        "variants": [
            {
                "variant": v["variant"],
                "metrics": v["metrics"],
                "quantization_loss": v["quantization_loss"],
                "file_size_bytes": v["file_size_bytes"],
                "compression_ratio": v["compression_ratio"],
            }
            for v in eval_doc["variants"]
        ],
    }


def test_evaluate_force_recomputation_and_chronological_rerun_comparison(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--force recomputes identically and rerun_comparison orders prior runs chronologically."""
    ws = tiny_cnn_evaluate_env.base
    monkeypatch.setenv("EDGEFORGE_TORCH_EXPORT_PYTHON", sys.executable)
    monkeypatch.setenv("EDGEFORGE_TF_CONVERT_PYTHON", sys.executable)

    for rid in ("run_zeta", "run_alpha", "run_mid"):
        _convert_and_quantize(ws, rid)

    env_zeta = run_evaluate_stage(
        ws.model_id,
        run_id="run_zeta",
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    _require_eval_manifest(env_zeta)
    assert env_zeta.data is not None

    env_alpha = run_evaluate_stage(
        ws.model_id,
        run_id="run_alpha",
        force=True,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    m_alpha = _require_eval_manifest(env_alpha)
    assert env_alpha.data is not None
    assert m_alpha.parameters["cache_hit"] is False

    env_mid = run_evaluate_stage(
        ws.model_id,
        run_id="run_mid",
        force=True,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    m_mid = _require_eval_manifest(env_mid)
    assert env_mid.data is not None
    assert m_mid.parameters["cache_hit"] is False
    assert m_mid.rerun_comparison is not None
    assert m_mid.rerun_comparison.reference_run_id == "run_alpha"
    assert isinstance(m_mid.rerun_comparison.output_hashes_matched, bool)

    sig_zeta = _deterministic_eval_signature(env_zeta.data.evaluation.model_dump(mode="json"))
    sig_alpha = _deterministic_eval_signature(env_alpha.data.evaluation.model_dump(mode="json"))
    sig_mid = _deterministic_eval_signature(env_mid.data.evaluation.model_dump(mode="json"))
    assert sig_zeta == sig_alpha == sig_mid

    code, stdout, stderr = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run",
            "run_mid",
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
    cli_env = json.loads(stdout)
    validate_against_contract_schema(
        cli_env,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    assert cli_env["data"]["manifest"]["parameters"]["cache_hit"] is False
    assert cli_env["data"]["manifest"]["rerun_comparison"]["reference_run_id"] == "run_mid"
    assert _deterministic_eval_signature(cli_env["data"]["evaluation"]) == sig_mid
