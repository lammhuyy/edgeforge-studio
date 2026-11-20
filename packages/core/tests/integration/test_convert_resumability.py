"""Integration tests for input-hash resumability, partial resume, --force, and determinism."""

from __future__ import annotations

import json
import shutil
import sys

import yaml

from edgeforge_core.provenance import PACKAGE_ROOT
from edgeforge_core.stages.convert import run_convert_stage
from tests.conftest import TinyCnnWorkspace


def test_rerun_skips_completed_stages_via_input_hash(tiny_cnn_env: TinyCnnWorkspace) -> None:
    """Re-running with unchanged inputs skips both subprocess stages via CAS cache."""
    first = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_cache_1",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert first.ok is True and first.data is not None
    sub1 = first.data.manifest.parameters["sub_stages"]
    assert sub1["source_to_onnx"]["cache_hit"] is False
    assert sub1["onnx_to_tflite_fp32"]["cache_hit"] is False

    # Pass nonexistent worker executables to prove neither subprocess worker is launched
    missing_py = str(tiny_cnn_env.workspace_root / "nonexistent_worker_python")
    second = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_cache_2",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        torch_python=missing_py,
        tf_python=missing_py,
    )
    assert second.ok is True and second.data is not None
    sub2 = second.data.manifest.parameters["sub_stages"]
    assert sub2["source_to_onnx"]["cache_hit"] is True
    assert sub2["onnx_to_tflite_fp32"]["cache_hit"] is True
    assert second.data.manifest.rerun_comparison is not None
    assert second.data.manifest.rerun_comparison.reference_run_id == "run_cache_1"
    assert second.data.manifest.rerun_comparison.output_hashes_matched is True
    assert second.data.manifest.rerun_comparison.mismatched_files == []


def test_partial_resume_when_stage_2_failed_on_first_run(tiny_cnn_env: TinyCnnWorkspace) -> None:
    """If source_to_onnx succeeds and stage 2 fails, re-run skips stage 1 and finishes stage 2."""
    missing_py = str(tiny_cnn_env.workspace_root / "missing_tf_python")
    failed = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_partial_1",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        torch_python=sys.executable,
        tf_python=missing_py,
    )
    assert failed.ok is False and failed.error is not None
    assert failed.error.stage == "onnx_to_tflite_fp32"
    stage1_manifest = (
        tiny_cnn_env.artifacts_dir
        / tiny_cnn_env.model_id
        / "run_partial_1"
        / "source_to_onnx"
        / "manifest.json"
    )
    assert stage1_manifest.is_file()

    # Now fix tf_python while making torch_python invalid to prove Stage 1 is skipped via cache
    resumed = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_partial_2",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        torch_python=missing_py,
        tf_python=sys.executable,
    )
    assert resumed.ok is True and resumed.data is not None
    sub = resumed.data.manifest.parameters["sub_stages"]
    assert sub["source_to_onnx"]["cache_hit"] is True
    assert sub["onnx_to_tflite_fp32"]["cache_hit"] is False


def test_cache_invalidation_on_seed_manifest_or_toolchain_change(
    tiny_cnn_env: TinyCnnWorkspace,
) -> None:
    """Changing seed, manifest parity_atol, or toolchain.lock invalidates stage cache keys."""
    lock_copy = tiny_cnn_env.workspace_root / "toolchain.lock"
    shutil.copy2(PACKAGE_ROOT / "toolchain.lock", lock_copy)

    r1 = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_1",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r1.ok is True and r1.data is not None

    # 1. Seed change misses cache
    r_seed = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_seed",
        seed=99,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_seed.ok is True and r_seed.data is not None
    sub_seed = r_seed.data.manifest.parameters["sub_stages"]
    assert sub_seed["source_to_onnx"]["cache_hit"] is False
    assert sub_seed["onnx_to_tflite_fp32"]["cache_hit"] is False

    # 2. Manifest parity_atol change misses cache
    m_data = yaml.safe_load(tiny_cnn_env.manifest_path.read_text(encoding="utf-8"))
    m_data["export"]["parity_atol"] = 0.0005
    tiny_cnn_env.manifest_path.write_text(yaml.safe_dump(m_data, sort_keys=False), encoding="utf-8")
    r_manifest = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_manifest",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_manifest.ok is True and r_manifest.data is not None
    sub_manifest = r_manifest.data.manifest.parameters["sub_stages"]
    assert sub_manifest["source_to_onnx"]["cache_hit"] is False
    assert sub_manifest["onnx_to_tflite_fp32"]["cache_hit"] is False

    # 3. toolchain.lock bump misses cache for the affected stage
    lock_data = json.loads(lock_copy.read_text(encoding="utf-8"))
    lock_data["environments"]["tf-convert"]["packages"]["onnx2tf"] = "1.26.4"
    lock_copy.write_text(json.dumps(lock_data, indent=2), encoding="utf-8")
    r_lock = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_lock",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_lock.ok is True and r_lock.data is not None
    sub_lock = r_lock.data.manifest.parameters["sub_stages"]
    assert sub_lock["source_to_onnx"]["cache_hit"] is True
    assert sub_lock["onnx_to_tflite_fp32"]["cache_hit"] is False

    # 4. preprocess edit invalidates BOTH stage 1 and stage 2 (including parity samples)
    m_prep = yaml.safe_load(tiny_cnn_env.manifest_path.read_text(encoding="utf-8"))
    m_prep["preprocess"]["mean"] = [0.1, 0.1, 0.1]
    tiny_cnn_env.manifest_path.write_text(yaml.safe_dump(m_prep, sort_keys=False), encoding="utf-8")
    r_prep = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_prep",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_prep.ok is True and r_prep.data is not None
    sub_prep = r_prep.data.manifest.parameters["sub_stages"]
    assert sub_prep["source_to_onnx"]["cache_hit"] is False
    assert sub_prep["onnx_to_tflite_fp32"]["cache_hit"] is False

    # 5. toolchain.lock python_version bumps invalidate affected stage(s)
    lock_py = json.loads(lock_copy.read_text(encoding="utf-8"))
    lock_py["environments"]["tf-convert"]["python_version"] = "3.11.11"
    lock_copy.write_text(json.dumps(lock_py, indent=2), encoding="utf-8")
    r_tf_py = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_tf_py",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_tf_py.ok is True and r_tf_py.data is not None
    sub_tf_py = r_tf_py.data.manifest.parameters["sub_stages"]
    assert sub_tf_py["source_to_onnx"]["cache_hit"] is True
    assert sub_tf_py["onnx_to_tflite_fp32"]["cache_hit"] is False

    lock_core = json.loads(lock_copy.read_text(encoding="utf-8"))
    lock_core["environments"]["core"]["python_version"] = "3.11.12"
    lock_copy.write_text(json.dumps(lock_core, indent=2), encoding="utf-8")
    r_core_py = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_inv_core_py",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
        toolchain_lock_path=lock_copy,
    )
    assert r_core_py.ok is True and r_core_py.data is not None
    sub_core_py = r_core_py.data.manifest.parameters["sub_stages"]
    assert sub_core_py["source_to_onnx"]["cache_hit"] is False
    assert sub_core_py["onnx_to_tflite_fp32"]["cache_hit"] is False


def test_rerun_comparison_selects_latest_chronological_run(tiny_cnn_env: TinyCnnWorkspace) -> None:
    """rerun_comparison orders prior runs chronologically by timestamp_utc, not run_id text."""
    r_zeta = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_zeta",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert r_zeta.ok is True

    r_alpha = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_alpha",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert r_alpha.ok is True

    r_mid = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_mid",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert r_mid.ok is True and r_mid.data is not None
    assert r_mid.data.manifest.rerun_comparison is not None
    assert r_mid.data.manifest.rerun_comparison.reference_run_id == "run_alpha"

    for stage_name in ("source_to_onnx", "onnx_to_tflite_fp32"):
        sub_manifest = json.loads(
            (
                tiny_cnn_env.artifacts_dir
                / tiny_cnn_env.model_id
                / "run_mid"
                / stage_name
                / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        assert sub_manifest["rerun_comparison"]["reference_run_id"] == "run_alpha"
        assert sub_manifest["rerun_comparison"]["output_hashes_matched"] is True


def test_force_override_and_deterministic_metrics(tiny_cnn_env: TinyCnnWorkspace) -> None:
    """--force recomputes stages, preserves metrics, and populates rerun_comparison."""
    r1 = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_det_1",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    r2 = run_convert_stage(
        tiny_cnn_env.model_id,
        run_id="run_det_2",
        seed=42,
        force=True,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    assert r1.ok is True and r1.data is not None
    assert r2.ok is True and r2.data is not None

    sub2 = r2.data.manifest.parameters["sub_stages"]
    assert sub2["source_to_onnx"]["cache_hit"] is False
    assert sub2["onnx_to_tflite_fp32"]["cache_hit"] is False
    p1 = r1.data.manifest.parameters["parity_summary"]
    p2 = r2.data.manifest.parameters["parity_summary"]
    assert p2 == p1
    assert r2.data.manifest.rerun_comparison is not None
    assert r2.data.manifest.rerun_comparison.reference_run_id == "run_det_1"
    assert r2.data.manifest.rerun_comparison.output_hashes_matched is True
