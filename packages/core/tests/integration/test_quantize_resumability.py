"""Integration tests for quantization per-mode resumability, selective invalidation, and reruns."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from referencing import Registry

from edgeforge_core.errors import QuantizeCliEnvelope
from edgeforge_core.provenance import PACKAGE_ROOT, RunStageManifest
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
    TinyCnnQuantizeWorkspace,
    create_disjoint_calibration_eval_datasets,
    validate_against_contract_schema,
    write_test_manifest,
)


def _convert_fixture(ws: TinyCnnQuantizeWorkspace, model_id: str, run_id: str) -> None:
    conv = run_convert_stage(
        model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.base.workspace_root,
        zoo_root=ws.base.zoo_dir,
        artifacts_root=ws.base.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error


def _require_manifest(env: QuantizeCliEnvelope) -> RunStageManifest:
    assert env.ok is True and env.data is not None, env.error
    assert env.data.manifest is not None
    return env.data.manifest


def test_quantize_rerun_skips_completed_modes_via_input_hash(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Unchanged inputs skip 100% of modes via CAS cache without launching worker subprocesses."""
    ws = tiny_cnn_quantize_env.base
    modes = ["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
    _convert_fixture(tiny_cnn_quantize_env, ws.model_id, "run_q_cache_1")
    _convert_fixture(tiny_cnn_quantize_env, ws.model_id, "run_q_cache_2")

    first = run_quantize_stage(
        ws.model_id,
        modes=modes,
        run_id="run_q_cache_1",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    m1 = _require_manifest(first)
    sub1 = m1.parameters["sub_stages"]
    for mode in modes:
        stage_name = f"quantize_{mode}"
        assert sub1[stage_name]["cache_hit"] is False
        assert isinstance(sub1[stage_name]["stage_input_hash"], str)
        assert len(sub1[stage_name]["stage_input_hash"]) == 64

    # Pass a nonexistent worker executable to prove zero quantization subprocesses launch
    missing_py = str(ws.workspace_root / "nonexistent_tf_worker")
    second = run_quantize_stage(
        ws.model_id,
        modes=modes,
        run_id="run_q_cache_2",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=missing_py,
    )
    m2 = _require_manifest(second)
    sub2 = m2.parameters["sub_stages"]
    for mode in modes:
        stage_name = f"quantize_{mode}"
        assert sub2[stage_name]["cache_hit"] is True
        assert sub2[stage_name]["stage_input_hash"] == sub1[stage_name]["stage_input_hash"]

        mode_dir = ws.artifacts_dir / ws.model_id / "run_q_cache_2" / stage_name
        assert (mode_dir / f"{ws.model_id}_{mode}.tflite").is_file()
        assert (mode_dir / "quantization_check.json").is_file()
        if mode != "fp16":
            assert (mode_dir / "correlation_sanity.json").is_file()

        mode_manifest = json.loads((mode_dir / "manifest.json").read_text(encoding="utf-8"))
        validate_against_contract_schema(
            mode_manifest,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        assert mode_manifest["parameters"]["cache_hit"] is True
        assert (
            mode_manifest["parameters"]["stage_input_hash"] == sub1[stage_name]["stage_input_hash"]
        )
        assert mode_manifest["rerun_comparison"]["reference_run_id"] == "run_q_cache_1"
        assert mode_manifest["rerun_comparison"]["output_hashes_matched"] is True
        assert mode_manifest["rerun_comparison"]["mismatched_files"] == []

    validate_against_contract_schema(
        m2.model_dump(mode="json"),
        "run-record/schemas/manifest.schema.json",
        contracts_registry,
    )
    assert m2.rerun_comparison is not None
    assert m2.rerun_comparison.reference_run_id == "run_q_cache_1"
    assert m2.rerun_comparison.output_hashes_matched is True
    assert m2.rerun_comparison.mismatched_files == []


def test_selective_cache_invalidation_on_calibration_change(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Calibration dataset/count changes invalidate only int8_full & int8_full_floatio."""
    ws = tiny_cnn_quantize_env.base
    ds_root = ws.workspace_root / "datasets" / "selective_cal"
    cal_dir, _eval_dir = create_disjoint_calibration_eval_datasets(
        ds_root,
        cal_count=130,
        eval_count=20,
        seed=55,
    )
    model_id = "tiny_selective_cal_test"
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id=model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=ws.weights_path,
        weights_sha256=None,
        calibration_path=ds_root,
        evaluation_path=ds_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"],
        io_type="int8",
    )
    _convert_fixture(tiny_cnn_quantize_env, model_id, "run_sel_1")

    modes = ["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
    _require_manifest(
        run_quantize_stage(
            model_id,
            modes=modes,
            run_id="run_sel_1",
            seed=42,
            calibration_count=100,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )

    # 1. Changing calibration_count invalidates ONLY full-integer modes
    m_cnt = _require_manifest(
        run_quantize_stage(
            model_id,
            modes=modes,
            run_id="run_sel_1",
            seed=42,
            calibration_count=120,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    sub_cnt = m_cnt.parameters["sub_stages"]
    assert sub_cnt["quantize_fp16"]["cache_hit"] is True
    assert sub_cnt["quantize_int8_dynamic"]["cache_hit"] is True
    assert sub_cnt["quantize_int8_full"]["cache_hit"] is False
    assert sub_cnt["quantize_int8_full_floatio"]["cache_hit"] is False

    # 2. Mutating calibration samples invalidates ONLY full-integer modes at count=100
    for sample_path in sorted(cal_dir.glob("cal_*.npy")):
        arr = np.load(sample_path, allow_pickle=False)
        arr[1, 1, 0] = np.uint8((int(arr[1, 1, 0]) + 17) % 256)
        with sample_path.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)

    m_data = _require_manifest(
        run_quantize_stage(
            model_id,
            modes=modes,
            run_id="run_sel_1",
            seed=42,
            calibration_count=100,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    sub_data = m_data.parameters["sub_stages"]
    assert sub_data["quantize_fp16"]["cache_hit"] is True
    assert sub_data["quantize_int8_dynamic"]["cache_hit"] is True
    assert sub_data["quantize_int8_full"]["cache_hit"] is False
    assert sub_data["quantize_int8_full_floatio"]["cache_hit"] is False

    # 3. Changing manifest io_type invalidates ONLY int8_full (not fp16 or int8_dynamic)
    m_path = ws.zoo_dir / f"{model_id}.yaml"
    m_doc = yaml.safe_load(m_path.read_text(encoding="utf-8"))
    m_doc["quantization"]["io_type"] = "uint8"
    m_path.write_text(yaml.safe_dump(m_doc, sort_keys=False), encoding="utf-8")

    m_io = _require_manifest(
        run_quantize_stage(
            model_id,
            modes=modes,
            run_id="run_sel_1",
            seed=42,
            calibration_count=100,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    sub_io = m_io.parameters["sub_stages"]
    assert sub_io["quantize_fp16"]["cache_hit"] is True
    assert sub_io["quantize_int8_dynamic"]["cache_hit"] is True
    assert sub_io["quantize_int8_full"]["cache_hit"] is False


def test_cache_invalidation_on_seed_and_toolchain_lock(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Changing seed or pinned core/tf-convert toolchain.lock invalidates quantization cache."""
    ws = tiny_cnn_quantize_env.base
    lock_copy = ws.workspace_root / "toolchain.lock"
    shutil.copy2(PACKAGE_ROOT / "toolchain.lock", lock_copy)
    _convert_fixture(tiny_cnn_quantize_env, ws.model_id, "run_inv_q1")

    modes = ["fp16", "int8_dynamic", "int8_full"]
    _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_inv_q1",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            tf_python=sys.executable,
        )
    )

    # Confirm unchanged inputs hit cache before testing invalidations
    m_hit = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_inv_q1",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            tf_python=sys.executable,
        )
    )
    sub_hit = m_hit.parameters["sub_stages"]
    for mode in modes:
        assert sub_hit[f"quantize_{mode}"]["cache_hit"] is True

    # 1. Seed change misses cache for all modes
    m_seed = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_inv_q1",
            seed=99,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            tf_python=sys.executable,
        )
    )
    sub_seed = m_seed.parameters["sub_stages"]
    for mode in modes:
        assert sub_seed[f"quantize_{mode}"]["cache_hit"] is False

    # 2. tf-convert package bump in toolchain.lock misses cache for all modes
    lock_doc = json.loads(lock_copy.read_text(encoding="utf-8"))
    lock_doc["environments"]["tf-convert"]["packages"]["tensorflow"] = "2.18.1"
    lock_copy.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    m_tf_lock = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_inv_q1",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            tf_python=sys.executable,
        )
    )
    sub_tf = m_tf_lock.parameters["sub_stages"]
    for mode in modes:
        assert sub_tf[f"quantize_{mode}"]["cache_hit"] is False

    # 3. core python_version bump in toolchain.lock misses cache for all modes
    lock_doc["environments"]["core"]["python_version"] = "3.11.12"
    lock_copy.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    m_core_lock = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_inv_q1",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            toolchain_lock_path=lock_copy,
            tf_python=sys.executable,
        )
    )
    sub_core = m_core_lock.parameters["sub_stages"]
    for mode in modes:
        assert sub_core[f"quantize_{mode}"]["cache_hit"] is False


def test_force_override_and_chronological_rerun_comparison(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """--force recomputes all modes and rerun_comparison orders prior runs chronologically."""
    ws = tiny_cnn_quantize_env.base
    modes = ["fp16", "int8_dynamic", "int8_full"]

    for run_id in ("run_zeta", "run_alpha", "run_mid"):
        _convert_fixture(tiny_cnn_quantize_env, ws.model_id, run_id)

    _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_zeta",
            seed=42,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )

    m_alpha = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_alpha",
            seed=42,
            force=True,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    sub_alpha = m_alpha.parameters["sub_stages"]
    for mode in modes:
        assert sub_alpha[f"quantize_{mode}"]["cache_hit"] is False

    # Force recompute on run_mid -> rerun_comparison MUST reference run_alpha (latest timestamp)
    m_mid = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_mid",
            seed=42,
            force=True,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    sub_mid = m_mid.parameters["sub_stages"]
    for mode in modes:
        assert sub_mid[f"quantize_{mode}"]["cache_hit"] is False
        mode_manifest_path: Path = (
            ws.artifacts_dir / ws.model_id / "run_mid" / f"quantize_{mode}" / "manifest.json"
        )
        mode_manifest = json.loads(mode_manifest_path.read_text(encoding="utf-8"))
        assert mode_manifest["rerun_comparison"]["reference_run_id"] == "run_alpha"
        assert mode_manifest["rerun_comparison"]["output_hashes_matched"] is True

    assert m_mid.rerun_comparison is not None
    assert m_mid.rerun_comparison.reference_run_id == "run_alpha"
    assert m_mid.rerun_comparison.output_hashes_matched is True

    # Same-run --force recompute also records rerun_comparison against prior run_mid execution
    m_mid_again = _require_manifest(
        run_quantize_stage(
            ws.model_id,
            modes=modes,
            run_id="run_mid",
            seed=42,
            force=True,
            workspace_root=ws.workspace_root,
            zoo_root=ws.zoo_dir,
            artifacts_root=ws.artifacts_dir,
            tf_python=sys.executable,
        )
    )
    assert m_mid_again.rerun_comparison is not None
    assert m_mid_again.rerun_comparison.reference_run_id == "run_mid"
    assert m_mid_again.rerun_comparison.output_hashes_matched is True
