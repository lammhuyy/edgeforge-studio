"""Unit tests for calibration dataset bounds, disjointness, determinism, and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgeforge_core.calibration import (
    CALIBRATION_COUNT_DEFAULT,
    CALIBRATION_COUNT_MAX,
    CALIBRATION_COUNT_MIN,
    prepare_calibration_dataset,
)
from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.manifest import load_zoo_manifest
from edgeforge_core.preprocess import preprocess_image_array
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
    TinyCnnQuantizeWorkspace,
    create_disjoint_calibration_eval_datasets,
    create_overlapping_calibration_eval_datasets,
    write_test_manifest,
)


def test_calibration_bounds_reject_under_100_and_over_300(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Calibration sample counts outside [100, 300] fail fast with stage='quantize'."""
    assert CALIBRATION_COUNT_MIN == 100
    assert CALIBRATION_COUNT_MAX == 300
    assert CALIBRATION_COUNT_DEFAULT == 200

    manifest = load_zoo_manifest(tiny_cnn_quantize_env.base.manifest_path)

    for bad_count in (0, 50, 99, 301, 500):
        with pytest.raises(EdgeForgeConvertError) as exc_info:
            prepare_calibration_dataset(
                manifest,
                dest_npy_path=tmp_path / f"cal_{bad_count}.npy",
                calibration_count=bad_count,
            )
        err = exc_info.value.structured_error
        assert err.stage == "quantize"
        assert "100" in err.message and "300" in err.message


def test_calibration_overlap_by_content_hash_fails_fast(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Identical file bytes across distinct train/val splits trigger disjointness failure."""
    overlap_root = tmp_path / "overlap_bytes_ds"
    create_overlapping_calibration_eval_datasets(
        overlap_root,
        overlap_kind="content_hash",
        cal_count=100,
        eval_count=20,
        seed=42,
    )
    manifest_path = write_test_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="overlap_bytes_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_quantize_env.base.weights_path,
        calibration_path=overlap_root,
        evaluation_path=overlap_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
    )
    manifest = load_zoo_manifest(manifest_path)

    with pytest.raises(EdgeForgeConvertError) as exc_info:
        prepare_calibration_dataset(manifest, dest_npy_path=tmp_path / "out.npy")
    err = exc_info.value.structured_error
    assert err.stage == "quantize"
    assert "disjoint" in err.message.lower() or "overlap" in err.message.lower()
    assert not (tmp_path / "out.npy").exists()


def test_calibration_overlap_by_sample_id_fails_fast(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Shared explicit sample_id in samples.json fails fast even when file bytes differ."""
    overlap_root = tmp_path / "overlap_id_ds"
    create_overlapping_calibration_eval_datasets(
        overlap_root,
        overlap_kind="sample_id",
        cal_count=100,
        eval_count=20,
        seed=42,
    )
    manifest_path = write_test_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="overlap_id_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_quantize_env.base.weights_path,
        calibration_path=overlap_root,
        evaluation_path=overlap_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
    )
    manifest = load_zoo_manifest(manifest_path)

    with pytest.raises(EdgeForgeConvertError) as exc_info:
        prepare_calibration_dataset(manifest, dest_npy_path=tmp_path / "out_id.npy")
    err = exc_info.value.structured_error
    assert err.stage == "quantize"
    assert "cal_0000" in err.message


def test_calibration_missing_or_insufficient_datasets_fail_fast(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Missing calibration/evaluation dirs or insufficient sample counts fail cleanly."""
    missing_path = write_test_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="missing_ds_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_quantize_env.base.weights_path,
        calibration_path=tmp_path / "does_not_exist",
        evaluation_path=tmp_path / "does_not_exist",
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
    )
    with pytest.raises(EdgeForgeConvertError) as exc_missing:
        prepare_calibration_dataset(
            load_zoo_manifest(missing_path),
            dest_npy_path=tmp_path / "missing.npy",
        )
    assert exc_missing.value.structured_error.stage == "quantize"

    # Sufficient for 100, insufficient when requesting 150
    manifest = load_zoo_manifest(tiny_cnn_quantize_env.base.manifest_path)
    with pytest.raises(EdgeForgeConvertError) as exc_short:
        prepare_calibration_dataset(
            manifest,
            dest_npy_path=tmp_path / "short.npy",
            calibration_count=150,
        )
    assert exc_short.value.structured_error.stage == "quantize"
    assert "100" in exc_short.value.structured_error.message


def test_calibration_deterministic_sampling_and_single_preprocess_path(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Identical seed yields identical calibration digest & matches preprocess_image_array."""
    ds_root = tmp_path / "ds_120"
    cal_dir, _ = create_disjoint_calibration_eval_datasets(
        ds_root,
        cal_count=120,
        eval_count=20,
        seed=77,
    )
    manifest_path = write_test_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="det_cal_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_quantize_env.base.weights_path,
        calibration_path=ds_root,
        evaluation_path=ds_root,
        calibration_count=100,
        evaluation_count=20,
        calibration_seed=42,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
    )
    manifest = load_zoo_manifest(manifest_path)

    out1, prov1 = prepare_calibration_dataset(manifest, dest_npy_path=tmp_path / "run1.npy")
    out2, prov2 = prepare_calibration_dataset(manifest, dest_npy_path=tmp_path / "run2.npy")

    assert prov1.disjoint_verified is True
    assert prov1.verification_method == "content_sha256_and_sample_id"
    assert prov1.requested_count == 100
    assert prov1.available_calibration_count == 120
    assert prov1.evaluation_checked_count == 20
    assert prov1.calibration_set_sha256 == prov2.calibration_set_sha256

    arr1 = np.load(out1, allow_pickle=False)
    arr2 = np.load(out2, allow_pickle=False)
    assert arr1.shape == (100, 16, 16, 3)
    assert arr1.dtype == np.float32
    assert np.array_equal(arr1, arr2)

    # Verify exact single-path preprocessing against preprocess_image_array on first selected sample
    all_files = sorted(cal_dir.glob("*.npy"))
    rng = np.random.default_rng(42)
    first_idx = int(rng.choice(len(all_files), size=100, replace=False)[0])
    expected_first = preprocess_image_array(
        np.load(all_files[first_idx], allow_pickle=False),
        src_color_order="RGB",
        preprocess=manifest.preprocess,
        target_height=16,
        target_width=16,
    )[0]
    assert np.array_equal(arr1[0], expected_first)


def test_quantize_stage_fails_fast_before_any_mode_on_overlap(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Overlapping calibration/evaluation datasets abort BEFORE fp16 or int8_full starts."""
    ws = tiny_cnn_quantize_env.base
    overlap_root = tmp_path / "overlap_e2e_ds"
    create_overlapping_calibration_eval_datasets(
        overlap_root,
        overlap_kind="content_hash",
        cal_count=100,
        eval_count=20,
        seed=42,
    )
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id="overlap_e2e_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=ws.weights_path,
        weights_sha256=None,
        calibration_path=overlap_root,
        evaluation_path=overlap_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_full"],
        io_type="int8",
    )
    conv = run_convert_stage(
        "overlap_e2e_model",
        run_id="run_overlap_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    q_env = run_quantize_stage(
        "overlap_e2e_model",
        modes=["fp16", "int8_full"],
        run_id="run_overlap_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert q_env.ok is False
    assert q_env.error is not None
    assert q_env.error.stage == "quantize"
    assert "overlap" in q_env.error.message.lower() or "disjoint" in q_env.error.message.lower()
    # Neither fp16 nor int8_full should have produced any output artifacts
    run_dir = ws.artifacts_dir / "overlap_e2e_model" / "run_overlap_001"
    assert not (run_dir / "quantize_fp16").exists()
    assert not (run_dir / "quantize_int8_full").exists()
