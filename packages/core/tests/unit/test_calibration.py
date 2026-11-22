"""Unit tests for calibration dataset bounds, disjointness, determinism, and preprocessing."""

from __future__ import annotations

import builtins
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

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


def test_calibration_rejects_path_traversal_in_split_and_samples_json(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
) -> None:
    """Dataset split and samples.json entries escaping root directories fail fast."""
    ds_root = tmp_path / "ds_trav"
    cal_dir, _eval_dir = create_disjoint_calibration_eval_datasets(
        ds_root, cal_count=100, eval_count=10, seed=42
    )
    outside_file = tmp_path / "outside.npy"
    np.save(outside_file, np.zeros((16, 16, 3), dtype=np.uint8), allow_pickle=False)

    # 1. Path traversal in DatasetSplit.split (escaping root or containing '..' segments)
    for bad_split in ("../outside_dir", "../ds_trav/train", str(cal_dir.resolve())):
        bad_split_manifest = write_test_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="trav_split_model",
            entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
            weights_path=tiny_cnn_quantize_env.base.weights_path,
            calibration_path=ds_root,
            evaluation_path=ds_root,
            calibration_split=bad_split,
            evaluation_split="val",
            calibration_count=100,
            evaluation_count=10,
            default_modes=["fp32", "int8_full"],
            io_type="int8",
        )
        with pytest.raises(EdgeForgeConvertError) as exc_split:
            prepare_calibration_dataset(
                load_zoo_manifest(bad_split_manifest),
                dest_npy_path=tmp_path / "trav_split.npy",
            )
        assert exc_split.value.structured_error.stage == "quantize"
        assert "traversal" in exc_split.value.structured_error.message.lower()

    # 2. Relative traversal and absolute path inside samples.json
    for bad_entry_path in ("../../outside.npy", str(outside_file.resolve())):
        (cal_dir / "samples.json").write_text(
            json.dumps([{"sample_id": "escape_0", "path": bad_entry_path}]) + "\n",
            encoding="utf-8",
        )
        ok_split_manifest = write_test_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="trav_index_model",
            entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
            weights_path=tiny_cnn_quantize_env.base.weights_path,
            calibration_path=ds_root,
            evaluation_path=ds_root,
            calibration_count=100,
            evaluation_count=10,
            default_modes=["fp32", "int8_full"],
            io_type="int8",
        )
        with pytest.raises(EdgeForgeConvertError) as exc_idx:
            prepare_calibration_dataset(
                load_zoo_manifest(ok_split_manifest),
                dest_npy_path=tmp_path / "trav_idx.npy",
            )
        assert exc_idx.value.structured_error.stage == "quantize"
        assert "traversal" in exc_idx.value.structured_error.message.lower()


def test_calibration_pillow_image_loading_rgb_bgr_and_missing_pillow(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pillow PNG decoding respects RGB->BGR swapping and fails cleanly when Pillow is absent."""
    img_root = tmp_path / "png_ds"
    train_dir = img_root / "train"
    val_dir = img_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    arrays_by_path: dict[str, np.ndarray[Any, Any]] = {}
    for idx in range(100):
        arr = np.zeros((16, 16, 3), dtype=np.uint8)
        arr[:, :, 0] = np.uint8(200)
        arr[:, :, 1] = np.uint8(100)
        arr[:, :, 2] = np.uint8(50)
        arr[0, 0, 0] = np.uint8(idx)
        p = train_dir / f"img_{idx:04d}.png"
        p.write_bytes(f"PNG_TRAIN_{idx:04d}".encode())
        arrays_by_path[str(p.resolve())] = arr

    for idx in range(10):
        arr = np.zeros((16, 16, 3), dtype=np.uint8)
        arr[:, :, 0] = np.uint8(10 + idx)
        arr[:, :, 1] = np.uint8(20)
        arr[:, :, 2] = np.uint8(30)
        p = val_dir / f"val_{idx:04d}.png"
        p.write_bytes(f"PNG_VAL_{idx:04d}".encode())
        arrays_by_path[str(p.resolve())] = arr

    # Provide a minimal PIL.Image stub simulating Pillow RGB/L decoding without requiring PIL wheel
    class _FakeImageObj:
        def __init__(self, rgb_arr: np.ndarray[Any, Any]) -> None:
            self._arr = rgb_arr

        def __enter__(self) -> _FakeImageObj:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def convert(self, mode: str) -> np.ndarray[Any, Any]:
            if mode == "L":
                return self._arr[:, :, 0]
            return self._arr

    fake_image_mod = types.ModuleType("PIL.Image")

    def _fake_open(path: Path) -> _FakeImageObj:
        return _FakeImageObj(arrays_by_path[str(Path(path).resolve())])

    fake_image_mod.open = _fake_open  # type: ignore[attr-defined]
    fake_pil_pkg = types.ModuleType("PIL")
    fake_pil_pkg.Image = fake_image_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL", fake_pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_image_mod)

    manifest_path = write_test_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="png_bgr_model",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=tiny_cnn_quantize_env.base.weights_path,
        calibration_path=img_root,
        evaluation_path=img_root,
        calibration_count=100,
        evaluation_count=10,
        default_modes=["fp32", "int8_full"],
        io_type="int8",
    )

    # Default color_order="RGB" keeps [R=200, G=100, B=50] / 255
    rgb_out, _ = prepare_calibration_dataset(
        load_zoo_manifest(manifest_path),
        dest_npy_path=tmp_path / "rgb.npy",
    )
    rgb_arr = np.load(rgb_out, allow_pickle=False)
    assert rgb_arr.shape == (100, 16, 16, 3)
    assert rgb_arr[0, 1, 1].tolist() == pytest.approx([200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0])

    # Manifest color_order="BGR" MUST swap Pillow-decoded RGB -> BGR ([50, 100, 200] / 255)
    raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw_manifest["preprocess"]["color_order"] = "BGR"
    bgr_path = tmp_path / "zoo" / "png_bgr_model_bgr.yaml"
    bgr_path.write_text(yaml.safe_dump(raw_manifest, sort_keys=False), encoding="utf-8")

    bgr_out, _ = prepare_calibration_dataset(
        load_zoo_manifest(bgr_path),
        dest_npy_path=tmp_path / "bgr.npy",
    )
    bgr_arr = np.load(bgr_out, allow_pickle=False)
    assert bgr_arr[0, 1, 1].tolist() == pytest.approx([50.0 / 255.0, 100.0 / 255.0, 200.0 / 255.0])

    # Simulate Pillow absent -> structured error stage="quantize"
    monkeypatch.delitem(sys.modules, "PIL.Image", raising=False)
    monkeypatch.delitem(sys.modules, "PIL", raising=False)
    real_import = builtins.__import__

    def _blocked_pil_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("Simulated missing Pillow")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocked_pil_import)
    with pytest.raises(EdgeForgeConvertError) as exc_pil:
        prepare_calibration_dataset(
            load_zoo_manifest(manifest_path),
            dest_npy_path=tmp_path / "no_pil.npy",
        )
    assert exc_pil.value.structured_error.stage == "quantize"
    assert "pillow" in exc_pil.value.structured_error.message.lower()
