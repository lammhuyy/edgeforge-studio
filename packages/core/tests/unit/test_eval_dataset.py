"""Unit tests for labeled eval dataset loading, disjointness, fallback labels & single prep."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

import edgeforge_core.eval_dataset as eval_dataset_mod
from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.eval_dataset import (
    prepare_evaluation_dataset,
    resolve_dataset_provenance,
)
from edgeforge_core.manifest import load_zoo_manifest
from edgeforge_core.preprocess import preprocess_image_array
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import (
    REPO_ROOT,
    TinyCnnEvaluateWorkspace,
    create_disjoint_labeled_eval_datasets,
    create_labeled_imagefolder_split,
    create_labeled_synthetic_split,
    create_overlapping_labeled_eval_datasets,
    create_synthetic_dataset_split,
)


def _write_custom_manifest(
    *,
    zoo_dir: Path,
    model_id: str,
    weights_path: Path,
    calibration_path: Path,
    evaluation_path: Path,
    calibration_split: str | None = "train",
    evaluation_split: str | None = "val",
    calibration_count: int = 10,
    evaluation_count: int = 10,
    evaluation_seed: int = 42,
    labels: list[str] | None = None,
) -> Path:
    effective_labels = labels or ["class_0", "class_1", "class_2", "class_3"]
    cal_block: dict[str, Any] = {
        "path": str(calibration_path),
        "count": calibration_count,
        "seed": 42,
    }
    if calibration_split is not None:
        cal_block["split"] = calibration_split

    eval_block: dict[str, Any] = {
        "path": str(evaluation_path),
        "count": evaluation_count,
        "seed": evaluation_seed,
    }
    if evaluation_split is not None:
        eval_block["split"] = evaluation_split

    manifest_data: dict[str, Any] = {
        "schema_version": "1.2.0",
        "id": model_id,
        "display_name": f"Test Eval ({model_id})",
        "task": "classification",
        "source": {
            "framework": "pytorch",
            "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
            "weights": {
                "location": str(weights_path),
                "location_type": "local_path",
                "sha256": None,
                "committed_to_repo": False,
            },
            "license": "MIT",
        },
        "input": {
            "shape": [1, 16, 16, 3],
            "dtype": "float32",
            "layout_source": "NCHW",
        },
        "preprocess": {
            "resize_mode": "none",
            "keep_aspect": False,
            "color_order": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "scale": 1.0 / 255.0,
        },
        "output": {
            "kind": "logits",
            "num_classes": len(effective_labels),
            "labels": effective_labels,
        },
        "datasets": {
            "calibration": cal_block,
            "evaluation": eval_block,
        },
        "metrics": ["top1", "top5"],
        "quantization": {
            "default_modes": ["fp32", "int8_full"],
            "io_type": "int8",
        },
        "export": {
            "opset": 17,
            "mcu_targets": ["cortex_m7_1m"],
            "parity_atol": 1e-4,
        },
    }
    out_path = zoo_dir / f"{model_id}.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(manifest_data, sort_keys=False), encoding="utf-8")
    return out_path


def test_prepare_evaluation_dataset_samples_json_int_and_name_labels_and_single_prep(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supports int and label-name samples.json, deterministic seed, and single preprocess path."""
    ws = tiny_cnn_evaluate_env.base
    ds_root = tmp_path / "ds_names"
    cal_dir = ds_root / "train"
    eval_dir = ds_root / "val"
    create_synthetic_dataset_split(cal_dir, count=12, seed=11, prefix="cal", write_index=True)
    create_labeled_synthetic_split(
        eval_dir,
        count=16,
        num_classes=4,
        seed=22,
        prefix="eval_name",
        labels_as_names=True,
    )
    m_path = _write_custom_manifest(
        zoo_dir=tmp_path / "zoo",
        model_id="eval_names_model",
        weights_path=ws.weights_path,
        calibration_path=ds_root,
        evaluation_path=ds_root,
        evaluation_count=10,
        evaluation_seed=99,
    )
    manifest = load_zoo_manifest(m_path)

    prep_calls: list[str] = []
    real_prep = preprocess_image_array

    def _spy_prep(*args: Any, **kwargs: Any) -> Any:
        prep_calls.append(str(kwargs.get("src_color_order")))
        return real_prep(*args, **kwargs)

    monkeypatch.setattr(eval_dataset_mod, "preprocess_image_array", _spy_prep)

    bundle1 = prepare_evaluation_dataset(manifest, dest_npy_path=tmp_path / "run1.npy")
    assert len(prep_calls) == 10
    assert bundle1.samples_nhwc.shape == (10, 16, 16, 3)
    assert bundle1.samples_nhwc.dtype == np.float32
    assert bundle1.labels.shape == (10,)
    assert bundle1.labels.dtype == np.int64
    assert bundle1.provenance.sample_count == 10
    assert bundle1.provenance.seed == 99
    assert len(bundle1.dataset_sha256) == 64

    bundle2 = prepare_evaluation_dataset(manifest, dest_npy_path=tmp_path / "run2.npy")
    assert bundle1.dataset_sha256 == bundle2.dataset_sha256
    assert np.array_equal(bundle1.samples_nhwc, bundle2.samples_nhwc)
    assert np.array_equal(bundle1.labels, bundle2.labels)


def test_prepare_evaluation_dataset_imagefolder_variants(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Resolves ImageFolder class dirs via label names, Imagenette WNIDs, indices, and meta."""
    ws = tiny_cnn_evaluate_env.base

    # 1. Manifest output.labels directory names
    ds_labels = tmp_path / "ds_if_labels"
    create_synthetic_dataset_split(
        ds_labels / "train", count=10, seed=1, prefix="cal", write_index=True
    )
    create_labeled_imagefolder_split(
        ds_labels / "val",
        class_names=["class_0", "class_1", "class_2", "class_3"],
        samples_per_class=3,
        seed=10,
    )
    m_labels = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="if_labels",
            weights_path=ws.weights_path,
            calibration_path=ds_labels,
            evaluation_path=ds_labels,
            evaluation_count=12,
        )
    )
    b_labels = prepare_evaluation_dataset(m_labels, dest_npy_path=tmp_path / "if_labels.npy")
    assert set(b_labels.labels.tolist()) == {0, 1, 2, 3}

    # 2. Built-in Imagenette2 WordNet ID directories mapped to MobileNetV2 class indices
    imagenette_labels = [
        "tench",
        "springer",
        "cassette_player",
        "chain_saw",
        "church",
        "french_horn",
        "garbage_truck",
        "gas_pump",
        "golf_ball",
        "parachute",
    ]
    ds_wnid = tmp_path / "imagenette2"
    create_synthetic_dataset_split(
        ds_wnid / "train", count=10, seed=2, prefix="cal", write_index=True
    )
    create_labeled_imagefolder_split(
        ds_wnid / "val",
        class_names=["n01440764", "n02102040", "n03888257"],
        samples_per_class=2,
        seed=20,
    )
    m_wnid = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="if_wnid",
            weights_path=ws.weights_path,
            calibration_path=ds_wnid,
            evaluation_path=ds_wnid,
            evaluation_count=6,
            labels=imagenette_labels,
        )
    )
    b_wnid = prepare_evaluation_dataset(m_wnid, dest_npy_path=tmp_path / "if_wnid.npy")
    assert set(b_wnid.labels.tolist()) == {0, 1, 9}
    assert b_wnid.provenance.is_fallback_dataset is True
    assert "imagenette2" in (b_wnid.provenance.fallback_label or "").lower()

    # 3. Numeric class directory names ("0", "1", ...)
    ds_num = tmp_path / "ds_if_num"
    create_synthetic_dataset_split(
        ds_num / "train", count=10, seed=3, prefix="cal", write_index=True
    )
    create_labeled_imagefolder_split(
        ds_num / "val",
        class_names=["0", "2"],
        samples_per_class=3,
        seed=30,
    )
    m_num = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="if_num",
            weights_path=ws.weights_path,
            calibration_path=ds_num,
            evaluation_path=ds_num,
            evaluation_count=6,
        )
    )
    b_num = prepare_evaluation_dataset(m_num, dest_npy_path=tmp_path / "if_num.npy")
    assert set(b_num.labels.tolist()) == {0, 2}

    # 4. Custom class_to_idx mapping in dataset_meta.json
    ds_meta = tmp_path / "ds_if_meta"
    create_synthetic_dataset_split(
        ds_meta / "train", count=10, seed=4, prefix="cal", write_index=True
    )
    create_labeled_imagefolder_split(
        ds_meta / "val",
        class_names=["alpha_dir", "omega_dir"],
        samples_per_class=2,
        seed=40,
    )
    (ds_meta / "dataset_meta.json").write_text(
        json.dumps(
            {
                "name": "custom_meta_ds",
                "is_fallback_dataset": True,
                "fallback_label": "Fallback dataset: custom meta",
                "class_to_idx": {"alpha_dir": 1, "omega_dir": 3},
            }
        ),
        encoding="utf-8",
    )
    m_meta = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="if_meta",
            weights_path=ws.weights_path,
            calibration_path=ds_meta,
            evaluation_path=ds_meta,
            evaluation_count=4,
        )
    )
    b_meta = prepare_evaluation_dataset(m_meta, dest_npy_path=tmp_path / "if_meta.npy")
    assert set(b_meta.labels.tolist()) == {1, 3}


def test_prepare_evaluation_dataset_rejects_path_traversal(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Rejects '..' or absolute path escapes in evaluation split and samples.json."""
    ws = tiny_cnn_evaluate_env.base
    ds_root = tmp_path / "ds_trav"
    _, eval_dir = create_disjoint_labeled_eval_datasets(
        ds_root, cal_count=10, eval_count=8, seed=42
    )
    outside = tmp_path / "outside.npy"
    np.save(outside, np.zeros((16, 16, 3), dtype=np.uint8), allow_pickle=False)

    for bad_split in ("../escape", str(eval_dir.resolve())):
        m_split = load_zoo_manifest(
            _write_custom_manifest(
                zoo_dir=tmp_path / "zoo",
                model_id="eval_trav_split",
                weights_path=ws.weights_path,
                calibration_path=ds_root,
                evaluation_path=ds_root,
                evaluation_split=bad_split,
                evaluation_count=4,
            )
        )
        with pytest.raises(EdgeForgeConvertError) as exc_info:
            prepare_evaluation_dataset(m_split, dest_npy_path=tmp_path / "trav_s.npy")
        assert exc_info.value.structured_error.stage == "evaluate"
        assert "traversal" in exc_info.value.structured_error.message.lower()

    for bad_rel in ("../../outside.npy", str(outside.resolve())):
        (eval_dir / "samples.json").write_text(
            json.dumps([{"sample_id": "esc_0", "path": bad_rel, "label": 0}]) + "\n",
            encoding="utf-8",
        )
        m_idx = load_zoo_manifest(
            _write_custom_manifest(
                zoo_dir=tmp_path / "zoo",
                model_id="eval_trav_idx",
                weights_path=ws.weights_path,
                calibration_path=ds_root,
                evaluation_path=ds_root,
                evaluation_count=1,
            )
        )
        with pytest.raises(EdgeForgeConvertError) as exc_idx:
            prepare_evaluation_dataset(m_idx, dest_npy_path=tmp_path / "trav_i.npy")
        assert exc_idx.value.structured_error.stage == "evaluate"
        assert "traversal" in exc_idx.value.structured_error.message.lower()


def test_prepare_evaluation_dataset_disjointness_fail_fast_all_overlap_kinds(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Fails fast before output creation on content hash, sample_id, or canonical path overlap."""
    ws = tiny_cnn_evaluate_env.base

    # 1 & 2: content_hash and sample_id overlap
    for kind in ("content_hash", "sample_id"):
        overlap_root = tmp_path / f"overlap_{kind}"
        create_overlapping_labeled_eval_datasets(
            overlap_root,
            overlap_kind=kind,
            cal_count=10,
            eval_count=8,
            seed=42,
        )
        manifest = load_zoo_manifest(
            _write_custom_manifest(
                zoo_dir=tmp_path / "zoo",
                model_id=f"overlap_{kind}_m",
                weights_path=ws.weights_path,
                calibration_path=overlap_root,
                evaluation_path=overlap_root,
                evaluation_count=8,
            )
        )
        dest_npy = tmp_path / f"out_{kind}.npy"
        with pytest.raises(EdgeForgeConvertError) as exc_info:
            prepare_evaluation_dataset(manifest, dest_npy_path=dest_npy)
        err = exc_info.value.structured_error
        assert err.stage == "evaluate"
        assert "overlap" in err.message.lower() or "disjoint" in err.message.lower()
        assert not dest_npy.exists()

    # 3: canonical file path overlap across distinct manifest path/split representations
    shared_root = tmp_path / "shared_root"
    shared_split = shared_root / "shared_split"
    create_labeled_synthetic_split(shared_split, count=6, num_classes=4, seed=55, prefix="sh")
    manifest_path = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="overlap_canonical_path",
            weights_path=ws.weights_path,
            calibration_path=shared_root,
            calibration_split="shared_split",
            evaluation_path=shared_split,
            evaluation_split=None,
            calibration_count=4,
            evaluation_count=4,
        )
    )
    dest_path_npy = tmp_path / "out_path.npy"
    with pytest.raises(EdgeForgeConvertError) as exc_path:
        prepare_evaluation_dataset(manifest_path, dest_npy_path=dest_path_npy)
    assert exc_path.value.structured_error.stage == "evaluate"
    assert not dest_path_npy.exists()


def test_prepare_evaluation_dataset_missing_or_insufficient_fails_with_readme_hint(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Missing cal/eval directories or insufficient sample count fail cleanly with data/README."""
    ws = tiny_cnn_evaluate_env.base
    ds_root = tmp_path / "ds_short"
    cal_dir = ds_root / "train"
    eval_dir = ds_root / "val"
    create_synthetic_dataset_split(cal_dir, count=10, seed=1, prefix="cal", write_index=True)
    create_labeled_synthetic_split(eval_dir, count=5, num_classes=4, seed=2, prefix="ev")

    # Missing evaluation directory
    m_missing_eval = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="missing_eval",
            weights_path=ws.weights_path,
            calibration_path=ds_root,
            evaluation_path=tmp_path / "no_such_eval",
            evaluation_count=5,
        )
    )
    with pytest.raises(EdgeForgeConvertError) as exc_me:
        prepare_evaluation_dataset(m_missing_eval, dest_npy_path=tmp_path / "me.npy")
    assert exc_me.value.structured_error.stage == "evaluate"
    assert "data/README.md" in exc_me.value.structured_error.remediation

    # Missing calibration directory
    m_missing_cal = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="missing_cal",
            weights_path=ws.weights_path,
            calibration_path=tmp_path / "no_such_cal",
            evaluation_path=ds_root,
            evaluation_count=5,
        )
    )
    with pytest.raises(EdgeForgeConvertError) as exc_mc:
        prepare_evaluation_dataset(m_missing_cal, dest_npy_path=tmp_path / "mc.npy")
    assert exc_mc.value.structured_error.stage == "evaluate"
    assert "data/README.md" in exc_mc.value.structured_error.remediation

    # Insufficient evaluation samples (5 available, 10 requested)
    m_short = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="short_eval",
            weights_path=ws.weights_path,
            calibration_path=ds_root,
            evaluation_path=ds_root,
            evaluation_count=10,
        )
    )
    with pytest.raises(EdgeForgeConvertError) as exc_short:
        prepare_evaluation_dataset(m_short, dest_npy_path=tmp_path / "short.npy")
    assert exc_short.value.structured_error.stage == "evaluate"
    assert "data/README.md" in exc_short.value.structured_error.remediation


def test_resolve_dataset_provenance_primary_vs_fallback(tmp_path: Path) -> None:
    """Detects primary ImageNet-1k vs. fallback Imagenette2, ImageNetV2, and synthetic datasets."""
    sha = "a" * 64

    # Explicit dataset_meta.json primary ImageNet-1k
    primary_meta = resolve_dataset_provenance(
        base_dir=tmp_path / "custom_dir",
        split_name="val",
        sample_count=500,
        seed=42,
        dataset_sha256=sha,
        meta={"name": "imagenet1k_val", "is_fallback_dataset": False, "fallback_label": None},
    )
    assert primary_meta.name == "imagenet1k_val"
    assert primary_meta.is_fallback_dataset is False
    assert primary_meta.fallback_label is None

    # Directory-name inference without dataset_meta.json
    inferred_im1k = resolve_dataset_provenance(
        base_dir=tmp_path / "imagenet1k_subset",
        split_name="val",
        sample_count=500,
        seed=42,
        dataset_sha256=sha,
        meta=None,
    )
    assert inferred_im1k.is_fallback_dataset is False
    assert inferred_im1k.fallback_label is None

    inferred_imagenette = resolve_dataset_provenance(
        base_dir=tmp_path / "imagenette2",
        split_name="val",
        sample_count=500,
        seed=42,
        dataset_sha256=sha,
        meta=None,
    )
    assert inferred_imagenette.is_fallback_dataset is True
    assert "imagenette2" in (inferred_imagenette.fallback_label or "").lower()

    inferred_imv2 = resolve_dataset_provenance(
        base_dir=tmp_path / "imagenetv2",
        split_name="val",
        sample_count=500,
        seed=42,
        dataset_sha256=sha,
        meta=None,
    )
    assert inferred_imv2.is_fallback_dataset is True
    assert "imagenetv2" in (inferred_imv2.fallback_label or "").lower()

    inferred_synth = resolve_dataset_provenance(
        base_dir=tmp_path / "tiny_synth",
        split_name="val",
        sample_count=20,
        seed=42,
        dataset_sha256=sha,
        meta=None,
    )
    assert inferred_synth.is_fallback_dataset is True
    assert inferred_synth.fallback_label and "tiny_synth" in inferred_synth.fallback_label


def test_evaluate_stage_fails_fast_on_overlap_leaving_zero_artifacts(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlap introduced before `evaluate` fails fast prior to launching source worker."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_overlap_001"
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

    # Inject duplicate calibration file bytes into eval/ after quantize completed
    dup_name = "eval_0000.npy"
    shutil.copyfile(
        tiny_cnn_evaluate_env.cal_dir / "cal_0000.npy",
        tiny_cnn_evaluate_env.eval_dir / dup_name,
    )

    def _forbid_worker(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("torch_eval_worker must not launch when calibration & eval overlap")

    monkeypatch.setattr("edgeforge_core.stages.evaluate.run_torch_eval_worker", _forbid_worker)

    ev = run_evaluate_stage(
        ws.model_id,
        run_id=run_id,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
    )
    assert ev.ok is False
    assert ev.error is not None
    assert ev.error.stage == "evaluate"
    assert "overlap" in ev.error.message.lower() or "disjoint" in ev.error.message.lower()

    eval_dir = ws.artifacts_dir / ws.model_id / run_id / "evaluate"
    assert not (eval_dir / "evaluation.json").exists()
    assert not (eval_dir / "manifest.json").exists()
    assert not (eval_dir / "summary.md").exists()
    assert (eval_dir / "error.json").is_file()


def test_prepare_imagenet1k_subset_script_loads_cleanly_as_primary_dataset(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Subset built by prepare_imagenet1k_subset.py loads via prepare_evaluation_dataset."""
    script_path = REPO_ROOT / "data" / "scripts" / "prepare_imagenet1k_subset.py"
    spec = importlib.util.spec_from_file_location("prepare_imagenet1k_subset_mod", script_path)
    assert spec is not None and spec.loader is not None
    script_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script_mod)

    ilsvrc_dir = tmp_path / "ilsvrc_val"
    rng = np.random.default_rng(1234)
    class_names = ["class_0", "class_1", "class_2", "class_3"]
    for c_idx, cls_name in enumerate(class_names):
        cls_dir = ilsvrc_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for s_idx in range(30):
            arr = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
            arr[0, 0, 0] = np.uint8(c_idx)
            arr[0, 0, 1] = np.uint8(s_idx)
            Image.fromarray(arr, mode="RGB").save(cls_dir / f"ILSVRC_{c_idx}_{s_idx:03d}.png")

    subset_dest = tmp_path / "im1k_subset"
    script_mod.prepare_imagenet1k_subset(
        source_val_dir=ilsvrc_dir,
        dest=subset_dest,
        cal_count=100,
        eval_count=20,
        seed=42,
    )

    manifest = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="im1k_primary_test",
            weights_path=tiny_cnn_evaluate_env.base.weights_path,
            calibration_path=subset_dest,
            evaluation_path=subset_dest,
            calibration_count=100,
            evaluation_count=20,
            labels=class_names,
        )
    )
    bundle = prepare_evaluation_dataset(manifest, dest_npy_path=tmp_path / "im1k_eval.npy")
    assert bundle.provenance.name == "imagenet1k_val"
    assert bundle.provenance.is_fallback_dataset is False
    assert bundle.provenance.fallback_label is None
    assert bundle.provenance.sample_count == 20
    assert bundle.samples_nhwc.shape == (20, 16, 16, 3)


def test_prepare_evaluation_dataset_resolves_imagenette_wnids_for_imagenet1k_labels(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    tmp_path: Path,
) -> None:
    """Imagenette2 WNID directories map accurately into 1,000-class ImageNet-1k label spellings."""
    expected_index_by_wnid: dict[str, int] = {
        "n01440764": 0,
        "n02102040": 217,
        "n02979186": 482,
        "n03000684": 491,
        "n03028079": 497,
        "n03394916": 566,
        "n03417042": 569,
        "n03425413": 571,
        "n03445777": 574,
        "n03888257": 701,
    }
    imagenet1k_labels = [f"class_{i}" for i in range(1000)]
    imagenet1k_labels[0] = "tench"
    imagenet1k_labels[217] = "English springer"
    imagenet1k_labels[482] = "cassette player"
    imagenet1k_labels[491] = "chain saw"
    imagenet1k_labels[497] = "church"
    imagenet1k_labels[566] = "French horn"
    imagenet1k_labels[569] = "garbage truck"
    imagenet1k_labels[571] = "gas pump"
    imagenet1k_labels[574] = "golf ball"
    imagenet1k_labels[701] = "parachute"

    ds_root = tmp_path / "imagenette2_1k"
    create_synthetic_dataset_split(
        ds_root / "train", count=12, seed=7, prefix="cal", write_index=True
    )
    create_labeled_imagefolder_split(
        ds_root / "val",
        class_names=sorted(expected_index_by_wnid.keys()),
        samples_per_class=1,
        seed=77,
    )
    (ds_root / "dataset_meta.json").write_text(
        json.dumps(
            {
                "name": "imagenette2",
                "is_fallback_dataset": True,
                "wnid_to_label": {
                    "n01440764": "tench",
                    "n02102040": "springer",
                    "n02979186": "cassette_player",
                    "n03000684": "chain_saw",
                    "n03028079": "church",
                    "n03394916": "french_horn",
                    "n03417042": "garbage_truck",
                    "n03425413": "gas_pump",
                    "n03445777": "golf_ball",
                    "n03888257": "parachute",
                },
            }
        ),
        encoding="utf-8",
    )
    manifest = load_zoo_manifest(
        _write_custom_manifest(
            zoo_dir=tmp_path / "zoo",
            model_id="imagenette_im1k_labels",
            weights_path=tiny_cnn_evaluate_env.base.weights_path,
            calibration_path=ds_root,
            evaluation_path=ds_root,
            calibration_count=12,
            evaluation_count=len(expected_index_by_wnid),
            labels=imagenet1k_labels,
        )
    )

    bundle = prepare_evaluation_dataset(manifest, dest_npy_path=tmp_path / "im1k_wnid.npy")
    assert len(bundle.selected_samples) == len(expected_index_by_wnid)
    for rec in bundle.selected_samples:
        wnid = Path(rec.path).parent.name
        assert rec.label == expected_index_by_wnid[wnid]
    assert set(bundle.labels.tolist()) == set(expected_index_by_wnid.values())
