"""Unit tests for detection evaluation dataset loading, disjointness, and subset provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from edgeforge_core.detect_dataset import (
    CocoEvalSample,
    DetectionEvaluationDataset,
    prepare_detection_evaluation_dataset,
    select_detection_evaluation_dataset,
)
from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.manifest import ZooModelManifest, load_zoo_manifest


def _write_rgb_png(path: Path, *, width: int, height: int, fill_value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((height, width, 3), fill_value % 256, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _write_coco_annotations(
    path: Path,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    num_categories: int = 2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": idx + 1, "name": f"cat_{idx}", "supercategory": "object"}
            for idx in range(num_categories)
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_det_manifest(
    *,
    tmp_path: Path,
    cal_dir: Path,
    eval_dir: Path,
    cal_split: str | None = "train",
    eval_split: str | None = "val",
    cal_count: int = 4,
    eval_count: int = 4,
    eval_seed: int = 42,
) -> ZooModelManifest:
    zoo_dir = tmp_path / "zoo" / "models"
    zoo_dir.mkdir(parents=True, exist_ok=True)
    weights_path = tmp_path / "tiny_det.npz"
    np.savez(weights_path, dummy=np.zeros((1,), dtype=np.float32))

    cal_block: dict[str, Any] = {"path": str(cal_dir), "count": cal_count, "seed": 42}
    if cal_split is not None:
        cal_block["split"] = cal_split

    eval_block: dict[str, Any] = {"path": str(eval_dir), "count": eval_count, "seed": eval_seed}
    if eval_split is not None:
        eval_block["split"] = eval_split

    manifest_dict: dict[str, Any] = {
        "schema_version": "1.4.0",
        "id": "tiny_det_test",
        "display_name": "Tiny Detection Test",
        "task": "detection",
        "source": {
            "framework": "pytorch",
            "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_det_split_test",
            "weights": {
                "location": str(weights_path),
                "location_type": "local_path",
                "sha256": None,
                "committed_to_repo": False,
            },
            "license": "MIT",
        },
        "input": {
            "shape": [1, 32, 32, 3],
            "dtype": "float32",
            "layout_source": "NCHW",
        },
        "preprocess": {
            "resize_mode": "letterbox",
            "keep_aspect": True,
            "color_order": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "scale": 1.0 / 255.0,
        },
        "output": {
            "kind": "yolo_split_norm",
            "num_classes": 6,
            "labels": [f"cls_{i}" for i in range(6)],
            "tensors": [
                {
                    "name": "boxes",
                    "role": "boxes_norm",
                    "shape": [1, 4, 16],
                    "value_range": [0.0, 1.0],
                },
                {
                    "name": "scores",
                    "role": "class_scores",
                    "shape": [1, 6, 16],
                    "value_range": [0.0, 1.0],
                },
            ],
            "postprocess": {
                "box_format": "cxcywh_norm",
                "conf_threshold": 0.25,
                "eval_conf_threshold": 0.001,
                "iou_threshold": 0.45,
                "eval_iou_threshold": 0.65,
                "max_detections": 50,
            },
        },
        "datasets": {
            "calibration": cal_block,
            "evaluation": eval_block,
        },
        "metrics": ["mAP@50"],
        "quantization": {
            "default_modes": ["fp32", "fp16", "int8_full"],
            "io_type": "int8",
            "leak_policy": "flag",
            "min_unique_bins": 2,
        },
        "export": {
            "opset": 12,
            "mcu_targets": ["cortex_m4_64k"],
            "parity_atol": 1e-3,
        },
    }
    manifest_path = zoo_dir / "tiny_det_test.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8")
    return load_zoo_manifest(manifest_path)


def test_select_detection_dataset_disjoint_and_deterministic(tmp_path: Path) -> None:
    dataset_root = tmp_path / "coco2017_subset"
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    for idx in range(6):
        _write_rgb_png(train_dir / f"train_{idx:04d}.png", width=40, height=30, fill_value=idx * 7)

    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    for idx in range(8):
        file_name = f"val_{idx:04d}.png"
        width = 48 + idx * 2
        height = 36
        _write_rgb_png(val_dir / file_name, width=width, height=height, fill_value=100 + idx * 11)
        coco_images.append(
            {"id": 1000 + idx, "file_name": file_name, "width": width, "height": height}
        )
        coco_anns.append(
            {
                "id": 5000 + idx,
                "image_id": 1000 + idx,
                "category_id": 1,
                "bbox": [4.0, 4.0, 12.0, 10.0],
                "area": 120.0,
                "iscrowd": 0,
            }
        )
    ann_path = dataset_root / "annotations" / "instances_val2017_subset500.json"
    _write_coco_annotations(ann_path, coco_images, coco_anns)

    manifest = _write_det_manifest(
        tmp_path=tmp_path,
        cal_dir=dataset_root,
        eval_dir=dataset_root,
        cal_count=4,
        eval_count=5,
        eval_seed=42,
    )

    samples_a, prov_a, resolved_ann_a = select_detection_evaluation_dataset(manifest)
    samples_b, prov_b, resolved_ann_b = select_detection_evaluation_dataset(manifest)

    assert resolved_ann_a == ann_path.resolve()
    assert resolved_ann_b == ann_path.resolve()
    assert len(samples_a) == 5
    assert [s.image_id for s in samples_a] == [s.image_id for s in samples_b]
    assert all(isinstance(s, CocoEvalSample) for s in samples_a)
    assert prov_a.is_subset is True
    assert prov_a.subset_label is not None
    assert "subset" in prov_a.subset_label.lower()
    assert "5" in prov_a.subset_label
    assert "42" in prov_a.subset_label
    assert prov_a.is_fallback_dataset is False
    assert prov_a.sample_count == 5
    assert prov_a.dataset_sha256 is not None
    assert prov_a.dataset_sha256 == prov_b.dataset_sha256


def test_select_detection_dataset_rejects_calibration_overlap(tmp_path: Path) -> None:
    dataset_root = tmp_path / "coco2017_overlap"
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    # Shared identical image bytes between train and val
    _write_rgb_png(train_dir / "shared.png", width=32, height=32, fill_value=77)
    _write_rgb_png(val_dir / "val_shared.png", width=32, height=32, fill_value=77)
    for idx in range(3):
        _write_rgb_png(train_dir / f"t_{idx}.png", width=32, height=32, fill_value=10 + idx)
        _write_rgb_png(val_dir / f"v_{idx}.png", width=32, height=32, fill_value=40 + idx)

    coco_images = [
        {"id": 1, "file_name": "val_shared.png", "width": 32, "height": 32},
        *[
            {"id": idx + 2, "file_name": f"v_{idx}.png", "width": 32, "height": 32}
            for idx in range(3)
        ],
    ]
    _write_coco_annotations(
        dataset_root / "annotations" / "instances_val2017_subset500.json",
        coco_images,
        [],
    )

    manifest = _write_det_manifest(
        tmp_path=tmp_path,
        cal_dir=dataset_root,
        eval_dir=dataset_root,
        cal_count=4,
        eval_count=4,
    )

    with pytest.raises(EdgeForgeConvertError, match="disjoint"):
        select_detection_evaluation_dataset(manifest)


def test_select_detection_dataset_fails_cleanly_when_annotations_missing(tmp_path: Path) -> None:
    dataset_root = tmp_path / "coco_missing_ann"
    for idx in range(4):
        _write_rgb_png(dataset_root / "train" / f"t_{idx}.png", width=32, height=32, fill_value=idx)
        _write_rgb_png(
            dataset_root / "val" / f"v_{idx}.png", width=32, height=32, fill_value=50 + idx
        )

    manifest = _write_det_manifest(
        tmp_path=tmp_path,
        cal_dir=dataset_root,
        eval_dir=dataset_root,
        cal_count=4,
        eval_count=4,
    )

    with pytest.raises(EdgeForgeConvertError, match="COCO annotations"):
        select_detection_evaluation_dataset(manifest)


def test_prepare_detection_dataset_writes_preprocessed_npy_and_provenance(tmp_path: Path) -> None:
    dataset_root = tmp_path / "coco2017_subset"
    for idx in range(4):
        _write_rgb_png(
            dataset_root / "train" / f"train_{idx}.png",
            width=40,
            height=30,
            fill_value=idx * 5,
        )

    coco_images = []
    coco_anns = []
    for idx in range(4):
        file_name = f"val_{idx}.png"
        _write_rgb_png(
            dataset_root / "val" / file_name, width=64, height=48, fill_value=80 + idx * 10
        )
        coco_images.append({"id": 200 + idx, "file_name": file_name, "width": 64, "height": 48})
        coco_anns.append(
            {
                "id": 900 + idx,
                "image_id": 200 + idx,
                "category_id": 1,
                "bbox": [8.0, 6.0, 20.0, 16.0],
                "area": 320.0,
                "iscrowd": 0,
            }
        )
    _write_coco_annotations(
        dataset_root / "annotations" / "instances_val2017_subset500.json",
        coco_images,
        coco_anns,
    )

    manifest = _write_det_manifest(
        tmp_path=tmp_path,
        cal_dir=dataset_root,
        eval_dir=dataset_root,
        cal_count=4,
        eval_count=4,
    )

    prepared: DetectionEvaluationDataset = prepare_detection_evaluation_dataset(
        manifest,
        tmp_path / "eval_cache",
    )
    assert len(prepared.samples) == 4
    assert prepared.sample_shape == (32, 32, 3)
    assert prepared.sample_dtype == "float32"
    assert prepared.provenance.is_subset is True
    assert prepared.provenance.subset_label is not None
    assert prepared.preprocessed_dir.is_dir()
    npy_files = sorted(prepared.preprocessed_dir.glob("*.npy"))
    assert len(npy_files) == 4
    arr = np.load(npy_files[0], allow_pickle=False)
    assert arr.shape == (32, 32, 3)
    assert arr.dtype == np.float32


def test_select_detection_dataset_rejects_shared_image_id_with_distinct_bytes(
    tmp_path: Path,
) -> None:
    """Shared COCO filename/image ID with distinct bytes fails fast even without samples.json."""
    from edgeforge_core.calibration import prepare_calibration_dataset

    dataset_root = tmp_path / "coco2017_id_overlap"
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    # Identical image ID/filename ("000000000139") with deliberately distinct pixel bytes
    _write_rgb_png(train_dir / "000000000139.png", width=32, height=32, fill_value=10)
    _write_rgb_png(val_dir / "000000000139.png", width=32, height=32, fill_value=200)
    for idx in range(99):
        _write_rgb_png(train_dir / f"t_{idx:04d}.png", width=32, height=32, fill_value=20 + idx)
    for idx in range(3):
        _write_rgb_png(val_dir / f"v_{idx:04d}.png", width=32, height=32, fill_value=140 + idx)

    coco_images = [
        {"id": 139, "file_name": "000000000139.png", "width": 32, "height": 32},
        *[
            {"id": idx + 200, "file_name": f"v_{idx:04d}.png", "width": 32, "height": 32}
            for idx in range(3)
        ],
    ]
    _write_coco_annotations(
        dataset_root / "annotations" / "instances_val2017_subset500.json",
        coco_images,
        [],
    )

    manifest = _write_det_manifest(
        tmp_path=tmp_path,
        cal_dir=dataset_root,
        eval_dir=dataset_root,
        cal_count=100,
        eval_count=4,
    )

    with pytest.raises(EdgeForgeConvertError, match="disjoint|overlap"):
        select_detection_evaluation_dataset(manifest)

    cal_npy = tmp_path / "cal_out.npy"
    with pytest.raises(EdgeForgeConvertError, match="disjoint|overlap"):
        prepare_calibration_dataset(manifest, dest_npy_path=cal_npy)
    assert not cal_npy.exists()


def test_missing_coco_or_weights_remediation_points_to_docs_and_scripts(
    tmp_path: Path,
) -> None:
    """Missing COCO splits/annotations and local weights surface actionable setup guidance."""
    from edgeforge_core.calibration import prepare_calibration_dataset
    from edgeforge_core.stages.convert import run_convert_stage
    from edgeforge_core.stages.evaluate import _resolve_weights_path

    # 1. Missing dataset directory
    missing_ds = tmp_path / "missing_coco"
    manifest_missing_ds = _write_det_manifest(
        tmp_path=tmp_path / "m1",
        cal_dir=missing_ds,
        eval_dir=missing_ds,
        cal_count=100,
        eval_count=4,
    )
    with pytest.raises(EdgeForgeConvertError) as ds_exc:
        prepare_calibration_dataset(manifest_missing_ds, dest_npy_path=tmp_path / "out.npy")
    assert "data/README.md" in ds_exc.value.structured_error.remediation
    assert "fetch_coco2017_subsets.py" in ds_exc.value.structured_error.remediation

    # 2. Missing COCO annotations JSON
    coco_no_ann = tmp_path / "coco_no_ann"
    for idx in range(4):
        _write_rgb_png(coco_no_ann / "train" / f"t_{idx}.png", width=32, height=32, fill_value=idx)
        _write_rgb_png(
            coco_no_ann / "val" / f"v_{idx}.png", width=32, height=32, fill_value=50 + idx
        )
    manifest_no_ann = _write_det_manifest(
        tmp_path=tmp_path / "m2",
        cal_dir=coco_no_ann,
        eval_dir=coco_no_ann,
        cal_count=4,
        eval_count=4,
    )
    with pytest.raises(EdgeForgeConvertError) as ann_exc:
        select_detection_evaluation_dataset(manifest_no_ann)
    assert "data/README.md" in ann_exc.value.structured_error.remediation
    assert "fetch_coco2017_subsets.py" in ann_exc.value.structured_error.remediation

    # 3. Missing local weights in convert and evaluate
    ws_root = tmp_path / "m3_ws"
    zoo_dir = ws_root / "zoo"
    artifacts_dir = ws_root / "artifacts"
    zoo_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    weights_loc = ws_root / "cache" / "weights" / "missing.pt"
    missing_w_manifest = _write_det_manifest(
        tmp_path=zoo_dir.parent,
        cal_dir=coco_no_ann,
        eval_dir=coco_no_ann,
        cal_count=4,
        eval_count=4,
    )
    (zoo_dir / "missing_w_det.yaml").write_text(
        yaml.safe_dump(
            {
                **missing_w_manifest.model_dump(mode="json"),
                "id": "missing_w_det",
                "source": {
                    "framework": "pytorch",
                    "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_det_split_test",
                    "license": "AGPL-3.0",
                    "weights": {
                        "location": str(weights_loc),
                        "location_type": "local_path",
                        "sha256": None,
                        "committed_to_repo": False,
                    },
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    loaded_missing_w = load_zoo_manifest(zoo_dir / "missing_w_det.yaml")

    conv_env = run_convert_stage(
        "missing_w_det",
        run_id="run_missing_w",
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert conv_env.ok is False
    assert conv_env.error is not None
    assert "data/README.md" in conv_env.error.remediation
    assert "setup_venvs.sh" in conv_env.error.remediation

    with pytest.raises(EdgeForgeConvertError) as eval_w_exc:
        _resolve_weights_path(loaded_missing_w, ws_root)
    assert "data/README.md" in eval_w_exc.value.structured_error.remediation
    assert "setup_venvs.sh" in eval_w_exc.value.structured_error.remediation
