"""Integration tests for YOLOv8n split-head detection pipeline and MCU target profiling."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
import yaml
from PIL import Image

from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.profile import run_profile_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from edgeforge_core.zoo.entrypoints import build_deterministic_tiny_det_weights
from tests.conftest import REPO_ROOT


def _write_rgb_png(path: Path, *, width: int, height: int, fill_value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((height, width, 3), fill_value % 256, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _setup_synthetic_det_workspace(
    tmp_path: Path,
    *,
    model_id: str,
    entrypoint: str,
    collapse_scores: bool,
    num_classes: int = 6,
    num_anchors: int = 16,
    cal_count: int = 100,
    eval_count: int = 4,
) -> tuple[Path, Path, Path, Path]:
    ws_root = tmp_path / f"ws_{model_id}"
    zoo_dir = ws_root / "zoo" / "models"
    zoo_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = ws_root / "artifacts"

    weights_path = ws_root / "weights" / f"{model_id}.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_payload = build_deterministic_tiny_det_weights(
        seed=11,
        num_classes=num_classes,
        num_anchors=num_anchors,
        collapse_scores=collapse_scores,
    )
    weights_path.write_text(json.dumps(weights_payload), encoding="utf-8")

    dataset_root = tmp_path / f"dataset_{model_id}"
    for idx in range(cal_count):
        _write_rgb_png(
            dataset_root / "train" / f"cal_{idx:04d}.png",
            width=40,
            height=30,
            fill_value=(idx * 3 + 10) % 256,
        )

    coco_images: list[dict[str, Any]] = []
    coco_anns: list[dict[str, Any]] = []
    for idx in range(eval_count):
        file_name = f"val_{idx:04d}.png"
        _write_rgb_png(
            dataset_root / "val" / file_name,
            width=64,
            height=48,
            fill_value=(150 + idx * 17) % 256,
        )
        img_id = 1000 + idx
        coco_images.append({"id": img_id, "file_name": file_name, "width": 64, "height": 48})
        coco_anns.append(
            {
                "id": 2000 + idx,
                "image_id": img_id,
                "category_id": 1,
                "bbox": [8.0, 6.0, 24.0, 20.0],
                "area": 480.0,
                "iscrowd": 0,
            }
        )

    ann_path = dataset_root / "annotations" / "instances_val2017_subset500.json"
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    ann_path.write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_anns,
                "categories": [
                    {"id": cid + 1, "name": f"cat_{cid}", "supercategory": "object"}
                    for cid in range(num_classes)
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest_dict: dict[str, Any] = {
        "schema_version": "1.4.0",
        "id": model_id,
        "display_name": f"Synthetic Split Detection ({model_id})",
        "task": "detection",
        "source": {
            "framework": "pytorch",
            "entrypoint": entrypoint,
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
            "num_classes": num_classes,
            "labels": [f"cls_{i}" for i in range(num_classes)],
            "tensors": [
                {
                    "name": "boxes",
                    "role": "boxes_norm",
                    "shape": [1, 4, num_anchors],
                    "value_range": [0.0, 1.0],
                },
                {
                    "name": "scores",
                    "role": "class_scores",
                    "shape": [1, num_classes, num_anchors],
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
            "calibration": {
                "path": str(dataset_root),
                "split": "train",
                "count": cal_count,
                "seed": 42,
            },
            "evaluation": {
                "path": str(dataset_root),
                "split": "val",
                "count": eval_count,
                "seed": 42,
            },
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
            "mcu_targets": ["cortex_m4_64k", "cortex_m33_256k", "cortex_m7_512k", "at32f435zmt7"],
            "parity_atol": 1e-3,
        },
    }
    manifest_path = zoo_dir / f"{model_id}.yaml"
    manifest_path.write_text(yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8")
    return ws_root, zoo_dir, artifacts_dir, manifest_path


def _assert_matches_contract_schema(payload: dict[str, Any], schema_rel_path: str) -> None:
    schema_path = REPO_ROOT / "contracts" / schema_rel_path
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=payload, schema=schema)


def test_split_head_detection_pipeline_end_to_end_offline(tmp_path: Path) -> None:
    """Convert -> quantize -> evaluate -> profile offline yields mAP@50 and subset labels."""
    ws_root, zoo_dir, artifacts_dir, _ = _setup_synthetic_det_workspace(
        tmp_path,
        model_id="tiny_det_e2e",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_det_split_test",
        collapse_scores=False,
    )
    run_id = "run_det_e2e_001"

    conv = run_convert_stage(
        "tiny_det_e2e",
        run_id=run_id,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert conv.ok, conv.error

    quant = run_quantize_stage(
        "tiny_det_e2e",
        run_id=run_id,
        modes=["fp16", "int8_full"],
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert quant.ok, quant.error
    assert quant.data is not None and quant.data.manifest is not None
    assert quant.data.manifest.schema_version == "1.5.0"
    int8_q_manifest = json.loads(
        (
            artifacts_dir / "tiny_det_e2e" / run_id / "quantize_int8_full" / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert int8_q_manifest["schema_version"] == "1.5.0"

    ev = run_evaluate_stage(
        "tiny_det_e2e",
        run_id=run_id,
        workers=1,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert ev.ok, ev.error
    assert ev.data is not None

    report = ev.data.evaluation
    assert report.task == "detection"
    assert report.dataset_provenance.is_subset is True
    assert report.dataset_provenance.subset_label is not None
    assert "subset" in report.dataset_provenance.subset_label.lower()
    assert report.conversion_loss.metric_name == "mAP@50"

    variants_by_name = {v.variant: v for v in report.variants}
    assert {"fp32", "fp16", "int8_full"} <= set(variants_by_name)
    for v_name in ("fp32", "fp16", "int8_full"):
        v_rec = variants_by_name[v_name]
        assert v_rec.primary_metric_name == "mAP@50"
        assert v_rec.output_tensors is not None and len(v_rec.output_tensors) == 2

    int8_rec = variants_by_name["int8_full"]
    assert int8_rec.collapse_detected is False
    scores_report = next(t for t in (int8_rec.output_tensors or []) if t.tensor_name == "scores")
    assert (scores_report.unique_quantized_values or 0) >= 2
    assert report.recommended_variant in ("int8_full", "fp16")
    assert report.recommended_variant_reason is not None

    eval_json_path = ws_root / ev.data.evaluation_path_rel
    _assert_matches_contract_schema(
        json.loads(eval_json_path.read_text(encoding="utf-8")),
        "run-record/schemas/evaluation.schema.json",
    )
    assert ev.data.summary_path_rel is not None
    summary_text = (ws_root / ev.data.summary_path_rel).read_text(encoding="utf-8")
    assert "SUBSET EVALUATION" in summary_text
    assert "mAP@50" in summary_text

    prof = run_profile_stage(
        "tiny_det_e2e",
        run_id=run_id,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert prof.ok, prof.error
    assert prof.data is not None
    assert {tv.target_name for tv in prof.data.profile.target_verdicts} == {
        "cortex_m4_64k",
        "cortex_m33_256k",
        "cortex_m7_512k",
        "at32f435zmt7",
    }


def test_collapsed_detection_fixture_flags_collapse_and_recommends_fp16(tmp_path: Path) -> None:
    """Deliberately collapsed detection head flags int8_full scores collapse & recommends fp16."""
    ws_root, zoo_dir, artifacts_dir, _ = _setup_synthetic_det_workspace(
        tmp_path,
        model_id="collapsed_det_e2e",
        entrypoint="edgeforge_core.zoo.entrypoints:collapsed_det_test",
        collapse_scores=True,
    )
    run_id = "run_det_collapsed_001"

    conv = run_convert_stage(
        "collapsed_det_e2e",
        run_id=run_id,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert conv.ok, conv.error

    quant = run_quantize_stage(
        "collapsed_det_e2e",
        run_id=run_id,
        modes=["fp16", "int8_full"],
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert quant.ok, quant.error

    ev = run_evaluate_stage(
        "collapsed_det_e2e",
        run_id=run_id,
        workers=1,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    assert ev.ok, ev.error
    assert ev.data is not None

    report = ev.data.evaluation
    variants_by_name = {v.variant: v for v in report.variants}
    int8_rec = variants_by_name["int8_full"]
    assert int8_rec.collapse_detected is True
    assert float(getattr(int8_rec.metrics, "map50", -1.0)) == pytest.approx(0.0, abs=1e-6)
    scores_report = next(t for t in (int8_rec.output_tensors or []) if t.tensor_name == "scores")
    assert scores_report.collapsed is True
    assert scores_report.unique_quantized_values == 1
    assert report.recommended_variant == "fp16"
    assert report.recommended_variant_reason is not None
    assert "fp16" in report.recommended_variant_reason.lower()


def test_yolov8n_sized_multi_output_flatbuffer_rejected_across_all_mcu_targets(
    tmp_path: Path,
) -> None:
    """~3 MB multi-output detection FlatBuffer runs TF-free and rejects on all 4 MCU targets."""
    # Ensure TensorFlow is not loaded when profiling standalone .tflite files.
    sys.modules.pop("tensorflow", None)

    tflite_path = tmp_path / "yolov8n_320_int8_full.tflite"
    weight_bytes = b"\x01" * (3 * 1024 * 1024)
    raw_fb = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input",
                shape=[1, 320, 320, 3],
                dtype="INT8",
                scales=[0.003921569],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="backbone_conv_w",
                shape=[32, 3, 3, 10923],
                dtype="INT8",
                scales=[0.02] * 32,
                zero_points=[0] * 32,
                buffer_bytes=weight_bytes,
            ),
            FlatBufferTensorSpec(
                name="boxes",
                shape=[1, 4, 2100],
                dtype="INT8",
                scales=[0.003921569],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="scores",
                shape=[1, 80, 2100],
                dtype="INT8",
                scales=[0.003921569],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2]),
            FlatBufferOperatorSpec(opcode_name="LOGISTIC", inputs=[2], outputs=[3]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[2, 3],
    )
    tflite_path.write_bytes(raw_fb)

    ws_root = tmp_path / "ws_prof"
    artifacts_dir = ws_root / "artifacts"
    prof = run_profile_stage(
        str(tflite_path),
        targets=["all"],
        workspace_root=ws_root,
        artifacts_root=artifacts_dir,
    )
    assert "tensorflow" not in sys.modules
    assert prof.ok, prof.error
    assert prof.data is not None

    report = prof.data.profile
    assert report.analysis_mode == "static_analysis_only"
    assert report.flash_estimate.label == "estimate"
    assert report.arena_estimates.lower_bound.label == "estimate"
    assert report.arena_estimates.planned_estimate.label == "estimate"
    assert len(report.subgraph_outputs or []) == 2

    verdicts_by_target = {tv.target_name: tv for tv in report.target_verdicts}
    expected_targets = {
        "cortex_m4_64k",
        "cortex_m33_256k",
        "cortex_m7_512k",
        "at32f435zmt7",
    }
    assert set(verdicts_by_target) == expected_targets
    for target_id in expected_targets:
        assert verdicts_by_target[target_id].verdict == "DOES_NOT_FIT"

    prof_json_path = ws_root / prof.data.profile_path_rel
    _assert_matches_contract_schema(
        json.loads(prof_json_path.read_text(encoding="utf-8")),
        "run-record/schemas/profile.schema.json",
    )


@pytest.mark.slow
def test_real_yolov8n_320_coco_pipeline_when_assets_present(tmp_path: Path) -> None:
    """Optional real yolov8n_320 + COCO 2017 subset test (skips when weights/datasets absent)."""
    weights = REPO_ROOT / "packages" / "core" / "cache" / "weights" / "yolov8n.pt"
    dataset = Path("/var/lib/edgeforge/datasets/coco2017_subset")
    ann_file = dataset / "annotations" / "instances_val2017_subset500.json"
    if not weights.is_file() or not ann_file.is_file():
        pytest.skip("Real yolov8n.pt weights or COCO 2017 subset not provisioned locally.")

    artifacts_dir = tmp_path / "artifacts"
    run_id = "run_real_yolov8n"
    conv = run_convert_stage("yolov8n_320", run_id=run_id, artifacts_root=artifacts_dir)
    assert conv.ok, conv.error
    quant = run_quantize_stage(
        "yolov8n_320",
        run_id=run_id,
        modes=["fp16", "int8_full"],
        artifacts_root=artifacts_dir,
    )
    assert quant.ok, quant.error
    ev = run_evaluate_stage("yolov8n_320", run_id=run_id, artifacts_root=artifacts_dir)
    assert ev.ok, ev.error
    prof = run_profile_stage(
        "yolov8n_320", run_id=run_id, targets=["all"], artifacts_root=artifacts_dir
    )
    assert prof.ok, prof.error
