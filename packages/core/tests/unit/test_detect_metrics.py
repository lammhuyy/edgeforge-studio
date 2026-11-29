"""Unit tests for pycocotools COCO mAP@50 scoring and variant recommendation logic."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Any

import pytest

from edgeforge_core.detect_metrics import (
    COCO80_TO_COCO91_CATEGORY_ID,
    compute_coco_map50,
    compute_coco_map50_with_counts,
    select_recommended_detection_variant,
)
from edgeforge_core.detect_postprocess import DecodedDetection
from edgeforge_core.provenance import (
    DetectionMetrics,
    QuantizationLossRecord,
    VariantEvaluationRecord,
)


def _build_two_image_coco_gt(tmp_path: Path) -> Path:
    ann_path = tmp_path / "instances_val_tiny.json"
    payload = {
        "images": [
            {"id": 101, "file_name": "img_101.jpg", "width": 320, "height": 320},
            {"id": 102, "file_name": "img_102.jpg", "width": 320, "height": 320},
        ],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "person"},
            {"id": 2, "name": "bicycle", "supercategory": "vehicle"},
            {"id": 90, "name": "toothbrush", "supercategory": "indoor"},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 101,
                "category_id": 1,
                "bbox": [40.0, 50.0, 100.0, 120.0],
                "area": 12000.0,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 102,
                "category_id": 90,
                "bbox": [160.0, 80.0, 60.0, 80.0],
                "area": 4800.0,
                "iscrowd": 0,
            },
        ],
    }
    ann_path.write_text(json.dumps(payload), encoding="utf-8")
    return ann_path


def test_coco80_to_coco91_mapping_covers_all_80_classes() -> None:
    assert len(COCO80_TO_COCO91_CATEGORY_ID) == 80
    assert COCO80_TO_COCO91_CATEGORY_ID[0] == 1  # person
    assert COCO80_TO_COCO91_CATEGORY_ID[1] == 2  # bicycle
    assert COCO80_TO_COCO91_CATEGORY_ID[79] == 90  # toothbrush
    assert len(set(COCO80_TO_COCO91_CATEGORY_ID)) == 80
    # Known COCO gaps (12, 26, 29, 30, 45, 66, 68, 69, 71, 83, 91) must not appear
    for missing_id in (12, 26, 29, 30, 45, 66, 68, 69, 71, 83, 91):
        assert missing_id not in COCO80_TO_COCO91_CATEGORY_ID


def test_compute_coco_map50_perfect_detections_scores_near_100_and_suppresses_stdout(
    tmp_path: Path,
) -> None:
    ann_path = _build_two_image_coco_gt(tmp_path)
    detections: dict[int, list[DecodedDetection]] = {
        101: [DecodedDetection(xyxy=(40.0, 50.0, 140.0, 170.0), class_id=0, score=0.95)],
        102: [DecodedDetection(xyxy=(160.0, 80.0, 220.0, 160.0), class_id=79, score=0.90)],
    }

    stdout_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf):
        summary = compute_coco_map50_with_counts(
            ann_path,
            detections,
            evaluated_image_ids=[101, 102],
        )

    assert stdout_buf.getvalue() == ""
    assert summary.metrics.map50 == pytest.approx(100.0, abs=0.5)
    assert summary.num_images_evaluated == 2
    assert summary.num_ground_truth_boxes == 2
    assert summary.num_predictions == 2


def test_compute_coco_map50_empty_detections_returns_zero(tmp_path: Path) -> None:
    ann_path = _build_two_image_coco_gt(tmp_path)
    detections: dict[int, list[DecodedDetection]] = {101: [], 102: []}

    metrics = compute_coco_map50(
        ann_path,
        detections,
        evaluated_image_ids=[101, 102],
    )
    assert metrics.map50 == pytest.approx(0.0, abs=1e-6)


def _make_variant_record(
    *,
    variant: Any,
    map50: float,
    collapse_detected: bool = False,
) -> VariantEvaluationRecord:
    return VariantEvaluationRecord(
        variant=variant,
        model_sha256="a" * 64,
        metrics=DetectionMetrics.model_validate({"mAP@50": map50}),
        primary_metric_name="mAP@50",
        quantization_loss=QuantizationLossRecord(
            absolute_drop_pp=0.0,
            relative_drop_pct=0.0,
        ),
        file_size_bytes=1024,
        compression_ratio=1.0,
        eval_wall_time_sec=0.5,
        collapse_detected=collapse_detected,
        mcu_deployable=False,
        mcu_deployable_reason="too large",
    )


def test_select_recommended_detection_variant_recommends_fp16_on_collapse_or_drop() -> None:
    # Case 1: int8 collapses -> fp16 recommended
    variants_collapsed = [
        _make_variant_record(variant="fp32", map50=45.0),
        _make_variant_record(variant="fp16", map50=44.8),
        _make_variant_record(variant="int8_full", map50=0.0, collapse_detected=True),
    ]
    rec, reason = select_recommended_detection_variant(variants_collapsed, fp32_map50=45.0)
    assert rec == "fp16"
    assert "collapse" in reason.lower() or "int8" in reason.lower()

    # Case 2: int8 uncollapsed, but mAP@50 drops > 5pp / > 10% -> fp16 recommended
    variants_poor = [
        _make_variant_record(variant="fp32", map50=45.0),
        _make_variant_record(variant="fp16", map50=44.9),
        _make_variant_record(variant="int8_full", map50=30.0, collapse_detected=False),
    ]
    rec2, reason2 = select_recommended_detection_variant(variants_poor, fp32_map50=45.0)
    assert rec2 == "fp16"
    assert "fp16" in reason2.lower()

    # Case 3: int8 is uncollapsed and within tolerance -> int8_full recommended
    variants_good = [
        _make_variant_record(variant="fp32", map50=45.0),
        _make_variant_record(variant="fp16", map50=44.9),
        _make_variant_record(variant="int8_full", map50=43.5, collapse_detected=False),
    ]
    rec3, _reason3 = select_recommended_detection_variant(variants_good, fp32_map50=45.0)
    assert rec3 == "int8_full"
