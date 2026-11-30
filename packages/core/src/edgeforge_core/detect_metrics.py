"""COCO mAP@50 detection evaluation metrics via pycocotools and honest variant selection."""

from __future__ import annotations

import contextlib
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edgeforge_core.detect_postprocess import DecodedDetection
from edgeforge_core.eval_metrics import compute_accuracy_loss
from edgeforge_core.provenance import DetectionMetrics, VariantEvaluationRecord

# Standard mapping from 0-indexed COCO 80-class YOLO IDs (0..79) to official COCO 91-category IDs.
COCO80_TO_COCO91_CATEGORY_ID: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)


@dataclass(frozen=True)
class CocoMap50Summary:
    """Detailed COCO evaluation result pairing contract DetectionMetrics with box counts."""

    metrics: DetectionMetrics
    num_images_evaluated: int
    num_ground_truth_boxes: int
    num_predictions: int


def compute_coco_map50_with_counts(
    annotations_path: Path,
    detections_by_image_id: dict[int, list[DecodedDetection]],
    *,
    evaluated_image_ids: list[int] | None = None,
) -> CocoMap50Summary:
    """Compute COCO mAP@50 (%) via pycocotools along with image/GT/prediction counts."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    silence = io.StringIO()
    with contextlib.redirect_stdout(silence):
        coco_gt = COCO(str(annotations_path))
        img_ids = (
            sorted(int(img_id) for img_id in evaluated_image_ids)
            if evaluated_image_ids is not None
            else sorted(int(img_id) for img_id in coco_gt.getImgIds())
        )
        gt_ann_ids = coco_gt.getAnnIds(imgIds=img_ids, iscrowd=None)
        gt_box_count = len(gt_ann_ids)

        results: list[dict[str, Any]] = []
        img_id_set = set(img_ids)
        for image_id, detections in detections_by_image_id.items():
            if int(image_id) not in img_id_set:
                continue
            for det in detections:
                if not (0 <= det.class_id < len(COCO80_TO_COCO91_CATEGORY_ID)):
                    continue
                x1, y1, x2, y2 = det.xyxy
                width = max(0.0, float(x2 - x1))
                height = max(0.0, float(y2 - y1))
                if width <= 0.0 or height <= 0.0:
                    continue
                results.append(
                    {
                        "image_id": int(image_id),
                        "category_id": COCO80_TO_COCO91_CATEGORY_ID[det.class_id],
                        "bbox": [float(x1), float(y1), width, height],
                        "score": float(det.score),
                    }
                )

        if not results or not img_ids or gt_box_count == 0:
            return CocoMap50Summary(
                metrics=DetectionMetrics.model_validate({"mAP@50": 0.0}),
                num_images_evaluated=len(img_ids),
                num_ground_truth_boxes=gt_box_count,
                num_predictions=len(results),
            )

        coco_dt = coco_gt.loadRes(results)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = img_ids
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    raw_ap50 = float(coco_eval.stats[1])
    map50_pct = 0.0 if (not math.isfinite(raw_ap50) or raw_ap50 < 0.0) else raw_ap50 * 100.0
    return CocoMap50Summary(
        metrics=DetectionMetrics.model_validate({"mAP@50": round(map50_pct, 4)}),
        num_images_evaluated=len(img_ids),
        num_ground_truth_boxes=gt_box_count,
        num_predictions=len(results),
    )


def compute_coco_map50(
    annotations_path: Path,
    detections_by_image_id: dict[int, list[DecodedDetection]],
    *,
    evaluated_image_ids: list[int] | None = None,
) -> DetectionMetrics:
    """Compute COCO mAP@50 (%) via pycocotools while keeping stdout completely silent."""
    return compute_coco_map50_with_counts(
        annotations_path,
        detections_by_image_id,
        evaluated_image_ids=evaluated_image_ids,
    ).metrics


def _extract_map50(record: VariantEvaluationRecord) -> float:
    if isinstance(record.metrics, DetectionMetrics):
        return float(record.metrics.map50)
    raise TypeError(f"Expected DetectionMetrics for variant {record.variant!r}.")


def select_recommended_detection_variant(
    variants: list[VariantEvaluationRecord],
    *,
    fp32_map50: float | None,
    max_relative_drop_pct: float = 10.0,
    max_absolute_drop_pp: float = 5.0,
) -> tuple[str, str]:
    """Recommend fp16 when full-INT8 collapses or loses detection accuracy; otherwise int8_full."""
    by_name = {record.variant: record for record in variants}
    int8_rec = by_name.get("int8_full")
    fp16_rec = by_name.get("fp16")
    fp32_rec = by_name.get("fp32")

    if fp16_rec is not None:
        fallback_name = "fp16"
    elif fp32_rec is not None:
        fallback_name = "fp32"
    else:
        fallback_name = variants[0].variant

    if int8_rec is None:
        return (
            fallback_name,
            f"Recommended variant is {fallback_name}: int8_full was not evaluated.",
        )

    if int8_rec.collapse_detected:
        collapsed_tensors = [
            tensor.tensor_name for tensor in (int8_rec.output_tensors or []) if tensor.collapsed
        ]
        tensor_detail = (
            f"collapsed output tensor(s) {', '.join(collapsed_tensors)}"
            if collapsed_tensors
            else "output quantization collapse"
        )
        return (
            fallback_name,
            (
                f"int8_full flagged by collapse detector ({tensor_detail}); "
                f"{fallback_name} is the recommended detection variant (no QAT)."
            ),
        )

    int8_map50 = _extract_map50(int8_rec)
    if fp32_map50 is not None and fp32_map50 > 0.0:
        abs_drop, rel_drop = compute_accuracy_loss(fp32_map50, int8_map50)
        if abs_drop > max_absolute_drop_pp or rel_drop > max_relative_drop_pct:
            return (
                fallback_name,
                (
                    f"int8_full mAP@50 degraded by {abs_drop:.2f} pp ({rel_drop:.2f}% relative) "
                    f"from FP32 ({fp32_map50:.2f}% -> {int8_map50:.2f}%); "
                    f"{fallback_name} is the recommended detection variant (no QAT)."
                ),
            )

    return (
        "int8_full",
        (
            f"int8_full passed collapse checks with acceptable mAP@50 ({int8_map50:.2f}%); "
            "int8_full is recommended."
        ),
    )
