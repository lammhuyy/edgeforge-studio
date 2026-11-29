"""Framework-free pure-NumPy split-head YOLO detection postprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

BoxFormat = Literal["cxcywh_norm", "xyxy_norm"]
ResizeMode = Literal["letterbox", "bilinear", "none"]


@dataclass(frozen=True)
class DecodedDetection:
    """Single post-NMS bounding box rescaled into original image pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    class_id: int
    score: float


def rescale_boxes_to_image(
    boxes_xyxy: NDArray[Any],
    *,
    input_width: int,
    input_height: int,
    orig_width: int,
    orig_height: int,
    resize_mode: ResizeMode = "letterbox",
) -> NDArray[np.float64]:
    """Invert input resizing geometry and clamp boxes into [0, orig_w] x [0, orig_h]."""
    if input_width < 1 or input_height < 1 or orig_width < 1 or orig_height < 1:
        raise ValueError("Image and model input dimensions must all be >= 1")
    arr = np.asarray(boxes_xyxy, dtype=np.float64).copy()
    if arr.size == 0:
        return arr.reshape(0, 4)
    if arr.ndim != 2 or int(arr.shape[1]) != 4:
        raise ValueError(f"Expected [M, 4] xyxy array, got shape {arr.shape}")

    if resize_mode == "letterbox":
        # Match edgeforge_core.preprocess._resize_letterbox_np geometry bit-for-bit.
        ratio = min(
            float(input_width) / float(orig_width), float(input_height) / float(orig_height)
        )
        new_w = max(1, int(round(orig_width * ratio)))
        new_h = max(1, int(round(orig_height * ratio)))
        pad_left = float((input_width - new_w) // 2)
        pad_top = float((input_height - new_h) // 2)
        scale_x = float(new_w) / float(orig_width)
        scale_y = float(new_h) / float(orig_height)
        arr[:, 0] = (arr[:, 0] - pad_left) / scale_x
        arr[:, 2] = (arr[:, 2] - pad_left) / scale_x
        arr[:, 1] = (arr[:, 1] - pad_top) / scale_y
        arr[:, 3] = (arr[:, 3] - pad_top) / scale_y
    elif resize_mode == "bilinear":
        scale_x = float(input_width) / float(orig_width)
        scale_y = float(input_height) / float(orig_height)
        arr[:, 0] /= scale_x
        arr[:, 2] /= scale_x
        arr[:, 1] /= scale_y
        arr[:, 3] /= scale_y
    elif resize_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported resize_mode: {resize_mode!r}")

    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(orig_width))
    arr[:, 2] = np.clip(arr[:, 2], 0.0, float(orig_width))
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(orig_height))
    arr[:, 3] = np.clip(arr[:, 3], 0.0, float(orig_height))
    arr[:, 2] = np.maximum(arr[:, 2], arr[:, 0])
    arr[:, 3] = np.maximum(arr[:, 3], arr[:, 1])
    return arr


def _nms_single_class(
    boxes_xyxy: NDArray[np.float64],
    scores: NDArray[np.float64],
    iou_threshold: float,
) -> list[int]:
    if boxes_xyxy.shape[0] == 0:
        return []
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores, kind="mergesort")

    kept: list[int] = []
    while order.size > 0:
        i = int(order[0])
        kept.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return kept


def nms_class_aware(
    boxes_xyxy: NDArray[Any],
    scores: NDArray[Any],
    class_ids: NDArray[Any],
    *,
    iou_threshold: float,
    max_detections: int,
) -> NDArray[np.int64]:
    """Run deterministic class-aware greedy NMS returning kept candidate indices."""
    if max_detections < 1:
        raise ValueError("max_detections must be >= 1")
    boxes_f = np.asarray(boxes_xyxy, dtype=np.float64)
    scores_f = np.asarray(scores, dtype=np.float64)
    classes_i = np.asarray(class_ids, dtype=np.int64)
    if boxes_f.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    kept_global: list[int] = []
    for cls_id in np.unique(classes_i):
        cls_mask = classes_i == cls_id
        cls_indices = np.flatnonzero(cls_mask)
        local_kept = _nms_single_class(boxes_f[cls_indices], scores_f[cls_indices], iou_threshold)
        kept_global.extend(int(cls_indices[idx]) for idx in local_kept)

    if not kept_global:
        return np.empty((0,), dtype=np.int64)
    kept_arr = np.asarray(kept_global, dtype=np.int64)
    # Sort globally by descending score with deterministic index tie-breaking
    kept_sorted = kept_arr[np.argsort(-scores_f[kept_arr], kind="mergesort")]
    return kept_sorted[:max_detections]


def _normalize_split_shapes(
    boxes_norm: NDArray[Any],
    class_scores: NDArray[Any],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    boxes = np.asarray(boxes_norm, dtype=np.float64)
    scores = np.asarray(class_scores, dtype=np.float64)
    if boxes.ndim == 3:
        if int(boxes.shape[0]) != 1:
            raise ValueError(f"Expected batch size 1 for decode_split_outputs, got {boxes.shape}")
        boxes = boxes[0]
    if scores.ndim == 3:
        if int(scores.shape[0]) != 1:
            raise ValueError(f"Expected batch size 1 for decode_split_outputs, got {scores.shape}")
        scores = scores[0]
    if boxes.ndim != 2 or int(boxes.shape[0]) != 4:
        raise ValueError(f"Expected boxes shape [1, 4, N] or [4, N], got {boxes_norm.shape}")
    if scores.ndim != 2 or int(scores.shape[1]) != int(boxes.shape[1]):
        raise ValueError(
            f"Expected class_scores shape [1, C, {boxes.shape[1]}], got {class_scores.shape}"
        )
    return boxes, scores


def decode_split_outputs(
    boxes_norm: NDArray[Any],
    class_scores: NDArray[Any],
    *,
    conf_threshold: float,
    iou_threshold: float,
    max_detections: int,
    input_width: int,
    input_height: int,
    orig_width: int,
    orig_height: int,
    resize_mode: ResizeMode = "letterbox",
    box_format: BoxFormat = "cxcywh_norm",
    multi_label: bool = False,
) -> list[DecodedDetection]:
    """Decode split normalized boxes + scores, threshold, apply NMS, and rescale to image px."""
    boxes, scores = _normalize_split_shapes(boxes_norm, class_scores)

    if multi_label:
        cand_classes, cand_anchors = np.where(scores >= conf_threshold)
        cand_scores = scores[cand_classes, cand_anchors]
    else:
        best_cls = np.argmax(scores, axis=0)
        best_scores = scores[best_cls, np.arange(scores.shape[1])]
        keep_mask = best_scores >= conf_threshold
        cand_anchors = np.flatnonzero(keep_mask)
        cand_classes = best_cls[keep_mask]
        cand_scores = best_scores[keep_mask]

    if cand_anchors.size == 0:
        return []

    sel_boxes = boxes[:, cand_anchors]
    if box_format == "cxcywh_norm":
        cx = sel_boxes[0] * float(input_width)
        cy = sel_boxes[1] * float(input_height)
        bw = np.maximum(0.0, sel_boxes[2] * float(input_width))
        bh = np.maximum(0.0, sel_boxes[3] * float(input_height))
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh
        x2 = cx + 0.5 * bw
        y2 = cy + 0.5 * bh
    elif box_format == "xyxy_norm":
        x1 = sel_boxes[0] * float(input_width)
        y1 = sel_boxes[1] * float(input_height)
        x2 = np.maximum(sel_boxes[2] * float(input_width), x1)
        y2 = np.maximum(sel_boxes[3] * float(input_height), y1)
    else:
        raise ValueError(f"Unsupported box_format: {box_format!r}")

    cand_xyxy_in = np.stack([x1, y1, x2, y2], axis=1)
    nms_indices = nms_class_aware(
        cand_xyxy_in,
        cand_scores,
        cand_classes,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )
    if nms_indices.size == 0:
        return []

    rescaled = rescale_boxes_to_image(
        cand_xyxy_in[nms_indices],
        input_width=input_width,
        input_height=input_height,
        orig_width=orig_width,
        orig_height=orig_height,
        resize_mode=resize_mode,
    )
    final_scores = np.clip(cand_scores[nms_indices], 0.0, 1.0)
    final_classes = cand_classes[nms_indices]

    return [
        DecodedDetection(
            xyxy=(
                float(rescaled[idx, 0]),
                float(rescaled[idx, 1]),
                float(rescaled[idx, 2]),
                float(rescaled[idx, 3]),
            ),
            class_id=int(final_classes[idx]),
            score=float(final_scores[idx]),
        )
        for idx in range(int(rescaled.shape[0]))
    ]
