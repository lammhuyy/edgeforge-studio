"""Unit tests for framework-free pure-NumPy split-head YOLO detection postprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from edgeforge_core.detect_postprocess import (
    DecodedDetection,
    decode_split_outputs,
    nms_class_aware,
    rescale_boxes_to_image,
)
from edgeforge_core.preprocess import _resize_letterbox_np


def test_decode_split_outputs_cxcywh_and_xyxy_thresholds() -> None:
    """decode_split_outputs handles cxcywh_norm, xyxy_norm, 2D inputs, and empty detections."""
    boxes_cxcywh = np.array(
        [
            [
                [0.5, 0.25, 0.8],
                [0.5, 0.25, 0.8],
                [0.2, 0.1, 0.2],
                [0.2, 0.1, 0.2],
            ]
        ],
        dtype=np.float32,
    )
    scores = np.array(
        [
            [
                [0.85, 0.10, 0.05],
                [0.10, 0.60, 0.05],
            ]
        ],
        dtype=np.float32,
    )
    dets = decode_split_outputs(
        boxes_cxcywh,
        scores,
        conf_threshold=0.25,
        iou_threshold=0.45,
        max_detections=10,
        input_width=320,
        input_height=320,
        orig_width=320,
        orig_height=320,
        resize_mode="none",
        box_format="cxcywh_norm",
    )
    assert len(dets) == 2
    assert isinstance(dets[0], DecodedDetection)
    assert dets[0].class_id == 0
    assert dets[0].score == pytest.approx(0.85)
    assert dets[0].xyxy == pytest.approx((128.0, 128.0, 192.0, 192.0))
    assert dets[1].class_id == 1
    assert dets[1].score == pytest.approx(0.60)
    assert dets[1].xyxy == pytest.approx((64.0, 64.0, 96.0, 96.0))

    # 2D unbatched + xyxy_norm
    boxes_xyxy = np.array(
        [
            [0.4, 0.1],
            [0.4, 0.1],
            [0.6, 0.2],
            [0.6, 0.2],
        ],
        dtype=np.float32,
    )
    dets_xyxy = decode_split_outputs(
        boxes_xyxy,
        scores[0, :, :2],
        conf_threshold=0.25,
        iou_threshold=0.45,
        max_detections=10,
        input_width=100,
        input_height=100,
        orig_width=200,
        orig_height=200,
        resize_mode="bilinear",
        box_format="xyxy_norm",
    )
    assert len(dets_xyxy) == 2
    assert dets_xyxy[0].xyxy == pytest.approx((80.0, 80.0, 120.0, 120.0))

    # Zero detections when threshold exceeds all scores
    empty = decode_split_outputs(
        boxes_cxcywh,
        scores,
        conf_threshold=0.99,
        iou_threshold=0.45,
        max_detections=10,
        input_width=320,
        input_height=320,
        orig_width=320,
        orig_height=320,
        resize_mode="none",
    )
    assert empty == []


def test_nms_class_aware_and_multi_label() -> None:
    """Class-aware NMS suppresses same-class overlap, keeps other classes, and caps count."""
    boxes = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],
            [11.0, 11.0, 51.0, 51.0],
            [10.0, 10.0, 50.0, 50.0],
            [100.0, 100.0, 140.0, 140.0],
        ],
        dtype=np.float64,
    )
    scores = np.array([0.9, 0.8, 0.85, 0.7], dtype=np.float64)
    class_ids = np.array([0, 0, 1, 2], dtype=np.int64)

    keep = nms_class_aware(boxes, scores, class_ids, iou_threshold=0.5, max_detections=3)
    assert keep.tolist() == [0, 2, 3]

    capped = nms_class_aware(boxes, scores, class_ids, iou_threshold=0.5, max_detections=2)
    assert capped.tolist() == [0, 2]

    # Multi-label emits both class 0 and class 1 from one anchor
    one_box = np.array([[[0.5], [0.5], [0.2], [0.2]]], dtype=np.float32)
    two_cls = np.array([[[0.8], [0.6]]], dtype=np.float32)
    single_lbl = decode_split_outputs(
        one_box,
        two_cls,
        conf_threshold=0.5,
        iou_threshold=0.5,
        max_detections=10,
        input_width=100,
        input_height=100,
        orig_width=100,
        orig_height=100,
        resize_mode="none",
        multi_label=False,
    )
    multi_lbl = decode_split_outputs(
        one_box,
        two_cls,
        conf_threshold=0.5,
        iou_threshold=0.5,
        max_detections=10,
        input_width=100,
        input_height=100,
        orig_width=100,
        orig_height=100,
        resize_mode="none",
        multi_label=True,
    )
    assert len(single_lbl) == 1
    assert [d.class_id for d in multi_lbl] == [0, 1]


def test_rescale_boxes_matches_letterbox_geometry_and_clamps() -> None:
    """rescale_boxes_to_image inverts preprocess._resize_letterbox_np accurately and clamps."""
    # Landscape 640x480 -> 320x320 letterbox => new_w=320, new_h=240, pad_top=40, pad_left=0
    img_land = np.zeros((480, 640, 3), dtype=np.float64)
    img_land[120:240, 160:320, :] = 255.0
    lb_canvas = _resize_letterbox_np(img_land, target_h=320, target_w=320)
    # Active vertical band sits in [40, 280]
    assert np.all(lb_canvas[0:40, :, :] == 114.0)
    assert np.all(lb_canvas[280:320, :, :] == 114.0)

    # Box spanning [-20, 10]..[340, 310] tests both inverse letterbox and clamping
    rescaled = rescale_boxes_to_image(
        np.array([[80.0, 100.0, 160.0, 160.0], [-20.0, 10.0, 360.0, 310.0]], dtype=np.float64),
        input_width=320,
        input_height=320,
        orig_width=640,
        orig_height=480,
        resize_mode="letterbox",
    )
    assert rescaled[0].tolist() == pytest.approx([160.0, 120.0, 320.0, 240.0])
    assert rescaled[1].tolist() == pytest.approx([0.0, 0.0, 640.0, 480.0])
    assert np.all(rescaled[:, 2] >= rescaled[:, 0])
    assert np.all(rescaled[:, 3] >= rescaled[:, 1])

    # Portrait 480x640 -> 320x320 letterbox => new_w=240, new_h=320, pad_left=40, pad_top=0
    portrait = rescale_boxes_to_image(
        np.array([[100.0, 80.0, 160.0, 160.0]], dtype=np.float64),
        input_width=320,
        input_height=320,
        orig_width=480,
        orig_height=640,
        resize_mode="letterbox",
    )
    assert portrait[0].tolist() == pytest.approx([120.0, 160.0, 240.0, 320.0])
