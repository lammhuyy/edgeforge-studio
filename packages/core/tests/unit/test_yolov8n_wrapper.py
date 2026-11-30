"""Unit tests for YOLOv8 split detection head wrapper and deterministic det fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from edgeforge_core.zoo.entrypoints import (
    CURATED_PYTORCH_ENTRYPOINTS,
    TEST_FIXTURE_EVAL_ENTRYPOINTS,
    Yolov8SplitHeadWrapper,
    build_deterministic_tiny_det_weights,
    eval_tiny_det_split_nchw,
    eval_tiny_det_split_nhwc,
    load_tiny_det_weights,
    resolve_pytorch_entrypoint,
    yolov8n_320,
)


def test_yolov8_split_head_wrapper_normalizes_boxes_and_preserves_scores() -> None:
    """Wrapper splits [1, 84, N] into [1, 4, N] normalized boxes and [1, 80, N] scores."""
    rng = np.random.default_rng(123)
    raw_boxes = np.stack(
        [
            rng.uniform(0.0, 320.0, size=2100),  # cx in [0, 320]
            rng.uniform(0.0, 320.0, size=2100),  # cy in [0, 320]
            rng.uniform(8.0, 160.0, size=2100),  # w
            rng.uniform(8.0, 160.0, size=2100),  # h
        ],
        axis=0,
    )
    raw_scores = rng.uniform(0.0, 1.0, size=(80, 2100))
    raw_preds = np.concatenate([raw_boxes, raw_scores], axis=0)[np.newaxis, ...].astype(np.float32)

    def _raw_model(_x: Any) -> NDArray[np.float32]:
        return np.asarray(raw_preds, dtype=np.float32)

    wrapper = Yolov8SplitHeadWrapper(_raw_model, input_width=320, input_height=320)
    dummy_in = np.zeros((1, 3, 320, 320), dtype=np.float32)
    boxes_norm, scores = wrapper(dummy_in)

    assert boxes_norm.shape == (1, 4, 2100)
    assert scores.shape == (1, 80, 2100)
    assert np.allclose(boxes_norm, raw_preds[:, :4, :] / 320.0, atol=1e-6)
    assert np.allclose(scores, raw_preds[:, 4:, :], atol=1e-7)
    assert float(np.max(boxes_norm)) <= 1.0
    assert float(np.min(boxes_norm)) >= 0.0


def test_yolov8_split_head_wrapper_tuple_output_nonsquare_and_validation() -> None:
    """Wrapper unwraps Ultralytics tuple outputs, scales non-square W/H, and validates shape."""
    preds = np.zeros((1, 10, 5), dtype=np.float32)
    preds[0, 0, :] = 160.0  # cx
    preds[0, 1, :] = 120.0  # cy
    preds[0, 2, :] = 80.0  # w
    preds[0, 3, :] = 60.0  # h
    preds[0, 4:, :] = 0.75

    def _tuple_model(_x: Any) -> tuple[NDArray[np.float32], list[str]]:
        return (preds, ["aux_feature"])

    wrapper = Yolov8SplitHeadWrapper(_tuple_model, input_width=320, input_height=240)
    boxes_norm, scores = wrapper.forward(np.zeros((1, 3, 240, 320), dtype=np.float32))

    assert boxes_norm.shape == (1, 4, 5)
    assert scores.shape == (1, 6, 5)
    assert np.allclose(boxes_norm[0, 0, :], 0.5)
    assert np.allclose(boxes_norm[0, 1, :], 0.5)
    assert np.allclose(boxes_norm[0, 2, :], 0.25)
    assert np.allclose(boxes_norm[0, 3, :], 0.25)
    assert np.allclose(scores, 0.75)

    def _bad_rank_model(_x: Any) -> NDArray[np.float32]:
        return np.zeros((84, 10), dtype=np.float32)

    with pytest.raises(ValueError, match="3D"):
        Yolov8SplitHeadWrapper(_bad_rank_model)(np.zeros((1, 3, 320, 320), dtype=np.float32))

    def _bad_channels_model(_x: Any) -> NDArray[np.float32]:
        return np.zeros((1, 4, 10), dtype=np.float32)

    with pytest.raises(ValueError, match="> 4"):
        Yolov8SplitHeadWrapper(_bad_channels_model)(np.zeros((1, 3, 320, 320), dtype=np.float32))


def test_yolov8n_320_registered_curated_without_dev_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """yolov8n_320 resolves from CURATED_PYTORCH_ENTRYPOINTS with EDGEFORGE_DEV_MODELS unset."""
    monkeypatch.delenv("EDGEFORGE_DEV_MODELS", raising=False)
    assert "yolov8n_320" in CURATED_PYTORCH_ENTRYPOINTS
    resolved = resolve_pytorch_entrypoint("edgeforge_core.zoo.entrypoints:yolov8n_320")
    assert resolved is yolov8n_320
    assert "tiny_det_split_test" in TEST_FIXTURE_EVAL_ENTRYPOINTS
    assert "collapsed_det_test" in TEST_FIXTURE_EVAL_ENTRYPOINTS


def test_deterministic_tiny_det_split_weights_and_nchw_nhwc_parity(tmp_path: Path) -> None:
    """Deterministic split-head detection fixture emits matched NCHW/NHWC boxes and scores."""
    weights = build_deterministic_tiny_det_weights(seed=11, num_classes=4, num_anchors=12)
    weights_path = tmp_path / "tiny_det.json"
    weights_path.write_text(json.dumps(weights), encoding="utf-8")
    loaded = load_tiny_det_weights(weights_path)
    assert loaded["num_classes"] == 4
    assert loaded["num_anchors"] == 12

    rng = np.random.default_rng(7)
    nhwc = rng.random((2, 16, 16, 3), dtype=np.float32)
    nchw = np.transpose(nhwc, (0, 3, 1, 2)).copy()

    b_shape_c, b_flat_c, s_shape_c, s_flat_c = eval_tiny_det_split_nchw(
        (2, 3, 16, 16), nchw.reshape(-1).tolist(), loaded
    )
    b_shape_h, b_flat_h, s_shape_h, s_flat_h = eval_tiny_det_split_nhwc(
        (2, 16, 16, 3), nhwc.reshape(-1).tolist(), loaded
    )

    assert b_shape_c == (2, 4, 12)
    assert s_shape_c == (2, 4, 12)
    assert b_shape_h == b_shape_c
    assert s_shape_h == s_shape_c

    boxes_c = np.asarray(b_flat_c, dtype=np.float32).reshape(b_shape_c)
    boxes_h = np.asarray(b_flat_h, dtype=np.float32).reshape(b_shape_h)
    scores_c = np.asarray(s_flat_c, dtype=np.float32).reshape(s_shape_c)
    scores_h = np.asarray(s_flat_h, dtype=np.float32).reshape(s_shape_h)

    assert np.all((boxes_c >= 0.0) & (boxes_c <= 1.0))
    assert np.all((scores_c > 0.0) & (scores_c < 1.0))
    assert float(np.max(np.abs(boxes_c - boxes_h))) < 1e-5
    assert float(np.max(np.abs(scores_c - scores_h))) < 1e-5

    collapsed = build_deterministic_tiny_det_weights(
        seed=11, num_classes=4, num_anchors=12, collapse_scores=True
    )
    _, _, _, col_s_flat = eval_tiny_det_split_nhwc(
        (2, 16, 16, 3), nhwc.reshape(-1).tolist(), collapsed
    )
    col_scores = np.asarray(col_s_flat, dtype=np.float32)
    assert np.allclose(col_scores, 0.0)
