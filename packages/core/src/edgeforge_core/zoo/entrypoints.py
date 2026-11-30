"""Curated zoo model entrypoints and deterministic test model builders."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

PYTORCH_ENTRYPOINT_MODULE = "edgeforge_core.zoo.entrypoints"
DEV_MODELS_ENV_VAR = "EDGEFORGE_DEV_MODELS"

PyTorchModelBuilder = Callable[[Path, int], Any]


class PyTorchEntrypointError(ValueError):
    """Actionable error for disallowed, disabled-dev, or unknown PyTorch entrypoints."""

    def __init__(self, message: str, *, remediation: str) -> None:
        super().__init__(message)
        self.remediation = remediation


def build_deterministic_tiny_cnn_weights(seed: int = 7) -> dict[str, Any]:
    """Synthesize deterministic weights for the tiny purpose-built CI CNN fixture."""
    rng = random.Random(seed)  # noqa: S311 - deterministic non-crypto fixture weights
    # Conv2d: 8 output channels, 3 input channels, 3x3 kernel (O, I, KH, KW)
    conv_w = [
        [
            [[round(rng.uniform(-0.25, 0.25), 5) for _ in range(3)] for _ in range(3)]
            for _ in range(3)
        ]
        for _ in range(8)
    ]
    conv_b = [round(rng.uniform(-0.05, 0.05), 5) for _ in range(8)]
    # Linear: 4 classes, 8 input features (O, I)
    fc_w = [[round(rng.uniform(-0.3, 0.3), 5) for _ in range(8)] for _ in range(4)]
    fc_b = [round(rng.uniform(-0.05, 0.05), 5) for _ in range(4)]
    return {
        "schema": "tiny_cnn_v1",
        "in_channels": 3,
        "conv_channels": 8,
        "kernel_size": 3,
        "stride": 2,
        "padding": 1,
        "num_classes": 4,
        "conv_w": conv_w,
        "conv_b": conv_b,
        "fc_w": fc_w,
        "fc_b": fc_b,
    }


def load_tiny_cnn_weights(weights_path: Path) -> dict[str, Any]:
    """Load JSON weights payload for tiny_cnn_nhwc_test."""
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "tiny_cnn_v1":
        raise ValueError(f"Unsupported tiny_cnn weights format at {weights_path}")
    return payload


def eval_tiny_cnn_nchw(
    batch_shape_nchw: tuple[int, int, int, int],
    flat_nchw: list[float],
    weights: dict[str, Any],
) -> tuple[tuple[int, int], list[float]]:
    """Evaluate tiny CNN (Conv3x3 stride2 pad1 + ReLU + GlobalAvgPool + Linear) on NCHW data."""
    n, c, h, w = batch_shape_nchw
    conv_w: list[list[list[list[float]]]] = weights["conv_w"]
    conv_b: list[float] = weights["conv_b"]
    fc_w: list[list[float]] = weights["fc_w"]
    fc_b: list[float] = weights["fc_b"]
    out_c = len(conv_w)
    num_classes = len(fc_w)
    out_h = (h + 2 - 3) // 2 + 1
    out_w = (w + 2 - 3) // 2 + 1
    spatial = float(out_h * out_w)

    logits: list[float] = []
    for ni in range(n):
        pooled = [0.0] * out_c
        for oc in range(out_c):
            acc_pool = 0.0
            for oy in range(out_h):
                iy_base = oy * 2 - 1
                for ox in range(out_w):
                    ix_base = ox * 2 - 1
                    conv_val = conv_b[oc]
                    for ic in range(c):
                        for ky in range(3):
                            iy = iy_base + ky
                            if iy < 0 or iy >= h:
                                continue
                            for kx in range(3):
                                ix = ix_base + kx
                                if ix < 0 or ix >= w:
                                    continue
                                inp_idx = ((ni * c + ic) * h + iy) * w + ix
                                conv_val += flat_nchw[inp_idx] * conv_w[oc][ic][ky][kx]
                    if conv_val > 0.0:
                        acc_pool += conv_val
            pooled[oc] = acc_pool / spatial

        for cls_idx in range(num_classes):
            val = fc_b[cls_idx]
            row_w = fc_w[cls_idx]
            for oc in range(out_c):
                val += pooled[oc] * row_w[oc]
            logits.append(val)

    return (n, num_classes), logits


def eval_tiny_cnn_nhwc(
    batch_shape_nhwc: tuple[int, int, int, int],
    flat_nhwc: list[float],
    weights: dict[str, Any],
) -> tuple[tuple[int, int], list[float]]:
    """Evaluate tiny CNN directly on canonical NHWC data for TFLite FP32 verification."""
    n, h, w, c = batch_shape_nhwc
    conv_w: list[list[list[list[float]]]] = weights["conv_w"]
    conv_b: list[float] = weights["conv_b"]
    fc_w: list[list[float]] = weights["fc_w"]
    fc_b: list[float] = weights["fc_b"]
    out_c = len(conv_w)
    num_classes = len(fc_w)
    out_h = (h + 2 - 3) // 2 + 1
    out_w = (w + 2 - 3) // 2 + 1
    spatial = float(out_h * out_w)

    logits: list[float] = []
    for ni in range(n):
        pooled = [0.0] * out_c
        for oc in range(out_c):
            acc_pool = 0.0
            for oy in range(out_h):
                iy_base = oy * 2 - 1
                for ox in range(out_w):
                    ix_base = ox * 2 - 1
                    conv_val = conv_b[oc]
                    for ky in range(3):
                        iy = iy_base + ky
                        if iy < 0 or iy >= h:
                            continue
                        for kx in range(3):
                            ix = ix_base + kx
                            if ix < 0 or ix >= w:
                                continue
                            pix_base = ((ni * h + iy) * w + ix) * c
                            for ic in range(c):
                                conv_val += flat_nhwc[pix_base + ic] * conv_w[oc][ic][ky][kx]
                    if conv_val > 0.0:
                        acc_pool += conv_val
            pooled[oc] = acc_pool / spatial

        for cls_idx in range(num_classes):
            val = fc_b[cls_idx]
            row_w = fc_w[cls_idx]
            for oc in range(out_c):
                val += pooled[oc] * row_w[oc]
            logits.append(val)

    return (n, num_classes), logits


def validate_and_filter_mobilenetv2_state_dict(
    model_shapes: dict[str, tuple[int, ...]],
    state_shapes: dict[str, tuple[int, ...]],
    *,
    width_mult: float = 0.35,
) -> tuple[list[str], list[str]]:
    """Validate MobileNetV2 checkpoint parameter shapes against target architecture."""
    matched_keys: list[str] = []
    skipped_classifier_keys: list[str] = []
    mismatched_backbone: list[str] = []

    for key, target_shape in model_shapes.items():
        if key not in state_shapes:
            continue
        ckpt_shape = state_shapes[key]
        if ckpt_shape == target_shape:
            matched_keys.append(key)
        elif key.startswith("classifier."):
            skipped_classifier_keys.append(key)
        else:
            mismatched_backbone.append(f"{key}: model={target_shape} vs checkpoint={ckpt_shape}")

    if mismatched_backbone:
        sample = "; ".join(mismatched_backbone[:3])
        raise ValueError(
            "Incompatible MobileNetV2 checkpoint architecture (backbone shape mismatch: "
            f"{sample}). Ensure checkpoint matches width_mult={width_mult}."
        )
    if not matched_keys:
        raise ValueError(
            f"No matching parameter keys found between MobileNetV2 {width_mult}x model "
            "and checkpoint."
        )
    return matched_keys, skipped_classifier_keys


def _build_mobilenetv2(
    weights_path: Path,
    *,
    width_mult: float,
    num_classes: int,
) -> Any:
    """Construct PyTorch MobileNetV2 for a configured width multiplier and load weights."""
    import torch
    import torchvision.models as tv_models

    model = tv_models.mobilenet_v2(weights=None, width_mult=width_mult, num_classes=num_classes)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Expected state_dict mapping in checkpoint {weights_path}")

    normalized_state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model_state = model.state_dict()
    model_shapes = {k: tuple(int(d) for d in v.shape) for k, v in model_state.items()}
    state_shapes = {
        k: tuple(int(d) for d in v.shape)
        for k, v in normalized_state.items()
        if hasattr(v, "shape")
    }
    matched_keys, skipped_classifier = validate_and_filter_mobilenetv2_state_dict(
        model_shapes,
        state_shapes,
        width_mult=width_mult,
    )
    filtered = {k: normalized_state[k] for k in matched_keys}
    strict_load = (not skipped_classifier) and (len(matched_keys) == len(model_state))
    model.load_state_dict(filtered, strict=strict_load)
    model.eval()
    return model


def mobilenetv2_035_96(weights_path: Path, num_classes: int = 10) -> Any:
    """Construct PyTorch MobileNetV2 (width_mult=0.35) for 96x96 classification."""
    return _build_mobilenetv2(weights_path, width_mult=0.35, num_classes=num_classes)


build_mobilenetv2_035_96 = mobilenetv2_035_96


def mobilenetv2_100_224(weights_path: Path, num_classes: int = 1000) -> Any:
    """Construct PyTorch MobileNetV2 (width_mult=1.0) for 224x224 dev/test classification."""
    return _build_mobilenetv2(weights_path, width_mult=1.0, num_classes=num_classes)


def build_tiny_cnn_torch_module(weights_path: Path) -> Any:
    """Construct a PyTorch nn.Module matching tiny_cnn_v1 weights when torch is installed."""
    import torch
    import torch.nn as nn

    weights = load_tiny_cnn_weights(weights_path)

    class TinyCnnModule(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=True)
            self.relu = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(8, 4, bias=True)
            with torch.no_grad():
                self.conv.weight.copy_(torch.tensor(weights["conv_w"], dtype=torch.float32))
                self.conv.bias.copy_(torch.tensor(weights["conv_b"], dtype=torch.float32))
                self.fc.weight.copy_(torch.tensor(weights["fc_w"], dtype=torch.float32))
                self.fc.bias.copy_(torch.tensor(weights["fc_b"], dtype=torch.float32))

        def forward(self, x: Any) -> Any:
            x = self.relu(self.conv(x))
            x = self.pool(x).flatten(1)
            return self.fc(x)

    module = TinyCnnModule()
    module.eval()
    return module


leaky_int8_op_test = build_tiny_cnn_torch_module
broken_quant_params_test = build_tiny_cnn_torch_module
broken_corr_sanity_test = build_tiny_cnn_torch_module


def _build_tiny_cnn_builder(weights_path: Path, _num_classes: int) -> Any:
    return build_tiny_cnn_torch_module(weights_path)


class Yolov8SplitHeadWrapper:
    """Wrap raw no-NMS YOLOv8 output [B, 4+C, N] into normalized boxes [B, 4, N] and scores."""

    def __init__(
        self,
        raw_model: Any,
        *,
        input_width: int = 320,
        input_height: int = 320,
    ) -> None:
        if input_width < 1 or input_height < 1:
            raise ValueError("input_width and input_height must be >= 1")
        self.raw_model = raw_model
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self._box_norm_factors = (
            1.0 / float(self.input_width),
            1.0 / float(self.input_height),
            1.0 / float(self.input_width),
            1.0 / float(self.input_height),
        )

    def forward(self, x: Any) -> tuple[Any, Any]:
        """Split and normalize raw [B, 4+C, N] predictions into (boxes_norm, class_scores)."""
        raw = self.raw_model(x)
        preds = raw[0] if isinstance(raw, (tuple, list)) else raw
        ndim = getattr(preds, "ndim", None)
        if ndim != 3:
            raise ValueError(f"Expected 3D detection output [B, 4+C, N], got ndim={ndim!r}")
        channels = int(preds.shape[1])
        if channels <= 4:
            raise ValueError(
                f"Expected detection channel dimension > 4 (4 box coords + classes), got {channels}"
            )
        boxes_px = preds[:, :4, :]
        scores = preds[:, 4:, :]
        mod_name = type(preds).__module__
        if mod_name.startswith("torch"):
            scale_t = preds.new_tensor(self._box_norm_factors).reshape(1, 4, 1)
            return boxes_px * scale_t, scores
        arr_boxes = np.asarray(boxes_px, dtype=np.float32)
        scale_np = np.asarray(self._box_norm_factors, dtype=np.float32).reshape(1, 4, 1)
        return (arr_boxes * scale_np).astype(np.float32), np.asarray(scores, dtype=np.float32)

    def __call__(self, x: Any) -> tuple[Any, Any]:
        return self.forward(x)


def build_yolov8_split_head_torch_module(
    raw_model: Any,
    *,
    input_width: int = 320,
    input_height: int = 320,
    normalize_boxes: bool = True,
) -> Any:
    """Wrap a PyTorch detection model in an nn.Module emitting (boxes_norm, class_scores)."""
    import torch
    import torch.nn as nn

    if input_width < 1 or input_height < 1:
        raise ValueError("input_width and input_height must be >= 1")

    class _Yolov8SplitHeadModule(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.raw_model = raw_model
            self.normalize_boxes = normalize_boxes
            self.register_buffer(
                "box_norm_scale",
                torch.tensor(
                    [
                        1.0 / float(input_width),
                        1.0 / float(input_height),
                        1.0 / float(input_width),
                        1.0 / float(input_height),
                    ],
                    dtype=torch.float32,
                ).reshape(1, 4, 1),
            )

        def forward(self, x: Any) -> tuple[Any, Any]:
            raw = self.raw_model(x)
            if (
                isinstance(raw, (tuple, list))
                and len(raw) == 2
                and hasattr(raw[0], "ndim")
                and hasattr(raw[1], "ndim")
                and raw[0].ndim == 3
                and raw[1].ndim == 3
                and int(raw[0].shape[1]) == 4
            ):
                boxes_in, scores_in = raw[0], raw[1]
                boxes_norm = boxes_in * self.box_norm_scale if self.normalize_boxes else boxes_in
                return boxes_norm, scores_in
            preds = raw[0] if isinstance(raw, (tuple, list)) else raw
            if preds.ndim != 3:
                raise ValueError(
                    f"Expected 3D detection output [B, 4+C, N], got shape {tuple(preds.shape)}"
                )
            if int(preds.shape[1]) <= 4:
                raise ValueError(
                    "Expected detection channel dimension > 4 (4 box coords + classes), "
                    f"got {int(preds.shape[1])}"
                )
            boxes_norm = (
                preds[:, :4, :] * self.box_norm_scale if self.normalize_boxes else preds[:, :4, :]
            )
            scores = preds[:, 4:, :]
            return boxes_norm, scores

    module = _Yolov8SplitHeadModule()
    module.eval()
    return module


def yolov8n_320(weights_path: Path, num_classes: int = 80) -> Any:
    """Load Ultralytics YOLOv8n weights with a quantization-safe split head (no in-graph NMS)."""
    try:
        import types

        import torch
        from ultralytics import YOLO
        from ultralytics.nn.modules import C2f, Detect
        from ultralytics.utils.tal import make_anchors
    except ImportError as exc:
        raise PyTorchEntrypointError(
            "ultralytics is required to load yolov8n_320 weights in torch-export.",
            remediation=(
                "Provision the isolated torch-export venv matching toolchain.lock "
                "(includes ultralytics) before running convert/evaluate on yolov8n_320."
            ),
        ) from exc

    def _split_detect_forward(self_det: Any, x: list[Any]) -> tuple[Any, Any]:
        box_feats = [self_det.cv2[i](x[i]) for i in range(self_det.nl)]
        cls_feats = [self_det.cv3[i](x[i]) for i in range(self_det.nl)]
        box_ch = int(self_det.reg_max * 4)
        cls_ch = int(self_det.nc)
        box = torch.cat([bf.reshape(int(bf.shape[0]), box_ch, -1) for bf in box_feats], 2)
        cls = torch.cat([cf.reshape(int(cf.shape[0]), cls_ch, -1) for cf in cls_feats], 2)

        feat0_shape = box_feats[0].shape
        if self_det.shape != feat0_shape or not hasattr(self_det, "_norm_box"):
            anchors, strides = (
                t.transpose(0, 1) for t in make_anchors(box_feats, self_det.stride, 0.5)
            )
            grid_h = int(feat0_shape[2])
            grid_w = int(feat0_shape[3])
            grid_size = torch.tensor(
                [grid_w, grid_h, grid_w, grid_h],
                dtype=torch.float32,
                device=box.device,
            ).reshape(1, 4, 1)
            norm = strides / (self_det.stride[0] * grid_size)
            self_det._norm_box = norm
            self_det._norm_anchors = anchors.unsqueeze(0) * norm[:, :2]
            self_det.shape = feat0_shape

        dist = self_det.dfl(box) * self_det._norm_box
        lt, rb = dist.split((2, 2), dim=1)
        # Avoid Sub(constant, tensor): onnx2tf swaps constant/tensor operands in Sub.
        c_xy = (rb + (-lt)) * 0.5 + self_det._norm_anchors
        wh = lt + rb
        dbox = torch.cat((c_xy, wh), dim=1)
        return dbox, cls.sigmoid()

    _ = num_classes
    yolo = YOLO(str(weights_path))
    det_model = yolo.model.fuse()
    det_model.to("cpu").float().eval()
    for submod in det_model.modules():
        if isinstance(submod, C2f):
            submod.forward = submod.forward_split
        if isinstance(submod, Detect):
            submod.export = True
            submod.dynamic = False
            submod.format = "tflite"
            submod.forward = types.MethodType(_split_detect_forward, submod)
    # Dry-run once before tracing so Detect caches static _norm_box and _norm_anchors.
    with torch.no_grad():
        det_model(torch.zeros(1, 3, 320, 320, dtype=torch.float32))
    return build_yolov8_split_head_torch_module(
        det_model,
        input_width=320,
        input_height=320,
        normalize_boxes=False,
    )


def build_deterministic_tiny_det_weights(
    seed: int = 11,
    *,
    num_classes: int = 4,
    num_anchors: int = 12,
    collapse_scores: bool = False,
) -> dict[str, Any]:
    """Synthesize deterministic weights for the CI split-head detection fixture."""
    rng = random.Random(seed)  # noqa: S311 - deterministic non-crypto fixture weights
    conv_w = [
        [
            [[round(rng.uniform(-0.25, 0.25), 5) for _ in range(3)] for _ in range(3)]
            for _ in range(3)
        ]
        for _ in range(8)
    ]
    conv_b = [round(rng.uniform(-0.05, 0.05), 5) for _ in range(8)]
    box_rows = 4 * num_anchors
    score_rows = num_classes * num_anchors
    box_w = [[round(rng.uniform(-0.6, 0.6), 5) for _ in range(8)] for _ in range(box_rows)]
    box_b = [round(rng.uniform(-0.4, 0.4), 5) for _ in range(box_rows)]
    score_w = [[round(rng.uniform(-1.5, 1.5), 5) for _ in range(8)] for _ in range(score_rows)]
    score_b = [round(rng.uniform(-1.2, 0.8), 5) for _ in range(score_rows)]
    return {
        "schema": "tiny_det_split_v1",
        "in_channels": 3,
        "conv_channels": 8,
        "num_classes": num_classes,
        "num_anchors": num_anchors,
        "collapse_scores": collapse_scores,
        "conv_w": conv_w,
        "conv_b": conv_b,
        "box_w": box_w,
        "box_b": box_b,
        "score_w": score_w,
        "score_b": score_b,
    }


def load_tiny_det_weights(weights_path: Path) -> dict[str, Any]:
    """Load JSON weights payload for tiny_det_split_test / collapsed_det_test."""
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != "tiny_det_split_v1":
        raise ValueError(f"Unsupported tiny_det weights format at {weights_path}")
    return payload


def _eval_tiny_det_from_nchw_np(
    arr_nchw: NDArray[np.float32],
    weights: dict[str, Any],
) -> tuple[tuple[int, int, int], list[float], tuple[int, int, int], list[float]]:
    """Run deterministic Conv3x3 stride2 pad1 + ReLU + GlobalAvgPool -> split boxes/scores."""
    n, c, h, w = (int(d) for d in arr_nchw.shape)
    conv_w = np.asarray(weights["conv_w"], dtype=np.float32)
    conv_b = np.asarray(weights["conv_b"], dtype=np.float32)
    box_w = np.asarray(weights["box_w"], dtype=np.float32)
    box_b = np.asarray(weights["box_b"], dtype=np.float32)
    score_w = np.asarray(weights["score_w"], dtype=np.float32)
    score_b = np.asarray(weights["score_b"], dtype=np.float32)
    num_classes = int(weights["num_classes"])
    num_anchors = int(weights["num_anchors"])
    out_c = int(conv_w.shape[0])
    out_h = (h + 2 - 3) // 2 + 1
    out_w = (w + 2 - 3) // 2 + 1
    spatial = float(out_h * out_w)

    padded = np.pad(arr_nchw, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    pooled = np.zeros((n, out_c), dtype=np.float32)
    for oy in range(out_h):
        iy0 = oy * 2
        for ox in range(out_w):
            ix0 = ox * 2
            patch = padded[:, :, iy0 : iy0 + 3, ix0 : ix0 + 3]
            conv_val = np.einsum("nchw,ochw->no", patch, conv_w) + conv_b[np.newaxis, :]
            pooled += np.maximum(conv_val, np.float32(0.0))
    pooled /= np.float32(spatial)

    raw_boxes = pooled @ box_w.T + box_b[np.newaxis, :]
    boxes = (1.0 / (1.0 + np.exp(-np.clip(raw_boxes, -20.0, 20.0)))).astype(np.float32)
    boxes = boxes.reshape(n, 4, num_anchors)

    if weights.get("collapse_scores"):
        scores = np.zeros((n, num_classes, num_anchors), dtype=np.float32)
    else:
        raw_scores = pooled @ score_w.T + score_b[np.newaxis, :]
        scores = (1.0 / (1.0 + np.exp(-np.clip(raw_scores, -20.0, 20.0)))).astype(np.float32)
        scores = scores.reshape(n, num_classes, num_anchors)

    b_shape = (n, 4, num_anchors)
    s_shape = (n, num_classes, num_anchors)
    return (
        b_shape,
        [float(x) for x in boxes.reshape(-1).tolist()],
        s_shape,
        [float(x) for x in scores.reshape(-1).tolist()],
    )


def eval_tiny_det_split_nchw(
    batch_shape_nchw: tuple[int, int, int, int],
    flat_nchw: list[float],
    weights: dict[str, Any],
) -> tuple[tuple[int, int, int], list[float], tuple[int, int, int], list[float]]:
    """Evaluate split-head detection fixture on NCHW data."""
    arr_nchw = np.asarray(flat_nchw, dtype=np.float32).reshape(batch_shape_nchw)
    return _eval_tiny_det_from_nchw_np(arr_nchw, weights)


def eval_tiny_det_split_nhwc(
    batch_shape_nhwc: tuple[int, int, int, int],
    flat_nhwc: list[float],
    weights: dict[str, Any],
) -> tuple[tuple[int, int, int], list[float], tuple[int, int, int], list[float]]:
    """Evaluate split-head detection fixture on NHWC data."""
    arr_nhwc = np.asarray(flat_nhwc, dtype=np.float32).reshape(batch_shape_nhwc)
    arr_nchw = np.ascontiguousarray(np.transpose(arr_nhwc, (0, 3, 1, 2)))
    return _eval_tiny_det_from_nchw_np(arr_nchw, weights)


def build_tiny_det_torch_module(weights_path: Path, *, collapse_scores: bool = False) -> Any:
    """Construct a PyTorch nn.Module emitting split (boxes_norm, class_scores) for CI."""
    import torch
    import torch.nn as nn

    weights = load_tiny_det_weights(weights_path)
    num_classes = int(weights["num_classes"])
    num_anchors = int(weights["num_anchors"])
    force_collapse = bool(collapse_scores or weights.get("collapse_scores"))

    class TinyDetSplitModule(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1, bias=True)
            self.relu = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.box_fc = nn.Linear(8, 4 * num_anchors, bias=True)
            self.score_fc = nn.Linear(8, num_classes * num_anchors, bias=True)
            with torch.no_grad():
                self.conv.weight.copy_(torch.tensor(weights["conv_w"], dtype=torch.float32))
                self.conv.bias.copy_(torch.tensor(weights["conv_b"], dtype=torch.float32))
                self.box_fc.weight.copy_(torch.tensor(weights["box_w"], dtype=torch.float32))
                self.box_fc.bias.copy_(torch.tensor(weights["box_b"], dtype=torch.float32))
                self.score_fc.weight.copy_(torch.tensor(weights["score_w"], dtype=torch.float32))
                self.score_fc.bias.copy_(torch.tensor(weights["score_b"], dtype=torch.float32))

        def forward(self, x: Any) -> tuple[Any, Any]:
            feat = self.pool(self.relu(self.conv(x))).flatten(1)
            batch = int(x.shape[0])
            boxes = torch.sigmoid(self.box_fc(feat)).reshape(batch, 4, num_anchors)
            scores = torch.sigmoid(self.score_fc(feat)).reshape(batch, num_classes, num_anchors)
            if force_collapse:
                scores = scores * 0.0
            return boxes, scores

    module = TinyDetSplitModule()
    module.eval()
    return module


def _build_tiny_det_builder(weights_path: Path, _num_classes: int) -> Any:
    return build_tiny_det_torch_module(weights_path, collapse_scores=False)


def _build_collapsed_det_builder(weights_path: Path, _num_classes: int) -> Any:
    return build_tiny_det_torch_module(weights_path, collapse_scores=True)


CURATED_PYTORCH_ENTRYPOINTS: dict[str, PyTorchModelBuilder] = {
    "mobilenetv2_035_96": mobilenetv2_035_96,
    "yolov8n_320": yolov8n_320,
}

DEV_PYTORCH_ENTRYPOINTS: dict[str, PyTorchModelBuilder] = {
    "mobilenetv2_100_224": mobilenetv2_100_224,
}

TEST_FIXTURE_EVAL_ENTRYPOINTS: frozenset[str] = frozenset(
    {
        "tiny_cnn_nhwc_test",
        "leaky_int8_op_test",
        "broken_quant_params_test",
        "broken_corr_sanity_test",
        "tiny_det_split_test",
        "collapsed_det_test",
    }
)

TEST_FIXTURE_EXPORT_ENTRYPOINTS: frozenset[str] = TEST_FIXTURE_EVAL_ENTRYPOINTS | frozenset(
    {
        "broken_tflite_op_test",
        "broken_parity_mismatch_test",
        "broken_nan_output_test",
    }
)


def dev_models_enabled() -> bool:
    """Return True when opt-in dev/debug/test models are enabled via environment."""
    return os.environ.get(DEV_MODELS_ENV_VAR, "").strip().lower() in {"1", "true", "yes"}


def _parse_allowlisted_entrypoint(entrypoint: str) -> str:
    if ":" not in entrypoint:
        raise PyTorchEntrypointError(
            (
                f"Disallowed PyTorch entrypoint {entrypoint!r}: expected "
                f"'{PYTORCH_ENTRYPOINT_MODULE}:<name>'."
            ),
            remediation=(
                f"Use an allowlisted entrypoint in '{PYTORCH_ENTRYPOINT_MODULE}:<name>' "
                "(curated or DEV_PYTORCH_ENTRYPOINTS with EDGEFORGE_DEV_MODELS=1)."
            ),
        )
    module_name, symbol_name = entrypoint.split(":", 1)
    if module_name != PYTORCH_ENTRYPOINT_MODULE or not symbol_name or ":" in symbol_name:
        raise PyTorchEntrypointError(
            (
                f"Disallowed PyTorch entrypoint {entrypoint!r}: only allowlisted entrypoints in "
                f"'{PYTORCH_ENTRYPOINT_MODULE}:<name>' are permitted."
            ),
            remediation=(
                "Register the model builder in edgeforge_core.zoo.entrypoints "
                "and reference it as 'edgeforge_core.zoo.entrypoints:<name>' "
                "(see packages/core/zoo/README.md)."
            ),
        )
    return symbol_name


def ensure_pytorch_entrypoint_enabled(
    entrypoint: str,
    *,
    allow_dev: bool | None = None,
) -> None:
    """Reject dev-only PyTorch entrypoints when EDGEFORGE_DEV_MODELS=1 is not enabled."""
    if ":" not in entrypoint:
        return
    module_name, symbol_name = entrypoint.split(":", 1)
    if module_name != PYTORCH_ENTRYPOINT_MODULE or symbol_name not in DEV_PYTORCH_ENTRYPOINTS:
        return
    enabled = dev_models_enabled() if allow_dev is None else allow_dev
    if not enabled:
        raise PyTorchEntrypointError(
            (
                f"PyTorch entrypoint {entrypoint!r} is a dev/debug/test-only model "
                "and is disabled by default."
            ),
            remediation=(
                f"Set {DEV_MODELS_ENV_VAR}=1 to enable dev/debug/test models "
                "(local development/testing only; see packages/core/zoo/README.md)."
            ),
        )


def resolve_pytorch_entrypoint(
    entrypoint: str,
    *,
    purpose: Literal["export", "eval"] = "export",
    allow_dev: bool | None = None,
) -> PyTorchModelBuilder:
    """Resolve an allowlisted PyTorch entrypoint from the curated, fixture, or dev registry."""
    symbol_name = _parse_allowlisted_entrypoint(entrypoint)
    if symbol_name in CURATED_PYTORCH_ENTRYPOINTS:
        return CURATED_PYTORCH_ENTRYPOINTS[symbol_name]

    fixture_set = (
        TEST_FIXTURE_EXPORT_ENTRYPOINTS if purpose == "export" else TEST_FIXTURE_EVAL_ENTRYPOINTS
    )
    if symbol_name == "tiny_det_split_test":
        return _build_tiny_det_builder
    if symbol_name == "collapsed_det_test":
        return _build_collapsed_det_builder
    if symbol_name in fixture_set:
        return _build_tiny_cnn_builder

    if symbol_name in DEV_PYTORCH_ENTRYPOINTS:
        ensure_pytorch_entrypoint_enabled(entrypoint, allow_dev=allow_dev)
        return DEV_PYTORCH_ENTRYPOINTS[symbol_name]

    curated_str = ", ".join(sorted(CURATED_PYTORCH_ENTRYPOINTS))
    raise PyTorchEntrypointError(
        f"Unknown PyTorch entrypoint {entrypoint!r}",
        remediation=(
            f"Use a curated entrypoint ({curated_str}) or register a dev/test builder in "
            f"DEV_PYTORCH_ENTRYPOINTS with {DEV_MODELS_ENV_VAR}=1 "
            "(see packages/core/zoo/README.md)."
        ),
    )


def compute_parity_stats(
    ref_values: list[float],
    cand_values: list[float],
    *,
    num_samples: int,
    threshold_atol: float,
) -> tuple[float, float, bool, bool, list[int]]:
    """Compute max/mean absolute difference, finiteness, and failing sample indices."""
    if len(ref_values) != len(cand_values) or len(ref_values) == 0:
        raise ValueError("Parity tensors must be non-empty and have matching lengths")
    per_sample = len(ref_values) // num_samples
    max_abs = 0.0
    total_abs = 0.0
    all_finite = True
    failing: list[int] = []

    for s_idx in range(num_samples):
        start = s_idx * per_sample
        end = start + per_sample
        sample_failed = False
        for idx in range(start, end):
            r = ref_values[idx]
            c = cand_values[idx]
            if not (math.isfinite(r) and math.isfinite(c)):
                all_finite = False
                sample_failed = True
                continue
            diff = abs(r - c)
            if diff > max_abs:
                max_abs = diff
            if diff > threshold_atol:
                sample_failed = True
            total_abs += diff
        if sample_failed:
            failing.append(s_idx)

    mean_abs = total_abs / len(ref_values) if all_finite else 0.0
    passed = all_finite and (max_abs <= threshold_atol) and (len(failing) == 0)
    return max_abs, mean_abs, all_finite, passed, failing
