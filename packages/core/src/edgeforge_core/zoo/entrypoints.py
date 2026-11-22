"""Curated zoo model entrypoints and deterministic test model builders."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any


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
            f"{sample}). Ensure checkpoint matches width_mult=0.35."
        )
    if not matched_keys:
        raise ValueError(
            "No matching parameter keys found between MobileNetV2 0.35x model and checkpoint."
        )
    return matched_keys, skipped_classifier_keys


def mobilenetv2_035_96(weights_path: Path, num_classes: int = 10) -> Any:
    """Construct PyTorch MobileNetV2 (width_mult=0.35) for 96x96 classification."""
    import torch
    import torchvision.models as tv_models

    model = tv_models.mobilenet_v2(weights=None, width_mult=0.35, num_classes=num_classes)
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
        model_shapes, state_shapes
    )
    filtered = {k: normalized_state[k] for k in matched_keys}
    strict_load = (not skipped_classifier) and (len(matched_keys) == len(model_state))
    model.load_state_dict(filtered, strict=strict_load)
    model.eval()
    return model


build_mobilenetv2_035_96 = mobilenetv2_035_96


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
