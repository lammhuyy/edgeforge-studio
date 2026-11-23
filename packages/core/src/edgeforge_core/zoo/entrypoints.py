"""Curated zoo model entrypoints and deterministic test model builders."""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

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


CURATED_PYTORCH_ENTRYPOINTS: dict[str, PyTorchModelBuilder] = {
    "mobilenetv2_035_96": mobilenetv2_035_96,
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
