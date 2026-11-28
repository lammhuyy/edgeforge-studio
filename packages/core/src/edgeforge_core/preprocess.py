"""Single manifest-driven NumPy preprocessing path and deterministic .npy parity helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from edgeforge_core.manifest import PreprocessSpec, ZooModelManifest
from edgeforge_core.provenance import SAFE_ID_PATTERN, SEMVER_PATTERN


class GoldenInputImage(BaseModel):
    """Input uint8 HWC image descriptor in golden preprocess vectors."""

    model_config = ConfigDict(extra="forbid")

    width: int = Field(ge=1)
    height: int = Field(ge=1)
    channels: int = Field(ge=1, le=4)
    color_order: Literal["RGB", "BGR", "GRAY"]
    dtype: Literal["uint8"]
    data: list[list[list[int]]] = Field(min_length=1)


class GoldenPreprocessConfig(BaseModel):
    """Preprocessing configuration embedded in golden-vectors fixtures."""

    model_config = ConfigDict(extra="forbid")

    resize_mode: Literal["bilinear", "letterbox", "nearest", "none"]
    target_height: int = Field(ge=1)
    target_width: int = Field(ge=1)
    keep_aspect: bool
    color_order: Literal["RGB", "BGR", "GRAY"]
    mean: list[float] = Field(min_length=1)
    std: list[float] = Field(min_length=1)
    scale: float = Field(gt=0.0)


class GoldenExpectedTensor(BaseModel):
    """Expected float32 NHWC output tensor in golden preprocess vectors."""

    model_config = ConfigDict(extra="forbid")

    shape: list[int] = Field(min_length=4, max_length=4)
    dtype: Literal["float32"]
    data: list[Any] = Field(min_length=1)


class ToleranceSpec(BaseModel):
    """Numerical tolerance bounds for golden vector assertions."""

    model_config = ConfigDict(extra="forbid")

    atol: float = Field(ge=0.0)
    rtol: float = Field(ge=0.0)


class GoldenPreprocessVector(BaseModel):
    """Golden preprocessing vector matching preprocess-vector.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    vector_id: str = Field(pattern=SAFE_ID_PATTERN)
    description: str = Field(min_length=1)
    input_image: GoldenInputImage
    preprocess: GoldenPreprocessConfig
    expected_tensor: GoldenExpectedTensor
    tolerance: ToleranceSpec


def load_golden_preprocess_vector(path: Path) -> GoldenPreprocessVector:
    """Load and validate a golden preprocessing vector JSON fixture."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GoldenPreprocessVector.model_validate(payload)


def _convert_color_np(
    arr: NDArray[np.float64],
    src_order: str,
    dst_order: str,
) -> NDArray[np.float64]:
    if src_order == dst_order or dst_order == "NONE":
        return arr.copy()
    channels = int(arr.shape[2])
    if {src_order, dst_order} == {"RGB", "BGR"} and channels >= 3:
        out = arr.copy()
        out[..., :3] = arr[..., [2, 1, 0]]
        return out
    if dst_order == "GRAY":
        if channels == 1:
            return arr.copy()
        if src_order == "BGR":
            lum = 0.114 * arr[..., 0] + 0.587 * arr[..., 1] + 0.299 * arr[..., 2]
        else:
            lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        return cast(NDArray[np.float64], lum[..., np.newaxis])
    if src_order == "GRAY" and dst_order in ("RGB", "BGR"):
        return np.repeat(arr[..., :1], 3, axis=2)
    return arr.copy()


def _resize_nearest_np(
    arr: NDArray[np.float64],
    target_h: int,
    target_w: int,
) -> NDArray[np.float64]:
    src_h, src_w, _ = arr.shape
    sy = np.minimum(src_h - 1, (np.arange(target_h, dtype=np.int64) * src_h) // target_h)
    sx = np.minimum(src_w - 1, (np.arange(target_w, dtype=np.int64) * src_w) // target_w)
    return cast(NDArray[np.float64], arr[np.ix_(sy, sx)])


def _resize_bilinear_np(
    arr: NDArray[np.float64],
    target_h: int,
    target_w: int,
) -> NDArray[np.float64]:
    src_h, src_w, _ = arr.shape
    if src_h == target_h and src_w == target_w:
        return arr.copy()
    fy = ((np.arange(target_h, dtype=np.float64) + 0.5) * src_h / target_h) - 0.5
    fy = np.clip(fy, 0.0, float(src_h - 1))
    y0 = np.floor(fy).astype(np.int64)
    y1 = np.minimum(src_h - 1, y0 + 1)
    wy = (fy - y0)[:, np.newaxis, np.newaxis]

    fx = ((np.arange(target_w, dtype=np.float64) + 0.5) * src_w / target_w) - 0.5
    fx = np.clip(fx, 0.0, float(src_w - 1))
    x0 = np.floor(fx).astype(np.int64)
    x1 = np.minimum(src_w - 1, x0 + 1)
    wx = (fx - x0)[np.newaxis, :, np.newaxis]

    v00 = arr[y0[:, np.newaxis], x0[np.newaxis, :]]
    v01 = arr[y0[:, np.newaxis], x1[np.newaxis, :]]
    v10 = arr[y1[:, np.newaxis], x0[np.newaxis, :]]
    v11 = arr[y1[:, np.newaxis], x1[np.newaxis, :]]
    blended = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)
    return cast(NDArray[np.float64], blended)


def _resize_letterbox_np(
    arr: NDArray[np.float64],
    target_h: int,
    target_w: int,
    pad_value: float = 114.0,
) -> NDArray[np.float64]:
    src_h, src_w, channels = arr.shape
    ratio = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * ratio)))
    new_h = max(1, int(round(src_h * ratio)))
    resized = _resize_bilinear_np(arr, new_h, new_w)
    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    canvas = np.full((target_h, target_w, channels), pad_value, dtype=np.float64)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas


def preprocess_image_array(
    image_hwc: list[list[list[int]]] | list[list[list[float]]] | NDArray[Any],
    *,
    src_color_order: str,
    preprocess: PreprocessSpec | GoldenPreprocessConfig,
    target_height: int,
    target_width: int,
) -> NDArray[np.float32]:
    """Single manifest-driven NumPy preprocessing returning [1, H, W, C] float32 ndarray."""
    float_img = np.asarray(image_hwc, dtype=np.float64)
    if float_img.ndim != 3:
        raise ValueError(f"Expected 3D HWC input image, got shape {float_img.shape}")
    colored = _convert_color_np(float_img, src_color_order, preprocess.color_order)

    if preprocess.resize_mode == "none":
        resized = colored
    elif preprocess.resize_mode == "nearest":
        resized = _resize_nearest_np(colored, target_height, target_width)
    elif preprocess.resize_mode == "letterbox":
        resized = _resize_letterbox_np(colored, target_height, target_width)
    elif preprocess.keep_aspect:
        resized = _resize_letterbox_np(colored, target_height, target_width, pad_value=0.0)
    else:
        resized = _resize_bilinear_np(colored, target_height, target_width)

    channels = int(resized.shape[2])
    means_list = preprocess.mean * channels if len(preprocess.mean) == 1 else preprocess.mean
    stds_list = preprocess.std * channels if len(preprocess.std) == 1 else preprocess.std
    means = np.asarray(means_list, dtype=np.float64).reshape(1, 1, channels)
    stds = np.asarray(stds_list, dtype=np.float64).reshape(1, 1, channels)
    normalized = (((resized * float(preprocess.scale)) - means) / stds).astype(np.float32)
    return cast(NDArray[np.float32], normalized[np.newaxis, ...])


def preprocess_image_hwc(
    image_hwc: list[list[list[int]]] | list[list[list[float]]] | NDArray[Any],
    *,
    src_color_order: str,
    preprocess: PreprocessSpec | GoldenPreprocessConfig,
    target_height: int,
    target_width: int,
) -> list[list[list[list[float]]]]:
    """Single manifest-driven preprocessing pipeline returning canonical [1, H, W, C] float32."""
    arr = preprocess_image_array(
        image_hwc,
        src_color_order=src_color_order,
        preprocess=preprocess,
        target_height=target_height,
        target_width=target_width,
    )
    return cast(list[list[list[list[float]]]], arr.tolist())


def preprocess_manifest_image(
    image_hwc: list[list[list[int]]] | list[list[list[float]]] | NDArray[Any],
    manifest: ZooModelManifest,
    *,
    src_color_order: str | None = None,
) -> list[list[list[list[float]]]]:
    """Preprocess an input image strictly using ZooModelManifest configuration."""
    _, target_h, target_w, _ = manifest.input.shape
    src_order = src_color_order or (
        "RGB" if manifest.preprocess.color_order == "NONE" else manifest.preprocess.color_order
    )
    return preprocess_image_hwc(
        image_hwc,
        src_color_order=src_order,
        preprocess=manifest.preprocess,
        target_height=target_h,
        target_width=target_w,
    )


def generate_parity_samples_nhwc(
    manifest: ZooModelManifest,
    seed: int,
    count: int = 16,
) -> tuple[tuple[int, int, int, int], list[float]]:
    """Generate `count` deterministic preprocessed NHWC float32 parity samples."""
    _, height, width, channels = manifest.input.shape
    rng = np.random.default_rng(seed)
    color_order = manifest.preprocess.color_order
    src_order = "RGB" if color_order == "NONE" else color_order

    raw_batch = rng.integers(0, 256, size=(count, height, width, channels), dtype=np.uint8)
    processed = [
        preprocess_image_array(
            raw_batch[idx],
            src_color_order=src_order,
            preprocess=manifest.preprocess,
            target_height=height,
            target_width=width,
        )[0]
        for idx in range(count)
    ]
    stacked = np.stack(processed, axis=0).astype(np.float32)
    flat_values = [float(x) for x in stacked.reshape(-1).tolist()]
    return (count, height, width, channels), flat_values


def save_npy_float32(path: Path, shape: tuple[int, ...], flat_values: list[float]) -> Path:
    """Save a float32 tensor in standard NumPy .npy format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(flat_values, dtype=np.float32).reshape(shape)
    with path.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    return path


def load_npy_float32(path: Path) -> tuple[tuple[int, ...], list[float]]:
    """Load a float32 tensor from standard NumPy .npy format."""
    arr = np.load(path, allow_pickle=False).astype(np.float32)
    return tuple(int(d) for d in arr.shape), [float(x) for x in arr.reshape(-1).tolist()]


def transpose_nhwc_to_nchw(
    shape: tuple[int, int, int, int],
    flat_nhwc: list[float],
) -> tuple[tuple[int, int, int, int], list[float]]:
    """Transpose contiguous [N, H, W, C] buffer to [N, C, H, W] using NumPy."""
    arr = np.asarray(flat_nhwc, dtype=np.float32).reshape(shape)
    nchw = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
    out_shape = (
        int(nchw.shape[0]),
        int(nchw.shape[1]),
        int(nchw.shape[2]),
        int(nchw.shape[3]),
    )
    return out_shape, [float(x) for x in nchw.reshape(-1).tolist()]
