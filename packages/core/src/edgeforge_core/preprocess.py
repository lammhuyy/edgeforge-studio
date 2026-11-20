"""Single manifest-driven preprocessing path and deterministic .npy parity helpers."""

from __future__ import annotations

import array
import ast
import json
import math
import random
import struct
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from edgeforge_core.manifest import PreprocessSpec, ZooModelManifest
from edgeforge_core.provenance import SAFE_ID_PATTERN, SEMVER_PATTERN

try:
    import numpy as _np
except ImportError:
    _np = None  # type: ignore[assignment]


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


def _convert_color(
    image: list[list[list[float]]],
    src_order: str,
    dst_order: str,
) -> list[list[list[float]]]:
    if src_order == dst_order or dst_order == "NONE":
        return [[list(px) for px in row] for row in image]
    out: list[list[list[float]]] = []
    for row in image:
        out_row: list[list[float]] = []
        for px in row:
            if {src_order, dst_order} == {"RGB", "BGR"} and len(px) >= 3:
                out_row.append([px[2], px[1], px[0], *px[3:]])
            elif dst_order == "GRAY":
                if len(px) == 1:
                    out_row.append([px[0]])
                elif src_order == "BGR":
                    lum = 0.114 * px[0] + 0.587 * px[1] + 0.299 * px[2]
                    out_row.append([lum])
                else:
                    lum = 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]
                    out_row.append([lum])
            elif src_order == "GRAY" and dst_order in ("RGB", "BGR"):
                out_row.append([px[0], px[0], px[0]])
            else:
                out_row.append(list(px))
        out.append(out_row)
    return out


def _resize_nearest(
    image: list[list[list[float]]],
    target_h: int,
    target_w: int,
) -> list[list[list[float]]]:
    src_h = len(image)
    src_w = len(image[0])
    out: list[list[list[float]]] = []
    for y in range(target_h):
        sy = min(src_h - 1, int(y * src_h / target_h))
        row: list[list[float]] = []
        for x in range(target_w):
            sx = min(src_w - 1, int(x * src_w / target_w))
            row.append(list(image[sy][sx]))
        out.append(row)
    return out


def _resize_bilinear(
    image: list[list[list[float]]],
    target_h: int,
    target_w: int,
) -> list[list[list[float]]]:
    src_h = len(image)
    src_w = len(image[0])
    if src_h == target_h and src_w == target_w:
        return [[list(px) for px in row] for row in image]
    channels = len(image[0][0])
    out: list[list[list[float]]] = []
    for y in range(target_h):
        fy = ((y + 0.5) * src_h / target_h) - 0.5
        fy = max(0.0, min(float(src_h - 1), fy))
        y0 = int(math.floor(fy))
        y1 = min(src_h - 1, y0 + 1)
        wy = fy - y0
        row: list[list[float]] = []
        for x in range(target_w):
            fx = ((x + 0.5) * src_w / target_w) - 0.5
            fx = max(0.0, min(float(src_w - 1), fx))
            x0 = int(math.floor(fx))
            x1 = min(src_w - 1, x0 + 1)
            wx = fx - x0
            px: list[float] = []
            for c in range(channels):
                v00 = image[y0][x0][c]
                v01 = image[y0][x1][c]
                v10 = image[y1][x0][c]
                v11 = image[y1][x1][c]
                val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * (
                    (1.0 - wx) * v10 + wx * v11
                )
                px.append(val)
            row.append(px)
        out.append(row)
    return out


def _resize_letterbox(
    image: list[list[list[float]]],
    target_h: int,
    target_w: int,
    pad_value: float = 114.0,
) -> list[list[list[float]]]:
    src_h = len(image)
    src_w = len(image[0])
    channels = len(image[0][0])
    ratio = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * ratio)))
    new_h = max(1, int(round(src_h * ratio)))
    resized = _resize_bilinear(image, new_h, new_w)
    pad_top = (target_h - new_h) // 2
    pad_left = (target_w - new_w) // 2
    canvas = [[[pad_value] * channels for _ in range(target_w)] for _ in range(target_h)]
    for y in range(new_h):
        for x in range(new_w):
            canvas[pad_top + y][pad_left + x] = resized[y][x]
    return canvas


def preprocess_image_hwc(
    image_hwc: list[list[list[int]]] | list[list[list[float]]],
    *,
    src_color_order: str,
    preprocess: PreprocessSpec | GoldenPreprocessConfig,
    target_height: int,
    target_width: int,
) -> list[list[list[list[float]]]]:
    """Single manifest-driven preprocessing pipeline returning canonical [1, H, W, C] float32."""
    float_img = [[[float(ch) for ch in px] for px in row] for row in image_hwc]
    colored = _convert_color(float_img, src_color_order, preprocess.color_order)

    if preprocess.resize_mode == "none":
        resized = colored
    elif preprocess.resize_mode == "nearest":
        resized = _resize_nearest(colored, target_height, target_width)
    elif preprocess.resize_mode == "letterbox":
        resized = _resize_letterbox(colored, target_height, target_width)
    elif preprocess.keep_aspect:
        resized = _resize_letterbox(colored, target_height, target_width, pad_value=0.0)
    else:
        resized = _resize_bilinear(colored, target_height, target_width)

    channels = len(resized[0][0])
    means = preprocess.mean * channels if len(preprocess.mean) == 1 else preprocess.mean
    stds = preprocess.std * channels if len(preprocess.std) == 1 else preprocess.std
    scale = preprocess.scale

    normalized: list[list[list[float]]] = []
    for row in resized:
        norm_row: list[list[float]] = []
        for px in row:
            norm_px = [
                struct.unpack("<f", struct.pack("<f", ((px[c] * scale) - means[c]) / stds[c]))[0]
                for c in range(channels)
            ]
            norm_row.append(norm_px)
        normalized.append(norm_row)

    return [normalized]


def preprocess_manifest_image(
    image_hwc: list[list[list[int]]],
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
    rng = random.Random(seed)  # noqa: S311 - deterministic non-crypto test/parity samples
    flat_data: list[float] = []
    color_order = manifest.preprocess.color_order
    src_order = "RGB" if color_order == "NONE" else color_order

    for _ in range(count):
        raw_img = [
            [[rng.randint(0, 255) for _ in range(channels)] for _ in range(width)]
            for _ in range(height)
        ]
        batch_nhwc = preprocess_manifest_image(raw_img, manifest, src_color_order=src_order)
        for row in batch_nhwc[0]:
            for px in row:
                flat_data.extend(px)

    return (count, height, width, channels), flat_data


def save_npy_float32(path: Path, shape: tuple[int, ...], flat_values: list[float]) -> Path:
    """Save a float32 tensor in standard NumPy .npy v1.0 format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if _np is not None:
        arr = _np.asarray(flat_values, dtype=_np.float32).reshape(shape)
        _np.save(path, arr)
        return path

    expected_len = 1
    for dim in shape:
        expected_len *= dim
    if len(flat_values) != expected_len:
        raise ValueError(
            f"Expected {expected_len} elements for shape {shape}, got {len(flat_values)}"
        )

    shape_repr = f"({shape[0]},)" if len(shape) == 1 else str(shape)
    header_str = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_repr}, }}"
    preamble_len = 10  # 6 magic + 2 version + 2 header_len
    pad_len = (64 - ((preamble_len + len(header_str) + 1) % 64)) % 64
    header_bytes = (header_str + (" " * pad_len) + "\n").encode("latin1")
    magic = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_bytes))
    arr_f32 = array.array("f", flat_values)
    raw_floats = arr_f32.tobytes()
    path.write_bytes(magic + header_bytes + raw_floats)
    return path


def load_npy_float32(path: Path) -> tuple[tuple[int, ...], list[float]]:
    """Load a float32 tensor from standard NumPy .npy v1.0/v2.0 format."""
    if _np is not None:
        arr = _np.load(path, allow_pickle=False).astype(_np.float32)
        return tuple(int(d) for d in arr.shape), [float(x) for x in arr.reshape(-1).tolist()]

    raw = path.read_bytes()
    if not raw.startswith(b"\x93NUMPY"):
        raise ValueError(f"Invalid .npy file header: {path}")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        header_start = 10
    elif major == 2:
        header_len = struct.unpack("<I", raw[8:12])[0]
        header_start = 12
    else:
        raise ValueError(f"Unsupported .npy version {major} in {path}")
    header_str = raw[header_start : header_start + header_len].decode("latin1").strip()
    header_dict = ast.literal_eval(header_str)
    shape = tuple(int(d) for d in header_dict["shape"])
    arr_f32 = array.array("f")
    arr_f32.frombytes(raw[header_start + header_len :])
    return shape, list(arr_f32)


def transpose_nhwc_to_nchw(
    shape: tuple[int, int, int, int],
    flat_nhwc: list[float],
) -> tuple[tuple[int, int, int, int], list[float]]:
    """Transpose contiguous [N, H, W, C] buffer to [N, C, H, W]."""
    n, h, w, c = shape
    out = [0.0] * (n * c * h * w)
    for ni in range(n):
        for hi in range(h):
            for wi in range(w):
                src_base = ((ni * h + hi) * w + wi) * c
                for ci in range(c):
                    dst_idx = ((ni * c + ci) * h + hi) * w + wi
                    out[dst_idx] = flat_nhwc[src_base + ci]
    return (n, c, h, w), out
