"""Contract tests verifying single manifest-driven preprocessing against golden-vectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from referencing import Registry

from edgeforge_core.detect_postprocess import decode_split_outputs
from edgeforge_core.manifest import ZooModelManifest
from edgeforge_core.preprocess import (
    load_golden_preprocess_vector,
    preprocess_image_array,
    preprocess_image_hwc,
    preprocess_manifest_image,
)
from edgeforge_core.quantize_math import (
    dequantize_affine,
    load_golden_quantize_vector,
    load_golden_yolo_postprocess_vector,
    quantize_affine_int8,
)
from tests.conftest import CONTRACTS_ROOT, validate_against_contract_schema

GOLDEN_PREPROCESS_FIXTURES = sorted(
    (CONTRACTS_ROOT / "golden-vectors" / "fixtures" / "valid").glob("preprocess-vector--*.json")
)
GOLDEN_QUANTIZE_FIXTURES = sorted(
    (CONTRACTS_ROOT / "golden-vectors" / "fixtures" / "valid").glob("quantize-vector--*.json")
)
GOLDEN_YOLO_POSTPROCESS_FIXTURES = sorted(
    (CONTRACTS_ROOT / "golden-vectors" / "fixtures" / "valid").glob(
        "yolo-postprocess-vector--*.json"
    )
)


def _flatten(nested: Any) -> list[float]:
    if isinstance(nested, list):
        out: list[float] = []
        for item in nested:
            out.extend(_flatten(item))
        return out
    return [float(nested)]


def _tensor_shape(nested: Any) -> list[int]:
    shape: list[int] = []
    cur = nested
    while isinstance(cur, list):
        shape.append(len(cur))
        cur = cur[0]
    return shape


@pytest.mark.parametrize("vector_path", GOLDEN_PREPROCESS_FIXTURES, ids=lambda p: p.name)
def test_preprocess_matches_golden_vectors(
    vector_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Single preprocessing path matches every golden preprocess-vector within tolerance."""
    raw = json.loads(vector_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw,
        "golden-vectors/schemas/preprocess-vector.schema.json",
        contracts_registry,
    )
    vector = load_golden_preprocess_vector(vector_path)

    actual_tensor = preprocess_image_hwc(
        vector.input_image.data,
        src_color_order=vector.input_image.color_order,
        preprocess=vector.preprocess,
        target_height=vector.preprocess.target_height,
        target_width=vector.preprocess.target_width,
    )
    assert _tensor_shape(actual_tensor) == vector.expected_tensor.shape

    actual_flat = _flatten(actual_tensor)
    expected_flat = _flatten(vector.expected_tensor.data)
    assert len(actual_flat) == len(expected_flat)

    atol = vector.tolerance.atol
    rtol = vector.tolerance.rtol
    for idx, (got, exp) in enumerate(zip(actual_flat, expected_flat, strict=True)):
        limit = atol + rtol * abs(exp)
        assert abs(got - exp) <= limit, (
            f"[{vector.vector_id}] index={idx}: got={got}, expected={exp}, limit={limit}"
        )

    # Also verify ZooModelManifest delegation executes the exact same preprocessing path
    manifest = ZooModelManifest.model_validate(
        {
            "schema_version": "1.1.0",
            "id": "golden_delegate",
            "display_name": "Golden Delegate",
            "task": "classification",
            "source": {
                "framework": "pytorch",
                "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
                "weights": {
                    "location": "/var/lib/edgeforge/weights/w.pt",
                    "location_type": "local_path",
                    "sha256": None,
                    "committed_to_repo": False,
                },
                "license": "MIT",
            },
            "input": {
                "shape": vector.expected_tensor.shape,
                "dtype": "float32",
                "layout_source": "NCHW",
            },
            "preprocess": {
                "resize_mode": vector.preprocess.resize_mode,
                "keep_aspect": vector.preprocess.keep_aspect,
                "color_order": vector.preprocess.color_order,
                "mean": vector.preprocess.mean,
                "std": vector.preprocess.std,
                "scale": vector.preprocess.scale,
            },
            "output": {"kind": "logits", "num_classes": 2, "labels": ["a", "b"]},
            "datasets": {
                "calibration": {
                    "path": "/var/lib/edgeforge/ds",
                    "split": "train",
                    "count": 1,
                    "seed": 0,
                },
                "evaluation": {
                    "path": "/var/lib/edgeforge/ds",
                    "split": "val",
                    "count": 1,
                    "seed": 0,
                },
            },
            "metrics": ["top1"],
            "quantization": {"default_modes": ["fp32"], "io_type": "float32"},
            "export": {"opset": 17, "mcu_targets": ["cortex_m7_1m"]},
        }
    )
    delegated = preprocess_manifest_image(
        vector.input_image.data,
        manifest,
        src_color_order=vector.input_image.color_order,
    )
    assert _flatten(delegated) == actual_flat

    np_input = np.asarray(vector.input_image.data, dtype=np.uint8)
    arr_out = preprocess_image_array(
        np_input,
        src_color_order=vector.input_image.color_order,
        preprocess=vector.preprocess,
        target_height=vector.preprocess.target_height,
        target_width=vector.preprocess.target_width,
    )
    assert arr_out.dtype == np.float32
    assert list(arr_out.shape) == vector.expected_tensor.shape
    assert [float(x) for x in arr_out.reshape(-1).tolist()] == actual_flat


def test_preprocess_supports_resize_and_color_modes() -> None:
    """Verify bilinear, nearest, letterbox resize and BGR->RGB / RGB->GRAY conversions."""
    from edgeforge_core.manifest import PreprocessSpec

    img_bgr = [
        [[10, 20, 30], [40, 50, 60]],
        [[70, 80, 90], [100, 110, 120]],
    ]
    modes: tuple[Literal["bilinear", "nearest", "letterbox"], ...] = (
        "bilinear",
        "nearest",
        "letterbox",
    )
    for mode in modes:
        spec = PreprocessSpec(
            resize_mode=mode,
            keep_aspect=(mode == "letterbox"),
            color_order="RGB",
            mean=[0.0, 0.0, 0.0],
            std=[1.0, 1.0, 1.0],
            scale=1.0,
        )
        out = preprocess_image_hwc(
            img_bgr,
            src_color_order="BGR",
            preprocess=spec,
            target_height=4,
            target_width=4,
        )
        assert _tensor_shape(out) == [1, 4, 4, 3]
        if mode == "nearest":
            # Top-left BGR [10, 20, 30] becomes RGB [30, 20, 10]
            assert out[0][0][0] == pytest.approx([30.0, 20.0, 10.0])

    gray_spec = PreprocessSpec(
        resize_mode="none",
        keep_aspect=False,
        color_order="GRAY",
        mean=[0.0],
        std=[1.0],
        scale=1.0,
    )
    gray_out = preprocess_image_hwc(
        img_bgr,
        src_color_order="RGB",
        preprocess=gray_spec,
        target_height=2,
        target_width=2,
    )
    assert _tensor_shape(gray_out) == [1, 2, 2, 1]


@pytest.mark.parametrize("vector_path", GOLDEN_QUANTIZE_FIXTURES, ids=lambda p: p.name)
def test_affine_quantize_matches_golden_vectors(
    vector_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Affine float-to-INT8 quantization matches every golden quantize-vector exactly."""
    raw = json.loads(vector_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw,
        "golden-vectors/schemas/quantize-vector.schema.json",
        contracts_registry,
    )
    vector = load_golden_quantize_vector(vector_path)
    actual = quantize_affine_int8(
        vector.input_float,
        scale=vector.scale,
        zero_point=vector.zero_point,
        rounding_mode=vector.rounding_mode,
    )
    assert actual == vector.expected_int8

    # Verify round-trip dequantization is finite and matches (q - zp) * scale
    deq = dequantize_affine(actual, scale=vector.scale, zero_point=vector.zero_point)
    assert len(deq) == len(actual)
    for q_val, d_val in zip(actual, deq, strict=True):
        assert d_val == pytest.approx((q_val - vector.zero_point) * vector.scale)


@pytest.mark.parametrize("vector_path", GOLDEN_YOLO_POSTPROCESS_FIXTURES, ids=lambda p: p.name)
def test_yolo_postprocess_matches_golden_vectors(
    vector_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Framework-free split-head YOLO postprocess matches every golden vector within tolerance."""
    assert GOLDEN_YOLO_POSTPROCESS_FIXTURES
    raw = json.loads(vector_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw,
        "golden-vectors/schemas/yolo-postprocess-vector.schema.json",
        contracts_registry,
    )
    vector = load_golden_yolo_postprocess_vector(vector_path)
    boxes_arr = np.asarray(vector.boxes_norm.data, dtype=np.float32).reshape(
        vector.boxes_norm.shape
    )
    scores_arr = np.asarray(vector.class_scores.data, dtype=np.float32).reshape(
        vector.class_scores.shape
    )

    detections = decode_split_outputs(
        boxes_arr,
        scores_arr,
        conf_threshold=vector.params.conf_threshold,
        iou_threshold=vector.params.iou_threshold,
        max_detections=vector.params.max_detections,
        input_width=vector.params.input_width,
        input_height=vector.params.input_height,
        orig_width=vector.params.orig_width,
        orig_height=vector.params.orig_height,
        resize_mode=vector.params.resize_mode,
        box_format=vector.boxes_norm.layout,
    )
    assert len(detections) == len(vector.expected_boxes)
    for idx, (got, exp) in enumerate(zip(detections, vector.expected_boxes, strict=True)):
        assert got.class_id == exp.class_id, f"[{vector.vector_id}] box[{idx}] class_id mismatch"
        assert abs(got.score - exp.score) <= vector.tolerance.score_atol, (
            f"[{vector.vector_id}] box[{idx}] score={got.score}, expected={exp.score}"
        )
        for coord_i, (g_c, e_c) in enumerate(zip(got.xyxy, exp.xyxy, strict=True)):
            assert abs(g_c - e_c) <= vector.tolerance.coord_atol, (
                f"[{vector.vector_id}] box[{idx}] xyxy[{coord_i}]={g_c}, expected={e_c}"
            )
