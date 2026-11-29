"""TensorFlow-free per-output quantization verifier and collapse detector."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.manifest import OutputTensorSpec
from edgeforge_core.provenance import OutputTensorQuantizationReport
from edgeforge_core.tflite_flatbuffer import FlatBufferTensorInfo, inspect_tflite_flatbuffer

CLASS_SCORE_MAX_SAFE_SCALE: float = 0.5
OutputDtypeStr = Literal["float32", "float16", "int8", "uint8"]


def _normalize_output_dtype(fb_dtype: str) -> OutputDtypeStr:
    upper = fb_dtype.upper()
    if upper == "INT8":
        return "int8"
    if upper == "UINT8":
        return "uint8"
    if upper == "FLOAT16":
        return "float16"
    return "float32"


def _compute_per_output_stats(
    fp32_output: NDArray[Any] | None,
    variant_output: NDArray[Any] | None,
) -> tuple[float | None, float | None, float | None, float | None, bool]:
    if variant_output is None:
        return None, None, None, None, True
    var_arr = np.asarray(variant_output, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(var_arr)):
        return None, None, None, None, False
    if fp32_output is None:
        return None, None, None, None, True

    fp32_arr = np.asarray(fp32_output, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(fp32_arr)):
        return None, None, None, None, False
    if fp32_arr.size == 0 or fp32_arr.size != var_arr.size:
        return None, None, None, None, True

    diffs = np.abs(fp32_arr - var_arr)
    max_abs = float(np.max(diffs))
    mean_abs = float(np.mean(diffs))
    rmse = float(np.sqrt(np.mean(diffs * diffs)))

    pearson_r: float | None = None
    fp32_std = float(np.std(fp32_arr))
    var_std = float(np.std(var_arr))
    if fp32_arr.size > 1 and fp32_std > 1e-12 and var_std > 1e-12:
        raw_r = float(np.corrcoef(fp32_arr, var_arr)[0, 1])
        if math.isfinite(raw_r):
            pearson_r = round(max(-1.0, min(1.0, raw_r)), 6)
    return (
        round(max_abs, 6),
        round(mean_abs, 6),
        round(rmse, 6),
        pearson_r,
        True,
    )


def evaluate_output_tensor_collapse(
    *,
    tensor_name: str,
    role: Literal["boxes_norm", "class_scores", "logits", "probabilities"] | None,
    shape: list[int],
    dtype: OutputDtypeStr,
    scale: float | None,
    zero_point: int | None,
    quant_params_valid: bool,
    fp32_output: NDArray[Any] | None = None,
    variant_output: NDArray[Any] | None = None,
    variant_quantized_output: NDArray[Any] | None = None,
    unique_quantized_values_override: int | None = None,
    min_unique_bins: int = 2,
    extra_collapse_reasons: list[str] | None = None,
) -> OutputTensorQuantizationReport:
    """Evaluate a single output tensor for quantization validity, bin collapse, and FP32 drift."""
    max_abs, mean_abs, rmse, pearson_r, all_finite = _compute_per_output_stats(
        fp32_output, variant_output
    )

    is_int_output = dtype in ("int8", "uint8")
    unique_count: int | None = None
    if is_int_output:
        if unique_quantized_values_override is not None:
            unique_count = int(unique_quantized_values_override)
        elif variant_quantized_output is not None:
            unique_count = int(np.unique(np.asarray(variant_quantized_output)).size)
        elif (
            variant_output is not None
            and all_finite
            and scale is not None
            and math.isfinite(scale)
            and scale > 0.0
            and zero_point is not None
        ):
            lo, hi = (0, 255) if dtype == "uint8" else (-128, 127)
            q_est = np.clip(np.rint(np.asarray(variant_output) / scale) + zero_point, lo, hi)
            unique_count = int(np.unique(q_est.astype(np.int64)).size)

    reasons: list[str] = []
    if not all_finite:
        reasons.append(f"output tensor {tensor_name!r} produced non-finite (NaN/Inf) values")
    if not quant_params_valid:
        reasons.append(
            f"output tensor {tensor_name!r} has invalid quantization parameters "
            f"(scale={scale!r}, zero_point={zero_point!r})"
        )
    if is_int_output:
        if unique_count is not None and unique_count < min_unique_bins:
            reasons.append(
                f"output tensor {tensor_name!r} collapsed to {unique_count} unique quantized "
                f"value(s) (required >= {min_unique_bins})"
            )
        if role == "class_scores" and (
            scale is None or not math.isfinite(scale) or scale >= CLASS_SCORE_MAX_SAFE_SCALE
        ):
            reasons.append(
                f"class_scores tensor {tensor_name!r} has oversized quantization scale "
                f"{scale!r} >= {CLASS_SCORE_MAX_SAFE_SCALE} (rounds [0, 1] scores to zero)"
            )
    if extra_collapse_reasons:
        reasons.extend(reason for reason in extra_collapse_reasons if reason)

    collapsed = len(reasons) > 0
    collapse_reason = "; ".join(reasons) if collapsed else None
    safe_scale = scale if (scale is not None and math.isfinite(scale)) else None
    safe_shape = [int(d) if int(d) >= 1 else 1 for d in shape]

    return OutputTensorQuantizationReport(
        tensor_name=tensor_name,
        role=role,
        shape=safe_shape,
        dtype=dtype,
        scale=safe_scale if is_int_output else None,
        zero_point=zero_point if is_int_output else None,
        quant_params_valid=quant_params_valid,
        unique_quantized_values=unique_count,
        min_unique_bins_required=min_unique_bins if is_int_output else None,
        collapsed=collapsed,
        collapse_reason=collapse_reason,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        rmse=rmse,
        pearson_r=pearson_r,
        all_finite=all_finite,
    )


def _match_flatbuffer_outputs(
    fb_outputs: list[FlatBufferTensorInfo],
    output_specs: list[OutputTensorSpec],
) -> dict[str, FlatBufferTensorInfo]:
    if len(fb_outputs) < len(output_specs):
        raise ValueError(
            f"TFLite model defines {len(fb_outputs)} outputs, expected {len(output_specs)}"
        )

    matched: dict[str, FlatBufferTensorInfo] = {}
    used: set[int] = set()

    for spec in output_specs:
        exact_idx = next(
            (idx for idx, fb in enumerate(fb_outputs) if idx not in used and fb.name == spec.name),
            None,
        )
        if exact_idx is None:
            substr = [
                idx
                for idx, fb in enumerate(fb_outputs)
                if idx not in used and spec.name.lower() in fb.name.lower()
            ]
            if len(substr) == 1:
                exact_idx = substr[0]
        if exact_idx is not None:
            matched[spec.name] = fb_outputs[exact_idx]
            used.add(exact_idx)

    for spec_idx, spec in enumerate(output_specs):
        if spec.name in matched:
            continue
        exp_nonbatch = spec.shape[1:]
        candidates: list[tuple[int, FlatBufferTensorInfo]] = []
        for idx, fb in enumerate(fb_outputs):
            if idx in used:
                continue
            fb_nonbatch = fb.shape[1:] if len(fb.shape) >= 2 else fb.shape
            if fb_nonbatch == exp_nonbatch or (
                len(fb_nonbatch) == 2
                and len(exp_nonbatch) == 2
                and fb_nonbatch[::-1] == exp_nonbatch
            ):
                candidates.append((idx, fb))
        if len(candidates) == 1:
            idx, fb = candidates[0]
            matched[spec.name] = fb
            used.add(idx)
            continue
        if len(candidates) > 1:
            suffix_matches = [cand for cand in candidates if cand[1].name.endswith(f":{spec_idx}")]
            if len(suffix_matches) == 1:
                idx, fb = suffix_matches[0]
                matched[spec.name] = fb
                used.add(idx)
                continue
        avail = [(t.name, t.shape) for t in fb_outputs]
        raise ValueError(
            f"Unable to match FlatBuffer output for {spec.name!r} ({spec.shape}) among {avail}"
        )

    return matched


def _extract_tensor_qparams(
    fb_tensor: FlatBufferTensorInfo,
) -> tuple[float | None, int | None, bool]:
    dtype = _normalize_output_dtype(fb_tensor.dtype)
    if dtype not in ("int8", "uint8"):
        return None, None, True
    q = fb_tensor.quantization
    if q is None or not q.scales or not q.zero_points or len(q.scales) != len(q.zero_points):
        return None, None, False
    scale = float(q.scales[0])
    zp = int(q.zero_points[0])
    lo, hi = (0, 255) if dtype == "uint8" else (-128, 127)
    valid = math.isfinite(scale) and scale > 0.0 and (lo <= zp <= hi)
    return scale, zp, valid


def inspect_multi_output_quantization(
    tflite_path: Path,
    *,
    output_specs: list[OutputTensorSpec],
    fp32_outputs: dict[str, NDArray[Any]] | None = None,
    variant_outputs: dict[str, NDArray[Any]] | None = None,
    variant_quantized_outputs: dict[str, NDArray[Any]] | None = None,
    unique_quantized_counts: dict[str, int] | None = None,
    min_unique_bins: int = 2,
    require_split_detection_head: bool = False,
) -> tuple[list[OutputTensorQuantizationReport], bool]:
    """Inspect all output tensors in a .tflite file without TensorFlow and detect collapse."""
    insp = inspect_tflite_flatbuffer(tflite_path)
    if output_specs:
        matched = _match_flatbuffer_outputs(insp.outputs, output_specs)
        iter_items: list[
            tuple[
                str,
                Literal["boxes_norm", "class_scores", "logits", "probabilities"] | None,
                list[int],
                FlatBufferTensorInfo,
            ]
        ] = [(spec.name, spec.role, list(spec.shape), matched[spec.name]) for spec in output_specs]
    else:
        iter_items = [(fb.name, None, list(fb.shape), fb) for fb in insp.outputs]

    reports: list[OutputTensorQuantizationReport] = []
    for tensor_name, role, shape, fb_tensor in iter_items:
        dtype = _normalize_output_dtype(fb_tensor.dtype)
        scale, zp, q_valid = _extract_tensor_qparams(fb_tensor)
        extra_reasons: list[str] | None = None
        if require_split_detection_head and len(insp.outputs) == 1:
            extra_reasons = [
                f"single-output detection tensor {tensor_name!r} combines mixed-scale "
                "box coordinates and class scores in one tensor; use a split detection "
                "head to prevent INT8 class-score collapse"
            ]
        report = evaluate_output_tensor_collapse(
            tensor_name=tensor_name,
            role=role,
            shape=shape,
            dtype=dtype,
            scale=scale,
            zero_point=zp,
            quant_params_valid=q_valid,
            fp32_output=fp32_outputs.get(tensor_name) if fp32_outputs else None,
            variant_output=variant_outputs.get(tensor_name) if variant_outputs else None,
            variant_quantized_output=(
                variant_quantized_outputs.get(tensor_name) if variant_quantized_outputs else None
            ),
            unique_quantized_values_override=(
                unique_quantized_counts.get(tensor_name) if unique_quantized_counts else None
            ),
            min_unique_bins=min_unique_bins,
            extra_collapse_reasons=extra_reasons,
        )
        reports.append(report)
    any_collapsed = any(r.collapsed for r in reports)
    return reports, any_collapsed
