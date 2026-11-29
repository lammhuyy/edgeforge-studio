"""Offline-safe onnx2tf translation, direct TFLite conversion, and multi-output helpers."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.errors import extract_op_name, truncate_log_excerpt

_ONNX2TF_CALIB_FILENAME = "calibration_image_sample_data_20x128x128x3_float32.npy"
_DOWNLOAD_MODULE_NAMES: tuple[str, ...] = (
    "onnx2tf.utils.common_functions",
    "onnx2tf.onnx2tf",
    "onnx2tf",
)


def save_npz_atomic(path: Path, arrays: dict[str, NDArray[Any]]) -> None:
    """Atomically write a named dictionary of NumPy arrays to an .npz archive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        np.savez(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


@contextmanager
def offline_onnx2tf_download_stub(work_dir: Path, *, seed: int = 42) -> Iterator[Path]:
    """Stub onnx2tf's GitHub test-data downloader to local deterministic float32 data."""
    work_dir.mkdir(parents=True, exist_ok=True)
    calib_path = work_dir / _ONNX2TF_CALIB_FILENAME
    rng = np.random.default_rng(seed)
    dummy_calib = rng.random((20, 128, 128, 3), dtype=np.float32)
    tmp_calib = calib_path.with_suffix(".npy.tmp")
    with tmp_calib.open("wb") as fh:
        np.save(fh, dummy_calib, allow_pickle=False)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_calib, calib_path)

    def _local_download(*_args: Any, **_kwargs: Any) -> NDArray[np.float32]:
        return dummy_calib.copy()

    saved_attrs: list[tuple[Any, str, Any]] = []
    for mod_name in _DOWNLOAD_MODULE_NAMES:
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "download_test_image_data"):
            mod_any: Any = mod
            orig = mod_any.download_test_image_data
            saved_attrs.append((mod_any, "download_test_image_data", orig))
            mod_any.download_test_image_data = _local_download

    try:
        yield calib_path
    finally:
        for mod, attr, orig in reversed(saved_attrs):
            setattr(mod, attr, orig)


def convert_onnx_to_saved_model_offline(
    onnx2tf_mod: Any,
    *,
    onnx_path: Path,
    saved_model_dir: Path,
    batch_size: int = 1,
    seed: int = 42,
) -> Path:
    """Run onnx2tf strictly for ONNX -> SavedModel translation without network access."""
    saved_model_dir.mkdir(parents=True, exist_ok=True)
    work_onnx_path = saved_model_dir / onnx_path.name
    if onnx_path.resolve() != work_onnx_path.resolve():
        shutil.copyfile(onnx_path, work_onnx_path)

    with offline_onnx2tf_download_stub(saved_model_dir, seed=seed):
        prev_cwd = Path.cwd()
        os.chdir(saved_model_dir)
        try:
            try:
                onnx2tf_mod.convert(
                    input_onnx_file_path=str(work_onnx_path),
                    output_folder_path=str(saved_model_dir),
                    batch_size=int(batch_size),
                    output_signaturedefs=True,
                    copy_onnx_input_output_names_to_tflite=True,
                    output_h5=False,
                    output_keras_v3=False,
                    output_integer_quantized_tflite=False,
                    output_dynamic_range_quantized_tflite=False,
                    not_use_onnxsim=True,
                    disable_group_convolution=True,
                    enable_batchmatmul_unfold=True,
                    non_verbose=True,
                )
            except SystemExit as exc:
                if exc.code not in (0, None):
                    raise RuntimeError(f"onnx2tf exited with status {exc.code}") from exc
        finally:
            os.chdir(prev_cwd)
    return saved_model_dir


def convert_saved_model_to_tflite_fp32(tf_mod: Any, saved_model_dir: Path) -> bytes:
    """Convert an onnx2tf SavedModel directly to FP32 .tflite via TFLiteConverter."""
    converter = tf_mod.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    return bytes(converter.convert())


def _normalize_3d_candidate(
    arr: NDArray[Any],
    expected_shape: list[int],
) -> tuple[bool, NDArray[Any]]:
    """Check whether `arr` matches `expected_shape` (either directly or 3D axis-2/1 transposed)."""
    if len(expected_shape) < 2:
        return False, arr
    if arr.ndim == len(expected_shape) and list(arr.shape[1:]) == expected_shape[1:]:
        return True, arr
    if arr.ndim == 3 and len(expected_shape) == 3:
        exp_c, exp_n = expected_shape[1], expected_shape[2]
        if int(arr.shape[1]) == exp_n and int(arr.shape[2]) == exp_c:
            return True, np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
        if int(arr.shape[1]) == exp_c:
            return True, arr
        if int(arr.shape[2]) == exp_c and int(arr.shape[1]) != exp_c:
            return True, np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
    return False, arr


def match_and_normalize_tflite_outputs(
    raw_outputs: list[tuple[str, NDArray[Any]]],
    output_specs: list[dict[str, Any]],
) -> dict[str, tuple[str, NDArray[Any]]]:
    """Match raw TFLite outputs to logical manifest specs and normalize [B, N, C] -> [B, C, N]."""
    if len(raw_outputs) < len(output_specs):
        raise ValueError(
            f"Unable to match outputs: expected at least {len(output_specs)} tensors, "
            f"got {len(raw_outputs)}"
        )

    matched: dict[str, tuple[str, NDArray[Any]]] = {}
    used_indices: set[int] = set()

    # Pass 1: exact or token-substring tensor name match
    for spec in output_specs:
        logical_name = str(spec["name"])
        expected_shape = [int(d) for d in spec["shape"]]
        exact_idx = next(
            (
                idx
                for idx, (raw_name, _) in enumerate(raw_outputs)
                if idx not in used_indices and raw_name == logical_name
            ),
            None,
        )
        if exact_idx is None:
            substr_matches = [
                idx
                for idx, (raw_name, _) in enumerate(raw_outputs)
                if idx not in used_indices and logical_name.lower() in raw_name.lower()
            ]
            if len(substr_matches) == 1:
                exact_idx = substr_matches[0]
        if exact_idx is not None:
            raw_name, arr = raw_outputs[exact_idx]
            _, normalized = _normalize_3d_candidate(arr, expected_shape)
            matched[logical_name] = (raw_name, normalized)
            used_indices.add(exact_idx)

    # Pass 2: match remaining outputs by non-batch shape / feature dimension
    for spec_idx, spec in enumerate(output_specs):
        logical_name = str(spec["name"])
        if logical_name in matched:
            continue
        expected_shape = [int(d) for d in spec["shape"]]
        candidates: list[tuple[int, str, NDArray[Any]]] = []
        for idx, (raw_name, arr) in enumerate(raw_outputs):
            if idx in used_indices:
                continue
            ok, normalized = _normalize_3d_candidate(arr, expected_shape)
            if ok:
                candidates.append((idx, raw_name, normalized))
        if len(candidates) == 1:
            idx, raw_name, normalized = candidates[0]
            matched[logical_name] = (raw_name, normalized)
            used_indices.add(idx)
            continue
        # Pass 3: tie-break identical-shape SavedModel PartitionedCall:<k> signature outputs
        if len(candidates) > 1:
            suffix_matches = [cand for cand in candidates if cand[1].endswith(f":{spec_idx}")]
            if len(suffix_matches) == 1:
                idx, raw_name, normalized = suffix_matches[0]
                matched[logical_name] = (raw_name, normalized)
                used_indices.add(idx)
                continue
        available = [(name, list(arr.shape)) for name, arr in raw_outputs]
        raise ValueError(
            f"Unable to match output tensor {logical_name!r} (expected {expected_shape}) "
            f"unambiguously among TFLite outputs {available}"
        )

    return matched


def extract_converter_error_details(
    exc: Exception,
    *,
    stage: str,
    log_path: Path,
) -> dict[str, Any]:
    """Build structured worker error payload from an onnx2tf or TFLiteConverter failure."""
    err_text = f"{type(exc).__name__}: {exc}"
    existing_log = (
        log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    )
    combined = "\n".join(part for part in (existing_log.strip(), err_text) if part)
    op_name = extract_op_name(combined)
    excerpt = truncate_log_excerpt(combined)
    if op_name:
        remediation = (
            f"Inspect unsupported/failing operator {op_name!r} in onnx2tf/TFLiteConverter output "
            "or try an alternative export opset."
        )
    else:
        remediation = (
            f"Inspect {stage} stage.log for onnx2tf SavedModel or TFLiteConverter failure details "
            "and verify model opset compatibility."
        )
    return {
        "op_name_if_known": op_name,
        "message": f"{stage} failed: {err_text}",
        "log_excerpt": excerpt,
        "remediation": remediation,
    }
