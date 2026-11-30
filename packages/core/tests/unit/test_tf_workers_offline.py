"""Unit tests for offline onnx2tf stubbing, direct TFLite conversion, and error details."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgeforge_core.workers._onnx2tf_utils import (
    convert_onnx_to_saved_model_offline,
    convert_saved_model_to_tflite_fp32,
    extract_converter_error_details,
    match_and_normalize_tflite_outputs,
    offline_onnx2tf_download_stub,
)


def _install_fake_onnx2tf(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, dict[str, Any]]:
    """Register fake onnx2tf module tree where unstubbed download raises AssertionError."""
    recorded: dict[str, Any] = {}

    def _forbidden_download(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network call forbidden during offline onnx2tf translation")

    root_mod = types.ModuleType("onnx2tf")
    utils_mod = types.ModuleType("onnx2tf.utils")
    cf_mod = types.ModuleType("onnx2tf.utils.common_functions")
    inner_mod = types.ModuleType("onnx2tf.onnx2tf")

    cf_mod.download_test_image_data = _forbidden_download  # type: ignore[attr-defined]
    inner_mod.download_test_image_data = _forbidden_download  # type: ignore[attr-defined]
    root_mod.download_test_image_data = _forbidden_download  # type: ignore[attr-defined]

    def _fake_convert(**kwargs: Any) -> None:
        recorded["convert_kwargs"] = dict(kwargs)
        recorded["cf_result_shape"] = cf_mod.download_test_image_data().shape
        recorded["inner_result_shape"] = inner_mod.download_test_image_data().shape
        recorded["cwd_npy_exists"] = (
            Path.cwd() / "calibration_image_sample_data_20x128x128x3_float32.npy"
        ).is_file()
        out_dir = Path(kwargs["output_folder_path"])
        (out_dir / "saved_model.pb").write_bytes(b"FAKE_SAVED_MODEL")

    root_mod.convert = _fake_convert  # type: ignore[attr-defined]
    utils_mod.common_functions = cf_mod  # type: ignore[attr-defined]
    root_mod.utils = utils_mod  # type: ignore[attr-defined]
    root_mod.onnx2tf = inner_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "onnx2tf", root_mod)
    monkeypatch.setitem(sys.modules, "onnx2tf.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "onnx2tf.utils.common_functions", cf_mod)
    monkeypatch.setitem(sys.modules, "onnx2tf.onnx2tf", inner_mod)
    return root_mod, recorded


def test_offline_onnx2tf_stub_blocks_download_and_restores_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """onnx2tf conversion stubs all download bindings to local data and requests SavedModel."""
    onnx2tf_mod, recorded = _install_fake_onnx2tf(monkeypatch)
    cf_mod = sys.modules["onnx2tf.utils.common_functions"]
    inner_mod = sys.modules["onnx2tf.onnx2tf"]

    onnx_path = tmp_path / "yolov8n_320.onnx"
    onnx_path.write_bytes(b"FAKE_ONNX")
    saved_model_dir = tmp_path / "saved_model_work"

    saved_path = convert_onnx_to_saved_model_offline(
        onnx2tf_mod,
        onnx_path=onnx_path,
        saved_model_dir=saved_model_dir,
        batch_size=1,
        seed=42,
    )

    assert saved_path == saved_model_dir
    assert (saved_model_dir / "saved_model.pb").is_file()
    assert (saved_model_dir / "calibration_image_sample_data_20x128x128x3_float32.npy").is_file()
    assert recorded["cf_result_shape"] == (20, 128, 128, 3)
    assert recorded["inner_result_shape"] == (20, 128, 128, 3)
    assert recorded["cwd_npy_exists"] is True

    kwargs = recorded["convert_kwargs"]
    assert kwargs["output_signaturedefs"] is True
    assert kwargs["copy_onnx_input_output_names_to_tflite"] is True
    assert kwargs["output_h5"] is False
    assert kwargs["output_keras_v3"] is False
    assert kwargs["output_integer_quantized_tflite"] is False
    assert kwargs["output_dynamic_range_quantized_tflite"] is False
    assert kwargs["non_verbose"] is True
    assert kwargs["batch_size"] == 1

    # Original unstubbed bindings restored on context exit
    with pytest.raises(AssertionError, match="network call forbidden"):
        cf_mod.download_test_image_data()
    with pytest.raises(AssertionError, match="network call forbidden"):
        inner_mod.download_test_image_data()


def test_offline_stub_restores_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stub context manager restores monkeypatched functions even if convert raises."""
    _onnx2tf_mod, _ = _install_fake_onnx2tf(monkeypatch)
    cf_mod = sys.modules["onnx2tf.utils.common_functions"]

    with pytest.raises(RuntimeError, match="boom"), offline_onnx2tf_download_stub(tmp_path, seed=7):
        assert cf_mod.download_test_image_data().dtype == np.float32
        raise RuntimeError("boom")

    with pytest.raises(AssertionError, match="network call forbidden"):
        cf_mod.download_test_image_data()


def test_convert_saved_model_to_tflite_fp32_uses_direct_converter(tmp_path: Path) -> None:
    """FP32 TFLite generation calls tf.lite.TFLiteConverter.from_saved_model directly."""
    calls: list[str] = []

    class _FakeConverter:
        def convert(self) -> bytes:
            return b"\x1c\x00\x00\x00TFL3_FP32"

    class _FakeTFLiteConverter:
        @staticmethod
        def from_saved_model(path_str: str) -> _FakeConverter:
            calls.append(path_str)
            return _FakeConverter()

    class _FakeLite:
        TFLiteConverter = _FakeTFLiteConverter

    class _FakeTf:
        lite = _FakeLite

    sm_dir = tmp_path / "saved_model"
    sm_dir.mkdir()
    result = convert_saved_model_to_tflite_fp32(_FakeTf(), sm_dir)
    assert calls == [str(sm_dir)]
    assert result.startswith(b"\x1c\x00\x00\x00TFL3")


def test_match_and_normalize_tflite_outputs_handles_order_and_transpose() -> None:
    """Outputs match by name or feature dim and normalize [B, N, C] -> [B, C, N]."""
    specs = [
        {"name": "boxes", "role": "boxes_norm", "shape": [1, 4, 2100]},
        {"name": "scores", "role": "class_scores", "shape": [1, 80, 2100]},
    ]
    # Reverse order + generic TF names + transposed layout [1, 2100, C]
    scores_transposed = np.arange(1 * 2100 * 80, dtype=np.float32).reshape(1, 2100, 80)
    boxes_transposed = np.arange(1 * 2100 * 4, dtype=np.float32).reshape(1, 2100, 4)

    matched = match_and_normalize_tflite_outputs(
        [
            ("StatefulPartitionedCall:1", scores_transposed),
            ("StatefulPartitionedCall:0", boxes_transposed),
        ],
        specs,
    )
    assert matched["boxes"][1].shape == (1, 4, 2100)
    assert matched["scores"][1].shape == (1, 80, 2100)
    assert np.allclose(matched["boxes"][1], np.transpose(boxes_transposed, (0, 2, 1)))
    assert np.allclose(matched["scores"][1], np.transpose(scores_transposed, (0, 2, 1)))

    # Name-based match takes precedence
    matched_named = match_and_normalize_tflite_outputs(
        [
            ("Identity_scores:0", np.zeros((1, 80, 2100), dtype=np.float32)),
            ("Identity_boxes:0", np.ones((1, 4, 2100), dtype=np.float32)),
        ],
        specs,
    )
    assert matched_named["boxes"][0] == "Identity_boxes:0"
    assert matched_named["scores"][0] == "Identity_scores:0"

    with pytest.raises(ValueError, match="Unable to match"):
        match_and_normalize_tflite_outputs([("only_one", np.zeros((1, 4, 2100)))], specs)


def test_extract_converter_error_details_parses_op_name_and_bounds_log(tmp_path: Path) -> None:
    """Converter failure formatter extracts op_name_if_known and keeps log_excerpt bounded."""
    log_path = tmp_path / "stage.log"
    long_prefix = "\n".join(f"info line {i}: " + ("x" * 180) for i in range(60))
    log_path.write_text(
        long_prefix
        + "\nTraceback (most recent call last):\n"
        + '  File "/tmp/conv.py", line 42, in run\n'
        + "    converter.convert()\n"
        + "onnx2tf: ERROR node=/detect/HardSwish op_type=HardSwish failed conversion\n",
        encoding="utf-8",
    )

    err = extract_converter_error_details(
        RuntimeError("Quantization not yet supported for op: 'HardSwish'"),
        stage="onnx_to_tflite_fp32",
        log_path=log_path,
    )
    assert err["op_name_if_known"] == "HardSwish"
    assert len(err["log_excerpt"].encode("utf-8")) <= 4096
    assert "Traceback (most recent call last)" not in err["log_excerpt"]
    assert "onnx2tf" in err["remediation"].lower() or "opset" in err["remediation"].lower()


def test_convert_onnx_to_saved_model_catches_system_exit_and_extracts_onnx_op_name(
    tmp_path: Path,
) -> None:
    """onnx2tf sys.exit(1) raises RuntimeError and extracts onnx_op_name cleanly."""
    log_path = tmp_path / "stage.log"
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    saved_model_dir = tmp_path / "saved_model"

    class _ExitingOnnx2TF:
        @staticmethod
        def convert(**kwargs: Any) -> None:
            _ = kwargs
            log_path.write_text(
                "ERROR: onnx_op_name: wa/raw_model/model.22/Expand\n",
                encoding="utf-8",
            )
            raise SystemExit(1)

    with pytest.raises(RuntimeError, match="exited with status 1") as exc_info:
        convert_onnx_to_saved_model_offline(
            _ExitingOnnx2TF(),
            onnx_path=onnx_path,
            saved_model_dir=saved_model_dir,
        )

    err = extract_converter_error_details(
        exc_info.value,
        stage="onnx_to_tflite_fp32",
        log_path=log_path,
    )
    assert err["op_name_if_known"] == "wa/raw_model/model.22/Expand"
    assert "Expand" in err["remediation"]
