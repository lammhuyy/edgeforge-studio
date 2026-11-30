"""Unit tests for operator extraction, bounded log excerpts, and StructuredError models."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import ValidationError

from edgeforge_core.errors import (
    ConvertCliEnvelope,
    build_stage_failure_error,
    extract_op_name,
    truncate_log_excerpt,
)
from edgeforge_core.preprocess import save_npy_float32
from edgeforge_core.provenance import PACKAGE_ROOT, ParityReport
from edgeforge_core.stages.runner import StageWorkerRequest
from edgeforge_core.workers.tf_convert_worker import _run_tf_convert
from edgeforge_core.zoo import entrypoints as zoo_entrypoints
from edgeforge_core.zoo.entrypoints import validate_and_filter_mobilenetv2_state_dict


@pytest.mark.parametrize(
    ("raw_log", "expected_op"),
    [
        ("onnx2tf: ERROR node=/act/HardSwish op_type=HardSwish failed", "HardSwish"),
        ("RuntimeError: Unsupported ONNX operator: GatherElements", "GatherElements"),
        ("Exporting the operator AtenCustomOp to ONNX opset 17 is not supported", "AtenCustomOp"),
        (
            "profile.py: op[14] builtin=RESIZE_NEAREST_NEIGHBOR version=3 -> UNSUPPORTED",
            "RESIZE_NEAREST_NEIGHBOR",
        ),
        ("TFLITE_CUSTOM_OP=CustomFoo unsupported", "CustomFoo"),
        ("Generic converter exit code 1 with no operator name", None),
    ],
)
def test_extract_op_name(raw_log: str, expected_op: str | None) -> None:
    """Operator extractor detects op names across converter log formats or returns None."""
    assert extract_op_name(raw_log) == expected_op


def test_truncate_log_excerpt_strips_raw_tracebacks_and_bounds_size() -> None:
    """truncate_log_excerpt strips raw Python traceback frames and enforces line/byte bounds."""
    raw = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/worker.py", line 42, in main\n'
        "    convert_model()\n"
        "    ^^^^^^^^^^^^^^^\n"
        "RuntimeError: Unsupported operator: NonMaxSuppression\n"
    )
    excerpt = truncate_log_excerpt(raw)
    assert "Traceback (most recent call last):" not in excerpt
    assert 'File "/tmp/worker.py"' not in excerpt
    assert "NonMaxSuppression" in excerpt

    long_lines = "\n".join(f"line_{i:03d}: " + ("x" * 120) for i in range(80))
    bounded = truncate_log_excerpt(long_lines, max_lines=40, max_bytes=4096)
    assert len(bounded.encode("utf-8")) <= 4096
    assert len(bounded.splitlines()) <= 40


def test_build_stage_failure_error_and_envelope_validation() -> None:
    """StructuredError and ConvertCliEnvelope enforce contract consistency."""
    err = build_stage_failure_error(
        stage="onnx_to_tflite_fp32",
        message="Conversion failed",
        raw_log="op_type=GridSample unsupported",
    )
    assert err.op_name_if_known == "GridSample"
    assert err.remediation

    with pytest.raises(ValidationError):
        ConvertCliEnvelope(ok=True, data=None, error=err)

    with pytest.raises(ValidationError):
        ConvertCliEnvelope(ok=False, data=None, error=None)


def test_parity_report_validators_reject_invalid_metrics_and_indices() -> None:
    """ParityReport rejects non-finite numbers, invalid sample indices, and passed mismatches."""
    with pytest.raises(ValidationError):
        ParityReport(
            boundary="source_vs_onnx",
            seed=42,
            layout_compared="LOGITS",
            max_abs_diff=math.nan,
            mean_abs_diff=0.0,
            threshold_atol=1e-4,
            all_finite=False,
            passed=False,
            failing_sample_indices=[0],
        )

    with pytest.raises(ValidationError):
        ParityReport(
            boundary="source_vs_onnx",
            seed=42,
            layout_compared="LOGITS",
            max_abs_diff=0.1,
            mean_abs_diff=0.01,
            threshold_atol=1e-4,
            all_finite=True,
            passed=False,
            failing_sample_indices=[16],
        )

    with pytest.raises(ValidationError):
        ParityReport(
            boundary="source_vs_onnx",
            seed=42,
            layout_compared="LOGITS",
            max_abs_diff=0.0,
            mean_abs_diff=0.0,
            threshold_atol=1e-4,
            all_finite=True,
            passed=False,
            failing_sample_indices=[],
        )


def test_mobilenetv2_entrypoint_symbol_and_shape_validation() -> None:
    """mobilenetv2_035_96 entrypoint matches YAML and validates checkpoint architecture."""
    manifest_raw = yaml.safe_load(
        (PACKAGE_ROOT / "zoo" / "models" / "mobilenetv2_035_96.yaml").read_text(encoding="utf-8")
    )
    symbol = manifest_raw["source"]["entrypoint"].split(":")[-1]
    assert hasattr(zoo_entrypoints, symbol)

    model_shapes = {
        "features.0.0.weight": (16, 3, 3, 3),
        "classifier.1.weight": (10, 1280),
        "classifier.1.bias": (10,),
    }
    state_shapes_diff_head = {
        "features.0.0.weight": (16, 3, 3, 3),
        "classifier.1.weight": (1000, 1280),
        "classifier.1.bias": (1000,),
    }
    matched, skipped = validate_and_filter_mobilenetv2_state_dict(
        model_shapes, state_shapes_diff_head
    )
    assert matched == ["features.0.0.weight"]
    assert skipped == ["classifier.1.weight", "classifier.1.bias"]

    incompatible_backbone = {
        "features.0.0.weight": (32, 3, 3, 3),
        "classifier.1.weight": (1000, 1280),
    }
    with pytest.raises(ValueError, match="width_mult=0.35"):
        validate_and_filter_mobilenetv2_state_dict(model_shapes, incompatible_backbone)


def test_tf_convert_real_stack_failure_branches_and_stdout_isolation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """_run_tf_convert redirects noisy stdout and enforces broken-op/NaN/parity failures."""

    class _FakeTensor:
        def __init__(self, shape: list[int], data: NDArray[np.float32]) -> None:
            self.shape = shape
            self._data = data

    class _FakeInterpreter:
        def __init__(self, model_path: str) -> None:
            _ = model_path
            self._batch = 1

        def get_input_details(self) -> list[dict[str, Any]]:
            return [{"index": 0}]

        def get_output_details(self) -> list[dict[str, Any]]:
            return [{"index": 1}]

        def allocate_tensors(self) -> None:
            return None

        def set_tensor(self, idx: int, arr: NDArray[np.float32]) -> None:
            _ = idx
            self._batch = int(arr.shape[0])

        def invoke(self) -> None:
            return None

        def get_tensor(self, idx: int) -> NDArray[np.float32]:
            _ = idx
            return np.ones((self._batch, 4), dtype=np.float32) * 0.5

    class _FakeConverterInstance:
        def __init__(self, saved_model_dir: str) -> None:
            self._saved_model_dir = Path(saved_model_dir)

        def convert(self) -> bytes:
            return (self._saved_model_dir / "model_float32.tflite").read_bytes()

    class _FakeTFLiteConverter:
        @staticmethod
        def from_saved_model(saved_model_dir: str) -> _FakeConverterInstance:
            return _FakeConverterInstance(saved_model_dir)

    class _FakeTFLiteModule:
        Interpreter = _FakeInterpreter
        TFLiteConverter = _FakeTFLiteConverter

    class _FakeTF:
        __version__ = "2.18.0-stub"
        lite = _FakeTFLiteModule
        random = type("_FakeTFRandom", (), {"set_seed": staticmethod(lambda s: None)})

    class _FakeOnnx2TF:
        __version__ = "1.26.3-stub"

        @staticmethod
        def convert(
            *,
            input_onnx_file_path: str,
            output_folder_path: str,
            batch_size: int | None = None,
            non_verbose: bool = True,
            **kwargs: Any,
        ) -> None:
            _ = (input_onnx_file_path, batch_size, non_verbose, kwargs)
            print("NOISY_ONNX2TF_BANNER")
            out_file = Path(output_folder_path) / "model_float32.tflite"
            out_file.write_bytes(b"\x1c\x00\x00\x00TFL3stub")

    class _FakeSession:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            _ = (path, providers)

        def get_inputs(self) -> list[Any]:
            return [_FakeTensor([1, 3, 4, 4], np.zeros((1,), dtype=np.float32))]

        def get_outputs(self) -> list[Any]:
            return [_SessionInput()]

        def run(
            self, output_names: Any, feed: dict[str, NDArray[np.float32]]
        ) -> list[NDArray[np.float32]]:
            _ = output_names
            batch = int(next(iter(feed.values())).shape[0])
            return [np.ones((batch, 4), dtype=np.float32) * 0.5]

    class _SessionInput:
        name = "input"

    class _FixedSession(_FakeSession):
        def get_inputs(self) -> list[Any]:
            return [_SessionInput()]

    class _FakeORT:
        __version__ = "1.19.2-stub"
        InferenceSession = _FixedSession
        name = "input"

    samples_path = tmp_path / "samples.npy"
    save_npy_float32(samples_path, (16, 4, 4, 3), [0.1] * (16 * 4 * 4 * 3))
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_bytes(b"REAL_ONNX_PROTO")

    def _make_req(entrypoint: str, tag: str) -> StageWorkerRequest:
        return StageWorkerRequest(
            stage="onnx_to_tflite_fp32",
            model_id="tiny_cnn_nhwc_test",
            run_id="run_stub_001",
            seed=42,
            entrypoint=entrypoint,
            weights_path=str(tmp_path / "w.json"),
            input_shape_nhwc=[1, 4, 4, 3],
            input_dtype="float32",
            layout_source="NCHW",
            opset=17,
            parity_atol=1e-4,
            input_artifact_path=str(onnx_path),
            parity_samples_npy_path=str(samples_path),
            reference_outputs_npy_path=str(tmp_path / f"{tag}_ref.npy"),
            output_artifact_path=str(tmp_path / f"{tag}_out.tflite.tmp"),
            parity_report_path=str(tmp_path / f"{tag}_parity.json.tmp"),
            log_file_path=str(tmp_path / f"{tag}.log"),
        )

    stack = (_FakeTF(), _FakeOnnx2TF(), _FakeORT())

    # 1. Clean run redirects noisy stdout to stage.log and emits pure JSON-lines on stdout
    ok_req = _make_req("edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test", "ok")
    assert _run_tf_convert(ok_req, stack, Path(ok_req.log_file_path)) == 0
    out_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(out_lines) >= 2
    for raw_line in out_lines:
        parsed = json.loads(raw_line)
        assert parsed["stage"] == "onnx_to_tflite_fp32"
    assert "NOISY_ONNX2TF_BANNER" not in "\n".join(out_lines)
    assert "NOISY_ONNX2TF_BANNER" in Path(ok_req.log_file_path).read_text(encoding="utf-8")

    # 2. broken_tflite_op_test fails with HardSwish error even on real TF stack
    op_req = _make_req("edgeforge_core.zoo.entrypoints:broken_tflite_op_test", "op")
    assert _run_tf_convert(op_req, stack, Path(op_req.log_file_path)) == 1
    op_evt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert op_evt["event"] == "error"
    assert op_evt["payload"]["op_name_if_known"] == "HardSwish"

    # 3. broken_nan_output_test fails with all_finite=False
    nan_req = _make_req("edgeforge_core.zoo.entrypoints:broken_nan_output_test", "nan")
    assert _run_tf_convert(nan_req, stack, Path(nan_req.log_file_path)) == 1
    nan_evt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "all_finite=False" in nan_evt["payload"]["message"]

    # 4. broken_parity_mismatch_test fails with parity threshold error
    par_req = _make_req("edgeforge_core.zoo.entrypoints:broken_parity_mismatch_test", "par")
    assert _run_tf_convert(par_req, stack, Path(par_req.log_file_path)) == 1
    par_evt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert "parity failed" in par_evt["payload"]["message"]
