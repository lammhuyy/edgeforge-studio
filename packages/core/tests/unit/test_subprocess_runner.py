"""Unit tests for subprocess runner shell=False enforcement and JSON-lines error handling."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.stages.runner import StageWorkerRequest, run_stage_worker


def _sample_request(tmp_path: Path) -> StageWorkerRequest:
    return StageWorkerRequest(
        stage="source_to_onnx",
        model_id="tiny_cnn_nhwc_test",
        run_id="run_test_001",
        seed=42,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=str(tmp_path / "weights.json"),
        input_shape_nhwc=[1, 16, 16, 3],
        input_dtype="float32",
        layout_source="NCHW",
        opset=17,
        parity_atol=1e-4,
        parity_samples_npy_path=str(tmp_path / "samples.npy"),
        reference_outputs_npy_path=str(tmp_path / "ref.npy"),
        output_artifact_path=str(tmp_path / "out.onnx.tmp"),
        parity_report_path=str(tmp_path / "parity.json.tmp"),
        log_file_path=str(tmp_path / "stage.log"),
    )


def test_runner_invokes_subprocess_with_shell_false_arg_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_stage_worker always calls subprocess.run with an argument list and shell=False."""
    req = _sample_request(tmp_path)
    recorded: dict[str, Any] = {}

    def _fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded["cmd"] = cmd
        recorded["shell"] = kwargs.get("shell")
        line = (
            '{"event":"result","stage":"source_to_onnx","timestamp_utc":"2026-11-21T00:00:00Z",'
            '"payload":{"tool_versions":{"onnx":"1.17.0"}}}\n'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=line, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    event = run_stage_worker(req, tmp_path / "req.json", python_executable=sys.executable)
    assert isinstance(recorded["cmd"], list)
    assert recorded["shell"] is False
    assert event.event == "result"


def test_runner_handles_crash_and_cleans_temp_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-zero worker crash with raw stderr traceback yields actionable error and removes tmp outputs."""
    req = _sample_request(tmp_path)
    Path(req.output_artifact_path).write_bytes(b"partial-onnx")
    Path(req.parity_report_path).write_text("partial", encoding="utf-8")

    def _crashing_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        stderr = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/fake.py", line 10, in <module>\n'
            "    export()\n"
            "RuntimeError: Unsupported operator: CustomCrashOp\n"
        )
        return subprocess.CompletedProcess(cmd, 134, stdout="", stderr=stderr)

    monkeypatch.setattr(subprocess, "run", _crashing_run)
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        run_stage_worker(req, tmp_path / "req.json", python_executable=sys.executable)

    err = exc_info.value.structured_error
    assert err.stage == "source_to_onnx"
    assert err.op_name_if_known == "CustomCrashOp"
    assert "Traceback (most recent call last):" not in err.log_excerpt
    assert not Path(req.output_artifact_path).exists()
    assert not Path(req.parity_report_path).exists()


def test_runner_handles_missing_executable(tmp_path: Path) -> None:
    """Missing worker Python executable raises clean EdgeForgeConvertError."""
    req = _sample_request(tmp_path)
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        run_stage_worker(
            req,
            tmp_path / "req.json",
            python_executable=str(tmp_path / "does_not_exist_python"),
        )
    assert exc_info.value.structured_error.stage == "source_to_onnx"
