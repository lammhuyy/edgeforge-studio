"""Unit tests for subprocess runner shell=False enforcement and JSON-lines error handling."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.stages.runner import (
    StageWorkerRequest,
    TorchEvalWorkerRequest,
    run_stage_worker,
    run_torch_eval_worker,
)
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs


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
    """run_stage_worker passes explicit shell=False arg list and deterministic env allowlist."""
    monkeypatch.setenv("EDGEFORGE_UNRELATED_SECRET", "do-not-leak")
    req = _sample_request(tmp_path)
    recorded: dict[str, Any] = {}

    def _fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded["cmd"] = cmd
        recorded["shell"] = kwargs.get("shell")
        recorded["env"] = kwargs.get("env")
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
    env_passed = recorded["env"]
    assert env_passed["PYTHONHASHSEED"] == "42"
    assert env_passed["OMP_NUM_THREADS"] == "1"
    assert env_passed["OPENBLAS_NUM_THREADS"] == "1"
    assert env_passed["MKL_NUM_THREADS"] == "1"
    assert env_passed["TF_DETERMINISTIC_OPS"] == "1"
    assert "EDGEFORGE_UNRELATED_SECRET" not in env_passed


def test_runner_handles_crash_and_cleans_temp_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Worker crash persists stderr to stage.log, extracts op, and removes tmp outputs."""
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
    log_path = Path(req.log_file_path)
    assert log_path.is_file()
    assert "CustomCrashOp" in log_path.read_text(encoding="utf-8")


def test_runner_merges_stage_log_on_error_and_rejects_stdout_pollution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runner combines stage.log on worker error events and rejects stray non-JSON stdout."""
    req = _sample_request(tmp_path)
    Path(req.log_file_path).write_text("onnx2tf: node=x op_type=GridSample\n", encoding="utf-8")

    def _generic_err_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        line = (
            '{"event":"error","stage":"source_to_onnx","timestamp_utc":"2026-11-21T00:00:00Z",'
            '"payload":{"message":"Export failed","log_excerpt":"failed step"}}\n'
        )
        return subprocess.CompletedProcess(cmd, 1, stdout=line, stderr="")

    monkeypatch.setattr(subprocess, "run", _generic_err_run)
    with pytest.raises(EdgeForgeConvertError) as exc_err:
        run_stage_worker(req, tmp_path / "req.json", python_executable=sys.executable)
    assert exc_err.value.structured_error.op_name_if_known == "GridSample"
    assert "failed step" in exc_err.value.structured_error.log_excerpt

    req_polluted = _sample_request(tmp_path)
    Path(req_polluted.output_artifact_path).write_bytes(b"temp")

    def _polluted_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        line = (
            "noisy framework stdout\n"
            '{"event":"result","stage":"source_to_onnx","timestamp_utc":"2026-11-21T00:00:00Z",'
            '"payload":{"tool_versions":{"onnx":"1.17.0"}}}\n'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=line, stderr="")

    monkeypatch.setattr(subprocess, "run", _polluted_run)
    with pytest.raises(EdgeForgeConvertError) as exc_pol:
        run_stage_worker(req_polluted, tmp_path / "req2.json", python_executable=sys.executable)
    assert "non-JSON output on stdout" in exc_pol.value.structured_error.message
    assert not Path(req_polluted.output_artifact_path).exists()
    assert "noisy framework stdout" in Path(req_polluted.log_file_path).read_text(encoding="utf-8")


def test_redirect_framework_io_captures_stdout_and_stderr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """redirect_framework_io isolates Python print/stderr into stage.log cleanly."""
    log_path = tmp_path / "nested" / "stage.log"
    _ = os.linesep
    with redirect_framework_io(log_path):
        sys.stdout.write("noisy torch banner\n")
        sys.stderr.write("noisy onnx warning\n")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    logged = log_path.read_text(encoding="utf-8")
    assert "noisy torch banner" in logged
    assert "noisy onnx warning" in logged


def test_runner_handles_missing_executable(tmp_path: Path) -> None:
    """Missing worker Python executable writes stage.log and raises clean error."""
    req = _sample_request(tmp_path)
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        run_stage_worker(
            req,
            tmp_path / "req.json",
            python_executable=str(tmp_path / "does_not_exist_python"),
        )
    assert exc_info.value.structured_error.stage == "source_to_onnx"
    assert Path(req.log_file_path).is_file()


def test_run_torch_eval_worker_forwards_force_cpu_and_maps_error_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_torch_eval_worker forwards allowed env flags & maps stage->evaluate."""
    monkeypatch.setenv("EDGEFORGE_FORCE_SOURCE_CPU", "1")
    monkeypatch.setenv("EDGEFORGE_DEV_MODELS", "1")
    monkeypatch.setenv("EDGEFORGE_UNRELATED_SECRET", "do-not-leak")
    req = TorchEvalWorkerRequest(
        model_id="tiny_cnn_nhwc_test",
        run_id="run_torch_env_001",
        seed=42,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=str(tmp_path / "weights.json"),
        input_shape_nhwc=[1, 16, 16, 3],
        layout_source="NCHW",
        num_classes=4,
        samples_npy_path=str(tmp_path / "samples.npy"),
        output_logits_npy_path=str(tmp_path / "logits.npy"),
        log_file_path=str(tmp_path / "stage.log"),
    )
    recorded: dict[str, Any] = {}

    def _fake_ok_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded["cmd"] = cmd
        recorded["shell"] = kwargs.get("shell")
        recorded["env"] = kwargs.get("env")
        line = (
            '{"event":"result","stage":"evaluate_source_fp32",'
            '"timestamp_utc":"2026-11-22T00:00:00Z",'
            '"payload":{"source_execution_device":"cpu","eval_wall_time_sec":0.1}}\n'
        )
        return subprocess.CompletedProcess(cmd, 0, stdout=line, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_ok_run)
    ev = run_torch_eval_worker(req, tmp_path / "eval_req.json", python_executable=sys.executable)
    assert ev.event == "result"
    assert recorded["shell"] is False
    env_passed = recorded["env"]
    assert env_passed["EDGEFORGE_FORCE_SOURCE_CPU"] == "1"
    assert env_passed["EDGEFORGE_DEV_MODELS"] == "1"
    assert "EDGEFORGE_UNRELATED_SECRET" not in env_passed

    def _fake_err_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        line = (
            '{"event":"error","stage":"evaluate_source_fp32",'
            '"timestamp_utc":"2026-11-22T00:00:00Z",'
            '"payload":{"message":"eval worker boom","log_excerpt":"failed step"}}\n'
        )
        return subprocess.CompletedProcess(cmd, 1, stdout=line, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_err_run)
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        run_torch_eval_worker(req, tmp_path / "eval_req.json", python_executable=sys.executable)
    assert exc_info.value.structured_error.stage == "evaluate"
    assert "eval worker boom" in exc_info.value.structured_error.message


def test_seed_worker_rngs_enables_cuda_and_cudnn_determinism() -> None:
    """seed_worker_rngs configures CUDA seeding and CuDNN deterministic flags when available."""

    class _FakeCuda:
        def __init__(self) -> None:
            self.seeded_all: int | None = None

        def is_available(self) -> bool:
            return True

        def manual_seed_all(self, seed: int) -> None:
            self.seeded_all = seed

    class _FakeCudnn:
        def __init__(self) -> None:
            self.deterministic: bool = False
            self.benchmark: bool = True

    class _FakeBackends:
        def __init__(self) -> None:
            self.cudnn = _FakeCudnn()

    class _FakeTorch:
        def __init__(self) -> None:
            self.seed_val: int | None = None
            self.threads: int | None = None
            self.det_args: tuple[bool, bool] | None = None
            self.cuda = _FakeCuda()
            self.backends = _FakeBackends()

        def manual_seed(self, seed: int) -> None:
            self.seed_val = seed

        def set_num_threads(self, count: int) -> None:
            self.threads = count

        def use_deterministic_algorithms(self, mode: bool, *, warn_only: bool = False) -> None:
            self.det_args = (mode, warn_only)

    fake_torch = _FakeTorch()
    seed_worker_rngs(42, torch_mod=fake_torch)
    assert fake_torch.seed_val == 42
    assert fake_torch.cuda.seeded_all == 42
    assert fake_torch.threads == 1
    assert fake_torch.det_args == (True, True)
    assert fake_torch.backends.cudnn.deterministic is True
    assert fake_torch.backends.cudnn.benchmark is False
