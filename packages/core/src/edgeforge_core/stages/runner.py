"""Subprocess stage worker runner communicating via files and JSON-lines on stdout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from edgeforge_core.errors import (
    EdgeForgeConvertError,
    build_stage_failure_error,
)
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
)
from edgeforge_core.store import ArtifactStore, atomic_write_json

WorkerStageName = Literal["source_to_onnx", "onnx_to_tflite_fp32"]

_WORKER_MODULES: dict[WorkerStageName, str] = {
    "source_to_onnx": "edgeforge_core.workers.torch_export_worker",
    "onnx_to_tflite_fp32": "edgeforge_core.workers.tf_convert_worker",
}

_ENV_VAR_OVERRIDES: dict[WorkerStageName, str] = {
    "source_to_onnx": "EDGEFORGE_TORCH_EXPORT_PYTHON",
    "onnx_to_tflite_fp32": "EDGEFORGE_TF_CONVERT_PYTHON",
}

_VENV_DIRS: dict[WorkerStageName, str] = {
    "source_to_onnx": "torch-export",
    "onnx_to_tflite_fp32": "tf-convert",
}


class StageWorkerRequest(BaseModel):
    """JSON request file passed to an isolated conversion stage subprocess worker."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    stage: WorkerStageName
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    seed: int = Field(ge=0)
    entrypoint: str = Field(min_length=1)
    weights_path: str = Field(min_length=1)
    input_shape_nhwc: list[int] = Field(min_length=4, max_length=4)
    input_dtype: Literal["float32", "uint8", "int8"]
    layout_source: Literal["NHWC", "NCHW", "NCW"]
    opset: int = Field(ge=11)
    parity_atol: float = Field(gt=0.0)
    input_artifact_path: str | None = None
    parity_samples_npy_path: str = Field(min_length=1)
    reference_outputs_npy_path: str = Field(min_length=1)
    output_artifact_path: str = Field(min_length=1)
    parity_report_path: str = Field(min_length=1)
    log_file_path: str = Field(min_length=1)


class WorkerJsonLineEvent(BaseModel):
    """Structured JSON-line event emitted on stdout by stage workers."""

    model_config = ConfigDict(extra="forbid")

    event: Literal["log", "progress", "result", "error"]
    stage: WorkerStageName
    timestamp_utc: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


def resolve_worker_python(stage: WorkerStageName) -> str:
    """Resolve the Python executable for an isolated stage environment."""
    override = os.environ.get(_ENV_VAR_OVERRIDES[stage])
    if override:
        return override
    venv_dir = _VENV_DIRS[stage]
    for root in (PACKAGE_ROOT, PACKAGE_ROOT.parents[1]):
        candidate = root / ".venvs" / venv_dir / "bin" / "python"
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def _parse_worker_stdout(stdout_text: str) -> tuple[list[WorkerJsonLineEvent], list[str]]:
    events: list[WorkerJsonLineEvent] = []
    non_json_lines: list[str] = []
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            events.append(WorkerJsonLineEvent.model_validate_json(line))
        except (ValidationError, ValueError):
            non_json_lines.append(line)
    return events, non_json_lines


def run_stage_worker(
    request: StageWorkerRequest,
    request_json_path: Path,
    *,
    python_executable: str | None = None,
) -> WorkerJsonLineEvent:
    """Execute a conversion worker subprocess via shell=False and parse JSON-lines stdout."""
    atomic_write_json(request_json_path, request.model_dump(mode="json"))

    python_exe = python_executable or resolve_worker_python(request.stage)
    worker_module = _WORKER_MODULES[request.stage]
    cmd = [
        python_exe,
        "-m",
        worker_module,
        "--request",
        str(request_json_path),
    ]

    src_dir = str(PACKAGE_ROOT / "src")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    try:
        proc = subprocess.run(  # noqa: S603 - explicit arg list with shell=False
            cmd,
            shell=False,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    except OSError as exc:
        ArtifactStore.cleanup_temp_files(
            Path(request.output_artifact_path),
            Path(request.parity_report_path),
        )
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=request.stage,
                message=f"Failed launching {request.stage} worker subprocess: {exc}",
                raw_log=str(exc),
                remediation="Verify worker Python executable path and toolchain environment.",
            )
        ) from exc

    events, non_json_lines = _parse_worker_stdout(proc.stdout)
    log_path = Path(request.log_file_path)
    file_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    combined_log = "\n".join(
        part for part in (file_log.strip(), proc.stderr.strip(), "\n".join(non_json_lines)) if part
    )

    error_event = next((e for e in reversed(events) if e.event == "error"), None)
    if error_event is not None:
        ArtifactStore.cleanup_temp_files(
            Path(request.output_artifact_path),
            Path(request.parity_report_path),
        )
        payload = error_event.payload
        raw_excerpt = str(payload.get("log_excerpt") or combined_log)
        op_name_raw = payload.get("op_name_if_known")
        op_name = op_name_raw if isinstance(op_name_raw, str) and op_name_raw else None
        remediation = str(
            payload.get("remediation")
            or (
                f"Inspect {request.stage} stage logs and resolve "
                "unsupported operator or parity drift."
            )
        )
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=request.stage,
                message=str(payload.get("message") or f"{request.stage} stage failed."),
                raw_log=raw_excerpt,
                op_name_if_known=op_name,
                remediation=remediation,
            )
        )

    result_event = next((e for e in reversed(events) if e.event == "result"), None)
    if proc.returncode != 0 or result_event is None:
        ArtifactStore.cleanup_temp_files(
            Path(request.output_artifact_path),
            Path(request.parity_report_path),
        )
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=request.stage,
                message=(
                    f"{request.stage} worker exited with status {proc.returncode} "
                    "without emitting a structured result."
                ),
                raw_log=combined_log,
                remediation=(
                    f"Inspect full worker log at {request.log_file_path} and verify "
                    f"{request.stage} dependencies in toolchain.lock."
                ),
            )
        )

    return result_event
