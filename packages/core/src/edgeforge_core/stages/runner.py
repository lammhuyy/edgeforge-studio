"""Subprocess stage worker runner communicating via files and JSON-lines on stdout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from edgeforge_core.errors import (
    EdgeForgeConvertError,
    ErrorStage,
    build_stage_failure_error,
)
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    IoType,
    LeakPolicy,
    QuantizeMode,
    QuantizeStageName,
)
from edgeforge_core.store import ArtifactStore, atomic_write_json, atomic_write_text

ConvertWorkerStageName = Literal["source_to_onnx", "onnx_to_tflite_fp32"]
WorkerStageName = Literal[
    "source_to_onnx",
    "onnx_to_tflite_fp32",
    "quantize_fp16",
    "quantize_int8_dynamic",
    "quantize_int8_full",
    "quantize_int8_full_floatio",
    "evaluate_source_fp32",
]

_WORKER_MODULES: dict[WorkerStageName, str] = {
    "source_to_onnx": "edgeforge_core.workers.torch_export_worker",
    "onnx_to_tflite_fp32": "edgeforge_core.workers.tf_convert_worker",
    "quantize_fp16": "edgeforge_core.workers.tf_quantize_worker",
    "quantize_int8_dynamic": "edgeforge_core.workers.tf_quantize_worker",
    "quantize_int8_full": "edgeforge_core.workers.tf_quantize_worker",
    "quantize_int8_full_floatio": "edgeforge_core.workers.tf_quantize_worker",
    "evaluate_source_fp32": "edgeforge_core.workers.torch_eval_worker",
}

_ENV_VAR_OVERRIDES: dict[WorkerStageName, str] = {
    "source_to_onnx": "EDGEFORGE_TORCH_EXPORT_PYTHON",
    "onnx_to_tflite_fp32": "EDGEFORGE_TF_CONVERT_PYTHON",
    "quantize_fp16": "EDGEFORGE_TF_CONVERT_PYTHON",
    "quantize_int8_dynamic": "EDGEFORGE_TF_CONVERT_PYTHON",
    "quantize_int8_full": "EDGEFORGE_TF_CONVERT_PYTHON",
    "quantize_int8_full_floatio": "EDGEFORGE_TF_CONVERT_PYTHON",
    "evaluate_source_fp32": "EDGEFORGE_TORCH_EXPORT_PYTHON",
}

_VENV_DIRS: dict[WorkerStageName, str] = {
    "source_to_onnx": "torch-export",
    "onnx_to_tflite_fp32": "tf-convert",
    "quantize_fp16": "tf-convert",
    "quantize_int8_dynamic": "tf-convert",
    "quantize_int8_full": "tf-convert",
    "quantize_int8_full_floatio": "tf-convert",
    "evaluate_source_fp32": "torch-export",
}

_ERROR_STAGE_MAP: dict[WorkerStageName, ErrorStage] = {
    "source_to_onnx": "source_to_onnx",
    "onnx_to_tflite_fp32": "onnx_to_tflite_fp32",
    "quantize_fp16": "quantize_fp16",
    "quantize_int8_dynamic": "quantize_int8_dynamic",
    "quantize_int8_full": "quantize_int8_full",
    "quantize_int8_full_floatio": "quantize_int8_full_floatio",
    "evaluate_source_fp32": "evaluate",
}


class StageWorkerRequest(BaseModel):
    """JSON request file passed to an isolated conversion stage subprocess worker."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    stage: ConvertWorkerStageName
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    seed: int = Field(ge=0)
    entrypoint: str = Field(min_length=1)
    weights_path: str = Field(min_length=1)
    input_shape_nhwc: list[int] = Field(min_length=4, max_length=4)
    input_dtype: Literal["float32", "uint8", "int8"]
    layout_source: Literal["NHWC", "NCHW", "NCW"]
    num_classes: int = Field(default=10, ge=1)
    opset: int = Field(ge=11)
    parity_atol: float = Field(gt=0.0)
    input_artifact_path: str | None = None
    parity_samples_npy_path: str = Field(min_length=1)
    reference_outputs_npy_path: str = Field(min_length=1)
    reference_outputs_npz_path: str | None = None
    output_names: list[str] | None = None
    output_specs: list[dict[str, Any]] | None = None
    output_artifact_path: str = Field(min_length=1)
    parity_report_path: str = Field(min_length=1)
    log_file_path: str = Field(min_length=1)


class QuantizeWorkerRequest(BaseModel):
    """JSON request file passed to the isolated tf-convert quantization subprocess worker."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    stage: QuantizeStageName
    mode: QuantizeMode
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    seed: int = Field(ge=0)
    entrypoint: str = Field(min_length=1)
    input_shape_nhwc: list[int] = Field(min_length=4, max_length=4)
    io_type: IoType
    leak_policy: LeakPolicy = "flag"
    input_onnx_path: str = Field(min_length=1)
    fp32_tflite_path: str = Field(min_length=1)
    calibration_samples_npy_path: str | None = None
    sanity_samples_npy_path: str = Field(min_length=1)
    output_artifact_path: str = Field(min_length=1)
    fp32_outputs_npy_path: str | None = None
    variant_outputs_npy_path: str | None = None
    fp32_outputs_npz_path: str | None = None
    variant_outputs_npz_path: str | None = None
    variant_quantized_outputs_npz_path: str | None = None
    output_specs: list[dict[str, Any]] | None = None
    log_file_path: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_mode_stage_and_paths(self) -> QuantizeWorkerRequest:
        expected_stage = f"quantize_{self.mode}"
        if self.stage != expected_stage:
            raise ValueError(
                f"QuantizeWorkerRequest.stage ({self.stage!r}) must equal {expected_stage!r}"
            )
        if any(dim < 1 for dim in self.input_shape_nhwc):
            raise ValueError("input_shape_nhwc dimensions must all be >= 1")
        if (
            self.mode in ("int8_full", "int8_full_floatio")
            and not self.calibration_samples_npy_path
        ):
            raise ValueError(
                f"calibration_samples_npy_path is required for full-integer mode {self.mode!r}"
            )
        has_npy_pair = bool(self.fp32_outputs_npy_path and self.variant_outputs_npy_path)
        has_npz_pair = bool(self.fp32_outputs_npz_path and self.variant_outputs_npz_path)
        if self.mode != "fp16" and not (has_npy_pair or has_npz_pair):
            raise ValueError(
                "fp32_outputs_{npy,npz}_path and variant_outputs_{npy,npz}_path are required "
                f"for INT8 mode {self.mode!r}"
            )
        return self


class TorchEvalWorkerRequest(BaseModel):
    """JSON request file passed to the isolated torch-export FP32 evaluation worker."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    schema_version: str = Field(default="1.0.0", pattern=SEMVER_PATTERN)
    stage: Literal["evaluate_source_fp32"] = "evaluate_source_fp32"
    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    seed: int = Field(ge=0)
    entrypoint: str = Field(min_length=1)
    weights_path: str = Field(min_length=1)
    input_shape_nhwc: list[int] = Field(min_length=4, max_length=4)
    layout_source: Literal["NHWC", "NCHW", "NCW"]
    num_classes: int = Field(ge=1)
    samples_npy_path: str = Field(min_length=1)
    output_logits_npy_path: str = Field(min_length=1)
    output_tensors_npz_path: str | None = None
    output_specs: list[dict[str, Any]] | None = None
    batch_size: int = Field(default=32, ge=1)
    log_file_path: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_positive_shape(self) -> TorchEvalWorkerRequest:
        if any(dim < 1 for dim in self.input_shape_nhwc):
            raise ValueError("input_shape_nhwc dimensions must all be >= 1")
        return self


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


_ALLOWED_AMBIENT_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "VIRTUAL_ENV",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "EDGEFORGE_FORCE_SOURCE_CPU",
    "EDGEFORGE_DEV_MODELS",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "XDG_CACHE_HOME",
    "TORCH_HOME",
    "HF_HOME",
)


def _build_worker_env(seed: int) -> dict[str, str]:
    """Construct a controlled deterministic environment for stage worker subprocesses."""
    env: dict[str, str] = {}
    for key in _ALLOWED_AMBIENT_ENV_KEYS:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    src_dir = str(PACKAGE_ROOT / "src")
    existing_pp = os.environ.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": str(seed),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TF_DETERMINISTIC_OPS": "1",
            "TF_NUM_INTEROP_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "1",
            "TF_CPP_MIN_LOG_LEVEL": "2",
            "TF_ENABLE_ONEDNN_OPTS": "0",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    return env


def _execute_worker_subprocess(
    *,
    stage: WorkerStageName,
    seed: int,
    request_payload: dict[str, Any],
    request_json_path: Path,
    log_file_path: Path,
    cleanup_paths: tuple[Path, ...],
    python_executable: str | None = None,
) -> WorkerJsonLineEvent:
    """Execute an isolated stage worker via shell=False and parse JSON-lines stdout."""
    atomic_write_json(request_json_path, request_payload)

    python_exe = python_executable or resolve_worker_python(stage)
    worker_module = _WORKER_MODULES[stage]
    cmd = [
        python_exe,
        "-m",
        worker_module,
        "--request",
        str(request_json_path),
    ]

    env = _build_worker_env(seed)
    error_stage = _ERROR_STAGE_MAP[stage]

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
        ArtifactStore.cleanup_temp_files(*cleanup_paths)
        atomic_write_text(log_file_path, f"{type(exc).__name__}: {exc}\n")
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=f"Failed launching {stage} worker subprocess: {exc}",
                raw_log=str(exc),
                remediation="Verify worker Python executable path and toolchain environment.",
            )
        ) from exc

    events, non_json_lines = _parse_worker_stdout(proc.stdout)
    file_log = (
        log_file_path.read_text(encoding="utf-8", errors="replace")
        if log_file_path.is_file()
        else ""
    )
    stray_stdout = "\n".join(non_json_lines).strip()
    combined_log = "\n".join(
        part for part in (file_log.strip(), proc.stderr.strip(), stray_stdout) if part
    )
    error_event = next((e for e in reversed(events) if e.event == "error"), None)
    if (
        proc.stderr.strip()
        or stray_stdout
        or (not log_file_path.is_file() and (proc.returncode != 0 or error_event is not None))
    ):
        persisted_log = combined_log + "\n" if combined_log else "(no converter log output)\n"
        atomic_write_text(log_file_path, persisted_log)

    if error_event is not None:
        ArtifactStore.cleanup_temp_files(*cleanup_paths)
        payload = error_event.payload
        event_excerpt = str(payload.get("log_excerpt") or "").strip()
        if event_excerpt and event_excerpt not in combined_log:
            raw_excerpt = f"{combined_log}\n{event_excerpt}" if combined_log else event_excerpt
        else:
            raw_excerpt = combined_log or event_excerpt
        op_name_raw = payload.get("op_name_if_known")
        op_name = op_name_raw if isinstance(op_name_raw, str) and op_name_raw else None
        remediation = str(
            payload.get("remediation")
            or f"Inspect {stage} stage logs and resolve unsupported operator or numerical failure."
        )
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=str(payload.get("message") or f"{stage} stage failed."),
                raw_log=raw_excerpt,
                op_name_if_known=op_name,
                remediation=remediation,
            )
        )

    result_event = next((e for e in reversed(events) if e.event == "result"), None)
    if proc.returncode != 0 or result_event is None:
        ArtifactStore.cleanup_temp_files(*cleanup_paths)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=(
                    f"{stage} worker exited with status {proc.returncode} "
                    "without emitting a structured result."
                ),
                raw_log=combined_log,
                remediation=(
                    f"Inspect full worker log at {log_file_path} and verify "
                    f"{stage} dependencies in toolchain.lock."
                ),
            )
        )

    if non_json_lines:
        ArtifactStore.cleanup_temp_files(*cleanup_paths)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=f"{stage} worker emitted unstructured non-JSON output on stdout.",
                raw_log=combined_log,
                remediation=(
                    "Redirect framework stdout/stderr logs to stage.log so worker stdout "
                    "emits strictly JSON-lines."
                ),
            )
        )

    return result_event


def run_stage_worker(
    request: StageWorkerRequest,
    request_json_path: Path,
    *,
    python_executable: str | None = None,
) -> WorkerJsonLineEvent:
    """Execute a conversion worker subprocess via shell=False and parse JSON-lines stdout."""
    cleanup_paths = [Path(request.output_artifact_path), Path(request.parity_report_path)]
    if request.reference_outputs_npz_path:
        cleanup_paths.append(Path(request.reference_outputs_npz_path))
    return _execute_worker_subprocess(
        stage=request.stage,
        seed=request.seed,
        request_payload=request.model_dump(mode="json"),
        request_json_path=request_json_path,
        log_file_path=Path(request.log_file_path),
        cleanup_paths=tuple(cleanup_paths),
        python_executable=python_executable,
    )


def run_quantize_worker(
    request: QuantizeWorkerRequest,
    request_json_path: Path,
    *,
    python_executable: str | None = None,
) -> WorkerJsonLineEvent:
    """Execute a quantization worker subprocess via shell=False and parse JSON-lines stdout."""
    cleanup: list[Path] = [Path(request.output_artifact_path)]
    for opt_path in (
        request.variant_outputs_npy_path,
        request.variant_outputs_npz_path,
        request.variant_quantized_outputs_npz_path,
    ):
        if opt_path:
            cleanup.append(Path(opt_path))
    return _execute_worker_subprocess(
        stage=request.stage,
        seed=request.seed,
        request_payload=request.model_dump(mode="json"),
        request_json_path=request_json_path,
        log_file_path=Path(request.log_file_path),
        cleanup_paths=tuple(cleanup),
        python_executable=python_executable,
    )


def run_torch_eval_worker(
    request: TorchEvalWorkerRequest,
    request_json_path: Path,
    *,
    python_executable: str | None = None,
) -> WorkerJsonLineEvent:
    """Execute source-framework FP32 evaluation worker via shell=False in torch-export venv."""
    cleanup: list[Path] = [Path(request.output_logits_npy_path)]
    if request.output_tensors_npz_path:
        cleanup.append(Path(request.output_tensors_npz_path))
    return _execute_worker_subprocess(
        stage=request.stage,
        seed=request.seed,
        request_payload=request.model_dump(mode="json"),
        request_json_path=request_json_path,
        log_file_path=Path(request.log_file_path),
        cleanup_paths=tuple(cleanup),
        python_executable=python_executable,
    )
