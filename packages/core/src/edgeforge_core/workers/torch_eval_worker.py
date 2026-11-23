"""Subprocess worker evaluating the source-framework PyTorch FP32 baseline in torch-export."""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.preprocess import load_npy_float32, transpose_nhwc_to_nchw
from edgeforge_core.provenance import utc_now_iso
from edgeforge_core.stages.runner import TorchEvalWorkerRequest, WorkerJsonLineEvent
from edgeforge_core.workers import redirect_framework_io, seed_worker_rngs
from edgeforge_core.zoo.entrypoints import (
    TEST_FIXTURE_EVAL_ENTRYPOINTS,
    PyTorchEntrypointError,
    ensure_pytorch_entrypoint_enabled,
    eval_tiny_cnn_nchw,
    load_tiny_cnn_weights,
    resolve_pytorch_entrypoint,
)


def _emit(
    event: Literal["log", "progress", "result", "error"],
    payload: dict[str, Any] | None = None,
) -> None:
    msg = WorkerJsonLineEvent(
        event=event,
        stage="evaluate_source_fp32",
        timestamp_utc=utc_now_iso(),
        payload=payload or {},
    )
    sys.stdout.write(msg.model_dump_json() + "\n")
    sys.stdout.flush()


def _append_log(log_path: Path, line: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip() + "\n")


def _save_npy_atomic(path: Path, arr: NDArray[np.float32]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.save(fh, np.asarray(arr, dtype=np.float32), allow_pickle=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _try_import_torch() -> tuple[Any, Any | None] | None:
    try:
        import torch
    except ImportError:
        return None
    try:
        import torchvision
    except ImportError:
        torchvision = None
    return torch, torchvision


def _run_fixture_eval(req: TorchEvalWorkerRequest, log_path: Path) -> int:
    seed_worker_rngs(req.seed)
    t0 = time.monotonic()
    weights = load_tiny_cnn_weights(Path(req.weights_path))
    sample_shape_nhwc, flat_nhwc = load_npy_float32(Path(req.samples_npy_path))
    n, h, w, c = sample_shape_nhwc
    if req.layout_source == "NCHW":
        batch_shape_src, flat_src = transpose_nhwc_to_nchw((n, h, w, c), flat_nhwc)
    else:
        batch_shape_src, flat_src = (n, h, w, c), flat_nhwc

    _emit("progress", {"message": f"Evaluating fixture source FP32 baseline across {n} samples"})
    out_shape, flat_logits = eval_tiny_cnn_nchw(batch_shape_src, flat_src, weights)
    logits_arr = np.asarray(flat_logits, dtype=np.float32).reshape(out_shape)
    _save_npy_atomic(Path(req.output_logits_npy_path), logits_arr)
    wall_sec = round(max(0.0, time.monotonic() - t0), 4)

    _append_log(
        log_path,
        f"evaluate_source_fp32 fixture completed: samples={n} device=cpu wall={wall_sec}s",
    )
    _emit(
        "result",
        {
            "source_execution_device": "cpu",
            "eval_wall_time_sec": wall_sec,
            "num_samples": n,
            "output_logits_npy_path": req.output_logits_npy_path,
            "tool_versions": {
                "python": platform.python_version(),
                "torch": "2.4.1-fixture",
            },
        },
    )
    return 0


def _run_torch_eval(
    req: TorchEvalWorkerRequest,
    torch_mod: Any,
    tv_mod: Any | None,
    log_path: Path,
) -> int:
    seed_worker_rngs(req.seed, torch_mod=torch_mod)
    try:
        builder = resolve_pytorch_entrypoint(req.entrypoint, purpose="eval")
    except PyTorchEntrypointError as exc:
        msg = str(exc)
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": exc.remediation,
            },
        )
        return 1

    force_cpu = os.environ.get("EDGEFORGE_FORCE_SOURCE_CPU", "") == "1"
    use_cuda = (not force_cpu) and bool(torch_mod.cuda.is_available())
    device_name: Literal["cuda", "cpu"] = "cuda" if use_cuda else "cpu"
    device = torch_mod.device(device_name)

    samples_nhwc = np.load(req.samples_npy_path, allow_pickle=False).astype(np.float32)
    if req.layout_source == "NCHW":
        samples_src = np.ascontiguousarray(np.transpose(samples_nhwc, (0, 3, 1, 2)))
    else:
        samples_src = np.ascontiguousarray(samples_nhwc)
    num_samples = int(samples_src.shape[0])

    _emit(
        "progress",
        {
            "message": (
                f"Evaluating source PyTorch FP32 baseline on {device_name} "
                f"across {num_samples} samples"
            )
        },
    )
    t0 = time.monotonic()
    with redirect_framework_io(log_path):
        model = builder(Path(req.weights_path), req.num_classes)
        model.eval()
        model.to(device)

        batch_outputs: list[NDArray[np.float32]] = []
        with torch_mod.no_grad():
            for start in range(0, num_samples, req.batch_size):
                end = min(start + req.batch_size, num_samples)
                batch_tensor = torch_mod.from_numpy(samples_src[start:end]).to(device)
                out_tensor = model(batch_tensor)
                batch_outputs.append(out_tensor.detach().cpu().numpy().astype(np.float32))
        logits_arr = np.concatenate(batch_outputs, axis=0).astype(np.float32)

    _save_npy_atomic(Path(req.output_logits_npy_path), logits_arr)
    wall_sec = round(max(0.0, time.monotonic() - t0), 4)

    tool_versions: dict[str, str] = {
        "python": platform.python_version(),
        "torch": str(torch_mod.__version__),
    }
    if tv_mod is not None:
        tool_versions["torchvision"] = str(tv_mod.__version__)

    _append_log(
        log_path,
        f"evaluate_source_fp32 completed: samples={num_samples} device={device_name} "
        f"wall={wall_sec}s",
    )
    _emit(
        "result",
        {
            "source_execution_device": device_name,
            "eval_wall_time_sec": wall_sec,
            "num_samples": num_samples,
            "output_logits_npy_path": req.output_logits_npy_path,
            "tool_versions": tool_versions,
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EdgeForge torch-export evaluation worker")
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args(argv)
    req = TorchEvalWorkerRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    log_path = Path(req.log_file_path)
    try:
        with redirect_framework_io(log_path):
            loaded = _try_import_torch()
        entrypoint_name = req.entrypoint.split(":")[-1]
        if loaded is not None:
            torch_mod, tv_mod = loaded
            return _run_torch_eval(req, torch_mod, tv_mod, log_path)
        try:
            ensure_pytorch_entrypoint_enabled(req.entrypoint)
        except PyTorchEntrypointError as exc:
            msg = str(exc)
            _append_log(log_path, msg)
            _emit(
                "error",
                {
                    "op_name_if_known": None,
                    "message": msg,
                    "log_excerpt": msg,
                    "remediation": exc.remediation,
                },
            )
            return 1
        if entrypoint_name in TEST_FIXTURE_EVAL_ENTRYPOINTS:
            return _run_fixture_eval(req, log_path)
        msg = (
            f"torch-export dependencies (torch, torchvision) are not installed "
            f"to evaluate source FP32 baseline for {req.entrypoint!r}."
        )
        _append_log(log_path, msg)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": msg,
                "log_excerpt": msg,
                "remediation": (
                    "Provision the torch-export venv matching toolchain.lock and "
                    "set EDGEFORGE_TORCH_EXPORT_PYTHON."
                ),
            },
        )
        return 1
    except Exception as exc:  # noqa: BLE001 - structured JSON error, never raw traceback
        err_text = f"{type(exc).__name__}: {exc}"
        _append_log(log_path, err_text)
        _emit(
            "error",
            {
                "op_name_if_known": None,
                "message": f"Source FP32 evaluation failed: {err_text}",
                "log_excerpt": err_text,
                "remediation": (
                    "Inspect evaluate stage.log and verify source model weights and "
                    "torch-export environment."
                ),
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
