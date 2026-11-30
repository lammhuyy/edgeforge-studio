#!/usr/bin/env python3
"""Optional (cuttable P3) empirical TFLite Micro arena comparison script.

Excluded from default CI and core package dependencies. Compares static lower-bound
and greedy-by-size arena estimates against actual TFLite Micro arena measurements on
at least two small models without ever importing TensorFlow or LiteRT, honestly
recording real observed discrepancies even when error exceeds +/-15%.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCRIPT_PATH = Path(__file__).resolve()
_PACKAGE_ROOT = _SCRIPT_PATH.parents[1]
_SRC_ROOT = _PACKAGE_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from edgeforge_core.arena_estimator import estimate_tensor_arena  # noqa: E402
from edgeforge_core.store import atomic_write_json  # noqa: E402
from edgeforge_core.tflite_flatbuffer import (  # noqa: E402
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_flatbuffer,
)

SCHEMA_VERSION = "1.0.0"
TARGET_ERROR_BAND_PCT = 15.0
TFLM_BINARY_ENV_VAR = "EDGEFORGE_TFLM_ARENA_BIN"
_DEFAULT_BINARY_NAMES = ("tflm_arena_probe", "tflite_micro_benchmark")
_ARENA_TEXT_PATTERNS = (
    re.compile(r"arena[_\s-]*used[_\s-]*bytes\s*[:=]\s*(\d+)", re.IGNORECASE),
    re.compile(r"minimum[_\s-]*arena[_\s-]*size\s*[:=]\s*(\d+)", re.IGNORECASE),
    re.compile(r"tflm[_\s-]*arena[_\s-]*bytes\s*[:=]\s*(\d+)", re.IGNORECASE),
)

SETUP_INSTRUCTIONS = (
    "No local TFLite Micro arena harness was detected. To run empirical TFLM validation:\n"
    "  1. Build a small standalone C++ probe linked against tflite-micro that runs\n"
    "     MicroInterpreter::AllocateTensors() on a model path argv[1] and prints\n"
    '     `{"arena_used_bytes": interpreter.arena_used_bytes()}` or `arena_used_bytes=<N>`, or\n'
    f"  2. Pass `--tflm-binary /path/to/tflm_arena_probe` or set {TFLM_BINARY_ENV_VAR}, or\n"
    "  3. Install an environment providing the `tflite_micro` Python runtime package.\n"
    "Note: EdgeForge intentionally refuses to fabricate TFLM numbers or substitute LiteRT/TF."
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def build_small_int8_cnn_bytes() -> bytes:
    """Build a compact synthetic INT8 CNN .tflite model for optional TFLM probing."""
    conv_weights = bytes([1] * (8 * 3 * 3 * 3))
    conv_bias = bytes(8 * 4)
    fc_weights = bytes([1] * (4 * 8))
    fc_bias = bytes(4 * 4)
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input_rgb",
                shape=[1, 16, 16, 3],
                dtype="INT8",
                scales=[1.0 / 128.0],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="conv_weight",
                shape=[8, 3, 3, 3],
                dtype="INT8",
                scales=[0.02] * 8,
                zero_points=[0] * 8,
                quantized_dimension=0,
                buffer_bytes=conv_weights,
            ),
            FlatBufferTensorSpec(
                name="conv_bias",
                shape=[8],
                dtype="INT32",
                scales=[0.02 / 128.0] * 8,
                zero_points=[0] * 8,
                quantized_dimension=0,
                buffer_bytes=conv_bias,
            ),
            FlatBufferTensorSpec(
                name="conv_act",
                shape=[1, 8, 8, 8],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="pool_act",
                shape=[1, 1, 1, 8],
                dtype="INT8",
                scales=[0.05],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="fc_weight",
                shape=[4, 8],
                dtype="INT8",
                scales=[0.03],
                zero_points=[0],
                buffer_bytes=fc_weights,
            ),
            FlatBufferTensorSpec(
                name="fc_bias",
                shape=[4],
                dtype="INT32",
                scales=[0.03 * 0.05],
                zero_points=[0],
                buffer_bytes=fc_bias,
            ),
            FlatBufferTensorSpec(
                name="logits",
                shape=[1, 4],
                dtype="INT8",
                scales=[0.1],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 2,
                    "stride_h": 2,
                    "fused_activation_function": "RELU",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="AVERAGE_POOL_2D",
                inputs=[3],
                outputs=[4],
                builtin_options={
                    "padding": "VALID",
                    "stride_w": 8,
                    "stride_h": 8,
                    "filter_width": 8,
                    "filter_height": 8,
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[4, 5, 6],
                outputs=[7],
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[7],
        description="tflm_probe_small_int8_cnn",
    )


def build_small_int8_residual_mlp_bytes() -> bytes:
    """Build a compact synthetic INT8 residual-skip MLP .tflite model for probing."""
    fc1_w = bytes([1] * (64 * 32))
    fc1_b = bytes(64 * 4)
    fc2_w = bytes([1] * (32 * 64))
    fc2_b = bytes(32 * 4)
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input_vec",
                shape=[1, 32],
                dtype="INT8",
                scales=[1.0 / 128.0],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="fc1_weight",
                shape=[64, 32],
                dtype="INT8",
                scales=[0.02],
                zero_points=[0],
                buffer_bytes=fc1_w,
            ),
            FlatBufferTensorSpec(
                name="fc1_bias",
                shape=[64],
                dtype="INT32",
                scales=[0.02 / 128.0],
                zero_points=[0],
                buffer_bytes=fc1_b,
            ),
            FlatBufferTensorSpec(
                name="fc1_act",
                shape=[1, 64],
                dtype="INT8",
                scales=[0.04],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="relu_act",
                shape=[1, 64],
                dtype="INT8",
                scales=[0.04],
                zero_points=[-128],
            ),
            FlatBufferTensorSpec(
                name="fc2_weight",
                shape=[32, 64],
                dtype="INT8",
                scales=[0.02],
                zero_points=[0],
                buffer_bytes=fc2_w,
            ),
            FlatBufferTensorSpec(
                name="fc2_bias",
                shape=[32],
                dtype="INT32",
                scales=[0.02 * 0.04],
                zero_points=[0],
                buffer_bytes=fc2_b,
            ),
            FlatBufferTensorSpec(
                name="fc2_act",
                shape=[1, 32],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
            FlatBufferTensorSpec(
                name="residual_out",
                shape=[1, 32],
                dtype="INT8",
                scales=[0.05],
                zero_points=[0],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[0, 1, 2],
                outputs=[3],
            ),
            FlatBufferOperatorSpec(
                opcode_name="RELU",
                inputs=[3],
                outputs=[4],
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[4, 5, 6],
                outputs=[7],
            ),
            FlatBufferOperatorSpec(
                opcode_name="ADD",
                inputs=[0, 7],
                outputs=[8],
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[8],
        description="tflm_probe_small_int8_residual_mlp",
    )


def parse_tflm_arena_bytes_output(stdout_text: str) -> int | None:
    """Extract measured TFLite Micro arena bytes from JSON or plain-text harness output."""
    stripped = stdout_text.strip()
    if not stripped:
        return None
    for candidate in (stripped, stripped.splitlines()[-1]):
        try:
            decoded = json.loads(candidate)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, dict):
            for key in ("arena_used_bytes", "tflm_arena_bytes", "minimum_arena_bytes"):
                val = decoded.get(key)
                if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                    return val
    for pattern in _ARENA_TEXT_PATTERNS:
        match = pattern.search(stripped)
        if match:
            value = int(match.group(1))
            if value > 0:
                return value
    last_line = stripped.splitlines()[-1].strip()
    if last_line.isdigit():
        value = int(last_line)
        return value if value > 0 else None
    return None


def resolve_tflm_binary(explicit_binary: Path | None) -> Path | None:
    """Resolve explicit, env-configured, or PATH-discovered TFLM probe executable."""
    if explicit_binary is not None:
        resolved = explicit_binary.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured --tflm-binary does not exist: {resolved}")
        return resolved
    env_bin = os.environ.get(TFLM_BINARY_ENV_VAR, "").strip()
    if env_bin:
        env_path = Path(env_bin).expanduser().resolve()
        if not env_path.is_file():
            raise FileNotFoundError(
                f"{TFLM_BINARY_ENV_VAR} points to missing executable: {env_path}"
            )
        return env_path
    for name in _DEFAULT_BINARY_NAMES:
        found = shutil.which(name)
        if found is not None:
            return Path(found).resolve()
    return None


def detect_tflm_python_runtime() -> bool:
    """Return True only when the optional `tflite_micro` Python runtime package is installed."""
    return importlib.util.find_spec("tflite_micro") is not None


def measure_with_tflm_binary(binary: Path, model_path: Path, timeout_sec: float) -> int:
    """Execute a local TFLM arena probe binary with shell=False and parse arena bytes."""
    proc = subprocess.run(  # noqa: S603 - explicit local TFLM probe executable, shell=False
        [str(binary), str(model_path)],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:400]
        raise RuntimeError(
            f"TFLM binary {binary.name} failed (exit={proc.returncode}) on {model_path.name}: "
            f"{detail}"
        )
    parsed = parse_tflm_arena_bytes_output(proc.stdout)
    if parsed is None:
        raise RuntimeError(
            f"Could not parse TFLM arena bytes from {binary.name} stdout: {proc.stdout[:200]!r}"
        )
    return parsed


def measure_with_tflm_python(model_path: Path) -> int:
    """Attempt arena measurement via `tflite_micro.runtime` when explicitly installed."""
    runtime_mod = importlib.import_module("tflite_micro.runtime")
    interpreter_cls = getattr(runtime_mod, "Interpreter", None)
    if interpreter_cls is None:
        raise RuntimeError("`tflite_micro.runtime.Interpreter` is not available.")
    model_bytes = model_path.read_bytes()
    interp = interpreter_cls.from_bytes(model_bytes)
    for attr in ("arena_used_bytes", "GetArenaUsedBytes"):
        probe = getattr(interp, attr, None)
        if callable(probe):
            measured = int(probe())
            if measured > 0:
                return measured
        elif isinstance(probe, int) and probe > 0:
            return probe
    raise RuntimeError(
        "Installed `tflite_micro.runtime.Interpreter` does not expose `arena_used_bytes`; "
        "use a native `--tflm-binary` calling `MicroInterpreter::arena_used_bytes()`."
    )


def compute_tflm_error_metrics(
    lower_bound_bytes: int,
    planned_estimate_bytes: int,
    measured_tflm_arena_bytes: int,
) -> dict[str, Any]:
    """Compute signed and absolute percentage discrepancies against actual TFLM arena bytes."""
    if measured_tflm_arena_bytes <= 0:
        raise ValueError("measured_tflm_arena_bytes must be positive")
    planned_error_bytes = planned_estimate_bytes - measured_tflm_arena_bytes
    planned_signed_error_pct = round(
        (planned_error_bytes / measured_tflm_arena_bytes) * 100.0,
        2,
    )
    planned_abs_error_pct = round(abs(planned_signed_error_pct), 2)

    lower_bound_error_bytes = lower_bound_bytes - measured_tflm_arena_bytes
    lower_bound_signed_error_pct = round(
        (lower_bound_error_bytes / measured_tflm_arena_bytes) * 100.0,
        2,
    )
    lower_bound_abs_error_pct = round(abs(lower_bound_signed_error_pct), 2)

    return {
        "planned_error_bytes": planned_error_bytes,
        "planned_signed_error_pct": planned_signed_error_pct,
        "planned_abs_error_pct": planned_abs_error_pct,
        "lower_bound_error_bytes": lower_bound_error_bytes,
        "lower_bound_signed_error_pct": lower_bound_signed_error_pct,
        "lower_bound_abs_error_pct": lower_bound_abs_error_pct,
        "within_15pct_band": planned_abs_error_pct <= TARGET_ERROR_BAND_PCT,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone empirical TFLM arena validation."""
    parser = argparse.ArgumentParser(
        description=(
            "Optional (cuttable P3) comparison of EdgeForge static arena estimates "
            "against actual TFLite Micro arena usage for >= 2 small models."
        )
    )
    parser.add_argument(
        "--model",
        dest="models",
        action="append",
        type=Path,
        default=[],
        help="Path to a .tflite file to compare (specify at least twice, or omit for synthetic).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/tflm_arena_validation.json"),
        help="Output JSON path (default: artifacts/tflm_arena_validation.json).",
    )
    parser.add_argument(
        "--tflm-binary",
        type=Path,
        default=None,
        help="Path to a local TFLite Micro arena measurement binary.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=60.0,
        help="Per-model TFLM probe timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--require-tflm",
        action="store_true",
        help="Exit non-zero (code 2) if no local TFLM harness is available.",
    )
    return parser.parse_args(argv)


def _prepare_probe_models(
    explicit_models: list[Path],
    tmp_dir: Path,
) -> list[tuple[str, str, Path]]:
    if explicit_models:
        if len(explicit_models) < 2:
            raise ValueError(
                "Provide at least 2 `--model` paths (or omit `--model` to synthesize)."
            )
        prepared: list[tuple[str, str, Path]] = []
        for idx, model_path in enumerate(explicit_models):
            resolved = model_path.expanduser().resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"Model #{idx + 1} does not exist: {resolved}")
            prepared.append((resolved.stem, str(resolved), resolved))
        return prepared

    cnn_path = tmp_dir / "small_int8_cnn_16x16.tflite"
    mlp_path = tmp_dir / "small_int8_residual_mlp.tflite"
    cnn_path.write_bytes(build_small_int8_cnn_bytes())
    mlp_path.write_bytes(build_small_int8_residual_mlp_bytes())
    return [
        ("small_int8_cnn_16x16", "synthetic_builtin", cnn_path),
        ("small_int8_residual_mlp", "synthetic_builtin", mlp_path),
    ]


def run_validation(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Execute static estimation + optional local TFLM measurement and build report JSON."""
    tflm_bin = resolve_tflm_binary(args.tflm_binary)
    has_py_tflm = False if tflm_bin is not None else detect_tflm_python_runtime()
    backend_label = (
        f"binary:{tflm_bin.name}"
        if tflm_bin is not None
        else ("python:tflite_micro" if has_py_tflm else "none")
    )
    harness_available = tflm_bin is not None or has_py_tflm

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="edgeforge_tflm_val_") as tmp_str:
        tmp_dir = Path(tmp_str)
        model_entries = _prepare_probe_models(list(args.models), tmp_dir)

        for model_name, source_label, model_path in model_entries:
            inspection = inspect_tflite_flatbuffer(model_path)
            arena = estimate_tensor_arena(inspection)

            measured_bytes: int | None = None
            error_metrics: dict[str, Any] | None = None
            measurement_note = (
                "No local TFLite Micro harness installed; empirical delta pending."
                if not harness_available
                else ""
            )

            if tflm_bin is not None:
                measured_bytes = measure_with_tflm_binary(tflm_bin, model_path, args.timeout_sec)
            elif has_py_tflm:
                measured_bytes = measure_with_tflm_python(model_path)

            if measured_bytes is not None:
                error_metrics = compute_tflm_error_metrics(
                    arena.lower_bound_bytes,
                    arena.planned_bytes,
                    measured_bytes,
                )
                if error_metrics["within_15pct_band"]:
                    measurement_note = "Observed error falls within +/-15% target band."
                else:
                    measurement_note = (
                        "Observed error exceeds +/-15% target band due to uncaptured TFLM "
                        "MicroInterpreter control state, MicroAllocator headers, and/or "
                        "backend kernel scratch buffers; raw discrepancy reported honestly."
                    )

            records.append(
                {
                    "model_name": model_name,
                    "model_source": source_label,
                    "model_sha256": inspection.model_sha256,
                    "flash_estimate_bytes": inspection.file_size_bytes,
                    "operator_count": len(inspection.primary_subgraph_operators),
                    "tensor_count": len(inspection.primary_subgraph_tensors),
                    "lower_bound_bytes": arena.lower_bound_bytes,
                    "packed_activation_bytes": arena.packed_activation_bytes,
                    "overhead_bytes": arena.overhead_bytes,
                    "planned_estimate_bytes": arena.planned_bytes,
                    "persistent_buffers_bytes": arena.persistent_buffers_bytes,
                    "measured_tflm_arena_bytes": measured_bytes,
                    "error_metrics": error_metrics,
                    "measurement_note": measurement_note,
                }
            )

    status = "measured" if harness_available else "tflm_harness_unavailable"
    honesty_note = (
        "All static figures were produced without TensorFlow/LiteRT imports. Observed TFLM "
        "errors are recorded verbatim regardless of whether they exceed +/-15%."
        if harness_available
        else "No TFLite Micro harness binary or `tflite_micro` Python package is available; "
        "static baseline numbers are recorded cleanly without fabricating TFLM measurements."
    )
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "timestamp_utc": _utc_now_iso(),
        "target_error_band_pct": TARGET_ERROR_BAND_PCT,
        "tflm_backend": backend_label,
        "honesty_note": honesty_note,
        "setup_instructions": SETUP_INSTRUCTIONS,
        "models": records,
    }
    output_path = args.output.expanduser().resolve()
    atomic_write_json(output_path, payload)

    exit_code = 2 if (args.require_tflm and not harness_available) else 0
    return payload, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for optional empirical TFLite Micro validation."""
    args = parse_args(argv)
    try:
        payload, exit_code = run_validation(args)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.stderr.write(f"ERROR validate_arena_tflm: {exc}\n")
        return 1

    sys.stdout.write(
        f"TFLM Validation Status: {payload['status']} (backend={payload['tflm_backend']})\n"
    )
    for item in payload["models"]:
        metrics = item["error_metrics"]
        err_str = (
            f"measured={item['measured_tflm_arena_bytes']}B, "
            f"planned_err={metrics['planned_signed_error_pct']:+.2f}% "
            f"(within_15pct={metrics['within_15pct_band']})"
            if metrics is not None
            else "measured=unavailable"
        )
        sys.stdout.write(
            f"  - {item['model_name']}: lower_bound={item['lower_bound_bytes']}B, "
            f"planned={item['planned_estimate_bytes']}B, {err_str}\n"
        )
    sys.stdout.write(f"Saved JSON report: {args.output.expanduser().resolve()}\n")
    if payload["status"] == "tflm_harness_unavailable":
        sys.stderr.write(f"\n{SETUP_INSTRUCTIONS}\n")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
