"""Standalone Typer CLI for edgeforge_core (`edgeforge`)."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Annotated, Any

import typer

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.eval_metrics import format_evaluation_summary
from edgeforge_core.facade import doctor as facade_doctor
from edgeforge_core.facade import list_models as facade_list_models
from edgeforge_core.profile_report import format_profile_summary
from edgeforge_core.provenance import EvaluationReport, ProfileReport
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.export import run_export_stage
from edgeforge_core.stages.profile import run_profile_stage
from edgeforge_core.stages.quantize import run_quantize_stage

app = typer.Typer(name="edgeforge", help="EdgeForge Core standalone CLI")
zoo_app = typer.Typer(help="Inspect curated model zoo")
app.add_typer(zoo_app, name="zoo")


@app.callback()
def main_callback() -> None:
    """EdgeForge Core standalone CLI."""


def _render_convert_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        manifest = data["manifest"]
        params = manifest["parameters"]
        parity = params["parity_summary"]
        s1_diff = parity["source_vs_onnx_max_abs_diff"]
        s2_diff = parity["onnx_vs_tflite_fp32_max_abs_diff"]
        thresh = parity["threshold_atol"]
        opset = params.get("converting_opset", params.get("opset"))
        out_lines = (
            f"Converted {data['model_id']} (run_id={data['run_id']})\n"
            f"  Opset:  {opset}\n"
            f"  ONNX:   {data['onnx_path_rel']}\n"
            f"  TFLite: {data['tflite_fp32_path_rel']} "
            f"(sha256={data['model_sha256'][:12]}...)\n"
        )
        out_tensors = params.get("output_tensors")
        if isinstance(out_tensors, list) and out_tensors:
            desc = ", ".join(
                f"{t.get('name')}{t.get('shape')} [{t.get('role')}]" for t in out_tensors
            )
            out_lines += f"  Outputs: {desc}\n"
        out_lines += (
            f"  Parity: source->onnx={s1_diff:.2e}, "
            f"onnx->tflite={s2_diff:.2e} (threshold={thresh})\n"
            f"  Duration: {manifest['duration_sec']}s\n"
        )
        sys.stdout.write(out_lines)
        return 0

    err = envelope["error"]
    sys.stderr.write(
        f"ERROR [{err['stage']}] {err['message']}\n"
        f"  Op: {err['op_name_if_known']}\n"
        f"  Remediation: {err['remediation']}\n"
    )
    if err.get("log_excerpt"):
        sys.stderr.write(f"  Log Excerpt:\n{err['log_excerpt']}\n")
    return 1


@app.command("convert")
def convert_cmd(
    model_id: Annotated[str, typer.Argument(help="Zoo model identifier")],
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed")] = 42,
    force: Annotated[
        bool, typer.Option("--force", help="Recompute all stages ignoring cache")
    ] = False,
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Explicit run identifier")] = None,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override artifacts directory"),
    ] = None,
    workspace_dir: Annotated[
        Path | None, typer.Option("--workspace-dir", help="Override workspace root")
    ] = None,
) -> None:
    """Convert a zoo model to a validated FP32 TFLite artifact."""
    env = run_convert_stage(
        model_id,
        run_id=run_id,
        seed=seed,
        force=force,
        workspace_root=workspace_dir,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    code = _render_convert_result(env.model_dump(mode="json"), json_mode=json_mode)
    raise typer.Exit(code=code)


def _render_quantize_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        manifest = data.get("manifest")
        sub_stages = (
            manifest.get("parameters", {}).get("sub_stages", {})
            if isinstance(manifest, dict)
            else {}
        )
        sys.stdout.write(f"Quantized {data['model_id']} (run_id={data['run_id']})\n")
        for variant in data["variants"]:
            mcu_str = "YES" if variant["mcu_deployable"] else "NO"
            sys.stdout.write(
                f"  - {variant['variant']}: {variant['file_size_bytes']} B "
                f"({variant['compression_ratio']:.2f}x vs FP32) | "
                f"MCU-deployable: {mcu_str} ({variant['mcu_deployable_reason']})\n"
                f"    TFLite: {variant['tflite_path_rel']} "
                f"(sha256={variant['model_sha256'][:12]}...)\n"
            )
            stage_meta = sub_stages.get(f"quantize_{variant['variant']}", {})
            out_reports = stage_meta.get("output_tensors") if isinstance(stage_meta, dict) else None
            if isinstance(out_reports, list):
                for out_rep in out_reports:
                    name = out_rep.get("tensor_name", "output")
                    dtype = out_rep.get("dtype", "?")
                    scale = out_rep.get("scale")
                    zp = out_rep.get("zero_point")
                    bins = out_rep.get("unique_quantized_values")
                    collapsed = bool(out_rep.get("collapsed"))
                    line = (
                        f"    Output {name}: dtype={dtype}, scale={scale}, "
                        f"zero_point={zp}, unique_quantized_values={bins}"
                    )
                    if collapsed:
                        reason = out_rep.get("collapse_reason") or "collapsed"
                        line += f" | COLLAPSED: {name} ({reason})"
                    sys.stdout.write(line + "\n")
        if isinstance(manifest, dict) and "duration_sec" in manifest:
            sys.stdout.write(f"  Duration: {manifest['duration_sec']}s\n")
        return 0

    err = envelope["error"]
    sys.stderr.write(
        f"ERROR [{err['stage']}] {err['message']}\n"
        f"  Op: {err['op_name_if_known']}\n"
        f"  Remediation: {err['remediation']}\n"
    )
    if err.get("log_excerpt"):
        sys.stderr.write(f"  Log Excerpt:\n{err['log_excerpt']}\n")
    return 1


@app.command("quantize")
def quantize_cmd(
    model_id: Annotated[str, typer.Argument(help="Zoo model identifier")],
    modes: Annotated[
        str | None,
        typer.Option(
            "--modes",
            help=(
                "Comma-separated quantization modes "
                "(fp16,int8_dynamic,int8_full,int8_full_floatio); "
                "defaults to non-FP32 modes from manifest"
            ),
        ),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic RNG seed")] = 42,
    force: Annotated[
        bool, typer.Option("--force", help="Recompute all quantization stages ignoring cache")
    ] = False,
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    run_id: Annotated[
        str | None, typer.Option("--run-id", help="Target convert run identifier")
    ] = None,
    calibration_count: Annotated[
        int | None,
        typer.Option(
            "--calibration-count",
            help="Override calibration image count (inclusive range 100..300)",
        ),
    ] = None,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override artifacts directory"),
    ] = None,
    workspace_dir: Annotated[
        Path | None, typer.Option("--workspace-dir", help="Override workspace root")
    ] = None,
) -> None:
    """Quantize a converted zoo model into precision variants with MCU-deployability verdicts."""
    parsed_modes = [m.strip() for m in modes.split(",")] if modes is not None else None
    env = run_quantize_stage(
        model_id,
        modes=parsed_modes,
        run_id=run_id,
        seed=seed,
        force=force,
        calibration_count=calibration_count,
        workspace_root=workspace_dir,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    code = _render_quantize_result(env.model_dump(mode="json"), json_mode=json_mode)
    raise typer.Exit(code=code)


def _render_evaluate_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        report = EvaluationReport.model_validate(data["evaluation"])
        sys.stdout.write(format_evaluation_summary(report))
        sys.stdout.write(f"\nSaved evaluation JSON: {data['evaluation_path_rel']}\n")
        if data.get("summary_path_rel"):
            sys.stdout.write(f"Saved summary report:  {data['summary_path_rel']}\n")
        return 0

    err = envelope["error"]
    sys.stderr.write(
        f"ERROR [{err['stage']}] {err['message']}\n"
        f"  Op: {err['op_name_if_known']}\n"
        f"  Remediation: {err['remediation']}\n"
    )
    if err.get("log_excerpt"):
        sys.stderr.write(f"  Log Excerpt:\n{err['log_excerpt']}\n")
    return 1


@app.command("evaluate")
def evaluate_cmd(
    model_id: Annotated[str, typer.Argument(help="Zoo model identifier")],
    run_id: Annotated[
        str | None,
        typer.Option("--run", "--run-id", help="Target run identifier"),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", help="CPU worker process count for TFLite evaluation"),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Recompute evaluation ignoring cache")
    ] = False,
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override artifacts directory"),
    ] = None,
    workspace_dir: Annotated[
        Path | None, typer.Option("--workspace-dir", help="Override workspace root")
    ] = None,
) -> None:
    """Evaluate precision variants (classification or detection mAP@50) and report losses."""
    env = run_evaluate_stage(
        model_id,
        run_id=run_id,
        workers=workers,
        force=force,
        progress=not json_mode,
        workspace_root=workspace_dir,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    code = _render_evaluate_result(env.model_dump(mode="json"), json_mode=json_mode)
    raise typer.Exit(code=code)


def _render_profile_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        report = ProfileReport.model_validate(data["profile"])
        sys.stdout.write(format_profile_summary(report))
        sys.stdout.write(f"\nSaved profile JSON: {data['profile_path_rel']}\n")
        return 0

    err = envelope["error"]
    sys.stderr.write(
        f"ERROR [{err['stage']}] {err['message']}\n"
        f"  Op: {err['op_name_if_known']}\n"
        f"  Remediation: {err['remediation']}\n"
    )
    if err.get("log_excerpt"):
        sys.stderr.write(f"  Log Excerpt:\n{err['log_excerpt']}\n")
    return 1


@app.command("profile")
def profile_cmd(
    target: Annotated[
        str,
        typer.Argument(help="Path to a .tflite model file or curated zoo model identifier"),
    ],
    run_id: Annotated[
        str | None,
        typer.Option("--run", "--run-id", help="Target run identifier for pipeline profiling"),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option(
            "--variant",
            help="Precision variant (fp32, fp16, int8_dynamic, int8_full, int8_full_floatio)",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Override output file path for profile.json"),
    ] = None,
    model_path: Annotated[
        Path | None,
        typer.Option("--model-path", help="Explicit .tflite file path to profile"),
    ] = None,
    mcu_targets: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            help="MCU target profile name (repeatable, comma-separated, or 'all')",
        ),
    ] = None,
    targets_dir: Annotated[
        Path | None,
        typer.Option("--targets-dir", help="Override zoo/mcu_targets directory"),
    ] = None,
    reserved_sram_pct: Annotated[
        float | None,
        typer.Option(
            "--reserved-sram-pct",
            help="Override target reserved SRAM percentage [0..90]",
        ),
    ] = None,
    margin_threshold_pct: Annotated[
        float | None,
        typer.Option(
            "--margin-threshold-pct",
            help="Override tight-margin threshold percentage (0..90]",
        ),
    ] = None,
    ops_catalog: Annotated[
        Path | None,
        typer.Option("--ops-catalog", help="Override TFLM operator catalog JSON path"),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic provenance seed")] = 42,
    force: Annotated[
        bool, typer.Option("--force", help="Recompute profile ignoring cache")
    ] = False,
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override artifacts directory"),
    ] = None,
    workspace_dir: Annotated[
        Path | None, typer.Option("--workspace-dir", help="Override workspace root")
    ] = None,
) -> None:
    """Statically parse a .tflite model and estimate Flash, liveness lower bound, and arena."""
    parsed_targets = (
        [part.strip() for item in mcu_targets for part in item.split(",")]
        if mcu_targets is not None
        else None
    )
    env = run_profile_stage(
        target,
        run_id=run_id,
        variant=variant,
        model_path=model_path,
        output_path=output,
        targets=parsed_targets,
        targets_root=targets_dir,
        reserved_sram_pct=reserved_sram_pct,
        margin_threshold_pct=margin_threshold_pct,
        ops_catalog_path=ops_catalog,
        seed=seed,
        force=force,
        workspace_root=workspace_dir,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
    )
    code = _render_profile_result(env.model_dump(mode="json"), json_mode=json_mode)
    raise typer.Exit(code=code)


def _render_export_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        meta = data["metadata"]
        readiness = (
            "MCU-READY"
            if meta["mcu_ready"]
            else "NOT MCU-READY (WARNING: not deployable to TFLite Micro as-is)"
        )
        sys.stdout.write(
            f"Exported {meta['model_id']} ({meta['variant']}, run_id={meta['run_id']})\n"
            f"  MCU Readiness: {readiness}\n"
        )
        for reason in meta.get("mcu_ready_reasons", []):
            sys.stdout.write(f"    - {reason}\n")
        bundle_sha = str(data.get("bundle_sha256") or "")[:12]
        sys.stdout.write(
            f"  Bundle: {data.get('out_path', data['bundle_dir_rel'])} "
            f"(sha256={bundle_sha}..., {data.get('bundle_size_bytes', 0)} B)\n"
        )
        for fname in data.get("files", []):
            sys.stdout.write(f"    * {fname}\n")
        return 0

    err = envelope["error"]
    sys.stderr.write(
        f"ERROR [{err['stage']}] {err['message']}\n"
        f"  Op: {err['op_name_if_known']}\n"
        f"  Remediation: {err['remediation']}\n"
    )
    if err.get("log_excerpt"):
        sys.stderr.write(f"  Log Excerpt:\n{err['log_excerpt']}\n")
    return 1


@app.command("export")
def export_cmd(
    model_id: Annotated[str, typer.Argument(help="Zoo model identifier")],
    run_id: Annotated[
        str,
        typer.Option("--run", "--run-id", help="Source pipeline run identifier"),
    ],
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Export variant mode (fp32, fp16, int8_dynamic, int8_full, int8_full_floatio)",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination firmware bundle .zip path"),
    ],
    force: Annotated[bool, typer.Option("--force", help="Recompute export ignoring cache")] = False,
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    ops_catalog: Annotated[
        Path | None,
        typer.Option("--ops-catalog", help="Override TFLM operator catalog JSON path"),
    ] = None,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
    artifacts_dir: Annotated[
        Path | None,
        typer.Option("--artifacts-dir", help="Override artifacts directory"),
    ] = None,
    workspace_dir: Annotated[
        Path | None, typer.Option("--workspace-dir", help="Override workspace root")
    ] = None,
) -> None:
    """Export a firmware-ready .zip bundle with compile-tested C array and metadata."""
    env = run_export_stage(
        model_id,
        run_id=run_id,
        mode=mode,
        out_path=out,
        force=force,
        workspace_root=workspace_dir,
        zoo_root=zoo_dir,
        artifacts_root=artifacts_dir,
        ops_catalog_path=ops_catalog,
    )
    code = _render_export_result(env.model_dump(mode="json"), json_mode=json_mode)
    raise typer.Exit(code=code)


@zoo_app.command("list")
def zoo_list_cmd(
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    zoo_dir: Annotated[
        Path | None, typer.Option("--zoo-dir", help="Override zoo/models directory")
    ] = None,
) -> None:
    """List curated zoo models."""
    try:
        models = facade_list_models(zoo_root=zoo_dir)
    except EdgeForgeConvertError as exc:
        err = exc.structured_error.model_dump(mode="json")
        if json_mode:
            payload: dict[str, Any] = {
                "schema_version": "1.1.0",
                "command": "zoo list",
                "ok": False,
                "data": None,
                "error": err,
            }
            sys.stdout.write(json.dumps(payload) + "\n")
        else:
            sys.stderr.write(
                f"ERROR [{err['stage']}] {err['message']}\n  Remediation: {err['remediation']}\n"
            )
        raise typer.Exit(code=1) from exc

    ok_payload: dict[str, Any] = {
        "schema_version": "1.1.0",
        "command": "zoo list",
        "ok": True,
        "data": {"models": models},
        "error": None,
    }
    if json_mode:
        sys.stdout.write(json.dumps(ok_payload) + "\n")
    else:
        for item in models:
            sys.stdout.write(f"{item['id']} ({item['framework']}, {item['task']})\n")


@app.command("doctor")
def doctor_cmd(
    json_mode: Annotated[bool, typer.Option("--json", help="Emit core-facade JSON")] = False,
    toolchain_lock: Annotated[
        Path | None, typer.Option("--toolchain-lock", help="Override toolchain.lock path")
    ] = None,
) -> None:
    """Inspect toolchain environments and lock configuration."""
    doc_payload = facade_doctor(toolchain_lock_path=toolchain_lock)
    if json_mode:
        sys.stdout.write(json.dumps(doc_payload) + "\n")
        if not doc_payload.get("ok"):
            raise typer.Exit(code=1)
        return

    if not doc_payload.get("ok"):
        err = doc_payload["error"]
        sys.stderr.write(
            f"ERROR [{err['stage']}] {err['message']}\n  Remediation: {err['remediation']}\n"
        )
        raise typer.Exit(code=1)

    core_ver = doc_payload["data"]["tools"]["edgeforge_core"]["version"]
    py_ver = doc_payload["data"]["python_version"]
    sys.stdout.write(f"edgeforge_core {core_ver} (python {py_ver})\n")
    for check in doc_payload["data"]["checks"]:
        sys.stdout.write(f"  [{check['status']}] {check['name']}: {check['detail']}\n")
    if not doc_payload["data"]["healthy"]:
        raise typer.Exit(code=1)


def invoke_cli(args: list[str]) -> tuple[int, str, str]:
    """Invoke Typer CLI in-process, returning (exit_code, stdout, stderr)."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    code = 0
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        try:
            rv = app(args=args, prog_name="edgeforge", standalone_mode=True)
            if isinstance(rv, int):
                code = rv
        except typer.Exit as exc:
            code = exc.exit_code
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out_buf.getvalue(), err_buf.getvalue()


if __name__ == "__main__":
    app()
