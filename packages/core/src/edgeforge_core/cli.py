"""Standalone Typer-compatible CLI for edgeforge_core (`edgeforge`)."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from typing import Any

from edgeforge_core.facade import doctor as facade_doctor
from edgeforge_core.facade import list_models as facade_list_models
from edgeforge_core.stages.convert import run_convert_stage

try:
    import typer  # type: ignore[import-not-found]
except ImportError:
    typer = None  # type: ignore[assignment]


def _render_convert_result(envelope: dict[str, Any], *, json_mode: bool) -> int:
    if json_mode:
        sys.stdout.write(json.dumps(envelope) + "\n")
        return 0 if envelope.get("ok") else 1

    if envelope.get("ok"):
        data = envelope["data"]
        manifest = data["manifest"]
        parity = manifest["parameters"]["parity_summary"]
        sys.stdout.write(
            f"Converted {data['model_id']} (run_id={data['run_id']})\n"
            f"  ONNX:   {data['onnx_path_rel']}\n"
            f"  TFLite: {data['tflite_fp32_path_rel']} (sha256={data['model_sha256'][:12]}...)\n"
            f"  Parity: source->onnx={parity['source_vs_onnx_max_abs_diff']:.2e}, "
            f"onnx->tflite={parity['onnx_vs_tflite_fp32_max_abs_diff']:.2e} "
            f"(threshold={parity['threshold_atol']})\n"
            f"  Duration: {manifest['duration_sec']}s\n"
        )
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


def _build_argparse_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgeforge", description="EdgeForge Core CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    conv = sub.add_parser("convert", help="Convert a zoo model to validated FP32 TFLite")
    conv.add_argument("model_id", help="Zoo model identifier (e.g. mobilenetv2_035_96)")
    conv.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    conv.add_argument("--force", action="store_true", help="Recompute all stages ignoring cache")
    conv.add_argument("--json", dest="json_mode", action="store_true", help="Emit core-facade JSON")
    conv.add_argument("--run-id", default=None, help="Explicit run identifier")
    conv.add_argument("--zoo-dir", type=Path, default=None, help="Override zoo/models directory")
    conv.add_argument("--artifacts-dir", type=Path, default=None, help="Override artifacts directory")
    conv.add_argument("--workspace-dir", type=Path, default=None, help="Override workspace root")

    zoo_p = sub.add_parser("zoo", help="Inspect curated model zoo")
    zoo_sub = zoo_p.add_subparsers(dest="zoo_command", required=True)
    zoo_list = zoo_sub.add_parser("list", help="List curated zoo models")
    zoo_list.add_argument("--json", dest="json_mode", action="store_true")
    zoo_list.add_argument("--zoo-dir", type=Path, default=None)

    doc_p = sub.add_parser("doctor", help="Inspect toolchain environments")
    doc_p.add_argument("--json", dest="json_mode", action="store_true")
    return parser


def _dispatch_args(argv: list[str] | None = None) -> int:
    parser = _build_argparse_parser()
    ns = parser.parse_args(argv)
    if ns.command == "convert":
        env = run_convert_stage(
            ns.model_id,
            run_id=ns.run_id,
            seed=ns.seed,
            force=bool(ns.force),
            workspace_root=ns.workspace_dir,
            zoo_root=ns.zoo_dir,
            artifacts_root=ns.artifacts_dir,
        )
        return _render_convert_result(env.model_dump(mode="json"), json_mode=bool(ns.json_mode))

    if ns.command == "zoo" and ns.zoo_command == "list":
        models = facade_list_models(zoo_root=ns.zoo_dir)
        payload = {"schema_version": "1.1.0", "command": "zoo list", "ok": True, "data": {"models": models}, "error": None}
        if ns.json_mode:
            sys.stdout.write(json.dumps(payload) + "\n")
        else:
            for item in models:
                sys.stdout.write(f"{item['id']} ({item['framework']}, {item['task']})\n")
        return 0

    if ns.command == "doctor":
        doc_payload = facade_doctor()
        if ns.json_mode:
            sys.stdout.write(json.dumps(doc_payload) + "\n")
        else:
            sys.stdout.write(f"edgeforge_core {doc_payload['data']['tools']['edgeforge_core']}\n")
        return 0

    return 2


if typer is not None:
    typer_app = typer.Typer(name="edgeforge", help="EdgeForge Core standalone CLI")

    @typer_app.command("convert")
    def convert_cmd(
        model_id: str = typer.Argument(..., help="Zoo model identifier"),
        seed: int = typer.Option(42, "--seed", help="Deterministic RNG seed"),
        force: bool = typer.Option(False, "--force", help="Recompute all stages ignoring cache"),
        json_mode: bool = typer.Option(False, "--json", help="Emit core-facade JSON"),
        run_id: str | None = typer.Option(None, "--run-id", help="Explicit run identifier"),
        zoo_dir: Path | None = typer.Option(None, "--zoo-dir", help="Override zoo/models directory"),
        artifacts_dir: Path | None = typer.Option(None, "--artifacts-dir", help="Override artifacts directory"),
        workspace_dir: Path | None = typer.Option(None, "--workspace-dir", help="Override workspace root"),
    ) -> None:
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

    app = typer_app
else:
    def app(argv: list[str] | None = None) -> None:  # type: ignore[misc]
        raise SystemExit(_dispatch_args(argv))


def invoke_cli(args: list[str]) -> tuple[int, str, str]:
    """Invoke CLI deterministically in-process, returning (exit_code, stdout, stderr)."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    code = 0
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        try:
            code = _dispatch_args(args)
        except SystemExit as exc:
            code = int(exc.code) if isinstance(exc.code, int) else 1
    return code, out_buf.getvalue(), err_buf.getvalue()


if __name__ == "__main__":
    raise SystemExit(_dispatch_args())
