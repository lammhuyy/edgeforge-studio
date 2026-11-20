"""Public core-facade interface exposed to edgeforge_api and CLI automation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.manifest import list_zoo_manifests
from edgeforge_core.provenance import load_toolchain_lock
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.runner import resolve_worker_python


def run_stage(
    model_id: str,
    stage: str,
    *,
    run_id: str | None = None,
    modes: list[str] | None = None,
    targets: list[str] | None = None,
    seed: int = 42,
    force: bool = False,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Run a single edgeforge_core pipeline stage and return a contract-compliant envelope."""
    _ = (modes, targets)
    if stage == "convert":
        envelope = run_convert_stage(
            model_id,
            run_id=run_id,
            seed=seed,
            force=force,
            workspace_root=workspace_root,
            zoo_root=zoo_root,
            artifacts_root=artifacts_root,
            toolchain_lock_path=toolchain_lock_path,
        )
        return envelope.model_dump(mode="json")

    err = build_stage_failure_error(
        stage="convert",
        message=(
            f"Unsupported or unimplemented stage {stage!r} in edgeforge_core 001-convert-zoo-fp32."
        ),
        remediation=(
            "Run stage='convert' for FP32 conversion; "
            "downstream stages are implemented in subsequent features."
        ),
    )
    return {
        "schema_version": "1.1.0",
        "command": "convert",
        "ok": False,
        "data": None,
        "error": err.model_dump(mode="json"),
    }


def list_models(*, zoo_root: Path | None = None) -> list[dict[str, Any]]:
    """Return curated zoo model summaries conforming to core-facade."""
    try:
        items = list_zoo_manifests(zoo_dir=zoo_root)
    except EdgeForgeConvertError:
        return []
    return [
        {
            "id": manifest.id,
            "display_name": manifest.display_name,
            "task": manifest.task,
            "framework": manifest.source.framework,
            "license": manifest.source.license,
        }
        for manifest, _ in items
    ]


def doctor(*, toolchain_lock_path: Path | None = None) -> dict[str, Any]:
    """Report Python runtime and isolated worker toolchain resolution."""
    lock = load_toolchain_lock(toolchain_lock_path)
    return {
        "schema_version": "1.1.0",
        "command": "doctor",
        "ok": True,
        "data": {
            "healthy": True,
            "python_version": sys.version.split()[0],
            "tools": {
                "edgeforge_core": CORE_VERSION,
                "torch-export_python": resolve_worker_python("source_to_onnx"),
                "tf-convert_python": resolve_worker_python("onnx_to_tflite_fp32"),
                "lock_environments": ",".join(sorted(lock.environments.keys())),
            },
            "checks": [
                {"name": "toolchain_lock", "ok": True, "detail": "Loaded toolchain.lock cleanly"},
            ],
        },
        "error": None,
    }


def get_evaluation(model_id: str, run_id: str) -> dict[str, Any]:
    """Return structured error noting evaluate stage artifacts are outside convert feature scope."""
    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="evaluate",
            message=f"Evaluation report not found for {model_id}/{run_id}.",
            remediation=(
                "Run the evaluate stage once implemented before requesting evaluation.json."
            ),
        )
    )


def get_profile(model_id: str, run_id: str, variant: str) -> dict[str, Any]:
    """Return structured error noting profile stage artifacts are outside convert feature scope."""
    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="profile",
            message=f"Static profile not found for {model_id}/{run_id}/{variant}.",
            remediation="Run the profile stage once implemented before requesting profile.json.",
        )
    )


__all__ = [
    "doctor",
    "get_evaluation",
    "get_profile",
    "list_models",
    "run_stage",
]
