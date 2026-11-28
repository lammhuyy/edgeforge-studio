"""Public core-facade interface exposed to edgeforge_api and CLI automation."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    ExportCliEnvelope,
    build_stage_failure_error,
)
from edgeforge_core.manifest import list_zoo_manifests
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    EvaluationReport,
    ProfileReport,
    load_toolchain_lock,
)
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.export import run_export_stage
from edgeforge_core.stages.profile import VALID_PROFILE_VARIANTS, run_profile_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.stages.runner import resolve_worker_python


def run_stage(
    model_id: str,
    stage: str,
    *,
    run_id: str | None = None,
    modes: list[str] | None = None,
    mode: str | None = None,
    out_path: Path | None = None,
    targets: list[str] | None = None,
    targets_root: Path | None = None,
    reserved_sram_pct: float | None = None,
    margin_threshold_pct: float | None = None,
    ops_catalog_path: Path | None = None,
    seed: int = 42,
    force: bool = False,
    calibration_count: int | None = None,
    workers: int | None = None,
    variant: str | None = None,
    model_path: Path | None = None,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Run a single edgeforge_core pipeline stage and return a contract-compliant envelope."""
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

    if stage == "quantize":
        q_envelope = run_quantize_stage(
            model_id,
            modes=modes,
            run_id=run_id,
            seed=seed,
            force=force,
            calibration_count=calibration_count,
            workspace_root=workspace_root,
            zoo_root=zoo_root,
            artifacts_root=artifacts_root,
            toolchain_lock_path=toolchain_lock_path,
        )
        return q_envelope.model_dump(mode="json")

    if stage == "evaluate":
        ev_envelope = run_evaluate_stage(
            model_id,
            run_id=run_id,
            workers=workers,
            force=force,
            workspace_root=workspace_root,
            zoo_root=zoo_root,
            artifacts_root=artifacts_root,
            toolchain_lock_path=toolchain_lock_path,
        )
        return ev_envelope.model_dump(mode="json")

    if stage == "profile":
        p_envelope = run_profile_stage(
            model_id,
            run_id=run_id,
            variant=variant,
            model_path=model_path,
            targets=targets,
            targets_root=targets_root,
            reserved_sram_pct=reserved_sram_pct,
            margin_threshold_pct=margin_threshold_pct,
            ops_catalog_path=ops_catalog_path,
            seed=seed,
            force=force,
            workspace_root=workspace_root,
            zoo_root=zoo_root,
            artifacts_root=artifacts_root,
            toolchain_lock_path=toolchain_lock_path,
        )
        return p_envelope.model_dump(mode="json")

    if stage == "export":
        effective_mode = mode or variant
        if not run_id or not effective_mode:
            missing = []
            if not run_id:
                missing.append("run_id")
            if not effective_mode:
                missing.append("mode")
            err = build_stage_failure_error(
                stage="export",
                message=f"Export stage requires {', '.join(missing)}.",
                remediation="Pass both `run_id` and `mode` (or `variant`) to run_stage('export').",
            )
            return ExportCliEnvelope(ok=False, data=None, error=err).model_dump(mode="json")
        art_root = (
            artifacts_root or ((workspace_root or PACKAGE_ROOT).resolve() / "artifacts")
        ).resolve()
        effective_out = (
            out_path
            if out_path is not None
            else (art_root / model_id / run_id / "export" / effective_mode / "bundle.zip")
        )
        ex_envelope = run_export_stage(
            model_id,
            run_id=run_id,
            mode=effective_mode,
            out_path=effective_out,
            force=force,
            workspace_root=workspace_root,
            zoo_root=zoo_root,
            artifacts_root=artifacts_root,
            toolchain_lock_path=toolchain_lock_path,
            ops_catalog_path=ops_catalog_path,
        )
        return ex_envelope.model_dump(mode="json")

    err = build_stage_failure_error(
        stage="convert",
        message=f"Unsupported or unimplemented stage {stage!r}.",
        remediation=(
            "Supported stages are 'convert', 'quantize', 'evaluate', 'profile', and 'export'; "
            "downstream stages are implemented in subsequent features."
        ),
    )
    return {
        "schema_version": "1.4.0",
        "command": "convert",
        "ok": False,
        "data": None,
        "error": err.model_dump(mode="json"),
    }


def list_models(*, zoo_root: Path | None = None) -> list[dict[str, Any]]:
    """Return curated zoo model summaries conforming to core-facade."""
    items = list_zoo_manifests(zoo_dir=zoo_root)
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


def _probe_python_executable(exe: str, locked_python: str) -> tuple[bool, str | None, bool]:
    exe_path = Path(exe)
    which_exe = shutil.which(exe) if not exe_path.is_file() else str(exe_path)
    if not exe_path.is_file() and which_exe is None:
        return False, None, False
    candidate = which_exe or str(exe_path)
    is_fallback = os.path.abspath(candidate) == os.path.abspath(sys.executable)
    version = sys.version.split()[0] if is_fallback else locked_python
    return True, version, is_fallback


def doctor(*, toolchain_lock_path: Path | None = None) -> dict[str, Any]:
    """Report Python runtime and isolated worker toolchain resolution."""
    try:
        lock = load_toolchain_lock(toolchain_lock_path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        err = build_stage_failure_error(
            stage="doctor",
            message=f"Failed loading toolchain lock: {type(exc).__name__}: {exc}",
            raw_log=str(exc),
            remediation="Ensure packages/core/toolchain.lock exists and matches ToolchainLock.",
        )
        return {
            "schema_version": "1.1.0",
            "command": "doctor",
            "ok": False,
            "data": None,
            "error": err.model_dump(mode="json"),
        }

    torch_exe = resolve_worker_python("source_to_onnx")
    tf_exe = resolve_worker_python("onnx_to_tflite_fp32")
    torch_avail, torch_ver, torch_fallback = _probe_python_executable(
        torch_exe, lock.environments["torch-export"].python_version
    )
    tf_avail, tf_ver, tf_fallback = _probe_python_executable(
        tf_exe, lock.environments["tf-convert"].python_version
    )

    checks: list[dict[str, str]] = [
        {
            "name": "toolchain_lock",
            "status": "ok",
            "detail": (
                "Loaded toolchain.lock covering environments: "
                + ", ".join(sorted(lock.environments.keys()))
            ),
        },
        {
            "name": "torch_export_env",
            "status": ("fail" if not torch_avail else ("warn" if torch_fallback else "ok")),
            "detail": (
                f"Resolved fallback interpreter ({torch_exe}); "
                "dedicated torch-export venv not configured."
                if torch_avail and torch_fallback
                else (
                    f"Resolved torch-export Python at {torch_exe}."
                    if torch_avail
                    else f"torch-export Python executable not found: {torch_exe}"
                )
            ),
        },
        {
            "name": "tf_convert_env",
            "status": ("fail" if not tf_avail else ("warn" if tf_fallback else "ok")),
            "detail": (
                f"Resolved fallback interpreter ({tf_exe}); "
                "dedicated tf-convert venv not configured."
                if tf_avail and tf_fallback
                else (
                    f"Resolved tf-convert Python at {tf_exe}."
                    if tf_avail
                    else f"tf-convert Python executable not found: {tf_exe}"
                )
            ),
        },
    ]
    healthy = all(c["status"] != "fail" for c in checks)

    return {
        "schema_version": "1.1.0",
        "command": "doctor",
        "ok": True,
        "data": {
            "healthy": healthy,
            "python_version": sys.version.split()[0],
            "tools": {
                "edgeforge_core": {"available": True, "version": CORE_VERSION},
                "torch_export_python": {"available": torch_avail, "version": torch_ver},
                "tf_convert_python": {"available": tf_avail, "version": tf_ver},
            },
            "checks": checks,
        },
        "error": None,
    }


def get_evaluation(
    model_id: str,
    run_id: str,
    *,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Load and validate evaluation.json for model_id/run_id per run-record v1.3.0."""
    if not re.match(SAFE_ID_PATTERN, model_id) or not re.match(SAFE_ID_PATTERN, run_id):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid model_id={model_id!r} or run_id={run_id!r}.",
                remediation="Provide safe alphanumeric model_id and run_id identifiers.",
            )
        )
    art_root = (artifacts_root or (PACKAGE_ROOT / "artifacts")).resolve()
    eval_path = art_root / model_id / run_id / "evaluate" / "evaluation.json"
    if not eval_path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Evaluation report not found for {model_id}/{run_id}.",
                remediation=f"Run `edgeforge evaluate {model_id} --run {run_id}` first.",
            )
        )
    try:
        report = EvaluationReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid evaluation.json for {model_id}/{run_id}: {exc}",
                raw_log=str(exc),
                remediation=f"Re-run `edgeforge evaluate {model_id} --run {run_id} --force`.",
            )
        ) from exc
    return report.model_dump(mode="json")


def get_profile(
    model_id: str,
    run_id: str,
    variant: str,
    *,
    artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Load and validate profile.json for model_id/run_id/variant per run-record v1.4.0."""
    if not re.match(SAFE_ID_PATTERN, model_id) or not re.match(SAFE_ID_PATTERN, run_id):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Invalid model_id={model_id!r} or run_id={run_id!r}.",
                remediation="Provide safe alphanumeric model_id and run_id identifiers.",
            )
        )
    if variant not in VALID_PROFILE_VARIANTS:
        supported = ", ".join(VALID_PROFILE_VARIANTS)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Unsupported variant {variant!r}.",
                remediation=f"Specify one of: {supported}.",
            )
        )
    art_root = (artifacts_root or (PACKAGE_ROOT / "artifacts")).resolve()
    profile_dir = art_root / model_id / run_id / "profile"
    variant_path = profile_dir / variant / "profile.json"
    flat_path = profile_dir / "profile.json"
    target_path = variant_path if variant_path.is_file() else flat_path
    if not target_path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Static profile not found for {model_id}/{run_id}/{variant}.",
                remediation=(
                    f"Run `edgeforge profile {model_id} --run {run_id} --variant {variant}` first."
                ),
            )
        )
    try:
        report = ProfileReport.model_validate_json(target_path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"Invalid profile.json for {model_id}/{run_id}/{variant}: {exc}",
                raw_log=str(exc),
                remediation=(
                    f"Re-run `edgeforge profile {model_id} --run {run_id} "
                    f"--variant {variant} --force`."
                ),
            )
        ) from exc
    if report.variant != variant:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"Profile variant mismatch at {target_path.name}: "
                    f"expected {variant!r}, found {report.variant!r}."
                ),
                remediation=(
                    f"Run `edgeforge profile {model_id} --run {run_id} "
                    f"--variant {variant} --force`."
                ),
            )
        )
    return report.model_dump(mode="json")


__all__ = [
    "doctor",
    "get_evaluation",
    "get_profile",
    "list_models",
    "run_stage",
]
