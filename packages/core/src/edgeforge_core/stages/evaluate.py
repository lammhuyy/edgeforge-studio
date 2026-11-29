"""Classification evaluation stage orchestrator separating conversion vs. quantization loss."""

from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.detect_dataset import (
    CocoEvalSample,
    preprocess_detection_evaluation_dataset,
    select_detection_evaluation_dataset,
)
from edgeforge_core.detect_metrics import (
    compute_coco_map50,
    select_recommended_detection_variant,
)
from edgeforge_core.detect_postprocess import DecodedDetection, decode_split_outputs
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    EvaluateCliData,
    EvaluateCliEnvelope,
    StructuredError,
    build_stage_failure_error,
)
from edgeforge_core.eval_dataset import (
    EvaluationDatasetPlan,
    preprocess_evaluation_dataset,
    select_evaluation_dataset,
)
from edgeforge_core.eval_metrics import (
    compute_accuracy_loss,
    compute_classification_metrics,
    format_evaluation_summary,
)
from edgeforge_core.manifest import OutputTensorSpec, ZooModelManifest, load_zoo_model_by_id
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    ArtifactDigest,
    ConversionLossRecord,
    DatasetProvenance,
    EvaluationReport,
    QuantizationLossRecord,
    RunStageManifest,
    SourceExecutionDevice,
    ToolchainLock,
    VariantEvaluationRecord,
    VariantName,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.quantize_collapse import inspect_multi_output_quantization
from edgeforge_core.stages.runner import TorchEvalWorkerRequest, run_torch_eval_worker
from edgeforge_core.store import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_text,
    compute_sha256,
)
from edgeforge_core.workers.litert_eval_worker import (
    LitertFixtureContext,
    evaluate_tflite_in_pool,
    evaluate_tflite_multi_output_in_pool,
    resolve_effective_workers,
)
from edgeforge_core.zoo.entrypoints import (
    TEST_FIXTURE_EVAL_ENTRYPOINTS,
    PyTorchEntrypointError,
    ensure_pytorch_entrypoint_enabled,
)

CANONICAL_VARIANT_ORDER: tuple[VariantName, ...] = (
    "fp32",
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
)


@dataclass(frozen=True)
class _ResolvedVariantArtifact:
    variant: VariantName
    path: Path
    digest: ArtifactDigest
    mcu_deployable: bool
    mcu_deployable_reason: str
    is_fixture_artifact: bool


def _parse_manifest_timestamp(manifest_file: Path) -> datetime:
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        raw_ts = payload.get("timestamp_utc")
        if isinstance(raw_ts, str) and raw_ts:
            normalized = raw_ts[:-1] + "+00:00" if raw_ts.endswith("Z") else raw_ts
            dt = datetime.fromisoformat(normalized)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except (OSError, json.JSONDecodeError, ValueError):
        pass
    return datetime.fromtimestamp(manifest_file.stat().st_mtime, tz=UTC)


def _find_latest_stage_manifest(
    artifacts_root: Path,
    model_id: str,
    stage: str,
    *,
    exclude_run_id: str | None = None,
) -> tuple[str, Path] | None:
    model_dir = artifacts_root / model_id
    if not model_dir.is_dir():
        return None
    candidates: list[tuple[datetime, int, str, Path]] = []
    for run_dir in model_dir.iterdir():
        if not run_dir.is_dir():
            continue
        if exclude_run_id is not None and run_dir.name == exclude_run_id:
            continue
        manifest_file = run_dir / stage / "manifest.json"
        if manifest_file.is_file():
            ts = _parse_manifest_timestamp(manifest_file)
            candidates.append((ts, manifest_file.stat().st_mtime_ns, run_dir.name, manifest_file))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    latest = candidates[-1]
    return latest[2], latest[3]


def _resolve_weights_path(manifest: ZooModelManifest, workspace_root: Path) -> Path:
    raw = Path(manifest.source.weights.location)
    candidate = raw if raw.is_absolute() else (workspace_root / raw)
    if not candidate.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Source weights file not found at {candidate}.",
                remediation=(
                    "Provision local uncommitted weights at manifest source.weights.location "
                    "(see data/README.md and scripts/setup_venvs.sh --yolov8n-only)."
                ),
            )
        )
    expected_sha = manifest.source.weights.sha256
    if expected_sha:
        actual_sha = compute_sha256(candidate)
        if actual_sha != expected_sha:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"Source weights SHA-256 mismatch for {candidate.name} "
                        f"(expected {expected_sha[:12]}, got {actual_sha[:12]})."
                    ),
                    remediation="Restore verified source weights matching manifest sha256.",
                )
            )
    return candidate


def _verify_artifact_file(
    digest: ArtifactDigest,
    workspace_root: Path,
    model_id: str,
) -> Path:
    raw_p = Path(digest.path_rel)
    path = raw_p if raw_p.is_absolute() else (workspace_root / raw_p)
    if not path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Required model artifact {digest.name!r} missing at {digest.path_rel}.",
                remediation=f"Re-run `edgeforge convert {model_id}` and `edgeforge quantize`.",
            )
        )
    actual_sha = compute_sha256(path)
    if actual_sha != digest.sha256:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Artifact {digest.name!r} failed SHA-256 verification "
                    f"(expected {digest.sha256[:12]}, got {actual_sha[:12]})."
                ),
                remediation=f"Re-run `edgeforge convert {model_id} --force` and `quantize`.",
            )
        )
    return path


def _resolve_run_variants(
    *,
    artifacts_root: Path,
    workspace_root: Path,
    model_id: str,
    run_id: str | None,
) -> tuple[str, list[_ResolvedVariantArtifact]]:
    """Resolve run_id and verify FP32 convert baseline plus all available quantized variants."""
    if run_id is not None:
        active_run_id = run_id
        conv_manifest_path = artifacts_root / model_id / active_run_id / "convert" / "manifest.json"
        if not conv_manifest_path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"No completed convert baseline found for {model_id!r} "
                        f"under run_id={active_run_id!r}."
                    ),
                    remediation=(
                        f"Run `edgeforge convert {model_id} --run-id {active_run_id}` and "
                        f"`edgeforge quantize {model_id} --run-id {active_run_id}` first."
                    ),
                )
            )
    else:
        found = _find_latest_stage_manifest(
            artifacts_root, model_id, "quantize"
        ) or _find_latest_stage_manifest(artifacts_root, model_id, "convert")
        if found is None:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"No completed convert or quantize run found for model {model_id!r}.",
                    remediation=(
                        f"Run `edgeforge convert {model_id}` and `edgeforge quantize {model_id}` "
                        "before evaluating."
                    ),
                )
            )
        active_run_id = found[0]
        conv_manifest_path = artifacts_root / model_id / active_run_id / "convert" / "manifest.json"
        if not conv_manifest_path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(f"Convert baseline manifest missing for {model_id}/{active_run_id}."),
                    remediation=f"Run `edgeforge convert {model_id} --run-id {active_run_id}`.",
                )
            )

    try:
        conv_manifest = RunStageManifest.model_validate_json(
            conv_manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:  # noqa: BLE001
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Corrupted convert manifest for {model_id}/{active_run_id}: {exc}",
                raw_log=str(exc),
                remediation=f"Re-run `edgeforge convert {model_id} --force`.",
            )
        ) from exc

    outputs_by_name = {item.name: item for item in conv_manifest.outputs}
    fp32_digest = outputs_by_name.get("fp32_tflite")
    if fp32_digest is None:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Convert manifest for {model_id}/{active_run_id} is missing 'fp32_tflite'."
                ),
                remediation=f"Re-run `edgeforge convert {model_id} --force`.",
            )
        )

    fp32_path = _verify_artifact_file(fp32_digest, workspace_root, model_id)
    fp32_is_fixture = str(conv_manifest.tool_versions.get("tensorflow", "")).endswith("-fixture")
    resolved_by_variant: dict[VariantName, _ResolvedVariantArtifact] = {
        "fp32": _ResolvedVariantArtifact(
            variant="fp32",
            path=fp32_path,
            digest=fp32_digest,
            mcu_deployable=False,
            mcu_deployable_reason="FP32 baseline uses floating-point weights and activations",
            is_fixture_artifact=fp32_is_fixture,
        )
    }

    quant_manifest_path = artifacts_root / model_id / active_run_id / "quantize" / "manifest.json"
    quant_manifests: list[RunStageManifest] = []
    if quant_manifest_path.is_file():
        try:
            quant_manifests.append(
                RunStageManifest.model_validate_json(
                    quant_manifest_path.read_text(encoding="utf-8")
                )
            )
        except Exception as exc:  # noqa: BLE001
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"Corrupted quantize manifest for {model_id}/{active_run_id}: {exc}",
                    raw_log=str(exc),
                    remediation=(
                        f"Re-run `edgeforge quantize {model_id} --run-id {active_run_id} --force`."
                    ),
                )
            ) from exc
    else:
        for mode_name in ("fp16", "int8_dynamic", "int8_full", "int8_full_floatio"):
            sub_manifest_path = (
                artifacts_root
                / model_id
                / active_run_id
                / f"quantize_{mode_name}"
                / "manifest.json"
            )
            if not sub_manifest_path.is_file():
                continue
            try:
                quant_manifests.append(
                    RunStageManifest.model_validate_json(
                        sub_manifest_path.read_text(encoding="utf-8")
                    )
                )
            except Exception as exc:  # noqa: BLE001
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="evaluate",
                        message=(
                            f"Corrupted quantize_{mode_name} manifest for "
                            f"{model_id}/{active_run_id}: {exc}"
                        ),
                        raw_log=str(exc),
                        remediation=(
                            f"Re-run `edgeforge quantize {model_id} "
                            f"--run-id {active_run_id} --modes {mode_name} --force`."
                        ),
                    )
                ) from exc

    for q_manifest in quant_manifests:
        q_is_fixture = str(q_manifest.tool_versions.get("tensorflow", "")).endswith("-fixture")
        for q_var in q_manifest.variants or []:
            if q_var.variant == "fp32":
                continue
            v_digest = ArtifactDigest(
                name=f"{q_var.variant}_tflite",
                path_rel=q_var.tflite_path_rel,
                sha256=q_var.model_sha256,
                size_bytes=q_var.file_size_bytes,
            )
            v_path = _verify_artifact_file(v_digest, workspace_root, model_id)
            resolved_by_variant[q_var.variant] = _ResolvedVariantArtifact(
                variant=q_var.variant,
                path=v_path,
                digest=v_digest,
                mcu_deployable=q_var.mcu_deployable,
                mcu_deployable_reason=q_var.mcu_deployable_reason,
                is_fixture_artifact=q_is_fixture,
            )

    ordered = [resolved_by_variant[v] for v in CANONICAL_VARIANT_ORDER if v in resolved_by_variant]
    return active_run_id, ordered


def _emit_progress(enabled: bool, message: str) -> None:
    if not enabled:
        return
    sys.stderr.write(message.rstrip("\n") + "\n")
    sys.stderr.flush()


def _make_variant_progress_callback(
    *,
    enabled: bool,
    variant: VariantName,
    workers_count: int,
) -> Callable[[int, int], None] | None:
    if not enabled:
        return None

    def _on_progress(done: int, total: int) -> None:
        pct = 100.0 * done / total if total > 0 else 100.0
        _emit_progress(
            True,
            f"[evaluate] {variant} (CPU, {workers_count} workers): "
            f"{done}/{total} samples ({pct:.1f}%)",
        )

    return _on_progress


def _build_fixture_context_if_applicable(
    rv: _ResolvedVariantArtifact,
    *,
    manifest: ZooModelManifest,
    weights_path: Path,
) -> LitertFixtureContext | None:
    entrypoint_name = manifest.source.entrypoint.split(":")[-1]
    is_synthetic_collapsed = entrypoint_name == "collapsed_det_test" and rv.variant == "int8_full"
    if (
        rv.is_fixture_artifact and entrypoint_name in TEST_FIXTURE_EVAL_ENTRYPOINTS
    ) or is_synthetic_collapsed:
        return LitertFixtureContext(
            variant=rv.variant,
            weights_path=str(weights_path),
            entrypoint=manifest.source.entrypoint,
        )
    return None


def _build_locked_eval_tool_versions(lock: ToolchainLock) -> dict[str, str]:
    versions: dict[str, str] = {"edgeforge_core": CORE_VERSION}
    for env_name in ("core", "torch-export"):
        env_spec = lock.environments.get(env_name)
        if env_spec is None:
            continue
        versions[f"{env_name}.python"] = env_spec.python_version
        for pkg_name, pkg_ver in env_spec.packages.items():
            versions[f"{env_name}.{pkg_name}"] = pkg_ver
    return versions


def _compute_evaluate_stage_input_hash(
    store: ArtifactStore,
    *,
    manifest: ZooModelManifest,
    stage_inputs: list[ArtifactDigest],
    dataset_provenance: DatasetProvenance,
    dataset_sha256: str,
    resolved_variants: list[_ResolvedVariantArtifact],
    lock: ToolchainLock,
) -> str:
    """Compute canonical SHA-256 input hash excluding worker count and run_id."""
    output_meta: dict[str, Any] = {
        "kind": manifest.output.kind,
        "num_classes": manifest.output.num_classes,
        "labels": manifest.output.labels,
    }
    if manifest.output.tensors is not None:
        output_meta["tensors"] = [s.model_dump(mode="json") for s in manifest.output.tensors]
    if manifest.output.postprocess is not None:
        output_meta["postprocess"] = manifest.output.postprocess.model_dump(mode="json")

    manifest_subset: dict[str, Any] = {
        "task": manifest.task,
        "entrypoint": manifest.source.entrypoint,
        "source_framework": manifest.source.framework,
        "input": manifest.input.model_dump(mode="json"),
        "preprocess": manifest.preprocess.model_dump(mode="json"),
        "output": output_meta,
        "quantization": {
            "leak_policy": manifest.quantization.leak_policy,
            "min_unique_bins": manifest.quantization.min_unique_bins,
        },
        "evaluation_dataset": {
            "split": dataset_provenance.split,
            "count": dataset_provenance.sample_count,
            "name": dataset_provenance.name,
            "is_fallback_dataset": dataset_provenance.is_fallback_dataset,
            "fallback_label": dataset_provenance.fallback_label,
            "is_subset": dataset_provenance.is_subset,
            "subset_label": dataset_provenance.subset_label,
            "dataset_sha256": dataset_sha256,
        },
        "metrics": manifest.metrics,
        "variants": [
            {
                "variant": rv.variant,
                "mcu_deployable": rv.mcu_deployable,
                "mcu_deployable_reason": rv.mcu_deployable_reason,
                "is_fixture_artifact": rv.is_fixture_artifact,
            }
            for rv in resolved_variants
        ],
    }
    return store.compute_stage_input_hash(
        stage="evaluate",
        model_id=manifest.id,
        input_digests=stage_inputs,
        manifest_subset=manifest_subset,
        tool_versions=_build_locked_eval_tool_versions(lock),
        seed=manifest.datasets.evaluation.seed,
    )


def _save_npy_atomic(path: Path, arr: NDArray[np.float32]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    os.replace(tmp_path, path)
    return path


def _resolve_detection_output_names(output_specs: list[OutputTensorSpec]) -> tuple[str, str]:
    boxes_name: str | None = None
    scores_name: str | None = None
    for spec in output_specs:
        if spec.role == "boxes_norm":
            boxes_name = spec.name
        elif spec.role == "class_scores":
            scores_name = spec.name
    if boxes_name is None and len(output_specs) >= 1:
        boxes_name = output_specs[0].name
    if scores_name is None and len(output_specs) >= 2:
        scores_name = output_specs[1].name
    if boxes_name is None or scores_name is None:
        raise ValueError("Detection evaluation requires two output tensor specs (boxes, scores).")
    return boxes_name, scores_name


def _decode_detection_outputs(
    outputs_by_name: dict[str, NDArray[np.float32]],
    samples: list[CocoEvalSample],
    manifest: ZooModelManifest,
) -> dict[int, list[DecodedDetection]]:
    if not manifest.output.tensors or manifest.output.postprocess is None:
        raise ValueError("Detection manifest must define output.tensors and output.postprocess.")
    boxes_name, scores_name = _resolve_detection_output_names(manifest.output.tensors)
    boxes_batch = outputs_by_name[boxes_name]
    scores_batch = outputs_by_name[scores_name]
    post = manifest.output.postprocess
    _, input_h, input_w, _ = manifest.input.shape
    raw_resize = manifest.preprocess.resize_mode
    resize_mode: str = (
        raw_resize if raw_resize in ("letterbox", "bilinear", "none") else "letterbox"
    )

    decoded: dict[int, list[DecodedDetection]] = {}
    for idx, sample in enumerate(samples):
        decoded[sample.image_id] = decode_split_outputs(
            boxes_batch[idx],
            scores_batch[idx],
            conf_threshold=post.eval_conf_threshold,
            iou_threshold=post.eval_iou_threshold,
            max_detections=post.max_detections,
            input_width=input_w,
            input_height=input_h,
            orig_width=sample.orig_width,
            orig_height=sample.orig_height,
            resize_mode=resize_mode,  # type: ignore[arg-type]
            box_format=post.box_format,
        )
    return decoded


def _try_restore_cached_evaluate(
    store: ArtifactStore,
    *,
    cached: dict[str, Any],
    active_run_id: str,
    stage_dir: Path,
    tmp_dir: Path,
) -> (
    tuple[
        EvaluationReport,
        ArtifactDigest,
        ArtifactDigest,
        dict[str, str],
        SourceExecutionDevice,
    ]
    | None
):
    """Restore verified CAS evaluation outputs, rewriting run_id & summary.md on cross-run hits."""
    outputs_raw = cached.get("outputs")
    tool_versions_raw = cached.get("tool_versions")
    if not isinstance(outputs_raw, list) or not isinstance(tool_versions_raw, dict):
        return None
    by_name = {
        entry["name"]: entry
        for entry in outputs_raw
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }
    if "evaluation_json" not in by_name or "evaluation_summary" not in by_name:
        return None

    eval_sha = str(by_name["evaluation_json"].get("sha256") or "")
    summary_sha = str(by_name["evaluation_summary"].get("sha256") or "")
    if len(eval_sha) != 64 or len(summary_sha) != 64:
        return None

    try:
        eval_blob = store.cas_blob_path(eval_sha)
        summary_blob = store.cas_blob_path(summary_sha)
        if not eval_blob.is_file() or compute_sha256(eval_blob) != eval_sha:
            return None
        if not summary_blob.is_file() or compute_sha256(summary_blob) != summary_sha:
            return None

        cached_report = EvaluationReport.model_validate_json(eval_blob.read_text(encoding="utf-8"))
        if cached_report.run_id == active_run_id:
            report = cached_report
            eval_digest = store.restore_cas_output(
                eval_sha, "evaluation_json", stage_dir / "evaluation.json"
            )
            summary_digest = store.restore_cas_output(
                summary_sha, "evaluation_summary", stage_dir / "summary.md"
            )
        else:
            report = cached_report.model_copy(update={"run_id": active_run_id})
            summary_text = format_evaluation_summary(report)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            eval_tmp = tmp_dir / "evaluation.json.tmp"
            summary_tmp = tmp_dir / "summary.md.tmp"
            atomic_write_json(eval_tmp, report.model_dump(mode="json"))
            atomic_write_text(summary_tmp, summary_text)
            eval_digest = store.store_stage_output(
                eval_tmp, "evaluation_json", stage_dir / "evaluation.json"
            )
            summary_digest = store.store_stage_output(
                summary_tmp, "evaluation_summary", stage_dir / "summary.md"
            )

        restored_versions = {str(k): str(v) for k, v in tool_versions_raw.items()}
        restored_versions.setdefault("edgeforge_core", CORE_VERSION)
        restored_versions.setdefault("python", platform.python_version())
        raw_src_dev = str(cached.get("source_execution_device") or "cpu")
        src_device: SourceExecutionDevice = "cuda" if raw_src_dev == "cuda" else "cpu"
        return report, eval_digest, summary_digest, restored_versions, src_device
    except (OSError, ValidationError, ValueError, KeyError):
        return None


def _persist_failed_stage(stage_dir: Path, err: StructuredError) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    log_path = stage_dir / "stage.log"
    entry = f"[{utc_now_iso()}] ERROR evaluate: {err.message}\n"
    if not log_path.is_file() or log_path.stat().st_size == 0:
        extra = f"{err.log_excerpt}\n" if err.log_excerpt else ""
        atomic_write_text(log_path, entry + extra)
    else:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry)
    atomic_write_json(stage_dir / "error.json", err.model_dump(mode="json"))


def run_evaluate_stage(
    model_id: str,
    *,
    run_id: str | None = None,
    workers: int | None = None,
    force: bool = False,
    progress: bool = False,
    workspace_root: Path | None = None,
    zoo_root: Path | None = None,
    artifacts_root: Path | None = None,
    toolchain_lock_path: Path | None = None,
    torch_python: str | None = None,
) -> EvaluateCliEnvelope:
    """Evaluate all available precision variants of a classification model."""
    if run_id is not None and not re.match(SAFE_ID_PATTERN, run_id):
        return EvaluateCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid run_id {run_id!r}.",
                remediation="Provide a safe alphanumeric run_id without path separators.",
            ),
        )
    if workers is not None and workers < 1:
        return EvaluateCliEnvelope(
            ok=False,
            data=None,
            error=build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid workers count {workers}: must be >= 1.",
                remediation="Pass a positive integer for --workers (e.g., --workers 4).",
            ),
        )

    ws_root = (workspace_root or PACKAGE_ROOT).resolve()
    art_root = (artifacts_root or (ws_root / "artifacts")).resolve()
    store = ArtifactStore(art_root, workspace_root=ws_root)
    stage_dir: Path | None = None
    tmp_dir: Path | None = None
    t_stage_start = time.monotonic()

    try:
        manifest, manifest_path = load_zoo_model_by_id(model_id, zoo_dir=zoo_root)
        if manifest.task not in ("classification", "detection"):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"Model {manifest.id!r} declares task={manifest.task!r}; "
                        "only 'classification' and 'detection' evaluation are supported."
                    ),
                    remediation=(
                        "Select a classification or object-detection zoo model for evaluation."
                    ),
                )
            )
        if manifest.task == "detection" and (
            not manifest.output.tensors or manifest.output.postprocess is None
        ):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"Detection model {manifest.id!r} must declare output.tensors "
                        "and output.postprocess in its zoo manifest."
                    ),
                    remediation="Add output.tensors and output.postprocess to the zoo YAML.",
                )
            )
        if manifest.source.framework == "pytorch":
            try:
                ensure_pytorch_entrypoint_enabled(manifest.source.entrypoint)
            except PyTorchEntrypointError as exc:
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="evaluate",
                        message=str(exc),
                        raw_log=str(exc),
                        remediation=exc.remediation,
                    )
                ) from exc

        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        if run_id is not None and (art_root / manifest.id / run_id).is_dir():
            stage_dir = store.stage_dir(manifest.id, run_id, "evaluate")

        weights_path = _resolve_weights_path(manifest, ws_root)

        active_run_id, resolved_variants = _resolve_run_variants(
            artifacts_root=art_root,
            workspace_root=ws_root,
            model_id=manifest.id,
            run_id=run_id,
        )

        stage_dir = store.stage_dir(manifest.id, active_run_id, "evaluate")
        tmp_dir = art_root / manifest.id / active_run_id / ".tmp_evaluate"

        manifest_digest = ArtifactDigest(
            name="zoo_manifest",
            path_rel=store.relative_path(manifest_path),
            sha256=compute_sha256(manifest_path),
            size_bytes=manifest_path.stat().st_size,
        )
        weights_digest = ArtifactDigest(
            name="source_weights",
            path_rel=store.relative_path(weights_path),
            sha256=compute_sha256(weights_path),
            size_bytes=weights_path.stat().st_size,
        )
        stage_inputs = [manifest_digest, weights_digest, *(rv.digest for rv in resolved_variants)]

        cls_plan: EvaluationDatasetPlan | None = None
        det_samples: list[CocoEvalSample] | None = None
        det_annotations_path: Path | None = None
        if manifest.task == "classification":
            cls_plan = select_evaluation_dataset(manifest)
            dataset_provenance = cls_plan.provenance
            dataset_sha256 = cls_plan.dataset_sha256
        else:
            det_samples, dataset_provenance, det_annotations_path = (
                select_detection_evaluation_dataset(manifest)
            )
            dataset_sha256 = dataset_provenance.dataset_sha256 or compute_sha256(
                det_annotations_path
            )

        effective_workers = resolve_effective_workers(workers, dataset_provenance.sample_count)
        stage_input_hash = _compute_evaluate_stage_input_hash(
            store,
            manifest=manifest,
            stage_inputs=stage_inputs,
            dataset_provenance=dataset_provenance,
            dataset_sha256=dataset_sha256,
            resolved_variants=resolved_variants,
            lock=lock,
        )

        if not force:
            cached_entry = store.lookup_stage_cache(stage_input_hash)
            if cached_entry is not None:
                restored = _try_restore_cached_evaluate(
                    store,
                    cached=cached_entry,
                    active_run_id=active_run_id,
                    stage_dir=stage_dir,
                    tmp_dir=tmp_dir,
                )
                if restored is not None:
                    (
                        cached_report,
                        eval_digest,
                        summary_digest,
                        cached_versions,
                        cached_src_device,
                    ) = restored
                    stage_outputs = [eval_digest, summary_digest]
                    _emit_progress(
                        progress,
                        f"[evaluate] cache hit ({stage_input_hash[:12]}): "
                        "restored cached evaluation",
                    )
                    prior_found = _find_latest_stage_manifest(art_root, manifest.id, "evaluate")
                    rerun_cmp = compute_rerun_comparison(
                        stage_outputs, prior_found[1] if prior_found else None
                    )
                    duration_sec = round(max(0.0, time.monotonic() - t_stage_start), 4)
                    cached_params: dict[str, Any] = {
                        "execution_device": "cpu",
                        "source_execution_device": cached_src_device,
                        "workers": effective_workers,
                        "dataset_name": dataset_provenance.name,
                        "dataset_split": dataset_provenance.split,
                        "dataset_sha256": dataset_sha256,
                        "is_fallback_dataset": dataset_provenance.is_fallback_dataset,
                        "is_subset": dataset_provenance.is_subset,
                        "subset_label": dataset_provenance.subset_label,
                        "variants": [rv.variant for rv in resolved_variants],
                        "stage_input_hash": stage_input_hash,
                        "cache_hit": True,
                    }
                    if cached_report.recommended_variant is not None:
                        cached_params["recommended_variant"] = cached_report.recommended_variant
                    cached_manifest = RunStageManifest(
                        schema_version="1.3.0",
                        model_id=manifest.id,
                        run_id=active_run_id,
                        stage="evaluate",
                        inputs=stage_inputs,
                        outputs=stage_outputs,
                        tool_versions=cached_versions,
                        parameters=cached_params,
                        seed=manifest.datasets.evaluation.seed,
                        git=git_info,
                        timestamp_utc=utc_now_iso(),
                        duration_sec=duration_sec,
                        rerun_comparison=rerun_cmp,
                    )
                    atomic_write_json(
                        stage_dir / "manifest.json", cached_manifest.model_dump(mode="json")
                    )
                    (stage_dir / "error.json").unlink(missing_ok=True)
                    ArtifactStore.cleanup_scratch_dir(tmp_dir)
                    return EvaluateCliEnvelope(
                        schema_version="1.3.0",
                        command="evaluate",
                        ok=True,
                        data=EvaluateCliData(
                            evaluation_path_rel=eval_digest.path_rel,
                            evaluation=cached_report,
                            summary_path_rel=summary_digest.path_rel,
                            manifest=cached_manifest,
                        ),
                        error=None,
                    )

        tmp_dir.mkdir(parents=True, exist_ok=True)
        if manifest.task == "classification":
            assert cls_plan is not None
            eval_data = preprocess_evaluation_dataset(
                cls_plan,
                manifest,
                dest_npy_path=tmp_dir / "eval_samples_nhwc.npy",
            )
            samples_npy_path = eval_data.samples_npy_path
            samples_nhwc_arr = eval_data.samples_nhwc
        else:
            assert det_samples is not None
            det_sample_paths = preprocess_detection_evaluation_dataset(
                manifest,
                det_samples,
                tmp_dir / "preprocessed_samples",
            )
            stacked_det = np.stack(
                [np.load(p, allow_pickle=False).astype(np.float32) for p in det_sample_paths],
                axis=0,
            ).astype(np.float32)
            samples_npy_path = _save_npy_atomic(tmp_dir / "eval_samples_nhwc.npy", stacked_det)
            samples_nhwc_arr = stacked_det

        # Baseline 1: source-framework FP32 in isolated torch-export subprocess
        _emit_progress(
            progress,
            f"[evaluate] source FP32 ({manifest.source.framework}): "
            f"evaluating {dataset_provenance.sample_count} samples...",
        )
        src_logits_path = tmp_dir / "source_fp32_logits.npy"
        src_npz_path = tmp_dir / "source_fp32_outputs.npz" if manifest.task == "detection" else None
        output_specs_dicts = (
            [spec.model_dump(mode="json") for spec in manifest.output.tensors]
            if manifest.output.tensors is not None
            else None
        )
        src_req = TorchEvalWorkerRequest(
            model_id=manifest.id,
            run_id=active_run_id,
            seed=manifest.datasets.evaluation.seed,
            entrypoint=manifest.source.entrypoint,
            weights_path=str(weights_path),
            input_shape_nhwc=manifest.input.shape,
            layout_source=manifest.input.layout_source,
            num_classes=manifest.output.num_classes,
            samples_npy_path=str(samples_npy_path),
            output_logits_npy_path=str(src_logits_path),
            output_tensors_npz_path=str(src_npz_path) if src_npz_path is not None else None,
            output_specs=output_specs_dicts,
            log_file_path=str(stage_dir / "stage.log"),
        )
        src_event = run_torch_eval_worker(
            src_req,
            tmp_dir / "evaluate_source_fp32.request.json",
            python_executable=torch_python,
        )
        raw_src_device = str(src_event.payload.get("source_execution_device") or "cpu")
        src_device: SourceExecutionDevice = "cuda" if raw_src_device == "cuda" else "cpu"
        src_wall_sec = round(max(0.0, float(src_event.payload.get("eval_wall_time_sec", 0.0))), 4)
        _emit_progress(
            progress,
            f"[evaluate] source FP32 ({src_device}): done in {src_wall_sec:.2f}s",
        )

        # Baseline 2 + quantized variants: CPU-only LiteRT ProcessPoolExecutor evaluation
        fp32_resolved = resolved_variants[0]
        fp32_size_bytes = fp32_resolved.digest.size_bytes
        recommended_variant: VariantName | None = None
        recommended_variant_reason: str | None = None

        if manifest.task == "classification":
            src_logits = np.load(src_logits_path, allow_pickle=False).astype(np.float32)
            src_metrics = compute_classification_metrics(src_logits, eval_data.labels)
            cls_results_raw: list[tuple[_ResolvedVariantArtifact, NDArray[np.float32], float]] = []
            for rv in resolved_variants:
                fixture_ctx = _build_fixture_context_if_applicable(
                    rv, manifest=manifest, weights_path=weights_path
                )
                progress_cb = _make_variant_progress_callback(
                    enabled=progress,
                    variant=rv.variant,
                    workers_count=effective_workers,
                )
                v_logits, v_wall, _ = evaluate_tflite_in_pool(
                    rv.path,
                    samples_nhwc_arr,
                    workers=effective_workers,
                    fixture_context=fixture_ctx,
                    progress_callback=progress_cb,
                )
                cls_results_raw.append((rv, v_logits, v_wall))

            fp32_cls_metrics = compute_classification_metrics(
                cls_results_raw[0][1], eval_data.labels
            )
            conv_abs_drop, conv_rel_drop = compute_accuracy_loss(
                src_metrics.top1, fp32_cls_metrics.top1
            )
            conversion_loss = ConversionLossRecord(
                source_framework=manifest.source.framework,
                metric_name="top1",
                source_fp32_value=src_metrics.top1,
                tflite_fp32_value=fp32_cls_metrics.top1,
                absolute_drop_pp=conv_abs_drop,
                relative_drop_pct=conv_rel_drop,
                source_execution_device=src_device,
                source_eval_wall_time_sec=src_wall_sec,
                source_metrics=src_metrics,
            )

            variant_records: list[VariantEvaluationRecord] = []
            for rv, v_logits, v_wall in cls_results_raw:
                v_metrics = compute_classification_metrics(v_logits, eval_data.labels)
                if rv.variant == "fp32":
                    q_abs, q_rel = 0.0, 0.0
                    comp_ratio = 1.0
                else:
                    q_abs, q_rel = compute_accuracy_loss(fp32_cls_metrics.top1, v_metrics.top1)
                    comp_ratio = round(fp32_size_bytes / rv.digest.size_bytes, 4)

                variant_records.append(
                    VariantEvaluationRecord(
                        variant=rv.variant,
                        model_sha256=rv.digest.sha256,
                        metrics=v_metrics,
                        primary_metric_name="top1",
                        quantization_loss=QuantizationLossRecord(
                            baseline_variant="fp32",
                            absolute_drop_pp=q_abs,
                            relative_drop_pct=q_rel,
                        ),
                        file_size_bytes=rv.digest.size_bytes,
                        compression_ratio=comp_ratio,
                        eval_wall_time_sec=v_wall,
                        mcu_deployable=rv.mcu_deployable,
                        mcu_deployable_reason=rv.mcu_deployable_reason,
                    )
                )

            report = EvaluationReport(
                schema_version="1.3.0",
                model_id=manifest.id,
                run_id=active_run_id,
                task="classification",
                execution_device="cpu",
                dataset_provenance=dataset_provenance,
                conversion_loss=conversion_loss,
                variants=variant_records,
            )
        else:
            assert det_samples is not None
            assert det_annotations_path is not None
            assert src_npz_path is not None
            assert output_specs_dicts is not None
            assert manifest.output.tensors is not None

            with np.load(src_npz_path, allow_pickle=False) as src_npz:
                src_outputs = {
                    name: np.asarray(src_npz[name], dtype=np.float32) for name in src_npz.files
                }
            evaluated_ids = [s.image_id for s in det_samples]
            src_decoded = _decode_detection_outputs(src_outputs, det_samples, manifest)
            src_det_metrics = compute_coco_map50(
                det_annotations_path, src_decoded, evaluated_image_ids=evaluated_ids
            )

            det_results_raw: list[
                tuple[
                    _ResolvedVariantArtifact,
                    dict[str, NDArray[np.float32]],
                    dict[str, int],
                    float,
                ]
            ] = []
            for rv in resolved_variants:
                fixture_ctx = _build_fixture_context_if_applicable(
                    rv, manifest=manifest, weights_path=weights_path
                )
                progress_cb = _make_variant_progress_callback(
                    enabled=progress,
                    variant=rv.variant,
                    workers_count=effective_workers,
                )
                v_outputs, v_unique_counts, v_wall, _ = evaluate_tflite_multi_output_in_pool(
                    rv.path,
                    samples_nhwc_arr,
                    output_specs=output_specs_dicts,
                    workers=effective_workers,
                    fixture_context=fixture_ctx,
                    progress_callback=progress_cb,
                )
                det_results_raw.append((rv, v_outputs, v_unique_counts, v_wall))

            fp32_det_outputs = det_results_raw[0][1]
            fp32_decoded = _decode_detection_outputs(fp32_det_outputs, det_samples, manifest)
            fp32_det_metrics = compute_coco_map50(
                det_annotations_path, fp32_decoded, evaluated_image_ids=evaluated_ids
            )
            conv_abs_drop, conv_rel_drop = compute_accuracy_loss(
                src_det_metrics.map50, fp32_det_metrics.map50
            )
            conversion_loss = ConversionLossRecord(
                source_framework=manifest.source.framework,
                metric_name="mAP@50",
                source_fp32_value=src_det_metrics.map50,
                tflite_fp32_value=fp32_det_metrics.map50,
                absolute_drop_pp=conv_abs_drop,
                relative_drop_pct=conv_rel_drop,
                source_execution_device=src_device,
                source_eval_wall_time_sec=src_wall_sec,
                source_metrics=src_det_metrics,
            )

            variant_records = []
            for rv, v_outputs, v_unique_counts, v_wall in det_results_raw:
                v_decoded = _decode_detection_outputs(v_outputs, det_samples, manifest)
                v_det_metrics = compute_coco_map50(
                    det_annotations_path, v_decoded, evaluated_image_ids=evaluated_ids
                )
                output_reports, collapse_detected = inspect_multi_output_quantization(
                    rv.path,
                    output_specs=manifest.output.tensors,
                    fp32_outputs=fp32_det_outputs,
                    variant_outputs=v_outputs,
                    unique_quantized_counts=v_unique_counts,
                    min_unique_bins=manifest.quantization.min_unique_bins,
                )
                if rv.variant == "fp32":
                    q_abs, q_rel = 0.0, 0.0
                    comp_ratio = 1.0
                else:
                    q_abs, q_rel = compute_accuracy_loss(
                        fp32_det_metrics.map50, v_det_metrics.map50
                    )
                    comp_ratio = round(fp32_size_bytes / rv.digest.size_bytes, 4)

                variant_records.append(
                    VariantEvaluationRecord(
                        variant=rv.variant,
                        model_sha256=rv.digest.sha256,
                        metrics=v_det_metrics,
                        primary_metric_name="mAP@50",
                        quantization_loss=QuantizationLossRecord(
                            baseline_variant="fp32",
                            absolute_drop_pp=q_abs,
                            relative_drop_pct=q_rel,
                        ),
                        file_size_bytes=rv.digest.size_bytes,
                        compression_ratio=comp_ratio,
                        eval_wall_time_sec=v_wall,
                        mcu_deployable=rv.mcu_deployable,
                        mcu_deployable_reason=rv.mcu_deployable_reason,
                        output_tensors=output_reports,
                        collapse_detected=collapse_detected,
                    )
                )

            rec_name, rec_reason = select_recommended_detection_variant(
                variant_records, fp32_map50=fp32_det_metrics.map50
            )
            recommended_variant = rec_name  # type: ignore[assignment]
            recommended_variant_reason = rec_reason

            report = EvaluationReport(
                schema_version="1.5.0",
                model_id=manifest.id,
                run_id=active_run_id,
                task="detection",
                execution_device="cpu",
                dataset_provenance=dataset_provenance,
                conversion_loss=conversion_loss,
                variants=variant_records,
                recommended_variant=recommended_variant,
                recommended_variant_reason=recommended_variant_reason,
            )
        summary_text = format_evaluation_summary(report)

        eval_tmp = tmp_dir / "evaluation.json.tmp"
        summary_tmp = tmp_dir / "summary.md.tmp"
        atomic_write_json(eval_tmp, report.model_dump(mode="json"))
        atomic_write_text(summary_tmp, summary_text)

        eval_digest = store.store_stage_output(
            eval_tmp, "evaluation_json", stage_dir / "evaluation.json"
        )
        summary_digest = store.store_stage_output(
            summary_tmp, "evaluation_summary", stage_dir / "summary.md"
        )
        stage_outputs = [eval_digest, summary_digest]

        raw_worker_versions = src_event.payload.get("tool_versions") or {}
        tool_versions: dict[str, str] = {
            "edgeforge_core": CORE_VERSION,
            "python": platform.python_version(),
            "ai-edge-litert": lock.environments["core"].packages.get("ai-edge-litert", "unknown"),
            **{str(k): str(v) for k, v in raw_worker_versions.items()},
        }
        store.save_stage_cache(
            stage_input_hash,
            {
                "schema_version": "1.3.0",
                "stage": "evaluate",
                "model_id": manifest.id,
                "stage_input_hash": stage_input_hash,
                "source_execution_device": src_device,
                "outputs": [item.model_dump(mode="json") for item in stage_outputs],
                "tool_versions": tool_versions,
            },
        )

        prior_found = _find_latest_stage_manifest(art_root, manifest.id, "evaluate")
        rerun_cmp = compute_rerun_comparison(stage_outputs, prior_found[1] if prior_found else None)
        duration_sec = round(max(0.0, time.monotonic() - t_stage_start), 4)

        eval_params: dict[str, Any] = {
            "execution_device": "cpu",
            "source_execution_device": src_device,
            "workers": effective_workers,
            "dataset_name": dataset_provenance.name,
            "dataset_split": dataset_provenance.split,
            "dataset_sha256": dataset_sha256,
            "is_fallback_dataset": dataset_provenance.is_fallback_dataset,
            "is_subset": dataset_provenance.is_subset,
            "subset_label": dataset_provenance.subset_label,
            "variants": [rv.variant for rv in resolved_variants],
            "stage_input_hash": stage_input_hash,
            "cache_hit": False,
        }
        if recommended_variant is not None:
            eval_params["recommended_variant"] = recommended_variant

        stage_manifest = RunStageManifest(
            schema_version="1.3.0",
            model_id=manifest.id,
            run_id=active_run_id,
            stage="evaluate",
            inputs=stage_inputs,
            outputs=stage_outputs,
            tool_versions=tool_versions,
            parameters=eval_params,
            seed=manifest.datasets.evaluation.seed,
            git=git_info,
            timestamp_utc=utc_now_iso(),
            duration_sec=duration_sec,
            rerun_comparison=rerun_cmp,
        )
        atomic_write_json(stage_dir / "manifest.json", stage_manifest.model_dump(mode="json"))
        (stage_dir / "error.json").unlink(missing_ok=True)
        ArtifactStore.cleanup_scratch_dir(tmp_dir)

        return EvaluateCliEnvelope(
            schema_version="1.3.0",
            command="evaluate",
            ok=True,
            data=EvaluateCliData(
                evaluation_path_rel=eval_digest.path_rel,
                evaluation=report,
                summary_path_rel=summary_digest.path_rel,
                manifest=stage_manifest,
            ),
            error=None,
        )
    except EdgeForgeConvertError as exc:
        if tmp_dir is not None:
            ArtifactStore.cleanup_scratch_dir(tmp_dir)
        err = exc.structured_error
        if err.stage != "evaluate" and err.stage != "zoo":
            err = err.model_copy(update={"stage": "evaluate"})
        if stage_dir is not None:
            _persist_failed_stage(stage_dir, err)
        return EvaluateCliEnvelope(ok=False, data=None, error=err)
    except Exception as exc:  # noqa: BLE001 - structured error, never raw traceback
        if tmp_dir is not None:
            ArtifactStore.cleanup_scratch_dir(tmp_dir)
        err = build_stage_failure_error(
            stage="evaluate",
            message=f"Evaluation failed: {type(exc).__name__}: {exc}",
            raw_log=str(exc),
            remediation="Inspect evaluate stage.log and verify model artifacts and dataset layout.",
        )
        if stage_dir is not None:
            _persist_failed_stage(stage_dir, err)
        return EvaluateCliEnvelope(ok=False, data=None, error=err)
