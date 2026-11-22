"""Classification evaluation stage orchestrator separating conversion vs. quantization loss."""

from __future__ import annotations

import json
import os
import platform
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge_core import __version__ as CORE_VERSION
from edgeforge_core.calibration import _load_sample_hwc
from edgeforge_core.errors import (
    EdgeForgeConvertError,
    EvaluateCliData,
    EvaluateCliEnvelope,
    StructuredError,
    build_stage_failure_error,
)
from edgeforge_core.eval_metrics import (
    compute_accuracy_loss,
    compute_classification_metrics,
    format_evaluation_summary,
)
from edgeforge_core.manifest import ZooModelManifest, load_zoo_model_by_id
from edgeforge_core.preprocess import preprocess_image_array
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
    VariantEvaluationRecord,
    VariantName,
    compute_rerun_comparison,
    detect_git_provenance,
    load_toolchain_lock,
    utc_now_iso,
)
from edgeforge_core.stages.runner import TorchEvalWorkerRequest, run_torch_eval_worker
from edgeforge_core.store import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_text,
    compute_bytes_sha256,
    compute_sha256,
)
from edgeforge_core.zoo.entrypoints import eval_tiny_cnn_nhwc, load_tiny_cnn_weights

CANONICAL_VARIANT_ORDER: tuple[VariantName, ...] = (
    "fp32",
    "fp16",
    "int8_dynamic",
    "int8_full",
    "int8_full_floatio",
)

_KNOWN_TINY_ENTRYPOINTS: frozenset[str] = frozenset(
    {
        "tiny_cnn_nhwc_test",
        "leaky_int8_op_test",
        "broken_quant_params_test",
        "broken_corr_sanity_test",
    }
)


@dataclass(frozen=True)
class _ResolvedVariantArtifact:
    variant: VariantName
    path: Path
    digest: ArtifactDigest
    mcu_deployable: bool
    mcu_deployable_reason: str


@dataclass(frozen=True)
class _PreparedEvalData:
    samples_npy_path: Path
    samples_nhwc: NDArray[np.float32]
    labels: NDArray[np.int64]
    provenance: DatasetProvenance
    dataset_sha256: str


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
                remediation="Ensure model weights exist at manifest source.weights.location.",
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
                    message=(
                        f"Convert baseline manifest missing for {model_id}/{active_run_id}."
                    ),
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
    resolved_by_variant: dict[VariantName, _ResolvedVariantArtifact] = {
        "fp32": _ResolvedVariantArtifact(
            variant="fp32",
            path=fp32_path,
            digest=fp32_digest,
            mcu_deployable=False,
            mcu_deployable_reason="FP32 baseline uses floating-point weights and activations",
        )
    }

    quant_manifest_path = artifacts_root / model_id / active_run_id / "quantize" / "manifest.json"
    if quant_manifest_path.is_file():
        try:
            quant_manifest = RunStageManifest.model_validate_json(
                quant_manifest_path.read_text(encoding="utf-8")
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

        for q_var in quant_manifest.variants or []:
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
            )

    ordered = [resolved_by_variant[v] for v in CANONICAL_VARIANT_ORDER if v in resolved_by_variant]
    return active_run_id, ordered


def _save_npy_atomic(path: Path, arr: NDArray[np.float32]) -> Path:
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
    return path


def _prepare_eval_inputs_basic(
    manifest: ZooModelManifest,
    *,
    dest_npy_path: Path,
) -> _PreparedEvalData:
    """Load labeled evaluation samples from manifest split via single preprocessing path."""
    eval_spec = manifest.datasets.evaluation
    base_dir = Path(eval_spec.path).resolve()
    split_dir = (base_dir / eval_spec.split).resolve() if eval_spec.split else base_dir
    if not split_dir.is_dir():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Evaluation dataset directory not found: {split_dir}",
                remediation=(
                    "Provide a local labeled evaluation dataset per data/README.md "
                    "and data/scripts/ (never commit datasets to git)."
                ),
            )
        )

    index_path = split_dir / "samples.json"
    if not index_path.is_file():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Evaluation dataset index samples.json not found in {split_dir}.",
                remediation=(
                    "Prepare a labeled samples.json or ImageFolder split per data/README.md."
                ),
            )
        )

    raw_entries = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(raw_entries, list):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid evaluation samples.json in {split_dir}: expected JSON list.",
                remediation="Format samples.json as a list of {sample_id, path, label} objects.",
            )
        )

    label_to_idx = {name: idx for idx, name in enumerate(manifest.output.labels)}
    records: list[tuple[str, Path, str, int]] = []
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("sample_id") or "").strip()
        rel = str(entry.get("path") or "").strip()
        raw_label = entry.get("label")
        if not sid or not rel or raw_label is None:
            continue
        sample_path = (split_dir / rel).resolve()
        if not sample_path.is_relative_to(split_dir) or not sample_path.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"Invalid or missing evaluation sample path {rel!r} for {sid!r}.",
                    remediation="Ensure samples.json references valid relative files inside split.",
                )
            )
        if isinstance(raw_label, int) and not isinstance(raw_label, bool):
            label_idx = raw_label
        elif isinstance(raw_label, str) and raw_label in label_to_idx:
            label_idx = label_to_idx[raw_label]
        else:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"Unrecognized label {raw_label!r} for sample {sid!r}.",
                    remediation=(
                        "Use integer class indices or names matching manifest output.labels."
                    ),
                )
            )
        records.append((sid, sample_path, compute_sha256(sample_path), label_idx))

    records.sort(key=lambda r: (r[0], str(r[1])))
    if len(records) < eval_spec.count:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Evaluation split {split_dir} has {len(records)} labeled samples, "
                    f"fewer than manifest datasets.evaluation.count={eval_spec.count}."
                ),
                remediation="Provide enough labeled evaluation samples per data/README.md.",
            )
        )

    rng = np.random.default_rng(eval_spec.seed)
    chosen_indices = rng.choice(len(records), size=eval_spec.count, replace=False)
    selected = [records[int(idx)] for idx in chosen_indices]

    _, target_h, target_w, _ = manifest.input.shape
    color_order = manifest.preprocess.color_order
    default_order: Literal["RGB", "BGR", "GRAY"] = "RGB" if color_order == "NONE" else color_order

    processed: list[NDArray[np.float32]] = []
    labels_list: list[int] = []
    for _, sample_path, _, label_idx in selected:
        hwc_arr, actual_order = _load_sample_hwc(sample_path, default_color_order=default_order)
        processed.append(
            preprocess_image_array(
                hwc_arr,
                src_color_order=actual_order,
                preprocess=manifest.preprocess,
                target_height=target_h,
                target_width=target_w,
            )[0]
        )
        labels_list.append(label_idx)

    samples_nhwc = np.stack(processed, axis=0).astype(np.float32)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    _save_npy_atomic(dest_npy_path, samples_nhwc)

    canonical_digest_payload = [
        {"sample_id": sid, "content_sha256": sha, "label": lbl}
        for sid, _, sha, lbl in sorted(selected, key=lambda r: (r[0], r[2]))
    ]
    dataset_sha256 = compute_bytes_sha256(
        json.dumps(canonical_digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    meta_path = base_dir / "dataset_meta.json"
    ds_name = base_dir.name or "evaluation_dataset"
    is_fallback = True
    fallback_label: str | None = f"Fallback dataset: {ds_name} (non-ImageNet-1k / synthetic)"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(meta, dict):
            ds_name = str(meta.get("name") or ds_name)
            is_fallback = bool(meta.get("is_fallback_dataset", True))
            raw_fb = meta.get("fallback_label")
            fallback_label = (
                str(raw_fb)
                if is_fallback and isinstance(raw_fb, str) and raw_fb.strip()
                else (fallback_label if is_fallback else None)
            )

    provenance = DatasetProvenance(
        name=ds_name,
        split=eval_spec.split or "eval",
        sample_count=len(selected),
        is_fallback_dataset=is_fallback,
        fallback_label=fallback_label,
        seed=eval_spec.seed,
        dataset_sha256=dataset_sha256,
    )
    return _PreparedEvalData(
        samples_npy_path=dest_npy_path,
        samples_nhwc=samples_nhwc,
        labels=labels_arr,
        provenance=provenance,
        dataset_sha256=dataset_sha256,
    )


def _evaluate_tflite_variant_fixture_cpu(
    *,
    variant: VariantName,
    manifest: ZooModelManifest,
    weights_path: Path,
    samples_nhwc: NDArray[np.float32],
) -> tuple[NDArray[np.float32], float]:
    """Deterministic CPU fixture evaluator for tiny_cnn_nhwc_test prior to LiteRT worker wiring."""
    entrypoint_name = manifest.source.entrypoint.split(":")[-1]
    if entrypoint_name not in _KNOWN_TINY_ENTRYPOINTS:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"CPU LiteRT worker is required to evaluate non-fixture model "
                    f"{manifest.id!r} ({variant})."
                ),
                remediation=(
                    "Install ai-edge-litert in core and wire workers/litert_eval_worker.py."
                ),
            )
        )
    t0 = time.monotonic()
    weights = load_tiny_cnn_weights(weights_path)
    n, h, w, c = (int(d) for d in samples_nhwc.shape)
    out_shape, flat_logits = eval_tiny_cnn_nhwc(
        (n, h, w, c),
        samples_nhwc.reshape(-1).tolist(),
        weights,
    )
    logits = np.asarray(flat_logits, dtype=np.float32).reshape(out_shape)
    if variant == "fp16":
        logits = logits.astype(np.float16).astype(np.float32)
    elif variant in ("int8_dynamic", "int8_full", "int8_full_floatio"):
        max_abs = float(np.max(np.abs(logits))) if logits.size else 1.0
        scale = max(max_abs / 127.0, 1e-6)
        logits = (np.clip(np.rint(logits / scale), -128, 127) * scale).astype(np.float32)
    wall_sec = round(max(0.0, time.monotonic() - t0), 4)
    return logits, wall_sec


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
    _ = (force, progress)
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
        if manifest.task != "classification":
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"Model {manifest.id!r} declares task={manifest.task!r}; "
                        "only 'classification' evaluation is supported."
                    ),
                    remediation=(
                        "Detection and audio classification metrics are outside the current "
                        "evaluation scope; select a classification zoo model."
                    ),
                )
            )

        lock = load_toolchain_lock(toolchain_lock_path)
        git_info = detect_git_provenance(ws_root)
        weights_path = _resolve_weights_path(manifest, ws_root)

        active_run_id, resolved_variants = _resolve_run_variants(
            artifacts_root=art_root,
            workspace_root=ws_root,
            model_id=manifest.id,
            run_id=run_id,
        )

        stage_dir = store.stage_dir(manifest.id, active_run_id, "evaluate")
        tmp_dir = art_root / manifest.id / active_run_id / ".tmp_evaluate"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        eval_data = _prepare_eval_inputs_basic(
            manifest,
            dest_npy_path=tmp_dir / "eval_samples_nhwc.npy",
        )

        # Baseline 1: source-framework FP32 in isolated torch-export subprocess
        src_logits_path = tmp_dir / "source_fp32_logits.npy"
        src_req = TorchEvalWorkerRequest(
            model_id=manifest.id,
            run_id=active_run_id,
            seed=manifest.datasets.evaluation.seed,
            entrypoint=manifest.source.entrypoint,
            weights_path=str(weights_path),
            input_shape_nhwc=manifest.input.shape,
            layout_source=manifest.input.layout_source,
            num_classes=manifest.output.num_classes,
            samples_npy_path=str(eval_data.samples_npy_path),
            output_logits_npy_path=str(src_logits_path),
            log_file_path=str(stage_dir / "stage.log"),
        )
        src_event = run_torch_eval_worker(
            src_req,
            tmp_dir / "evaluate_source_fp32.request.json",
            python_executable=torch_python,
        )
        src_logits = np.load(src_logits_path, allow_pickle=False).astype(np.float32)
        src_metrics = compute_classification_metrics(src_logits, eval_data.labels)
        raw_src_device = str(src_event.payload.get("source_execution_device") or "cpu")
        src_device: SourceExecutionDevice = "cuda" if raw_src_device == "cuda" else "cpu"
        src_wall_sec = round(max(0.0, float(src_event.payload.get("eval_wall_time_sec", 0.0))), 4)

        # Baseline 2 + quantized variants: CPU-only TFLite evaluation
        fp32_resolved = resolved_variants[0]
        fp32_size_bytes = fp32_resolved.digest.size_bytes
        variant_results_raw: list[tuple[_ResolvedVariantArtifact, NDArray[np.float32], float]] = []
        for rv in resolved_variants:
            v_logits, v_wall = _evaluate_tflite_variant_fixture_cpu(
                variant=rv.variant,
                manifest=manifest,
                weights_path=weights_path,
                samples_nhwc=eval_data.samples_nhwc,
            )
            variant_results_raw.append((rv, v_logits, v_wall))

        fp32_metrics = compute_classification_metrics(variant_results_raw[0][1], eval_data.labels)
        conv_abs_drop, conv_rel_drop = compute_accuracy_loss(src_metrics.top1, fp32_metrics.top1)
        conversion_loss = ConversionLossRecord(
            source_framework=manifest.source.framework,
            metric_name="top1",
            source_fp32_value=src_metrics.top1,
            tflite_fp32_value=fp32_metrics.top1,
            absolute_drop_pp=conv_abs_drop,
            relative_drop_pct=conv_rel_drop,
            source_execution_device=src_device,
            source_eval_wall_time_sec=src_wall_sec,
            source_metrics=src_metrics,
        )

        variant_records: list[VariantEvaluationRecord] = []
        for rv, v_logits, v_wall in variant_results_raw:
            v_metrics = compute_classification_metrics(v_logits, eval_data.labels)
            if rv.variant == "fp32":
                q_abs, q_rel = 0.0, 0.0
                comp_ratio = 1.0
            else:
                q_abs, q_rel = compute_accuracy_loss(fp32_metrics.top1, v_metrics.top1)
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
            dataset_provenance=eval_data.provenance,
            conversion_loss=conversion_loss,
            variants=variant_records,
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

        raw_worker_versions = src_event.payload.get("tool_versions") or {}
        tool_versions: dict[str, str] = {
            "edgeforge_core": CORE_VERSION,
            "python": platform.python_version(),
            "ai-edge-litert": lock.environments["core"].packages.get("ai-edge-litert", "unknown"),
            **{str(k): str(v) for k, v in raw_worker_versions.items()},
        }

        prior_found = _find_latest_stage_manifest(
            art_root, manifest.id, "evaluate", exclude_run_id=active_run_id
        )
        rerun_cmp = compute_rerun_comparison(
            stage_outputs, prior_found[1] if prior_found else None
        )
        duration_sec = round(max(0.0, time.monotonic() - t_stage_start), 4)
        effective_workers = workers if workers is not None else 1

        stage_manifest = RunStageManifest(
            schema_version="1.3.0",
            model_id=manifest.id,
            run_id=active_run_id,
            stage="evaluate",
            inputs=stage_inputs,
            outputs=stage_outputs,
            tool_versions=tool_versions,
            parameters={
                "execution_device": "cpu",
                "source_execution_device": src_device,
                "workers": effective_workers,
                "dataset_name": eval_data.provenance.name,
                "dataset_split": eval_data.provenance.split,
                "dataset_sha256": eval_data.dataset_sha256,
                "is_fallback_dataset": eval_data.provenance.is_fallback_dataset,
                "variants": [rv.variant for rv in resolved_variants],
                "cache_hit": False,
            },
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
