"""Labeled evaluation dataset loading, disjointness enforcement, and single-path prep."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from edgeforge_core.calibration import (
    _SUPPORTED_EXTENSIONS,
    CalibrationSampleRecord,
    _enumerate_dataset_split,
    _load_sample_hwc,
    _resolve_split_dir,
    _save_npy_atomic,
    _verify_disjoint_sets,
)
from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.manifest import DatasetSplit, ZooModelManifest
from edgeforge_core.preprocess import preprocess_image_array
from edgeforge_core.provenance import SHA256_PATTERN, DatasetProvenance
from edgeforge_core.store import compute_bytes_sha256, compute_sha256

IMAGENETTE_WNID_TO_LABEL: dict[str, str] = {
    "n01440764": "tench",
    "n02102040": "springer",
    "n02979186": "cassette_player",
    "n03000684": "chain_saw",
    "n03028079": "church",
    "n03394916": "french_horn",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03445777": "golf_ball",
    "n03888257": "parachute",
}

IMAGENETTE_WNID_LABEL_ALIASES: dict[str, tuple[str, ...]] = {
    "n01440764": ("tench",),
    "n02102040": ("springer", "English springer"),
    "n02979186": ("cassette_player", "cassette player"),
    "n03000684": ("chain_saw", "chain saw"),
    "n03028079": ("church",),
    "n03394916": ("french_horn", "French horn"),
    "n03417042": ("garbage_truck", "garbage truck"),
    "n03425413": ("gas_pump", "gas pump"),
    "n03445777": ("golf_ball", "golf ball"),
    "n03888257": ("parachute",),
}


class LabeledEvalSample(BaseModel):
    """Individual labeled evaluation sample tracked for disjointness and evaluation."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    content_sha256: str = Field(pattern=SHA256_PATTERN)
    label: int = Field(ge=0)


@dataclass(frozen=True)
class EvaluationDatasetPlan:
    """Pre-flight verified and deterministically sampled evaluation dataset metadata."""

    selected_samples: tuple[LabeledEvalSample, ...]
    provenance: DatasetProvenance
    dataset_sha256: str


@dataclass(frozen=True)
class EvaluationDatasetBundle:
    """Preprocessed evaluation batch, ground-truth labels, and dataset provenance."""

    samples_npy_path: Path
    samples_nhwc: NDArray[np.float32]
    labels: NDArray[np.int64]
    selected_samples: tuple[LabeledEvalSample, ...]
    provenance: DatasetProvenance
    dataset_sha256: str


def _remap_eval_error(
    exc: EdgeForgeConvertError,
    *,
    include_data_readme_hint: bool = False,
) -> EdgeForgeConvertError:
    err = exc.structured_error
    remediation = err.remediation
    if include_data_readme_hint and "data/README.md" not in remediation:
        remediation = f"{remediation} See data/README.md and data/scripts/ for local dataset setup."
    if err.stage == "evaluate" and remediation == err.remediation:
        return exc
    return EdgeForgeConvertError(
        err.model_copy(update={"stage": "evaluate", "remediation": remediation})
    )


def _resolve_eval_split_dir(
    split_spec: DatasetSplit,
    *,
    role: Literal["calibration", "evaluation"],
) -> Path:
    try:
        return _resolve_split_dir(split_spec, role=role)
    except EdgeForgeConvertError as exc:
        raise _remap_eval_error(exc) from exc


def _load_dataset_meta(base_dir: Path) -> dict[str, Any] | None:
    meta_path = base_dir / "dataset_meta.json"
    if not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Failed parsing dataset metadata {meta_path}: {exc}",
                raw_log=str(exc),
                remediation="Fix JSON syntax in dataset_meta.json or regenerate via data/scripts/.",
            )
        ) from exc
    if not isinstance(raw, dict):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid dataset metadata {meta_path}: expected JSON object.",
                remediation="Format dataset_meta.json as a JSON object.",
            )
        )
    return raw


def _default_fallback_label(ds_name: str) -> str:
    lower = ds_name.lower()
    if "imagenette" in lower:
        return "Fallback dataset: Imagenette2 validation split (10-class subset of ImageNet)"
    if "imagenetv2" in lower or "imagenet-v2" in lower or "imagenet_v2" in lower:
        return "Fallback dataset: ImageNetV2 matched-frequency test set"
    return f"Fallback dataset: {ds_name} (non-ImageNet-1k / synthetic dataset)"


def _infer_is_primary_imagenet1k(name: str) -> bool:
    lower = name.lower()
    if any(tok in lower for tok in ("imagenette", "imagenetv2", "imagenet-v2", "imagenet_v2")):
        return False
    return any(tok in lower for tok in ("imagenet1k", "imagenet-1k", "imagenet_1k"))


def resolve_dataset_provenance(
    *,
    base_dir: Path,
    split_name: str,
    sample_count: int,
    seed: int,
    dataset_sha256: str,
    meta: dict[str, Any] | None,
) -> DatasetProvenance:
    """Resolve dataset name and honest primary vs. fallback labeling."""
    ds_name = base_dir.name or "evaluation_dataset"
    is_fallback: bool
    fallback_label: str | None

    if meta is not None:
        raw_name = meta.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            ds_name = raw_name.strip()
        raw_fb_flag = meta.get("is_fallback_dataset")
        if isinstance(raw_fb_flag, bool):
            is_fallback = raw_fb_flag
        else:
            is_fallback = not _infer_is_primary_imagenet1k(ds_name)

        if is_fallback:
            raw_fb_label = meta.get("fallback_label")
            fallback_label = (
                raw_fb_label.strip()
                if isinstance(raw_fb_label, str) and raw_fb_label.strip()
                else _default_fallback_label(ds_name)
            )
        else:
            fallback_label = None
    else:
        is_fallback = not _infer_is_primary_imagenet1k(ds_name)
        fallback_label = _default_fallback_label(ds_name) if is_fallback else None

    return DatasetProvenance(
        name=ds_name,
        split=split_name or "eval",
        sample_count=sample_count,
        is_fallback_dataset=is_fallback,
        fallback_label=fallback_label,
        seed=seed,
        dataset_sha256=dataset_sha256,
    )


def _resolve_label_value(
    raw_label: Any,
    *,
    manifest: ZooModelManifest,
    meta: dict[str, Any] | None,
    sample_id: str,
) -> int:
    num_classes = manifest.output.num_classes
    label_to_idx = {name: idx for idx, name in enumerate(manifest.output.labels)}
    lower_label_to_idx: dict[str, int] = {}
    for idx, name in enumerate(manifest.output.labels):
        lower_label_to_idx.setdefault(name.lower(), idx)
    class_to_idx: dict[str, int] = {}
    wnid_to_label: dict[str, str] = {}
    if meta is not None:
        raw_c2i = meta.get("class_to_idx")
        if isinstance(raw_c2i, dict):
            for k, v in raw_c2i.items():
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool):
                    class_to_idx[k] = v
        raw_w2l = meta.get("wnid_to_label")
        if isinstance(raw_w2l, dict):
            for k, v in raw_w2l.items():
                if isinstance(k, str) and isinstance(v, str):
                    wnid_to_label[k] = v

    if isinstance(raw_label, int) and not isinstance(raw_label, bool):
        if 0 <= raw_label < num_classes:
            return raw_label
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Label index {raw_label} for sample {sample_id!r} out of range "
                    f"[0, {num_classes - 1}]."
                ),
                remediation="Align dataset class labels with manifest output.num_classes.",
            )
        )

    if isinstance(raw_label, str):
        key = raw_label.strip()
        if key in class_to_idx:
            idx = class_to_idx[key]
            if 0 <= idx < num_classes:
                return idx
        if key in wnid_to_label and wnid_to_label[key] in label_to_idx:
            return label_to_idx[wnid_to_label[key]]
        if key in label_to_idx:
            return label_to_idx[key]
        if key in IMAGENETTE_WNID_LABEL_ALIASES:
            aliases = IMAGENETTE_WNID_LABEL_ALIASES[key]
            for alias in aliases:
                if alias in label_to_idx:
                    return label_to_idx[alias]
            for alias in aliases:
                lower_alias = alias.lower()
                if lower_alias in lower_label_to_idx:
                    return lower_label_to_idx[lower_alias]
        if key.isdigit():
            idx = int(key)
            if 0 <= idx < num_classes:
                return idx

    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="evaluate",
            message=f"Unrecognized label {raw_label!r} for sample {sample_id!r}.",
            remediation=(
                "Use integer class indices, manifest output.labels names, Imagenette WNIDs, "
                "or class_to_idx in dataset_meta.json."
            ),
        )
    )


def _enumerate_labeled_eval_split(
    manifest: ZooModelManifest,
    *,
    meta: dict[str, Any] | None,
) -> tuple[Path, list[LabeledEvalSample], bool]:
    eval_spec = manifest.datasets.evaluation
    split_dir = _resolve_eval_split_dir(eval_spec, role="evaluation")
    if not split_dir.is_dir():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Evaluation dataset directory not found: {split_dir}",
                remediation=(
                    "Provide a local labeled evaluation dataset per data/README.md "
                    "and data/scripts/ (datasets are never committed to git)."
                ),
            )
        )

    index_path = split_dir / "samples.json"
    if index_path.is_file():
        try:
            raw_entries = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"Failed parsing evaluation dataset index {index_path}: {exc}",
                    raw_log=str(exc),
                    remediation="Ensure samples.json is a JSON list of {sample_id, path, label}.",
                )
            ) from exc
        if not isinstance(raw_entries, list):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"Invalid evaluation samples.json in {split_dir}: expected JSON list.",
                    remediation="Format samples.json as a list of {sample_id, path, label}.",
                )
            )

        split_root = split_dir.resolve()
        records: list[LabeledEvalSample] = []
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            sid = str(entry.get("sample_id") or "").strip()
            rel = str(entry.get("path") or "").strip()
            raw_label = entry.get("label")
            if not sid or not rel or raw_label is None:
                continue
            rel_path = Path(rel)
            sample_path = (split_root / rel_path).resolve()
            if (
                rel_path.is_absolute()
                or ".." in rel_path.parts
                or not sample_path.is_relative_to(split_root)
            ):
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="evaluate",
                        message=(
                            f"Invalid evaluation sample path {rel!r} for sample {sid!r} in "
                            f"{index_path}: path traversal outside {split_root} is forbidden."
                        ),
                        remediation=(
                            "Use relative paths strictly inside the evaluation split directory."
                        ),
                    )
                )
            if not sample_path.is_file():
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="evaluate",
                        message=(
                            f"Evaluation sample {sid!r} referenced by {index_path} does not "
                            f"exist at {sample_path}."
                        ),
                        remediation="Fix broken sample paths in samples.json.",
                    )
                )
            label_idx = _resolve_label_value(raw_label, manifest=manifest, meta=meta, sample_id=sid)
            records.append(
                LabeledEvalSample(
                    sample_id=sid,
                    path=str(sample_path),
                    content_sha256=compute_sha256(sample_path),
                    label=label_idx,
                )
            )
        records.sort(key=lambda r: (r.sample_id, r.path))
        return split_dir, records, True

    # ImageFolder layout: <split>/<class_dir>/<sample>
    records = []
    for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        class_files = sorted(
            p
            for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
        )
        if not class_files:
            continue
        label_idx = _resolve_label_value(
            class_dir.name,
            manifest=manifest,
            meta=meta,
            sample_id=class_dir.name,
        )
        for p in class_files:
            records.append(
                LabeledEvalSample(
                    sample_id=p.relative_to(split_dir).as_posix(),
                    path=str(p.resolve()),
                    content_sha256=compute_sha256(p),
                    label=label_idx,
                )
            )
    records.sort(key=lambda r: (r.sample_id, r.path))
    return split_dir, records, False


def select_evaluation_dataset(manifest: ZooModelManifest) -> EvaluationDatasetPlan:
    """Verify calibration/eval disjointness, sample deterministically, and resolve provenance."""
    cal_spec = manifest.datasets.calibration
    eval_spec = manifest.datasets.evaluation
    eval_base_dir = Path(eval_spec.path).resolve()
    meta = _load_dataset_meta(eval_base_dir)

    try:
        _cal_dir, cal_records, cal_explicit_ids = _enumerate_dataset_split(
            cal_spec, role="calibration"
        )
    except EdgeForgeConvertError as exc:
        raise _remap_eval_error(exc, include_data_readme_hint=True) from exc

    eval_dir, eval_records, eval_explicit_ids = _enumerate_labeled_eval_split(manifest, meta=meta)

    eval_as_cal = [
        CalibrationSampleRecord(
            sample_id=rec.sample_id,
            path=rec.path,
            content_sha256=rec.content_sha256,
        )
        for rec in eval_records
    ]
    try:
        _verify_disjoint_sets(
            cal_records,
            eval_as_cal,
            check_sample_ids=(cal_explicit_ids and eval_explicit_ids),
        )
    except EdgeForgeConvertError as exc:
        raise _remap_eval_error(exc) from exc

    if len(eval_records) < eval_spec.count:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Evaluation dataset {eval_dir} contains {len(eval_records)} labeled samples, "
                    f"fewer than requested datasets.evaluation.count={eval_spec.count}."
                ),
                remediation=(
                    "Provide at least the requested number of disjoint labeled evaluation "
                    "samples per data/README.md and data/scripts/."
                ),
            )
        )

    rng = np.random.default_rng(eval_spec.seed)
    chosen_indices = rng.choice(len(eval_records), size=eval_spec.count, replace=False)
    selected = tuple(eval_records[int(idx)] for idx in chosen_indices)

    canonical_digest_payload = [
        {
            "sample_id": rec.sample_id,
            "content_sha256": rec.content_sha256,
            "label": rec.label,
        }
        for rec in sorted(selected, key=lambda r: (r.sample_id, r.content_sha256))
    ]
    dataset_sha256 = compute_bytes_sha256(
        json.dumps(canonical_digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    provenance = resolve_dataset_provenance(
        base_dir=eval_base_dir,
        split_name=eval_spec.split or "eval",
        sample_count=len(selected),
        seed=eval_spec.seed,
        dataset_sha256=dataset_sha256,
        meta=meta,
    )

    return EvaluationDatasetPlan(
        selected_samples=selected,
        provenance=provenance,
        dataset_sha256=dataset_sha256,
    )


def preprocess_evaluation_dataset(
    plan: EvaluationDatasetPlan,
    manifest: ZooModelManifest,
    *,
    dest_npy_path: Path,
) -> EvaluationDatasetBundle:
    """Decode and preprocess selected samples through the single manifest path into dest_npy."""
    _, target_h, target_w, _ = manifest.input.shape
    color_order = manifest.preprocess.color_order
    default_order: Literal["RGB", "BGR", "GRAY"] = "RGB" if color_order == "NONE" else color_order

    processed: list[NDArray[np.float32]] = []
    labels_list: list[int] = []
    for rec in plan.selected_samples:
        try:
            hwc_arr, actual_order = _load_sample_hwc(
                Path(rec.path), default_color_order=default_order
            )
        except EdgeForgeConvertError as exc:
            raise _remap_eval_error(exc) from exc
        processed.append(
            preprocess_image_array(
                hwc_arr,
                src_color_order=actual_order,
                preprocess=manifest.preprocess,
                target_height=target_h,
                target_width=target_w,
            )[0]
        )
        labels_list.append(rec.label)

    samples_nhwc = np.stack(processed, axis=0).astype(np.float32)
    labels_arr = np.asarray(labels_list, dtype=np.int64)
    _save_npy_atomic(dest_npy_path, samples_nhwc)

    return EvaluationDatasetBundle(
        samples_npy_path=dest_npy_path,
        samples_nhwc=samples_nhwc,
        labels=labels_arr,
        selected_samples=plan.selected_samples,
        provenance=plan.provenance,
        dataset_sha256=plan.dataset_sha256,
    )


def prepare_evaluation_dataset(
    manifest: ZooModelManifest,
    *,
    dest_npy_path: Path,
) -> EvaluationDatasetBundle:
    """Verify calibration/eval disjointness, sample deterministically, and preprocess inputs."""
    plan = select_evaluation_dataset(manifest)
    return preprocess_evaluation_dataset(plan, manifest, dest_npy_path=dest_npy_path)
