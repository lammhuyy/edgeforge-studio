"""Detection evaluation dataset resolution, disjointness verification, and COCO prep."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from edgeforge_core.calibration import (
    _IMAGE_EXTENSIONS,
    CalibrationSampleRecord,
    _enumerate_dataset_split,
    _load_sample_hwc,
    _resolve_split_dir,
    _verify_disjoint_sets,
)
from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.manifest import DatasetSplit, ZooModelManifest
from edgeforge_core.preprocess import preprocess_image_array
from edgeforge_core.provenance import DatasetProvenance
from edgeforge_core.store import compute_bytes_sha256, compute_sha256


@dataclass(frozen=True)
class CocoEvalSample:
    """Single detection evaluation image paired with its COCO metadata and digest."""

    image_id: int
    file_name: str
    image_path: Path
    orig_width: int
    orig_height: int
    sha256: str


@dataclass(frozen=True)
class DetectionEvaluationDataset:
    """Prepared detection evaluation dataset with preprocessed inputs and subset provenance."""

    samples: list[CocoEvalSample]
    annotations_path: Path
    preprocessed_dir: Path
    sample_paths: list[Path]
    sample_shape: tuple[int, int, int]
    sample_dtype: str
    provenance: DatasetProvenance
    selected_dir_sha256: str


def _save_npy_atomic(path: Path, arr: NDArray[np.float32]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    os.replace(tmp_path, path)
    return path


def _find_coco_annotations(
    eval_split: DatasetSplit,
    split_dir: Path,
    *,
    annotations_path: Path | None = None,
) -> Path:
    if annotations_path is not None:
        resolved = annotations_path.resolve()
        if not resolved.is_file():
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=f"COCO annotations file does not exist at {resolved}.",
                    remediation="Provide a valid COCO instances JSON annotations file.",
                )
            )
        return resolved

    base_dir = Path(eval_split.path).resolve()
    candidates = [
        split_dir / "instances_val2017_subset500.json",
        split_dir / "annotations.json",
        base_dir / "annotations" / "instances_val2017_subset500.json",
        base_dir / "annotations" / "instances_val2017.json",
        base_dir / "instances_val2017_subset500.json",
        base_dir / "annotations.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    ann_dir = base_dir / "annotations"
    if ann_dir.is_dir():
        instances = sorted(ann_dir.glob("instances_*.json"))
        if len(instances) == 1:
            return instances[0].resolve()

    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="evaluate",
            message=(f"COCO annotations JSON not found under {base_dir} or {split_dir}."),
            remediation=(
                "Follow data/README.md and run data/scripts/fetch_coco2017_subsets.py to generate "
                "annotations/instances_val2017_subset500.json under the dataset root."
            ),
        )
    )


def _read_coco_images_index(annotations_file: Path) -> tuple[dict[str, dict[str, Any]], int]:
    try:
        payload = json.loads(annotations_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Failed to read COCO annotations JSON {annotations_file}: {exc}",
                remediation="Verify the COCO annotations JSON file is readable and valid JSON.",
            )
        ) from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"Invalid COCO annotations format in {annotations_file}: missing 'images'.",
                remediation=(
                    "Provide a valid COCO instances JSON with 'images', 'annotations', "
                    "and 'categories'."
                ),
            )
        )

    by_name: dict[str, dict[str, Any]] = {}
    images_list = cast(list[dict[str, Any]], payload["images"])
    for img in images_list:
        file_name = str(img.get("file_name", ""))
        if not file_name:
            continue
        by_name[file_name] = img
        by_name.setdefault(Path(file_name).name, img)
    return by_name, len(images_list)


def _read_dataset_meta(base_dir: Path) -> dict[str, Any]:
    meta_path = base_dir / "dataset_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def select_detection_evaluation_dataset(
    manifest: ZooModelManifest,
    *,
    annotations_path: Path | None = None,
) -> tuple[list[CocoEvalSample], DatasetProvenance, Path]:
    """Select verified-disjoint COCO detection evaluation samples and build subset provenance."""
    cal_split = manifest.datasets.calibration
    eval_split = manifest.datasets.evaluation

    _, cal_records, _cal_indexed = _enumerate_dataset_split(cal_split, role="calibration")
    split_dir, eval_records, _eval_indexed = _enumerate_dataset_split(eval_split, role="evaluation")
    _verify_disjoint_sets(
        cal_records,
        eval_records,
        check_sample_ids=True,
        check_image_ids=True,
    )

    image_records: list[CalibrationSampleRecord] = [
        rec for rec in eval_records if Path(rec.path).suffix.lower() in _IMAGE_EXTENSIONS
    ]
    if not image_records:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=f"No detection image files found under {split_dir}.",
                remediation=(
                    "Populate the evaluation split with JPEG/PNG images matching COCO annotations."
                ),
            )
        )

    resolved_ann = _find_coco_annotations(eval_split, split_dir, annotations_path=annotations_path)
    coco_by_name, total_ann_images = _read_coco_images_index(resolved_ann)

    matched_samples: list[CocoEvalSample] = []
    for rec in image_records:
        img_path = Path(rec.path)
        meta = coco_by_name.get(rec.sample_id) or coco_by_name.get(img_path.name)
        if meta is None:
            continue
        matched_samples.append(
            CocoEvalSample(
                image_id=int(meta["id"]),
                file_name=str(meta["file_name"]),
                image_path=img_path,
                orig_width=int(meta["width"]),
                orig_height=int(meta["height"]),
                sha256=rec.content_sha256,
            )
        )

    matched_samples.sort(key=lambda s: (s.image_id, s.file_name))
    requested = int(eval_split.count)
    if len(matched_samples) < requested:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="evaluate",
                message=(
                    f"Evaluation split matched only {len(matched_samples)} COCO images, "
                    f"fewer than requested count={requested}."
                ),
                remediation=(
                    f"Fetch at least {requested} COCO validation images matching {resolved_ann} "
                    "or lower datasets.evaluation.count."
                ),
            )
        )

    seed = int(eval_split.seed)
    if len(matched_samples) == requested:
        selected = list(matched_samples)
    else:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(matched_samples), size=requested, replace=False)
        selected = sorted(
            (matched_samples[int(i)] for i in indices),
            key=lambda s: (s.image_id, s.file_name),
        )

    base_dir = Path(eval_split.path).resolve()
    meta_json = _read_dataset_meta(base_dir)
    dataset_name = str(meta_json.get("source") or base_dir.name or "coco2017")
    split_name = str(eval_split.split or split_dir.name)
    is_subset = bool(
        meta_json.get("is_subset") or len(selected) < total_ann_images or len(selected) < 5000
    )
    subset_label: str | None = None
    if is_subset:
        subset_label = f"COCO val2017 subset ({len(selected)} images, seed={seed})"

    ann_sha = compute_sha256(resolved_ann)
    manifest_blob = json.dumps(
        {
            "annotations_sha256": ann_sha,
            "seed": seed,
            "samples": [
                {"image_id": s.image_id, "file_name": s.file_name, "sha256": s.sha256}
                for s in selected
            ],
        },
        sort_keys=True,
    ).encode("utf-8")
    dataset_sha256 = compute_bytes_sha256(manifest_blob)

    provenance = DatasetProvenance(
        name=dataset_name,
        split=split_name,
        sample_count=len(selected),
        is_fallback_dataset=False,
        fallback_label=None,
        seed=seed,
        dataset_sha256=dataset_sha256,
        is_subset=is_subset,
        subset_label=subset_label,
    )
    return selected, provenance, resolved_ann


def preprocess_detection_evaluation_dataset(
    manifest: ZooModelManifest,
    samples: list[CocoEvalSample],
    output_dir: Path,
) -> list[Path]:
    """Preprocess COCO evaluation images once using manifest.preprocess into NHWC .npy files."""
    _, target_h, target_w, target_c = manifest.input.shape
    default_color_order: Literal["RGB", "BGR", "GRAY"] = (
        "GRAY"
        if manifest.preprocess.color_order == "GRAY"
        else ("BGR" if manifest.preprocess.color_order == "BGR" else "RGB")
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, sample in enumerate(samples):
        hwc_arr, src_order = _load_sample_hwc(
            sample.image_path,
            default_color_order=default_color_order,
        )
        processed = preprocess_image_array(
            hwc_arr,
            src_color_order=src_order,
            preprocess=manifest.preprocess,
            target_height=target_h,
            target_width=target_w,
        )
        if processed.shape != (1, target_h, target_w, target_c):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="evaluate",
                    message=(
                        f"Preprocessed shape mismatch for {sample.image_path}: "
                        f"got {tuple(processed.shape)}, "
                        f"expected (1, {target_h}, {target_w}, {target_c})."
                    ),
                    remediation="Check manifest.input.shape and manifest.preprocess settings.",
                )
            )
        npy_path = output_dir / f"sample_{idx:05d}.npy"
        _save_npy_atomic(npy_path, np.asarray(processed[0], dtype=np.float32))
        written.append(npy_path)
    return written


def prepare_detection_evaluation_dataset(
    manifest: ZooModelManifest,
    eval_dir: Path,
    *,
    annotations_path: Path | None = None,
) -> DetectionEvaluationDataset:
    """Resolve, disjoint-check, and preprocess the detection evaluation dataset."""
    samples, provenance, resolved_ann = select_detection_evaluation_dataset(
        manifest,
        annotations_path=annotations_path,
    )
    preprocessed_dir = eval_dir / "preprocessed_samples"
    sample_paths = preprocess_detection_evaluation_dataset(
        manifest,
        samples,
        preprocessed_dir,
    )
    _, target_h, target_w, target_c = manifest.input.shape
    resolved_split_dir = _resolve_split_dir(manifest.datasets.evaluation, role="evaluation")
    selected_blob = json.dumps(
        {
            "split_dir": str(resolved_split_dir),
            "annotations_path": str(resolved_ann),
            "dataset_sha256": provenance.dataset_sha256,
        },
        sort_keys=True,
    ).encode("utf-8")
    return DetectionEvaluationDataset(
        samples=samples,
        annotations_path=resolved_ann,
        preprocessed_dir=preprocessed_dir,
        sample_paths=sample_paths,
        sample_shape=(target_h, target_w, target_c),
        sample_dtype="float32",
        provenance=provenance,
        selected_dir_sha256=compute_bytes_sha256(selected_blob),
    )
