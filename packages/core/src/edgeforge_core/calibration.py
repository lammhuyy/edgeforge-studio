"""Calibration dataset resolution, byte/ID disjointness verification, and single-path prep."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.manifest import DatasetSplit, ZooModelManifest
from edgeforge_core.preprocess import preprocess_image_array
from edgeforge_core.provenance import SHA256_PATTERN
from edgeforge_core.store import compute_bytes_sha256, compute_sha256

CALIBRATION_COUNT_MIN = 100
CALIBRATION_COUNT_MAX = 300
CALIBRATION_COUNT_DEFAULT = 200

_NPY_EXTENSIONS: frozenset[str] = frozenset({".npy"})
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".ppm"})
_SUPPORTED_EXTENSIONS: frozenset[str] = _NPY_EXTENSIONS | _IMAGE_EXTENSIONS


class CalibrationSampleRecord(BaseModel):
    """Individual calibration or evaluation sample tracked for disjointness verification."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    content_sha256: str = Field(pattern=SHA256_PATTERN)


class CalibrationProvenance(BaseModel):
    """Provenance record for a verified-disjoint representative calibration dataset."""

    model_config = ConfigDict(extra="forbid")

    calibration_path: str = Field(min_length=1)
    evaluation_path: str = Field(min_length=1)
    requested_count: int = Field(ge=CALIBRATION_COUNT_MIN, le=CALIBRATION_COUNT_MAX)
    available_calibration_count: int = Field(ge=1)
    evaluation_checked_count: int = Field(ge=0)
    seed: int = Field(ge=0)
    disjoint_verified: Literal[True] = True
    verification_method: Literal["content_sha256_and_sample_id"] = "content_sha256_and_sample_id"
    calibration_set_sha256: str = Field(pattern=SHA256_PATTERN)


def _resolve_split_dir(
    split_spec: DatasetSplit,
    *,
    role: Literal["calibration", "evaluation"],
) -> Path:
    base = Path(split_spec.path).resolve()
    if not split_spec.split:
        return base
    split_rel = Path(split_spec.split)
    resolved = (base / split_rel).resolve()
    if split_rel.is_absolute() or ".." in split_rel.parts or not resolved.is_relative_to(base):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(
                    f"Invalid {role} dataset split {split_spec.split!r}: "
                    f"path traversal outside {base} is forbidden."
                ),
                remediation=(
                    f"Set datasets.{role}.split to a relative subdirectory inside "
                    f"datasets.{role}.path."
                ),
            )
        )
    return resolved


def _enumerate_dataset_split(
    split_spec: DatasetSplit,
    *,
    role: Literal["calibration", "evaluation"],
) -> tuple[Path, list[CalibrationSampleRecord], bool]:
    """Enumerate all sample records in a dataset split via samples.json or directory scan."""
    split_dir = _resolve_split_dir(split_spec, role=role)
    if not split_dir.is_dir():
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=f"{role.capitalize()} dataset directory not found: {split_dir}",
                remediation=(
                    f"Ensure datasets.{role}.path/split exists on disk (see data/README.md and "
                    "data/scripts/fetch_coco2017_subsets.py for COCO 2017 setup) so calibration "
                    "sampling and calibration/evaluation disjointness can be verified before "
                    "quantization."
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
                    stage="quantize",
                    message=f"Failed parsing {role} dataset index {index_path}: {exc}",
                    raw_log=str(exc),
                    remediation="Ensure samples.json is a valid JSON list of {sample_id, path}.",
                )
            ) from exc
        if not isinstance(raw_entries, list):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=f"Invalid {role} dataset index {index_path}: expected a JSON list.",
                    remediation="Format samples.json as a list of {sample_id, path} objects.",
                )
            )
        split_root = split_dir.resolve()
        records: list[CalibrationSampleRecord] = []
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            sid = str(entry.get("sample_id") or "").strip()
            rel = str(entry.get("path") or "").strip()
            if not sid or not rel:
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
                        stage="quantize",
                        message=(
                            f"Invalid {role} sample path {rel!r} for sample {sid!r} in "
                            f"{index_path}: path traversal outside {split_root} is forbidden."
                        ),
                        remediation=(
                            "Use relative paths strictly inside the dataset split directory "
                            "in samples.json."
                        ),
                    )
                )
            if not sample_path.is_file():
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage="quantize",
                        message=(
                            f"Sample {sid!r} referenced by {index_path} does not exist at "
                            f"{sample_path}."
                        ),
                        remediation="Fix broken sample paths in samples.json.",
                    )
                )
            records.append(
                CalibrationSampleRecord(
                    sample_id=sid,
                    path=str(sample_path),
                    content_sha256=compute_sha256(sample_path),
                )
            )
        records.sort(key=lambda r: (r.sample_id, r.path))
        return split_dir, records, True

    discovered = sorted(
        p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
    )
    records = [
        CalibrationSampleRecord(
            sample_id=p.relative_to(split_dir).as_posix(),
            path=str(p.resolve()),
            content_sha256=compute_sha256(p),
        )
        for p in discovered
    ]
    return split_dir, records, False


def _extract_image_id_tokens(rec: CalibrationSampleRecord) -> set[str]:
    p = Path(rec.path)
    stem = p.stem
    tokens = {p.name, stem}
    if stem.isdigit():
        tokens.add(str(int(stem)))
    return tokens


def _verify_disjoint_sets(
    cal_records: list[CalibrationSampleRecord],
    eval_records: list[CalibrationSampleRecord],
    *,
    check_sample_ids: bool,
    check_image_ids: bool = False,
) -> None:
    """Fail fast if calibration and evaluation sets overlap by path, content SHA-256, or ID."""
    cal_by_path = {r.path: r for r in cal_records}
    eval_by_path = {r.path: r for r in eval_records}
    shared_paths = sorted(set(cal_by_path) & set(eval_by_path))

    cal_by_hash: dict[str, CalibrationSampleRecord] = {}
    for r in cal_records:
        cal_by_hash.setdefault(r.content_sha256, r)
    eval_by_hash: dict[str, CalibrationSampleRecord] = {}
    for r in eval_records:
        eval_by_hash.setdefault(r.content_sha256, r)
    shared_hashes = sorted(set(cal_by_hash) & set(eval_by_hash))

    shared_ids: list[str] = []
    if check_sample_ids:
        cal_ids = {r.sample_id for r in cal_records}
        eval_ids = {r.sample_id for r in eval_records}
        shared_ids = sorted(cal_ids & eval_ids)

    shared_image_ids: list[str] = []
    if check_image_ids:
        cal_tokens = {tok for r in cal_records for tok in _extract_image_id_tokens(r)}
        eval_tokens = {tok for r in eval_records for tok in _extract_image_id_tokens(r)}
        shared_image_ids = sorted(cal_tokens & eval_tokens)

    if not shared_paths and not shared_hashes and not shared_ids and not shared_image_ids:
        return

    details: list[str] = []
    if shared_hashes:
        examples = ", ".join(
            f"{cal_by_hash[h].sample_id}=={eval_by_hash[h].sample_id} (sha256={h[:12]})"
            for h in shared_hashes[:5]
        )
        details.append(f"{len(shared_hashes)} shared content hash(es): {examples}")
    if shared_ids:
        examples_id = ", ".join(shared_ids[:5])
        details.append(f"{len(shared_ids)} shared sample_id(s): {examples_id}")
    if shared_image_ids:
        examples_img = ", ".join(shared_image_ids[:5])
        details.append(f"{len(shared_image_ids)} shared image identifier(s): {examples_img}")
    if shared_paths:
        examples_p = ", ".join(shared_paths[:5])
        details.append(f"{len(shared_paths)} shared file path(s): {examples_p}")

    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="quantize",
            message=(
                "Calibration and evaluation datasets overlap and are NOT disjoint: "
                + "; ".join(details)
            ),
            remediation=(
                "Ensure datasets.calibration and datasets.evaluation contain strictly disjoint "
                "samples (distinct content hashes, paths, and sample IDs) before quantizing."
            ),
        )
    )


def _load_sample_hwc(
    sample_path: Path,
    *,
    default_color_order: Literal["RGB", "BGR", "GRAY"],
) -> tuple[NDArray[np.float64], Literal["RGB", "BGR", "GRAY"]]:
    suffix = sample_path.suffix.lower()
    if suffix in _NPY_EXTENSIONS:
        arr = np.load(sample_path, allow_pickle=False)
        if arr.ndim == 2:
            arr = arr[..., np.newaxis]
        if arr.ndim != 3:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage="quantize",
                    message=(
                        f"Calibration sample {sample_path.name} has shape {tuple(arr.shape)}; "
                        "expected 3D HWC array."
                    ),
                    remediation="Store calibration .npy samples as 3D HWC uint8/float arrays.",
                )
            )
        return np.asarray(arr, dtype=np.float64), default_color_order

    try:
        from PIL import Image
    except ImportError as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(
                    f"Pillow is required to decode image calibration file {sample_path.name}."
                ),
                raw_log=str(exc),
                remediation="Install Pillow in the core environment matching toolchain.lock.",
            )
        ) from exc

    with Image.open(sample_path) as img:
        pil_mode = "L" if default_color_order == "GRAY" else "RGB"
        decoded_order: Literal["RGB", "GRAY"] = "GRAY" if pil_mode == "L" else "RGB"
        converted = img.convert(pil_mode)
        arr = np.asarray(converted, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[..., np.newaxis]
        return arr, decoded_order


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


def prepare_calibration_dataset(
    manifest: ZooModelManifest,
    *,
    dest_npy_path: Path,
    calibration_count: int | None = None,
) -> tuple[Path, CalibrationProvenance]:
    """Validate bounds & disjointness, deterministically sample, and preprocess calibration set."""
    cal_spec = manifest.datasets.calibration
    eval_spec = manifest.datasets.evaluation
    effective_count = calibration_count if calibration_count is not None else cal_spec.count

    if effective_count < CALIBRATION_COUNT_MIN or effective_count > CALIBRATION_COUNT_MAX:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(
                    f"Invalid calibration count {effective_count}: must be within inclusive "
                    f"range [{CALIBRATION_COUNT_MIN}, {CALIBRATION_COUNT_MAX}] "
                    f"(default {CALIBRATION_COUNT_DEFAULT})."
                ),
                remediation=(
                    f"Set datasets.calibration.count or --calibration-count to an integer "
                    f"between {CALIBRATION_COUNT_MIN} and {CALIBRATION_COUNT_MAX}."
                ),
            )
        )

    cal_dir, cal_records, cal_explicit_ids = _enumerate_dataset_split(cal_spec, role="calibration")
    eval_dir, eval_records, eval_explicit_ids = _enumerate_dataset_split(
        eval_spec, role="evaluation"
    )

    if len(cal_records) < effective_count:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="quantize",
                message=(
                    f"Calibration dataset {cal_dir} contains {len(cal_records)} usable samples, "
                    f"fewer than requested {effective_count}."
                ),
                remediation=(
                    "Provide at least the requested number of disjoint calibration samples "
                    "(never silently fall back to unlabeled noise)."
                ),
            )
        )

    is_detection = manifest.task == "detection"
    _verify_disjoint_sets(
        cal_records,
        eval_records,
        check_sample_ids=(cal_explicit_ids and eval_explicit_ids) or is_detection,
        check_image_ids=is_detection,
    )

    rng = np.random.default_rng(cal_spec.seed)
    chosen_indices = rng.choice(len(cal_records), size=effective_count, replace=False)
    selected = [cal_records[int(idx)] for idx in chosen_indices]

    _, target_h, target_w, _ = manifest.input.shape
    color_order = manifest.preprocess.color_order
    default_order: Literal["RGB", "BGR", "GRAY"] = "RGB" if color_order == "NONE" else color_order

    processed: list[NDArray[np.float32]] = []
    for rec in selected:
        hwc_arr, actual_src_order = _load_sample_hwc(
            Path(rec.path), default_color_order=default_order
        )
        processed.append(
            preprocess_image_array(
                hwc_arr,
                src_color_order=actual_src_order,
                preprocess=manifest.preprocess,
                target_height=target_h,
                target_width=target_w,
            )[0]
        )
    stacked = np.stack(processed, axis=0).astype(np.float32)
    _save_npy_atomic(dest_npy_path, stacked)

    canonical_digest_payload = [
        {"sample_id": rec.sample_id, "content_sha256": rec.content_sha256}
        for rec in sorted(selected, key=lambda r: (r.sample_id, r.content_sha256))
    ]
    cal_set_sha256 = compute_bytes_sha256(
        json.dumps(canonical_digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    provenance = CalibrationProvenance(
        calibration_path=str(cal_dir),
        evaluation_path=str(eval_dir),
        requested_count=effective_count,
        available_calibration_count=len(cal_records),
        evaluation_checked_count=len(eval_records),
        seed=cal_spec.seed,
        disjoint_verified=True,
        verification_method="content_sha256_and_sample_id",
        calibration_set_sha256=cal_set_sha256,
    )
    return dest_npy_path, provenance
