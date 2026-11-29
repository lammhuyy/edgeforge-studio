"""Fetch verified-disjoint COCO 2017 train (200) and val (500) subsets for YOLOv8n.

This script downloads the official COCO 2017 trainval annotations archive (or reads
from ``--local-annotations-dir`` / ``--zips-dir``), deterministically selects 200
calibration images from ``train2017`` and 500 evaluation images from ``val2017``,
verifies strict disjointness (by image ID, file name, and SHA-256 content hash),
writes filtered COCO annotations to ``annotations/instances_val2017_subset500.json``,
and records full provenance in ``dataset_meta.json``.

Datasets MUST never be committed to git.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

# Use S3 path-style HTTPS URLs: images.cocodataset.org TLS cert matches *.s3.amazonaws.com.
COCO_S3_BASE = "https://s3.amazonaws.com/images.cocodataset.org"
COCO_ANNOTATIONS_URL = f"{COCO_S3_BASE}/annotations/annotations_trainval2017.zip"
COCO_TRAIN_IMAGE_BASE_URL = f"{COCO_S3_BASE}/train2017"
COCO_VAL_IMAGE_BASE_URL = f"{COCO_S3_BASE}/val2017"
COCO_TRAIN_ZIP_URL = f"{COCO_S3_BASE}/zips/train2017.zip"
COCO_VAL_ZIP_URL = f"{COCO_S3_BASE}/zips/val2017.zip"

DEFAULT_OUTPUT_DIR = Path("/var/lib/edgeforge/datasets/coco2017_subset")
DEFAULT_CALIBRATION_COUNT = 200
DEFAULT_EVALUATION_COUNT = 500
DEFAULT_SEED = 42


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download_https(url: str, destination: Path) -> Path:
    if not url.startswith("https://"):
        raise ValueError(f"Only HTTPS downloads are permitted, got {url!r}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f"{destination.name}.part")
    req = urllib.request.Request(  # noqa: S310 - scheme verified above as https://
        url,
        headers={"User-Agent": "edgeforge-coco-fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_fh:  # noqa: S310
        shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
    tmp_path.replace(destination)
    return destination


def _safe_extract_member(zf: zipfile.ZipFile, member: zipfile.ZipInfo, target_dir: Path) -> Path:
    if member.is_dir():
        raise ValueError(f"Refusing to extract directory entry {member.filename!r} as file.")
    rel = Path(member.filename)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe zip member path traversal detected: {member.filename!r}.")
    dest_root = target_dir.resolve()
    dest_path = (dest_root / rel).resolve()
    if not dest_path.is_relative_to(dest_root):
        raise ValueError(f"Archive member {member.filename!r} escapes destination {dest_root}.")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member, "r") as src_fh, dest_path.open("wb") as dst_fh:
        shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
    return dest_path


def _extract_coco_annotation_jsons(annotations_zip: Path, work_dir: Path) -> tuple[Path, Path]:
    needed = {
        "annotations/instances_train2017.json",
        "annotations/instances_val2017.json",
    }
    extracted: dict[str, Path] = {}
    with zipfile.ZipFile(annotations_zip, "r") as zf:
        for info in zf.infolist():
            if info.filename in needed:
                extracted[info.filename] = _safe_extract_member(zf, info, work_dir)
    if len(extracted) != 2:
        missing = sorted(needed - set(extracted))
        raise RuntimeError(f"Missing expected files in {annotations_zip}: {missing}")
    return (
        extracted["annotations/instances_train2017.json"],
        extracted["annotations/instances_val2017.json"],
    )


def select_disjoint_coco_subsets(
    *,
    train_images: list[dict[str, Any]],
    val_images: list[dict[str, Any]],
    calibration_count: int = DEFAULT_CALIBRATION_COUNT,
    evaluation_count: int = DEFAULT_EVALUATION_COUNT,
    seed: int = DEFAULT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select disjoint COCO train and val image entries."""
    sorted_train = sorted(train_images, key=lambda img: (int(img["id"]), str(img["file_name"])))
    sorted_val = sorted(val_images, key=lambda img: (int(img["id"]), str(img["file_name"])))

    if len(sorted_train) < calibration_count:
        raise ValueError(
            f"Requested {calibration_count} train images, but only {len(sorted_train)} available."
        )
    if len(sorted_val) < evaluation_count:
        raise ValueError(
            f"Requested {evaluation_count} val images, but only {len(sorted_val)} available."
        )

    val_rng = random.Random(seed)  # noqa: S311 - deterministic non-crypto subset seed
    val_selected = val_rng.sample(sorted_val, evaluation_count)
    val_selected.sort(key=lambda img: (int(img["id"]), str(img["file_name"])))

    val_ids = {int(img["id"]) for img in val_selected}
    val_names = {str(img["file_name"]) for img in val_selected}

    disjoint_train = [
        img
        for img in sorted_train
        if int(img["id"]) not in val_ids and str(img["file_name"]) not in val_names
    ]
    if len(disjoint_train) < calibration_count:
        raise ValueError(
            f"Only {len(disjoint_train)} disjoint train images remain after excluding val set."
        )

    train_rng = random.Random(seed)  # noqa: S311 - deterministic non-crypto subset seed
    train_selected = train_rng.sample(disjoint_train, calibration_count)
    train_selected.sort(key=lambda img: (int(img["id"]), str(img["file_name"])))
    return train_selected, val_selected


def build_coco_val_subset_annotations(
    val_annotations_payload: dict[str, Any],
    selected_val_images: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    """Filter COCO val annotations payload down to the selected subset of images."""
    selected_ids = {int(img["id"]) for img in selected_val_images}
    filtered_anns = [
        ann
        for ann in val_annotations_payload.get("annotations", [])
        if int(ann["image_id"]) in selected_ids
    ]
    return {
        "info": {
            "description": (
                f"COCO val2017 subset ({len(selected_val_images)} images, seed={seed})"
            ),
            "source_info": val_annotations_payload.get("info", {}),
        },
        "licenses": val_annotations_payload.get("licenses", []),
        "categories": val_annotations_payload.get("categories", []),
        "images": selected_val_images,
        "annotations": filtered_anns,
    }


def _extract_images_from_zip_or_download(
    *,
    selected_images: list[dict[str, Any]],
    dest_dir: Path,
    split_prefix: str,
    base_url: str,
    local_zip: Path | None,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    needed_names = {str(img["file_name"]) for img in selected_images}

    if local_zip is not None and local_zip.is_file():
        with zipfile.ZipFile(local_zip, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = Path(info.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe zip path in {local_zip}: {info.filename!r}")
                name = rel.name
                if name in needed_names and (rel.parts[0] == split_prefix or len(rel.parts) == 1):
                    out_path = (dest_dir / name).resolve()
                    if not out_path.is_relative_to(dest_dir.resolve()):
                        raise ValueError(f"Escaping path {out_path}")
                    with zf.open(info, "r") as src_fh, out_path.open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
                    needed_names.discard(name)
        if not needed_names:
            return

    missing: list[tuple[str, Path]] = []
    for img in selected_images:
        file_name = str(img["file_name"])
        target = dest_dir / file_name
        if not (target.is_file() and target.stat().st_size > 0):
            missing.append((f"{base_url}/{file_name}", target))

    if not missing:
        return

    print(f"Downloading {len(missing)} images for {split_prefix} -> {dest_dir}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_download_https, url, target) for url, target in missing]
        for done_count, fut in enumerate(concurrent.futures.as_completed(futures), start=1):
            fut.result()
            if done_count % 100 == 0 or done_count == len(missing):
                print(f"  {split_prefix}: {done_count}/{len(missing)} images ready")


def _is_existing_dataset_complete(
    output_dir: Path,
    *,
    calibration_count: int,
    evaluation_count: int,
    seed: int,
) -> bool:
    meta_path = output_dir / "dataset_meta.json"
    ann_path = output_dir / "annotations" / "instances_val2017_subset500.json"
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    if not (meta_path.is_file() and ann_path.is_file() and train_dir.is_dir() and val_dir.is_dir()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("calibration_count") == calibration_count
        and meta.get("evaluation_count") == evaluation_count
        and meta.get("seed") == seed
        and meta.get("disjoint_verified") is True
    )


def fetch_coco2017_subsets(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    calibration_count: int = DEFAULT_CALIBRATION_COUNT,
    evaluation_count: int = DEFAULT_EVALUATION_COUNT,
    seed: int = DEFAULT_SEED,
    local_cache_dir: Path | None = None,
    force: bool = False,
) -> Path:
    """Download, verify disjointness, and persist COCO 2017 train/val subsets."""
    resolved_out = output_dir.resolve()
    if not force and _is_existing_dataset_complete(
        resolved_out,
        calibration_count=calibration_count,
        evaluation_count=evaluation_count,
        seed=seed,
    ):
        return resolved_out

    work_dir = (local_cache_dir or (resolved_out / "_cache")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    train_ann_json = work_dir / "annotations" / "instances_train2017.json"
    val_ann_json = work_dir / "annotations" / "instances_val2017.json"
    if not (train_ann_json.is_file() and val_ann_json.is_file()):
        ann_zip = work_dir / "annotations_trainval2017.zip"
        if not ann_zip.is_file():
            print(f"Downloading COCO annotations archive ({COCO_ANNOTATIONS_URL})...")
            _download_https(COCO_ANNOTATIONS_URL, ann_zip)
        print("Extracting COCO 2017 instance annotations...")
        train_ann_json, val_ann_json = _extract_coco_annotation_jsons(ann_zip, work_dir)

    train_payload = json.loads(train_ann_json.read_text(encoding="utf-8"))
    val_payload = json.loads(val_ann_json.read_text(encoding="utf-8"))

    train_selected, val_selected = select_disjoint_coco_subsets(
        train_images=train_payload["images"],
        val_images=val_payload["images"],
        calibration_count=calibration_count,
        evaluation_count=evaluation_count,
        seed=seed,
    )

    train_dir = resolved_out / "train"
    val_dir = resolved_out / "val"
    _extract_images_from_zip_or_download(
        selected_images=train_selected,
        dest_dir=train_dir,
        split_prefix="train2017",
        base_url=COCO_TRAIN_IMAGE_BASE_URL,
        local_zip=work_dir / "train2017.zip",
    )
    _extract_images_from_zip_or_download(
        selected_images=val_selected,
        dest_dir=val_dir,
        split_prefix="val2017",
        base_url=COCO_VAL_IMAGE_BASE_URL,
        local_zip=work_dir / "val2017.zip",
    )

    train_hashes = {
        str(img["file_name"]): compute_file_sha256(train_dir / str(img["file_name"]))
        for img in train_selected
    }
    val_hashes = {
        str(img["file_name"]): compute_file_sha256(val_dir / str(img["file_name"]))
        for img in val_selected
    }
    shared_hashes = set(train_hashes.values()) & set(val_hashes.values())
    if shared_hashes:
        raise RuntimeError(
            f"Selected COCO train and val subsets share {len(shared_hashes)} image hashes."
        )

    subset_ann = build_coco_val_subset_annotations(val_payload, val_selected, seed=seed)
    ann_out_path = resolved_out / "annotations" / "instances_val2017_subset500.json"
    ann_out_path.parent.mkdir(parents=True, exist_ok=True)
    ann_out_path.write_text(json.dumps(subset_ann, indent=2), encoding="utf-8")

    meta_payload = {
        "source": "COCO 2017 (train2017 + val2017)",
        "is_subset": True,
        "subset_label": f"COCO val2017 subset ({evaluation_count} images, seed={seed})",
        "seed": seed,
        "calibration_split": "train2017",
        "calibration_count": len(train_selected),
        "evaluation_split": "val2017",
        "evaluation_count": len(val_selected),
        "disjoint_verified": True,
        "annotations_path": "annotations/instances_val2017_subset500.json",
        "annotations_sha256": compute_file_sha256(ann_out_path),
        "train_sha256": train_hashes,
        "val_sha256": val_hashes,
    }
    meta_path = resolved_out / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return resolved_out


def main() -> int:
    """CLI entrypoint for fetching verified-disjoint COCO 2017 subsets."""
    parser = argparse.ArgumentParser(
        description="Download and prepare disjoint COCO 2017 train (200) and val (500) subsets."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory (default: /var/lib/edgeforge/datasets/coco2017_subset).",
    )
    parser.add_argument(
        "--calibration-count",
        type=int,
        default=DEFAULT_CALIBRATION_COUNT,
        help="Number of calibration images from train2017 (default: 200).",
    )
    parser.add_argument(
        "--evaluation-count",
        type=int,
        default=DEFAULT_EVALUATION_COUNT,
        help="Number of evaluation images from val2017 (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic random seed for subset selection (default: 42).",
    )
    parser.add_argument(
        "--local-cache-dir",
        type=Path,
        default=None,
        help="Optional directory holding pre-downloaded COCO annotation/zip archives.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild subset even if dataset_meta.json already exists.",
    )
    args = parser.parse_args()
    out_dir = fetch_coco2017_subsets(
        output_dir=args.output_dir,
        calibration_count=args.calibration_count,
        evaluation_count=args.evaluation_count,
        seed=args.seed,
        local_cache_dir=args.local_cache_dir,
        force=args.force,
    )
    print(f"COCO 2017 subsets ready at {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
