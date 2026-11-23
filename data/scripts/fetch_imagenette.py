"""Reproducible SHA-256-verified Imagenette2 fallback dataset fetcher."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

IMAGENETTE_URLS: dict[str, str] = {
    "320": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
    "160": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
    "full": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
}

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


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _download_https(url: str, dest_file: Path) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS dataset URL: {url!r}")
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    with (
        urllib.request.urlopen(url, timeout=60) as resp,  # noqa: S310 - scheme validated as https
        dest_file.open("wb") as out_fh,
    ):
        shutil.copyfileobj(resp, out_fh, length=65536)


def safe_extract_tar(archive_path: Path, dest_dir: Path, *, strip_top_dir: bool = True) -> None:
    """Extract regular files from tar archive safely enforcing is_relative_to containment."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink entry in archive: {member.name!r}")
            raw_parts = Path(member.name).parts
            if Path(member.name).is_absolute() or ".." in raw_parts:
                raise ValueError(f"Refusing unsafe path traversal entry: {member.name!r}")
            rel_parts = raw_parts[1:] if (strip_top_dir and len(raw_parts) > 1) else raw_parts
            if not rel_parts or (strip_top_dir and len(raw_parts) == 1 and member.isdir()):
                continue
            target_path = (dest_resolved / Path(*rel_parts)).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise ValueError(f"Archive member escaped destination: {member.name!r}")
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with src_fh, target_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=65536)


def _has_prepared_splits(dest_dir: Path) -> bool:
    train_dir = dest_dir / "train"
    val_dir = dest_dir / "val"
    meta_file = dest_dir / "dataset_meta.json"
    if not (train_dir.is_dir() and val_dir.is_dir() and meta_file.is_file()):
        return False
    return any(p.is_file() for p in train_dir.rglob("*")) and any(
        p.is_file() for p in val_dir.rglob("*")
    )


def fetch_imagenette(
    *,
    dest: Path,
    variant: str = "320",
    archive: Path | None = None,
    expected_sha256: str | None = None,
    force: bool = False,
) -> Path:
    """Download/extract Imagenette2 and write dataset_meta.json flagging fallback provenance."""
    url = IMAGENETTE_URLS[variant]
    dest_resolved = dest.resolve()

    if not force and _has_prepared_splits(dest_resolved):
        print(f"Imagenette2 already prepared at {dest_resolved} (use --force to re-download)")
        return dest_resolved

    with tempfile.TemporaryDirectory(prefix="edgeforge_imagenette_") as tmp_dir_str:
        archive_path = (
            archive.resolve() if archive is not None else Path(tmp_dir_str) / "imagenette2.tgz"
        )
        if archive is None:
            print(f"Downloading Imagenette2 ({variant}) from {url} ...")
            _download_https(url, archive_path)
        actual_sha = compute_file_sha256(archive_path)
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {archive_path}: expected {expected_sha256}, got {actual_sha}"
            )
        safe_extract_tar(archive_path, dest_resolved, strip_top_dir=True)

    if not (dest_resolved / "train").is_dir() or not (dest_resolved / "val").is_dir():
        raise RuntimeError(
            f"Extracted archive at {dest_resolved} is missing required train/ or val/ splits."
        )

    meta = {
        "name": "imagenette2",
        "variant": variant,
        "source_url": url,
        "archive_sha256": actual_sha,
        "license": "Apache-2.0 (FastAI wrapper) / ImageNet subset terms",
        "is_fallback_dataset": True,
        "fallback_label": (
            f"Fallback dataset: Imagenette2-{variant} validation split "
            "(10-class subset of ImageNet)"
        ),
        "wnid_to_label": IMAGENETTE_WNID_TO_LABEL,
    }
    (dest_resolved / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Imagenette2 ready at {dest_resolved} (sha256={actual_sha[:12]}...)")
    print(
        "Note: packages/core/zoo/models/mobilenetv2_035_96.yaml uses "
        "/var/lib/edgeforge/datasets/imagenette2"
    )
    return dest_resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and extract the Imagenette2 fallback classification dataset."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/local/imagenette2"),
        help="Destination directory (default: data/local/imagenette2)",
    )
    parser.add_argument(
        "--variant",
        choices=sorted(IMAGENETTE_URLS.keys()),
        default="320",
        help="Imagenette resolution variant (default: 320)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Optional pre-downloaded local .tgz archive path",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected archive SHA-256 hex digest",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if splits already exist",
    )
    args = parser.parse_args(argv)
    fetch_imagenette(
        dest=args.dest,
        variant=args.variant,
        archive=args.archive,
        expected_sha256=args.expected_sha256,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
