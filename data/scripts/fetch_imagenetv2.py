"""Reproducible SHA-256-verified ImageNetV2 fallback dataset fetcher."""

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

IMAGENETV2_URL = (
    "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/"
    "imagenetv2-matched-frequency.tar.gz"
)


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


def fetch_imagenetv2(
    *,
    dest: Path,
    archive: Path | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Download/extract ImageNetV2 matched-frequency and write fallback dataset_meta.json."""
    dest_resolved = dest.resolve()
    val_dir = dest_resolved / "val"
    with tempfile.TemporaryDirectory(prefix="edgeforge_imagenetv2_") as tmp_dir_str:
        archive_path = (
            archive.resolve() if archive is not None else Path(tmp_dir_str) / "imagenetv2.tar.gz"
        )
        if archive is None:
            print(f"Downloading ImageNetV2 matched-frequency from {IMAGENETV2_URL} ...")
            _download_https(IMAGENETV2_URL, archive_path)
        actual_sha = compute_file_sha256(archive_path)
        if expected_sha256 is not None and actual_sha != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {archive_path}: expected {expected_sha256}, got {actual_sha}"
            )
        safe_extract_tar(archive_path, val_dir, strip_top_dir=True)

    meta = {
        "name": "imagenetv2",
        "source_url": IMAGENETV2_URL,
        "archive_sha256": actual_sha,
        "license": "MIT / ImageNetV2 research terms",
        "is_fallback_dataset": True,
        "fallback_label": "Fallback dataset: ImageNetV2 matched-frequency test set",
    }
    (dest_resolved / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"ImageNetV2 ready at {dest_resolved} (sha256={actual_sha[:12]}...)")
    return dest_resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and extract the ImageNetV2 matched-frequency fallback dataset."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/local/imagenetv2"),
        help="Destination directory (default: data/local/imagenetv2)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Optional pre-downloaded local .tar.gz archive path",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected archive SHA-256 hex digest",
    )
    args = parser.parse_args(argv)
    fetch_imagenetv2(
        dest=args.dest,
        archive=args.archive,
        expected_sha256=args.expected_sha256,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
