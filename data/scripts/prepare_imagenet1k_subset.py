"""Build a disjoint calibration/eval subset from a user's own ImageNet-1k validation folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from pathlib import Path

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".ppm"})


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_imagenet1k_subset(
    *,
    source_val_dir: Path,
    dest: Path,
    cal_count: int = 200,
    eval_count: int = 500,
    seed: int = 42,
    copy_files: bool = True,
) -> Path:
    """Partition user-supplied ImageNet-1k val ImageFolder into disjoint train/ and val/ splits."""
    if cal_count < 100 or cal_count > 300:
        raise ValueError(f"--cal-count must be within [100, 300], got {cal_count}")
    if eval_count < 1:
        raise ValueError(f"--eval-count must be >= 1, got {eval_count}")

    src_resolved = source_val_dir.resolve()
    if not src_resolved.is_dir():
        raise FileNotFoundError(f"Source ImageNet-1k val directory not found: {src_resolved}")

    class_dirs = sorted(p for p in src_resolved.iterdir() if p.is_dir())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found under {src_resolved}")

    all_items: list[tuple[str, Path, int, str]] = []
    class_to_idx: dict[str, int] = {}
    for idx, c_dir in enumerate(class_dirs):
        class_to_idx[c_dir.name] = idx
        for img_path in sorted(
            p for p in c_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ):
            rel_id = img_path.relative_to(src_resolved).as_posix()
            all_items.append((rel_id, img_path.resolve(), idx, c_dir.name))

    total_needed = cal_count + eval_count
    if len(all_items) < total_needed:
        raise ValueError(
            f"Found {len(all_items)} images under {src_resolved}, fewer than needed {total_needed}"
        )

    rng = random.Random(seed)  # noqa: S311 - deterministic dataset split sampling
    shuffled = list(all_items)
    rng.shuffle(shuffled)

    # Deduplicate by content SHA-256 so calibration & evaluation are strictly disjoint
    seen_hashes: set[str] = set()
    unique_records: list[tuple[str, Path, int, str, str]] = []
    for rel_id, img_path, label_idx, cls_name in shuffled:
        sha = compute_file_sha256(img_path)
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)
        unique_records.append((rel_id, img_path, label_idx, cls_name, sha))
        if len(unique_records) >= total_needed:
            break

    if len(unique_records) < total_needed:
        raise ValueError(
            f"Only {len(unique_records)} unique-hash images available; need {total_needed}."
        )

    cal_selected = unique_records[:cal_count]
    eval_selected = unique_records[cal_count:total_needed]

    dest_resolved = dest.resolve()
    train_dir = dest_resolved / "train"
    val_dir = dest_resolved / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    def _materialize(
        records: list[tuple[str, Path, int, str, str]],
        split_dir: Path,
        prefix: str,
    ) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        for idx, (_rel_id, src_path, label_idx, cls_name, sha) in enumerate(records):
            rel_out = Path(cls_name) / src_path.name
            target = (split_dir / rel_out).resolve()
            if not target.is_relative_to(split_dir.resolve()):
                raise ValueError(f"Unsafe destination path for {src_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.exists():
                target.unlink()
            if copy_files:
                shutil.copy2(src_path, target)
            else:
                try:
                    os.link(src_path, target)
                except OSError:
                    shutil.copy2(src_path, target)
            entries.append(
                {
                    "sample_id": f"{prefix}_{idx:05d}",
                    "path": rel_out.as_posix(),
                    "label": label_idx,
                    "content_sha256": sha,
                }
            )
        return entries

    cal_entries = _materialize(cal_selected, train_dir, "im1k_cal")
    eval_entries = _materialize(eval_selected, val_dir, "im1k_val")

    (train_dir / "samples.json").write_text(
        json.dumps(cal_entries, indent=2) + "\n",
        encoding="utf-8",
    )
    (val_dir / "samples.json").write_text(
        json.dumps(eval_entries, indent=2) + "\n",
        encoding="utf-8",
    )

    meta = {
        "name": "imagenet1k_val",
        "is_fallback_dataset": False,
        "fallback_label": None,
        "seed": seed,
        "cal_count": cal_count,
        "eval_count": eval_count,
        "disjoint_verified": True,
        "class_to_idx": class_to_idx,
    }
    (dest_resolved / "dataset_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Prepared disjoint ImageNet-1k subset at {dest_resolved} "
        f"({cal_count} cal / {eval_count} val)"
    )
    return dest_resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build disjoint calibration & evaluation subsets from local ImageNet-1k val."
    )
    parser.add_argument(
        "--source-val-dir",
        type=Path,
        required=True,
        help="Path to user's local ImageNet-1k validation ImageFolder directory",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/local/imagenet1k_subset"),
        help="Output dataset directory (default: data/local/imagenet1k_subset)",
    )
    parser.add_argument(
        "--cal-count",
        type=int,
        default=200,
        help="Calibration sample count in [100, 300] (default: 200)",
    )
    parser.add_argument(
        "--eval-count",
        type=int,
        default=500,
        help="Evaluation sample count (default: 500)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy images into dest (default; keeps files strictly inside split root)",
    )
    parser.add_argument(
        "--hardlink",
        action="store_true",
        help="Hardlink images into dest instead of copying (falls back to copy across filesystems)",
    )
    args = parser.parse_args(argv)
    prepare_imagenet1k_subset(
        source_val_dir=args.source_val_dir,
        dest=args.dest,
        cal_count=args.cal_count,
        eval_count=args.eval_count,
        seed=args.seed,
        copy_files=not args.hardlink,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
