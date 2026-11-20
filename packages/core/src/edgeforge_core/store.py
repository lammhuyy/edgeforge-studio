"""Content-addressed atomic artifact store and input-hash stage cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from edgeforge_core.provenance import ArtifactDigest


def compute_bytes_sha256(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest for in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256(path: Path) -> str:
    """Stream-compute lowercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(target_path: Path, data: bytes) -> Path:
    """Write bytes to a same-filesystem temp file, fsync, and atomically move into place."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def atomic_write_text(target_path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to target_path."""
    return atomic_write_bytes(target_path, text.encode("utf-8"))


def atomic_write_json(target_path: Path, payload: Any) -> Path:
    """Atomically write pretty-printed UTF-8 JSON to target_path."""
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    return atomic_write_text(target_path, serialized)


def atomic_copy_file(src_path: Path, target_path: Path) -> Path:
    """Atomically copy src_path into target_path using same-filesystem staging."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with src_path.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=65536)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


class ArtifactStore:
    """Manages content-addressed blobs, run stage outputs, and stage cache entries."""

    def __init__(self, artifacts_root: Path, workspace_root: Path | None = None) -> None:
        self.artifacts_root = artifacts_root.resolve()
        self.workspace_root = (workspace_root or self.artifacts_root.parent).resolve()
        self.cas_root = self.artifacts_root / ".cas" / "sha256"
        self.cache_root = self.artifacts_root / ".cache"

    def relative_path(self, path: Path) -> str:
        """Return POSIX path relative to workspace_root when nested, else path.name."""
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.workspace_root).as_posix()
        except ValueError:
            return resolved.as_posix()

    def cas_blob_path(self, sha256: str) -> Path:
        """Return canonical CAS blob location for a SHA-256 hex digest."""
        return self.cas_root / sha256[:2] / sha256

    def stage_dir(self, model_id: str, run_id: str, stage: str) -> Path:
        """Return directory for a model run stage."""
        return self.artifacts_root / model_id / run_id / stage

    def put_file_in_cas(self, src_path: Path) -> tuple[str, int, Path]:
        """Store file content atomically in CAS and return (sha256, size_bytes, blob_path)."""
        sha256 = compute_sha256(src_path)
        size_bytes = src_path.stat().st_size
        blob_path = self.cas_blob_path(sha256)
        if not blob_path.is_file() or compute_sha256(blob_path) != sha256:
            atomic_copy_file(src_path, blob_path)
        return sha256, size_bytes, blob_path

    def store_stage_output(
        self, src_tmp_path: Path, logical_name: str, dest_path: Path
    ) -> ArtifactDigest:
        """Promote a temporary stage artifact into CAS and its run destination atomically."""
        sha256, size_bytes, _ = self.put_file_in_cas(src_tmp_path)
        atomic_copy_file(src_tmp_path, dest_path)
        if src_tmp_path.exists():
            src_tmp_path.unlink(missing_ok=True)
        return ArtifactDigest(
            name=logical_name,
            path_rel=self.relative_path(dest_path),
            sha256=sha256,
            size_bytes=size_bytes,
        )

    def restore_cas_output(self, sha256: str, logical_name: str, dest_path: Path) -> ArtifactDigest:
        """Materialize a verified CAS blob into a new run stage directory atomically."""
        blob_path = self.cas_blob_path(sha256)
        if not blob_path.is_file() or compute_sha256(blob_path) != sha256:
            raise FileNotFoundError(f"CAS blob missing or corrupted for digest {sha256}")
        atomic_copy_file(blob_path, dest_path)
        size_bytes = dest_path.stat().st_size
        return ArtifactDigest(
            name=logical_name,
            path_rel=self.relative_path(dest_path),
            sha256=sha256,
            size_bytes=size_bytes,
        )

    def compute_stage_input_hash(
        self,
        *,
        stage: str,
        model_id: str,
        input_digests: list[ArtifactDigest],
        manifest_subset: dict[str, Any],
        tool_versions: dict[str, str],
        seed: int,
    ) -> str:
        """Compute canonical SHA-256 input hash for resumable stage caching."""
        canonical_payload = {
            "stage": stage,
            "model_id": model_id,
            "inputs": [
                {"name": item.name, "sha256": item.sha256, "size_bytes": item.size_bytes}
                for item in sorted(input_digests, key=lambda d: d.name)
            ],
            "manifest": manifest_subset,
            "tool_versions": tool_versions,
            "seed": seed,
        }
        encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return compute_bytes_sha256(encoded)

    def lookup_stage_cache(self, stage_input_hash: str) -> dict[str, Any] | None:
        """Load cached stage metadata if present and all referenced CAS blobs verify."""
        cache_file = self.cache_root / f"{stage_input_hash}.json"
        if not cache_file.is_file():
            return None
        try:
            record = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict):
            return None
        outputs = record.get("outputs")
        if not isinstance(outputs, list) or not outputs:
            return None
        for entry in outputs:
            if not isinstance(entry, dict):
                return None
            sha = entry.get("sha256")
            if not isinstance(sha, str) or len(sha) != 64:
                return None
            blob = self.cas_blob_path(sha)
            if not blob.is_file() or compute_sha256(blob) != sha:
                return None
        return record

    def save_stage_cache(self, stage_input_hash: str, record: dict[str, Any]) -> Path:
        """Persist stage cache record atomically."""
        cache_file = self.cache_root / f"{stage_input_hash}.json"
        return atomic_write_json(cache_file, record)

    @staticmethod
    def cleanup_temp_files(*paths: Path) -> None:
        """Delete temporary staging files if present."""
        for path in paths:
            if path.exists() and path.is_file():
                path.unlink(missing_ok=True)

    @staticmethod
    def cleanup_scratch_dir(scratch_dir: Path) -> None:
        """Remove a transient run scratch directory and any temporary files inside it."""
        if scratch_dir.exists():
            shutil.rmtree(scratch_dir, ignore_errors=True)
