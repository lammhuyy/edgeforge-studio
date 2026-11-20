"""Unit tests for atomic artifact store writes, fault injection, and CAS integrity."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from edgeforge_core.store import (
    ArtifactStore,
    atomic_copy_file,
    atomic_write_bytes,
    atomic_write_json,
    compute_sha256,
)


def test_atomic_writes_leave_no_temp_files(tmp_path: Path) -> None:
    """atomic_write_bytes and atomic_write_json commit cleanly without leftover .tmp files."""
    target = tmp_path / "out" / "data.bin"
    atomic_write_bytes(target, b"hello-edgeforge")
    assert target.read_bytes() == b"hello-edgeforge"

    json_target = tmp_path / "out" / "meta.json"
    atomic_write_json(json_target, {"ok": True})
    assert '"ok": true' in json_target.read_text(encoding="utf-8")

    leftovers = list((tmp_path / "out").glob("*.tmp"))
    assert leftovers == []


def test_mid_write_fault_injection_leaves_zero_partial_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulating a crash during os.replace cleans temp files and preserves prior state."""
    existing = tmp_path / "existing.bin"
    existing.write_bytes(b"original-content")
    fresh = tmp_path / "fresh.bin"

    def _boom(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        raise OSError("Simulated power loss during atomic move")

    monkeypatch.setattr(os, "replace", _boom)

    with pytest.raises(OSError, match="Simulated power loss"):
        atomic_write_bytes(existing, b"corrupted-new-content")
    assert existing.read_bytes() == b"original-content"

    with pytest.raises(OSError, match="Simulated power loss"):
        atomic_write_bytes(fresh, b"partial-new-content")
    assert not fresh.exists()

    src_copy = tmp_path / "src.bin"
    src_copy.write_bytes(b"source-payload")
    with pytest.raises(OSError, match="Simulated power loss"):
        atomic_copy_file(src_copy, tmp_path / "dest.bin")
    assert not (tmp_path / "dest.bin").exists()

    assert list(tmp_path.glob("*.tmp")) == []


def test_cas_store_promotion_and_corruption_detection(tmp_path: Path) -> None:
    """ArtifactStore promotes to CAS, restores cleanly, and rejects tampered blobs."""
    store = ArtifactStore(tmp_path / "artifacts", workspace_root=tmp_path)
    tmp_src = tmp_path / "staging.tflite.tmp"
    tmp_src.write_bytes(b"\x1c\x00\x00\x00TFL3payload")
    expected_sha = compute_sha256(tmp_src)

    dest = store.stage_dir("m", "r1", "convert") / "m_fp32.tflite"
    digest = store.store_stage_output(tmp_src, "fp32_tflite", dest)

    assert not tmp_src.exists()
    assert dest.is_file()
    assert digest.sha256 == expected_sha
    cas_blob = store.cas_blob_path(expected_sha)
    assert cas_blob.is_file()

    restored = store.stage_dir("m", "r2", "convert") / "m_fp32.tflite"
    r_digest = store.restore_cas_output(expected_sha, "fp32_tflite", restored)
    assert r_digest.sha256 == expected_sha

    # Corrupt CAS blob and confirm restore rejects it
    cas_blob.write_bytes(b"tampered")
    with pytest.raises(FileNotFoundError, match="missing or corrupted"):
        store.restore_cas_output(expected_sha, "fp32_tflite", tmp_path / "bad.tflite")
