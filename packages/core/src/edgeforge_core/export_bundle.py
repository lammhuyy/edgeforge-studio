"""Deterministic firmware bundle data container and ZIP packaging helpers."""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from edgeforge_core.export_codegen import parse_c_array_bytes
from edgeforge_core.store import atomic_write_bytes, compute_bytes_sha256

_ZIP_MIN_DATETIME: tuple[int, int, int, int, int, int] = (1980, 1, 1, 0, 0, 0)
_ZIP_MAX_YEAR = 2107


@dataclass(frozen=True)
class ExportBundleFiles:
    """In-memory representation of the 5 deliverables (6 files) packed into bundle.zip."""

    tflite_filename: str
    tflite_bytes: bytes
    model_data_h: str
    model_data_cc: str
    model_metadata_json: str
    model_ops_resolver_h: str
    readme_integration_md: str

    def to_archive_entries(self) -> list[tuple[str, bytes]]:
        """Return deterministically sorted (archive_name, raw_bytes) pairs."""
        entries: list[tuple[str, bytes]] = [
            (self.tflite_filename, self.tflite_bytes),
            ("model_data.h", self.model_data_h.encode("utf-8")),
            ("model_data.cc", self.model_data_cc.encode("utf-8")),
            ("model_metadata.json", self.model_metadata_json.encode("utf-8")),
            ("model_ops_resolver.h", self.model_ops_resolver_h.encode("utf-8")),
            ("README_integration.md", self.readme_integration_md.encode("utf-8")),
        ]
        entries.sort(key=lambda item: item[0])
        return entries


def parse_deterministic_zip_datetime(
    timestamp_utc: str | None,
) -> tuple[int, int, int, int, int, int]:
    """Parse an ISO-8601 UTC timestamp into a valid ZIP (Y, M, D, h, m, s) tuple."""
    if not timestamp_utc:
        return _ZIP_MIN_DATETIME
    normalized = timestamp_utc[:-1] + "+00:00" if timestamp_utc.endswith("Z") else timestamp_utc
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return _ZIP_MIN_DATETIME
    dt_utc = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    if dt_utc.year < 1980:
        return _ZIP_MIN_DATETIME
    if dt_utc.year > _ZIP_MAX_YEAR:
        return (_ZIP_MAX_YEAR, 12, 31, 23, 59, 58)
    # DOS ZIP timestamps have 2-second granularity; round down to even second for determinism.
    even_second = dt_utc.second - (dt_utc.second % 2)
    return (dt_utc.year, dt_utc.month, dt_utc.day, dt_utc.hour, dt_utc.minute, even_second)


def build_deterministic_zip(
    files: ExportBundleFiles,
    *,
    timestamp_utc: str | None = None,
    verify_round_trip: bool = True,
) -> bytes:
    """Build a deterministic, byte-identical ZIP archive from ExportBundleFiles."""
    if verify_round_trip:
        _, parsed_bytes, parsed_len = parse_c_array_bytes(files.model_data_cc)
        if parsed_len != len(files.tflite_bytes) or parsed_bytes != files.tflite_bytes:
            raise ValueError(
                "C-array round-trip verification failed: model_data.cc bytes do not match "
                f"{files.tflite_filename}"
            )

    zip_dt = parse_deterministic_zip_datetime(timestamp_utc)
    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for entry_name, entry_bytes in files.to_archive_entries():
            info = zipfile.ZipInfo(filename=entry_name, date_time=zip_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, entry_bytes)
    return buf.getvalue()


def _stage_out_zip_temp(resolved_out: Path, zip_bytes: bytes) -> Path:
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved_out.name}.",
        suffix=".tmp",
        dir=str(resolved_out.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(zip_bytes)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path


def write_export_bundle(
    files: ExportBundleFiles,
    *,
    bundle_dir: Path,
    out_zip_path: Path,
    timestamp_utc: str | None = None,
    verify_round_trip: bool = True,
    on_staged: Callable[[dict[str, Path]], None] | None = None,
) -> tuple[bytes, str, dict[str, Path]]:
    """Atomically write all bundle files, bundle.zip in bundle_dir, and out_zip_path."""
    zip_bytes = build_deterministic_zip(
        files,
        timestamp_utc=timestamp_utc,
        verify_round_trip=verify_round_trip,
    )
    resolved_out = out_zip_path.resolve()
    resolved_bundle_dir = bundle_dir.resolve()
    store_zip_path = (resolved_bundle_dir / "bundle.zip").resolve()
    if resolved_out.is_dir():
        raise IsADirectoryError(f"Output path points to a directory: {resolved_out}")

    resolved_bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{resolved_bundle_dir.name}.staging.",
            dir=str(resolved_bundle_dir.parent),
        )
    )
    backup_dir: Path | None = None
    out_tmp: Path | None = None
    promoted_bundle = False
    try:
        staged_paths: dict[str, Path] = {}
        for entry_name, entry_bytes in files.to_archive_entries():
            dest = staging_dir / entry_name
            atomic_write_bytes(dest, entry_bytes)
            staged_paths[entry_name] = dest

        staged_zip = staging_dir / "bundle.zip"
        atomic_write_bytes(staged_zip, zip_bytes)
        staged_paths["bundle.zip"] = staged_zip

        if on_staged is not None:
            on_staged(staged_paths)

        if resolved_out != store_zip_path:
            out_tmp = _stage_out_zip_temp(resolved_out, zip_bytes)

        if resolved_bundle_dir.exists():
            backup_candidate = (
                resolved_bundle_dir.parent
                / f".{resolved_bundle_dir.name}.bak.{uuid.uuid4().hex[:8]}"
            )
            os.replace(resolved_bundle_dir, backup_candidate)
            backup_dir = backup_candidate

        os.replace(staging_dir, resolved_bundle_dir)
        promoted_bundle = True

        if out_tmp is not None:
            os.replace(out_tmp, resolved_out)
            out_tmp = None

        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        written = {name: resolved_bundle_dir / name for name in staged_paths}
        return zip_bytes, compute_bytes_sha256(zip_bytes), written
    except BaseException:
        if out_tmp is not None and out_tmp.exists():
            out_tmp.unlink(missing_ok=True)
        if promoted_bundle:
            if resolved_bundle_dir.exists():
                shutil.rmtree(resolved_bundle_dir, ignore_errors=True)
            if backup_dir is not None and backup_dir.exists():
                os.replace(backup_dir, resolved_bundle_dir)
        elif backup_dir is not None and backup_dir.exists() and not resolved_bundle_dir.exists():
            os.replace(backup_dir, resolved_bundle_dir)
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
