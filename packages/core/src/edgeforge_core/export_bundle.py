"""Deterministic firmware bundle data container and ZIP packaging helpers."""

from __future__ import annotations

import zipfile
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


def write_export_bundle(
    files: ExportBundleFiles,
    *,
    bundle_dir: Path,
    out_zip_path: Path,
    timestamp_utc: str | None = None,
    verify_round_trip: bool = True,
) -> tuple[bytes, str, dict[str, Path]]:
    """Atomically write all bundle files, bundle.zip in bundle_dir, and out_zip_path."""
    zip_bytes = build_deterministic_zip(
        files,
        timestamp_utc=timestamp_utc,
        verify_round_trip=verify_round_trip,
    )
    resolved_out = out_zip_path.resolve()
    store_zip_path = (bundle_dir / "bundle.zip").resolve()
    if resolved_out != store_zip_path:
        if resolved_out.is_dir():
            raise IsADirectoryError(f"Output path points to a directory: {resolved_out}")
        atomic_write_bytes(resolved_out, zip_bytes)

    bundle_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for entry_name, entry_bytes in files.to_archive_entries():
        dest = bundle_dir / entry_name
        atomic_write_bytes(dest, entry_bytes)
        written[entry_name] = dest

    store_zip_dest = bundle_dir / "bundle.zip"
    atomic_write_bytes(store_zip_dest, zip_bytes)
    written["bundle.zip"] = store_zip_dest

    return zip_bytes, compute_bytes_sha256(zip_bytes), written
