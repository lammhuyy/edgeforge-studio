"""Deterministic firmware bundle data container and ZIP packaging helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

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
