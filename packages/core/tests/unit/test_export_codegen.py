"""Unit tests for C-array generation, round-trip byte fidelity, and idempotency (US2)."""

from __future__ import annotations

import hashlib
import zipfile
from io import BytesIO

import pytest

from edgeforge_core.export_bundle import (
    ExportBundleFiles,
    build_deterministic_zip,
    parse_deterministic_zip_datetime,
)
from edgeforge_core.export_codegen import (
    build_header_guard,
    build_model_symbol_name,
    parse_c_array_bytes,
    render_model_data_cc,
    render_model_data_h,
    sanitize_c_identifier,
)


def test_symbol_sanitization_and_header_guards() -> None:
    """Identifiers with hyphens, dots, or leading digits sanitize to valid C symbols."""
    assert sanitize_c_identifier("mobilenetv2-0.35_96") == "mobilenetv2_0_35_96"
    assert sanitize_c_identifier("123model") == "_123model"
    assert sanitize_c_identifier("---") == "model_data"
    assert build_model_symbol_name("mobilenetv2-035", "int8_full") == (
        "model_mobilenetv2_035_int8_full_data"
    )
    assert build_header_guard("model_data.h") == "EDGEFORGE_MODEL_DATA_H_"


@pytest.mark.parametrize(
    "payload",
    [
        bytes([0x00]),
        bytes(range(256)),
        bytes([0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0xFF, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70]),
    ],
)
def test_c_array_round_trip_matches_tflite_bytes_exactly(payload: bytes) -> None:
    """Parsing bytes back out of model_data.cc reproduces the input bytes byte for byte."""
    sha256 = hashlib.sha256(payload).hexdigest()
    symbol = build_model_symbol_name("mobilenetv2_035_96", "int8_full")

    header = render_model_data_h(
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    source = render_model_data_cc(
        tflite_bytes=payload,
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )

    # Header structural requirements
    assert "#ifndef EDGEFORGE_MODEL_DATA_H_" in header
    assert "#define EDGEFORGE_MODEL_DATA_H_" in header
    assert "#endif" in header
    assert 'extern "C"' in header
    assert "MODEL_DATA_SECTION" in header
    assert "__GNUC__" in header
    assert "__CC_ARM" in header or "__ARMCC_VERSION" in header
    assert "__ICCARM__" in header
    assert sha256 in header
    assert "0.1.0" in header
    assert "2026-11-27T16:00:00Z" in header
    assert f"extern const unsigned char {symbol}[];" in header
    assert f"extern const unsigned int {symbol}_len;" in header

    # Source structural requirements
    assert '#include "model_data.h"' in source
    assert "alignas(16)" in source
    assert "MODEL_DATA_SECTION" in source
    assert f"const unsigned int {symbol}_len = {len(payload)}u;" in source
    assert sha256 in source

    # Byte-exact round-trip verification
    parsed_symbol, parsed_bytes, parsed_len = parse_c_array_bytes(source)
    assert parsed_symbol == symbol
    assert parsed_len == len(payload)
    assert parsed_bytes == payload


def test_c_array_and_zip_generation_are_idempotent() -> None:
    """Repeated generation with identical inputs produces byte-identical sources and ZIP archive."""
    payload = b"TFL3" + bytes(range(64))
    sha256 = hashlib.sha256(payload).hexdigest()
    symbol = build_model_symbol_name("mobilenetv2_035_96", "int8_full")

    h1 = render_model_data_h(
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    h2 = render_model_data_h(
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    cc1 = render_model_data_cc(
        tflite_bytes=payload,
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    cc2 = render_model_data_cc(
        tflite_bytes=payload,
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    assert h1 == h2
    assert cc1 == cc2

    bundle = ExportBundleFiles(
        tflite_filename="model_mobilenetv2_035_96_int8_full.tflite",
        tflite_bytes=payload,
        model_data_h=h1,
        model_data_cc=cc1,
        model_metadata_json='{"ok": true}\n',
        model_ops_resolver_h="// resolver\n",
        readme_integration_md="# guide\n",
    )
    zip1 = build_deterministic_zip(bundle, timestamp_utc="2026-11-27T16:00:01Z")
    zip2 = build_deterministic_zip(bundle, timestamp_utc="2026-11-27T16:00:01Z")
    assert zip1 == zip2

    with zipfile.ZipFile(BytesIO(zip1), "r") as zf:
        names = zf.namelist()
        assert names == sorted(names)
        assert names == [
            "README_integration.md",
            "model_data.cc",
            "model_data.h",
            "model_metadata.json",
            "model_mobilenetv2_035_96_int8_full.tflite",
            "model_ops_resolver.h",
        ]
        for info in zf.infolist():
            assert info.date_time == parse_deterministic_zip_datetime("2026-11-27T16:00:01Z")


def test_deterministic_zip_rejects_corrupted_c_array_mismatch() -> None:
    """build_deterministic_zip fails fast if model_data.cc bytes diverge from .tflite."""
    payload = b"TFL3\x01\x02\x03\x04"
    sha256 = hashlib.sha256(payload).hexdigest()
    symbol = build_model_symbol_name("tiny", "int8_full")
    h = render_model_data_h(
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    bad_cc = render_model_data_cc(
        tflite_bytes=b"TFL3\xff\xff\xff\xff",
        symbol_name=symbol,
        model_sha256=sha256,
        tool_version="0.1.0",
        generated_date="2026-11-27T16:00:00Z",
    )
    bundle = ExportBundleFiles(
        tflite_filename="model_tiny_int8_full.tflite",
        tflite_bytes=payload,
        model_data_h=h,
        model_data_cc=bad_cc,
        model_metadata_json="{}\n",
        model_ops_resolver_h="// ok\n",
        readme_integration_md="# ok\n",
    )
    with pytest.raises(ValueError, match="round-trip"):
        build_deterministic_zip(bundle, timestamp_utc="2026-11-27T16:00:00Z")
