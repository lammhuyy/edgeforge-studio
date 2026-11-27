"""Deterministic C/C++ and Markdown code generation helpers for firmware bundle export."""

from __future__ import annotations

import re

_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def sanitize_c_identifier(raw: str, *, fallback: str = "model_data") -> str:
    """Convert an arbitrary model/mode string into a valid C/C++ identifier."""
    cleaned = _NON_IDENT_RE.sub("_", raw.strip())
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def build_model_symbol_name(model_id: str, mode: str) -> str:
    """Build deterministic C byte-array symbol name for a (model_id, mode) pair."""
    return sanitize_c_identifier(f"model_{model_id}_{mode}_data")


def build_header_guard(filename: str, *, prefix: str = "EDGEFORGE") -> str:
    """Build deterministic uppercase C/C++ include guard macro name."""
    stem = sanitize_c_identifier(filename).upper()
    pref = sanitize_c_identifier(prefix).upper()
    return f"{pref}_{stem}_"
