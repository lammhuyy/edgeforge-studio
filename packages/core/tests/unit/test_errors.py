"""Unit tests for operator extraction, bounded log excerpts, and StructuredError models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from edgeforge_core.errors import (
    ConvertCliEnvelope,
    build_stage_failure_error,
    extract_op_name,
    truncate_log_excerpt,
)


@pytest.mark.parametrize(
    ("raw_log", "expected_op"),
    [
        ("onnx2tf: ERROR node=/act/HardSwish op_type=HardSwish failed", "HardSwish"),
        ("RuntimeError: Unsupported ONNX operator: GatherElements", "GatherElements"),
        ("Exporting the operator AtenCustomOp to ONNX opset 17 is not supported", "AtenCustomOp"),
        (
            "profile.py: op[14] builtin=RESIZE_NEAREST_NEIGHBOR version=3 -> UNSUPPORTED",
            "RESIZE_NEAREST_NEIGHBOR",
        ),
        ("TFLITE_CUSTOM_OP=CustomFoo unsupported", "CustomFoo"),
        ("Generic converter exit code 1 with no operator name", None),
    ],
)
def test_extract_op_name(raw_log: str, expected_op: str | None) -> None:
    """Operator extractor detects op names across converter log formats or returns None."""
    assert extract_op_name(raw_log) == expected_op


def test_truncate_log_excerpt_strips_raw_tracebacks_and_bounds_size() -> None:
    """truncate_log_excerpt strips raw Python traceback frames and enforces line/byte bounds."""
    raw = (
        "Traceback (most recent call last):\n"
        '  File "/tmp/worker.py", line 42, in main\n'
        "    convert_model()\n"
        "    ^^^^^^^^^^^^^^^\n"
        "RuntimeError: Unsupported operator: NonMaxSuppression\n"
    )
    excerpt = truncate_log_excerpt(raw)
    assert "Traceback (most recent call last):" not in excerpt
    assert 'File "/tmp/worker.py"' not in excerpt
    assert "NonMaxSuppression" in excerpt

    long_lines = "\n".join(f"line_{i:03d}: " + ("x" * 120) for i in range(80))
    bounded = truncate_log_excerpt(long_lines, max_lines=40, max_bytes=4096)
    assert len(bounded.encode("utf-8")) <= 4096
    assert len(bounded.splitlines()) <= 40


def test_build_stage_failure_error_and_envelope_validation() -> None:
    """StructuredError and ConvertCliEnvelope enforce contract consistency."""
    err = build_stage_failure_error(
        stage="onnx_to_tflite_fp32",
        message="Conversion failed",
        raw_log="op_type=GridSample unsupported",
    )
    assert err.op_name_if_known == "GridSample"
    assert err.remediation

    with pytest.raises(ValidationError):
        ConvertCliEnvelope(ok=True, data=None, error=err)

    with pytest.raises(ValidationError):
        ConvertCliEnvelope(ok=False, data=None, error=None)
