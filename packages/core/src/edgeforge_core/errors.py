"""Structured errors, CLI response envelopes, and converter diagnostic extractors."""

from __future__ import annotations

import re
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from edgeforge_core.export_metadata import ModelMetadataReport
from edgeforge_core.provenance import (
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    SHA256_PATTERN,
    EvaluationReport,
    ProfileReport,
    QuantizedVariantRecord,
    RunStageManifest,
)

ErrorStage = Literal[
    "zoo",
    "source_to_onnx",
    "onnx_to_tflite_fp32",
    "convert",
    "quantize",
    "quantize_fp16",
    "quantize_int8_dynamic",
    "quantize_int8_full",
    "quantize_int8_full_floatio",
    "evaluate",
    "profile",
    "export",
    "pipeline",
    "bench_import",
    "report",
    "doctor",
]

_OP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"onnx_op_name\s*:\s*([A-Za-z0-9_./:-]+)"),
    re.compile(r"op_type\s*=\s*([A-Za-z0-9_.:-]+)"),
    re.compile(r"Unsupported\s+(?:ONNX\s+)?(?:operator|op)\s*[:=]?\s*['\"]?([A-Za-z0-9_.:-]+)"),
    re.compile(r"Exporting\s+the\s+operator\s+([A-Za-z0-9_.:-]+)\s+to\s+ONNX"),
    re.compile(r"builtin=([A-Z0-9_]+)"),
    re.compile(r"TFLITE_CUSTOM_OP\s*[:=]?\s*([A-Za-z0-9_.:-]+)"),
    re.compile(r"Didn't find op for builtin opcode '([A-Z0-9_]+)'"),
    re.compile(r"Quantization not yet supported for op:\s*'?([A-Za-z0-9_.:-]+)'?"),
    re.compile(r"operator\s+([A-Z][A-Z0-9_.:-]+)\s+(?:is not supported|failed)"),
    re.compile(r"float\s+operators?\s*[:=]?\s*\[?['\"]?([A-Z][A-Z0-9_.:-]+)"),
)


class StructuredError(BaseModel):
    """Actionable failure payload matching structured-error.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.2.0", pattern=SEMVER_PATTERN)
    stage: ErrorStage
    op_name_if_known: str | None = None
    message: str = Field(min_length=1)
    log_excerpt: str = ""
    remediation: str = Field(min_length=1)


class ConvertCliData(BaseModel):
    """Successful payload for edgeforge convert --json."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    onnx_path_rel: str = Field(min_length=1)
    tflite_fp32_path_rel: str = Field(min_length=1)
    model_sha256: str = Field(pattern=SHA256_PATTERN)
    manifest: RunStageManifest


class ConvertCliEnvelope(BaseModel):
    """CLI JSON envelope conforming to contracts/core-facade/schemas/cli-convert.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.1.0", pattern=SEMVER_PATTERN)
    command: Literal["convert"] = "convert"
    ok: bool
    data: ConvertCliData | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> ConvertCliEnvelope:
        if self.ok:
            if self.data is None or self.error is not None:
                raise ValueError("When ok is True, data must be populated and error must be None")
        else:
            if self.data is not None or self.error is None:
                raise ValueError("When ok is False, data must be None and error must be populated")
        return self


class QuantizeCliData(BaseModel):
    """Successful payload for edgeforge quantize --json."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_id: str = Field(pattern=SAFE_ID_PATTERN)
    run_id: str = Field(pattern=SAFE_ID_PATTERN)
    variants: list[QuantizedVariantRecord] = Field(min_length=1)
    manifest: RunStageManifest | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_manifest(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if data.get("manifest") is None:
            data.pop("manifest", None)
        return data


class QuantizeCliEnvelope(BaseModel):
    """CLI JSON envelope conforming to contracts/core-facade/schemas/cli-quantize.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.2.0", pattern=SEMVER_PATTERN)
    command: Literal["quantize"] = "quantize"
    ok: bool
    data: QuantizeCliData | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> QuantizeCliEnvelope:
        if self.ok:
            if self.data is None or self.error is not None:
                raise ValueError("When ok is True, data must be populated and error must be None")
        else:
            if self.data is not None or self.error is None:
                raise ValueError("When ok is False, data must be None and error must be populated")
        return self


class EvaluateCliData(BaseModel):
    """Successful payload for edgeforge evaluate --json conforming to core-facade v1.3.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    evaluation_path_rel: str = Field(min_length=1)
    evaluation: EvaluationReport
    summary_path_rel: str | None = Field(default=None, min_length=1)
    manifest: RunStageManifest | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if data.get("summary_path_rel") is None:
            data.pop("summary_path_rel", None)
        if data.get("manifest") is None:
            data.pop("manifest", None)
        return data


class EvaluateCliEnvelope(BaseModel):
    """CLI JSON envelope conforming to contracts/core-facade/schemas/cli-evaluate.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.3.0", pattern=SEMVER_PATTERN)
    command: Literal["evaluate"] = "evaluate"
    ok: bool
    data: EvaluateCliData | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> EvaluateCliEnvelope:
        if self.ok:
            if self.data is None or self.error is not None:
                raise ValueError("When ok is True, data must be populated and error must be None")
        else:
            if self.data is not None or self.error is None:
                raise ValueError("When ok is False, data must be None and error must be populated")
        return self


class ProfileCliData(BaseModel):
    """Successful payload for edgeforge profile --json conforming to core-facade v1.4.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    profile_path_rel: str = Field(min_length=1)
    profile: ProfileReport
    manifest: RunStageManifest | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_manifest(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if data.get("manifest") is None:
            data.pop("manifest", None)
        return data


class ProfileCliEnvelope(BaseModel):
    """CLI JSON envelope conforming to contracts/core-facade/schemas/cli-profile.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.4.0", pattern=SEMVER_PATTERN)
    command: Literal["profile"] = "profile"
    ok: bool
    data: ProfileCliData | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> ProfileCliEnvelope:
        if self.ok:
            if self.data is None or self.error is not None:
                raise ValueError("When ok is True, data must be populated and error must be None")
        else:
            if self.data is not None or self.error is None:
                raise ValueError("When ok is False, data must be None and error must be populated")
        return self


class ExportCliData(BaseModel):
    """Successful payload for edgeforge export --json conforming to core-facade v1.5.0."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    bundle_dir_rel: str = Field(min_length=1)
    tflite_path_rel: str = Field(min_length=1)
    header_path_rel: str = Field(min_length=1)
    source_path_rel: str | None = Field(default=None, min_length=1)
    resolver_path_rel: str | None = Field(default=None, min_length=1)
    readme_path_rel: str | None = Field(default=None, min_length=1)
    metadata_path_rel: str = Field(min_length=1)
    bundle_zip_path_rel: str | None = Field(default=None, min_length=1)
    out_path: str | None = Field(default=None, min_length=1)
    bundle_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    bundle_size_bytes: int | None = Field(default=None, ge=1)
    files: list[str] | None = Field(default=None, min_length=1)
    metadata: ModelMetadataReport
    manifest: RunStageManifest | None = None

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in (
            "source_path_rel",
            "resolver_path_rel",
            "readme_path_rel",
            "bundle_zip_path_rel",
            "out_path",
            "bundle_sha256",
            "bundle_size_bytes",
            "files",
            "manifest",
        ):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ExportCliEnvelope(BaseModel):
    """CLI JSON envelope conforming to contracts/core-facade/schemas/cli-export.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.5.0", pattern=SEMVER_PATTERN)
    command: Literal["export"] = "export"
    ok: bool
    data: ExportCliData | None = None
    error: StructuredError | None = None

    @model_validator(mode="after")
    def _validate_ok_consistency(self) -> ExportCliEnvelope:
        if self.ok:
            if self.data is None or self.error is not None:
                raise ValueError("When ok is True, data must be populated and error must be None")
        else:
            if self.data is not None or self.error is None:
                raise ValueError("When ok is False, data must be None and error must be populated")
        return self


class EdgeForgeConvertError(Exception):
    """Domain exception wrapping an actionable StructuredError."""

    def __init__(self, structured_error: StructuredError) -> None:
        super().__init__(structured_error.message)
        self.structured_error = structured_error


_TRACEBACK_HEADER_RE = re.compile(r"^Traceback \(most recent call last\):\s*$")
_TRACEBACK_FRAME_RE = re.compile(r'^\s*File\s+"[^"]+",\s+line\s+\d+.*$')
_TRACEBACK_CARET_RE = re.compile(r"^\s*[~^]+\s*$")


def truncate_log_excerpt(raw_log: str, max_lines: int = 40, max_bytes: int = 4096) -> str:
    """Return a bounded diagnostic tail of converter logs without raw Python tracebacks."""
    cleaned = raw_log.strip()
    if not cleaned:
        return ""
    raw_lines = cleaned.splitlines()
    filtered: list[str] = []
    skip_next_code_line = False
    for line in raw_lines:
        if _TRACEBACK_HEADER_RE.match(line):
            skip_next_code_line = False
            continue
        if _TRACEBACK_FRAME_RE.match(line):
            skip_next_code_line = True
            continue
        if skip_next_code_line:
            skip_next_code_line = False
            if line.startswith("    "):
                continue
        if _TRACEBACK_CARET_RE.match(line):
            continue
        filtered.append(line)

    effective = filtered if filtered else [raw_lines[-1]]
    lines = effective[-max_lines:]
    joined = "\n".join(lines)
    encoded = joined.encode("utf-8")
    if len(encoded) <= max_bytes:
        return joined
    tail = encoded[-max_bytes:].decode("utf-8", errors="ignore")
    return tail


def extract_op_name(raw_log: str) -> str | None:
    """Extract offending operator name from converter diagnostics if present."""
    for pattern in _OP_PATTERNS:
        match = pattern.search(raw_log)
        if match:
            op_name = match.group(1).strip()
            if op_name:
                return op_name
    return None


def build_stage_failure_error(
    stage: ErrorStage,
    message: str,
    raw_log: str = "",
    *,
    op_name_if_known: str | None = None,
    remediation: str | None = None,
) -> StructuredError:
    """Construct an actionable StructuredError with extracted op name and bounded log."""
    detected_op = op_name_if_known if op_name_if_known is not None else extract_op_name(raw_log)
    excerpt = truncate_log_excerpt(raw_log)
    default_remediation = (
        f"Inspect {stage} stage diagnostics and verify model opset/operator support "
        "or manifest export.parity_atol settings."
    )
    return StructuredError(
        stage=stage,
        op_name_if_known=detected_op,
        message=message,
        log_excerpt=excerpt,
        remediation=remediation or default_remediation,
    )
