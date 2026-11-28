"""Zoo model manifest Pydantic schema, YAML loader, and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.provenance import (
    PACKAGE_ROOT,
    SAFE_ID_PATTERN,
    SEMVER_PATTERN,
    SHA256_PATTERN,
)

DEFAULT_ZOO_MODELS_DIR = PACKAGE_ROOT / "zoo" / "models"


class WeightsSpec(BaseModel):
    """Model weight provenance declaration (never committed to git)."""

    model_config = ConfigDict(extra="forbid")

    location: str = Field(min_length=1)
    location_type: Literal["local_path", "url"]
    sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    committed_to_repo: Literal[False]


class SourceSpec(BaseModel):
    """Source model framework and entrypoint specification."""

    model_config = ConfigDict(extra="forbid")

    framework: Literal["pytorch", "keras", "onnx"]
    entrypoint: str = Field(min_length=1)
    weights: WeightsSpec
    license: str = Field(min_length=1)


class InputSpec(BaseModel):
    """Canonical NHWC input tensor specification paired with source framework layout."""

    model_config = ConfigDict(extra="forbid")

    shape: list[int] = Field(min_length=4, max_length=4)
    dtype: Literal["float32", "uint8", "int8"]
    layout_source: Literal["NHWC", "NCHW", "NCW"]

    @field_validator("shape")
    @classmethod
    def _validate_positive_dims(cls, value: list[int]) -> list[int]:
        if any(dim < 1 for dim in value):
            raise ValueError("input.shape dimensions must all be integers >= 1")
        return value


class PreprocessSpec(BaseModel):
    """Single-source-of-truth preprocessing parameters driven by the zoo manifest."""

    model_config = ConfigDict(extra="forbid")

    resize_mode: Literal["bilinear", "letterbox", "nearest", "none"]
    keep_aspect: bool
    color_order: Literal["RGB", "BGR", "GRAY", "NONE"]
    mean: list[float] = Field(min_length=1)
    std: list[float] = Field(min_length=1)
    scale: float = Field(gt=0.0)

    @field_validator("std")
    @classmethod
    def _validate_positive_std(cls, value: list[float]) -> list[float]:
        if any(v <= 0.0 for v in value):
            raise ValueError("preprocess.std values must all be strictly > 0")
        return value


OutputTensorRole = Literal["boxes_norm", "class_scores", "logits", "probabilities"]


class OutputTensorSpec(BaseModel):
    """Named output tensor descriptor for multi-output models such as split detection heads."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    role: OutputTensorRole
    shape: list[int] = Field(min_length=2)
    value_range: list[float] | None = Field(default=None, min_length=2, max_length=2)

    @field_validator("shape")
    @classmethod
    def _validate_positive_tensor_dims(cls, value: list[int]) -> list[int]:
        if any(dim < 1 for dim in value):
            raise ValueError("output.tensors[].shape dimensions must all be integers >= 1")
        return value

    @field_validator("value_range")
    @classmethod
    def _validate_value_range(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        import math

        if any(not math.isfinite(v) for v in value):
            raise ValueError("output.tensors[].value_range values must be finite")
        if value[0] > value[1]:
            raise ValueError("output.tensors[].value_range[0] must be <= value_range[1]")
        return value

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        if data.get("value_range") is None:
            data.pop("value_range", None)
        return data


class DetectionPostprocessSpec(BaseModel):
    """Detection postprocessing defaults declared in the zoo manifest."""

    model_config = ConfigDict(extra="forbid")

    box_format: Literal["cxcywh_norm", "xyxy_norm"] = "cxcywh_norm"
    conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    eval_conf_threshold: float = Field(default=0.001, ge=0.0, le=1.0, allow_inf_nan=False)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0, allow_inf_nan=False)
    eval_iou_threshold: float = Field(default=0.65, ge=0.0, le=1.0, allow_inf_nan=False)
    max_detections: int = Field(default=300, ge=1)


class OutputSpec(BaseModel):
    """Model output head specification."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["logits", "probabilities", "yolo_raw", "yolo_split_norm"]
    num_classes: int = Field(ge=1)
    labels: list[str] = Field(min_length=1)
    tensors: list[OutputTensorSpec] | None = Field(default=None, min_length=1)
    postprocess: DetectionPostprocessSpec | None = None

    @field_validator("labels")
    @classmethod
    def _validate_nonempty_labels(cls, value: list[str]) -> list[str]:
        if any(not label for label in value):
            raise ValueError("output.labels entries must be non-empty strings")
        return value

    @model_validator(mode="after")
    def _validate_split_head_tensors(self) -> OutputSpec:
        if self.tensors is not None:
            names = [item.name for item in self.tensors]
            if len(set(names)) != len(names):
                raise ValueError("output.tensors names must be unique")
        if self.kind == "yolo_split_norm":
            if not self.tensors:
                raise ValueError("output.tensors is required when output.kind is 'yolo_split_norm'")
            roles = {item.role for item in self.tensors}
            missing = sorted({"boxes_norm", "class_scores"} - roles)
            if missing:
                raise ValueError(
                    "output.kind='yolo_split_norm' requires output.tensors roles "
                    f"'boxes_norm' and 'class_scores' (missing: {', '.join(missing)})"
                )
        return self

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in ("tensors", "postprocess"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class DatasetSplit(BaseModel):
    """Dataset path/split definition for calibration or evaluation."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    split: str | None = Field(default=None, min_length=1)
    count: int = Field(ge=1)
    seed: int = Field(ge=0)


class DatasetsSpec(BaseModel):
    """Disjoint calibration and evaluation datasets."""

    model_config = ConfigDict(extra="forbid")

    calibration: DatasetSplit
    evaluation: DatasetSplit

    @model_validator(mode="after")
    def _ensure_disjoint_splits(self) -> DatasetsSpec:
        cal_split = (self.calibration.split or "").strip()
        eval_split = (self.evaluation.split or "").strip()
        if self.calibration.path == self.evaluation.path and cal_split == eval_split:
            raise ValueError(
                "datasets.calibration and datasets.evaluation must be disjoint "
                f"(shared path={self.calibration.path!r}, split={cal_split!r})"
            )
        return self


QuantizeManifestMode = Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
LeakPolicy = Literal["flag", "fail"]


class QuantizationSpec(BaseModel):
    """Quantization target modes, I/O types, leak policy, and correlation sanity threshold."""

    model_config = ConfigDict(extra="forbid")

    default_modes: list[QuantizeManifestMode] = Field(min_length=1)
    io_type: Literal["int8", "uint8", "float32"]
    leak_policy: LeakPolicy = "flag"
    correlation_min: float = Field(default=0.90, ge=-1.0, le=1.0, allow_inf_nan=False)
    min_unique_bins: int = Field(default=2, ge=2)

    @field_validator("default_modes")
    @classmethod
    def _validate_unique_modes(
        cls,
        value: list[QuantizeManifestMode],
    ) -> list[QuantizeManifestMode]:
        if len(set(value)) != len(value):
            raise ValueError("quantization.default_modes entries must be unique")
        return value


class ExportSpec(BaseModel):
    """Export configuration including ONNX opset, MCU targets, and parity tolerance."""

    model_config = ConfigDict(extra="forbid")

    opset: int = Field(ge=11)
    mcu_targets: list[str] = Field(min_length=1)
    parity_atol: float = Field(default=1e-4, gt=0.0)

    @field_validator("mcu_targets")
    @classmethod
    def _validate_unique_targets(cls, value: list[str]) -> list[str]:
        import re

        pat = re.compile(SAFE_ID_PATTERN)
        for target in value:
            if not pat.match(target):
                raise ValueError(f"Invalid MCU target identifier: {target!r}")
        if len(set(value)) != len(value):
            raise ValueError("export.mcu_targets entries must be unique")
        return value


class ZooModelManifest(BaseModel):
    """Typed zoo model manifest matching model-manifest.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    id: str = Field(pattern=SAFE_ID_PATTERN)
    display_name: str = Field(min_length=1)
    task: Literal["classification", "detection", "audio_classification"]
    source: SourceSpec
    input: InputSpec
    preprocess: PreprocessSpec
    output: OutputSpec
    datasets: DatasetsSpec
    metrics: list[Literal["top1", "top5", "mAP@50", "audio_top1"]] = Field(min_length=1)
    quantization: QuantizationSpec
    export: ExportSpec

    @field_validator("metrics")
    @classmethod
    def _validate_unique_metrics(
        cls,
        value: list[Literal["top1", "top5", "mAP@50", "audio_top1"]],
    ) -> list[Literal["top1", "top5", "mAP@50", "audio_top1"]]:
        if len(set(value)) != len(value):
            raise ValueError("metrics entries must be unique")
        return value

    @model_validator(mode="after")
    def _validate_channel_stats(self) -> ZooModelManifest:
        channels = self.input.shape[3]
        if len(self.preprocess.mean) not in (1, channels):
            raise ValueError(
                f"preprocess.mean length ({len(self.preprocess.mean)}) "
                f"must be 1 or match input channels ({channels})"
            )
        if len(self.preprocess.std) not in (1, channels):
            raise ValueError(
                f"preprocess.std length ({len(self.preprocess.std)}) "
                f"must be 1 or match input channels ({channels})"
            )
        if self.output.kind == "yolo_split_norm" and "mAP@50" not in self.metrics:
            raise ValueError(
                "metrics must include 'mAP@50' when output.kind is 'yolo_split_norm'"
            )
        return self


def _format_validation_error(exc: ValidationError) -> str:
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "$"
        msg = err.get("msg", "validation error")
        details.append(f"{loc}: {msg}")
    return "; ".join(details)


def load_zoo_manifest(manifest_path: Path) -> ZooModelManifest:
    """Load and validate a YAML zoo manifest file, raising EdgeForgeConvertError on invalid data."""
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="zoo",
                message=f"Failed reading YAML zoo manifest {manifest_path}: {exc}",
                raw_log=str(exc),
                remediation="Ensure the YAML manifest file exists and is valid YAML syntax.",
            )
        ) from exc

    try:
        return ZooModelManifest.model_validate(raw_data)
    except ValidationError as exc:
        summary = _format_validation_error(exc)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="zoo",
                message=f"Invalid zoo manifest {manifest_path.name}: {summary}",
                raw_log=summary,
                remediation=(
                    "Fix the invalid manifest fields reported above per "
                    "contracts/zoo-manifest/schemas/model-manifest.schema.json."
                ),
            )
        ) from exc


def list_zoo_manifests(zoo_dir: Path | None = None) -> list[tuple[ZooModelManifest, Path]]:
    """Discover and validate all YAML manifests in zoo_dir."""
    root = zoo_dir or DEFAULT_ZOO_MODELS_DIR
    if not root.is_dir():
        return []
    items: list[tuple[ZooModelManifest, Path]] = []
    for path in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        items.append((load_zoo_manifest(path), path))
    return items


def load_zoo_model_by_id(
    model_id: str,
    zoo_dir: Path | None = None,
) -> tuple[ZooModelManifest, Path]:
    """Load a specific zoo model manifest by id or fail cleanly listing available models."""
    import re

    if not re.match(SAFE_ID_PATTERN, model_id):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="zoo",
                message=f"Invalid model_id {model_id!r}.",
                remediation="Provide a safe alphanumeric model_id without path separators.",
            )
        )

    root = zoo_dir or DEFAULT_ZOO_MODELS_DIR
    available_ids: list[str] = []
    if root.is_dir():
        for ext in (".yaml", ".yml"):
            direct = root / f"{model_id}{ext}"
            if direct.is_file():
                manifest = load_zoo_manifest(direct)
                if manifest.id != model_id:
                    raise EdgeForgeConvertError(
                        build_stage_failure_error(
                            stage="zoo",
                            message=(
                                f"Manifest file {direct.name} declares id={manifest.id!r}, "
                                f"expected {model_id!r}."
                            ),
                            remediation="Align the manifest id field with the requested model_id.",
                        )
                    )
                return manifest, direct

        for candidate in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
            try:
                raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                continue
            available_ids.append(candidate.stem)
            if isinstance(raw, dict) and raw.get("id") == model_id:
                return load_zoo_manifest(candidate), candidate

    available_str = ", ".join(sorted(set(available_ids))) if available_ids else "none"
    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage="zoo",
            message=f"Unknown zoo model {model_id!r}. Available models: {available_str}.",
            remediation=(
                f"Use a valid model_id ({available_str}) or add a valid YAML manifest under {root}."
            ),
        )
    )
