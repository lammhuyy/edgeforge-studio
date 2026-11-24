"""Declarative MCU target profile Pydantic schema, YAML loader, and discovery."""

from __future__ import annotations

import math
import re
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
)

from edgeforge_core.errors import EdgeForgeConvertError, ErrorStage, build_stage_failure_error
from edgeforge_core.provenance import PACKAGE_ROOT, SAFE_ID_PATTERN, SEMVER_PATTERN

DEFAULT_MCU_TARGETS_DIR = PACKAGE_ROOT / "zoo" / "mcu_targets"
DEFAULT_MARGIN_THRESHOLD_PCT = 15.0

McuCoreName = Literal["M4", "M7", "M33"]

_OPTIONAL_TARGET_FIELDS: tuple[str, ...] = (
    "display_name",
    "description",
    "part_number",
    "datasheet_url",
    "margin_threshold_pct",
)


class McuTargetProfile(BaseModel):
    """Typed MCU target profile matching zoo-manifest mcu-target.schema.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(pattern=SEMVER_PATTERN)
    name: str = Field(pattern=SAFE_ID_PATTERN)
    core: McuCoreName
    total_flash_bytes: int = Field(ge=1)
    total_sram_bytes: int = Field(ge=1)
    reserved_sram_pct: float = Field(ge=0.0, le=90.0, allow_inf_nan=False)
    cmsis_nn_available: bool
    dsp_available: bool

    display_name: str | None = Field(default=None, min_length=1)
    description: str | None = Field(default=None, min_length=1)
    part_number: str | None = Field(default=None, min_length=1)
    datasheet_url: str | None = Field(default=None, min_length=1)
    margin_threshold_pct: float | None = Field(default=None, gt=0.0, le=90.0, allow_inf_nan=False)

    @field_validator(
        "total_flash_bytes",
        "total_sram_bytes",
        "reserved_sram_pct",
        "margin_threshold_pct",
        mode="before",
    )
    @classmethod
    def _reject_bool_numbers(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("boolean value is not valid for numeric MCU target fields")
        return value

    @field_validator("datasheet_url")
    @classmethod
    def _validate_datasheet_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"datasheet_url must be a valid http(s) URI with host, got {value!r}")
        return value

    @model_serializer(mode="wrap")
    def _serialize_omit_none_optionals(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        data = cast(dict[str, Any], handler(self))
        for key in _OPTIONAL_TARGET_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        return data

    def effective_reserved_sram_pct(
        self,
        override: float | None = None,
        *,
        error_stage: ErrorStage = "profile",
    ) -> float:
        """Return validated effective reserved SRAM percentage (target default or CLI override)."""
        if override is None:
            return float(self.reserved_sram_pct)
        if (
            isinstance(override, bool)
            or not math.isfinite(override)
            or not (0.0 <= override <= 90.0)
        ):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage=error_stage,
                    message=(
                        f"Invalid reserved_sram_pct override {override!r} "
                        f"for target {self.name!r}: must be finite and within [0, 90]."
                    ),
                    remediation="Pass --reserved-sram-pct in the inclusive range [0, 90].",
                )
            )
        return float(override)

    def effective_margin_threshold_pct(
        self,
        override: float | None = None,
        *,
        error_stage: ErrorStage = "profile",
    ) -> float:
        """Return validated tight-margin threshold percentage (default 15.0%)."""
        candidate = (
            override
            if override is not None
            else (
                self.margin_threshold_pct
                if self.margin_threshold_pct is not None
                else DEFAULT_MARGIN_THRESHOLD_PCT
            )
        )
        if (
            isinstance(candidate, bool)
            or not math.isfinite(candidate)
            or not (0.0 < candidate <= 90.0)
        ):
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage=error_stage,
                    message=(
                        f"Invalid margin_threshold_pct {candidate!r} for target {self.name!r}: "
                        "must be finite and within (0, 90]."
                    ),
                    remediation="Pass --margin-threshold-pct strictly > 0 and <= 90.",
                )
            )
        return float(candidate)

    def effective_sram_available_bytes(
        self,
        reserved_sram_pct_override: float | None = None,
        *,
        error_stage: ErrorStage = "profile",
    ) -> int:
        """Compute conservative floored usable SRAM bytes after reserved stack/heap/app overhead."""
        pct = self.effective_reserved_sram_pct(
            reserved_sram_pct_override,
            error_stage=error_stage,
        )
        # Use Decimal floor arithmetic so exact percentages never under-round from binary float.
        available_dec = (
            Decimal(self.total_sram_bytes) * (Decimal(100) - Decimal(str(pct))) / Decimal(100)
        ).to_integral_value(rounding=ROUND_FLOOR)
        available = int(available_dec)
        if available < 1:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage=error_stage,
                    message=(
                        f"Target {self.name!r} leaves < 1 usable SRAM byte "
                        f"(total_sram_bytes={self.total_sram_bytes}, reserved_sram_pct={pct})."
                    ),
                    remediation="Reduce reserved_sram_pct or choose a target with larger SRAM.",
                )
            )
        return available


def _format_validation_error(exc: ValidationError) -> str:
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "$"
        msg = err.get("msg", "validation error")
        details.append(f"{loc}: {msg}")
    return "; ".join(details)


def load_mcu_target(
    target_path: Path,
    *,
    error_stage: ErrorStage = "profile",
) -> McuTargetProfile:
    """Load and validate a YAML MCU target profile, raising EdgeForgeConvertError on failure."""
    try:
        raw_text = target_path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=f"Failed reading MCU target YAML {target_path}: {exc}",
                raw_log=str(exc),
                remediation="Ensure the MCU target YAML file exists and has valid YAML syntax.",
            )
        ) from exc

    try:
        return McuTargetProfile.model_validate(raw_data)
    except ValidationError as exc:
        summary = _format_validation_error(exc)
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=f"Invalid MCU target profile {target_path.name}: {summary}",
                raw_log=summary,
                remediation=(
                    "Fix the invalid MCU target fields reported above per "
                    "contracts/zoo-manifest/schemas/mcu-target.schema.json."
                ),
            )
        ) from exc


def list_mcu_targets(
    targets_dir: Path | None = None,
    *,
    error_stage: ErrorStage = "profile",
) -> list[tuple[McuTargetProfile, Path]]:
    """Discover and validate all YAML MCU target profiles in targets_dir."""
    root = targets_dir or DEFAULT_MCU_TARGETS_DIR
    if not root.is_dir():
        return []
    items: list[tuple[McuTargetProfile, Path]] = []
    seen_names: dict[str, Path] = {}
    for path in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        profile = load_mcu_target(path, error_stage=error_stage)
        if profile.name in seen_names:
            first_path = seen_names[profile.name]
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage=error_stage,
                    message=(
                        f"Duplicate MCU target name {profile.name!r} in "
                        f"{first_path.name} and {path.name}."
                    ),
                    remediation=(
                        "Ensure every YAML file under zoo/mcu_targets/ defines a unique name."
                    ),
                )
            )
        seen_names[profile.name] = path
        items.append((profile, path))
    return items


def load_mcu_target_by_name(
    target_name: str,
    targets_dir: Path | None = None,
    *,
    error_stage: ErrorStage = "profile",
) -> tuple[McuTargetProfile, Path]:
    """Load a specific MCU target profile by name or fail cleanly listing available targets."""
    if not re.match(SAFE_ID_PATTERN, target_name):
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage=error_stage,
                message=f"Invalid MCU target identifier {target_name!r}.",
                remediation="Provide a safe alphanumeric target name without path separators.",
            )
        )

    root = targets_dir or DEFAULT_MCU_TARGETS_DIR
    available_names: list[str] = []
    if root.is_dir():
        for ext in (".yaml", ".yml"):
            direct = root / f"{target_name}{ext}"
            if direct.is_file():
                profile = load_mcu_target(direct, error_stage=error_stage)
                if profile.name != target_name:
                    raise EdgeForgeConvertError(
                        build_stage_failure_error(
                            stage=error_stage,
                            message=(
                                f"MCU target file {direct.name} declares name={profile.name!r}, "
                                f"expected {target_name!r}."
                            ),
                            remediation=(
                                "Align the YAML 'name' field with the requested target name."
                            ),
                        )
                    )
                return profile, direct

        for candidate in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
            try:
                raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                available_names.append(candidate.stem)
                continue
            if isinstance(raw, dict) and isinstance(raw.get("name"), str) and raw["name"]:
                available_names.append(raw["name"])
                if raw["name"] == target_name:
                    return load_mcu_target(candidate, error_stage=error_stage), candidate
            else:
                available_names.append(candidate.stem)

    available_str = ", ".join(sorted(set(available_names))) if available_names else "none"
    raise EdgeForgeConvertError(
        build_stage_failure_error(
            stage=error_stage,
            message=f"Unknown MCU target {target_name!r}. Available targets: {available_str}.",
            remediation=(
                f"Pass --target using one of ({available_str}) or add a valid YAML profile "
                f"under {root}."
            ),
        )
    )


def resolve_mcu_targets(
    target_names: list[str],
    targets_dir: Path | None = None,
    *,
    error_stage: ErrorStage = "profile",
) -> list[tuple[McuTargetProfile, Path]]:
    """Resolve one or more target identifiers (or 'all') into deduplicated validated profiles."""
    if not target_names:
        return []

    root = targets_dir or DEFAULT_MCU_TARGETS_DIR
    resolved: list[tuple[McuTargetProfile, Path]] = []
    seen: set[str] = set()

    for raw_name in target_names:
        cleaned = raw_name.strip()
        if not cleaned:
            raise EdgeForgeConvertError(
                build_stage_failure_error(
                    stage=error_stage,
                    message="Empty MCU target name provided.",
                    remediation="Provide valid non-empty target names via --target <name>.",
                )
            )
        if cleaned == "all":
            all_targets = list_mcu_targets(root, error_stage=error_stage)
            if not all_targets:
                raise EdgeForgeConvertError(
                    build_stage_failure_error(
                        stage=error_stage,
                        message=f"No MCU target profiles found under {root}.",
                        remediation="Add valid *.yaml MCU target profiles under zoo/mcu_targets/.",
                    )
                )
            for prof, path in all_targets:
                if prof.name not in seen:
                    seen.add(prof.name)
                    resolved.append((prof, path))
            continue

        prof, path = load_mcu_target_by_name(cleaned, root, error_stage=error_stage)
        if prof.name not in seen:
            seen.add(prof.name)
            resolved.append((prof, path))

    return resolved
