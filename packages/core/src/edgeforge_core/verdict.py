"""Deterministic MCU Flash/SRAM fit verdict evaluator (static-analysis-only)."""

from __future__ import annotations

from decimal import Decimal

from edgeforge_core.arena_estimator import ArenaEstimateResult
from edgeforge_core.errors import EdgeForgeConvertError, build_stage_failure_error
from edgeforge_core.mcu_targets import McuTargetProfile
from edgeforge_core.provenance import LimitingResource, TargetVerdictEntry, TargetVerdictStatus


def evaluate_target_verdict(
    target: McuTargetProfile,
    *,
    flash_used_bytes: int,
    sram_used_bytes: int,
    reserved_sram_pct_override: float | None = None,
    margin_threshold_pct_override: float | None = None,
) -> TargetVerdictEntry:
    """Evaluate static Flash/SRAM fit and limiting resource against a single MCU target."""
    if isinstance(flash_used_bytes, bool) or flash_used_bytes < 0:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=(
                    f"flash_used_bytes must be a non-negative integer, got {flash_used_bytes!r}."
                ),
                remediation="Verify static Flash estimate calculation before target evaluation.",
            )
        )
    if isinstance(sram_used_bytes, bool) or sram_used_bytes < 0:
        raise EdgeForgeConvertError(
            build_stage_failure_error(
                stage="profile",
                message=f"sram_used_bytes must be a non-negative integer, got {sram_used_bytes!r}.",
                remediation="Verify static SRAM estimate calculation before target evaluation.",
            )
        )

    flash_budget_bytes = target.total_flash_bytes
    sram_available_bytes = target.effective_sram_available_bytes(
        reserved_sram_pct_override,
        error_stage="profile",
    )
    threshold_pct = target.effective_margin_threshold_pct(
        margin_threshold_pct_override,
        error_stage="profile",
    )

    # Exact Decimal comparison guarantees boundary cases never suffer binary float rounding drift.
    flash_margin_dec = (
        Decimal(flash_budget_bytes - flash_used_bytes) * Decimal(100) / Decimal(flash_budget_bytes)
    )
    sram_margin_dec = (
        Decimal(sram_available_bytes - sram_used_bytes)
        * Decimal(100)
        / Decimal(sram_available_bytes)
    )
    threshold_dec = Decimal(str(threshold_pct))

    # Break exact ties toward SRAM because SRAM limits are harder to mitigate on MCUs.
    limiting_resource: LimitingResource = "SRAM" if sram_margin_dec <= flash_margin_dec else "Flash"
    limiting_margin_dec = sram_margin_dec if limiting_resource == "SRAM" else flash_margin_dec

    verdict: TargetVerdictStatus
    if flash_used_bytes > flash_budget_bytes or sram_used_bytes > sram_available_bytes:
        verdict = "DOES_NOT_FIT"
        verdict_label = "DOES NOT FIT"
    elif limiting_margin_dec < threshold_dec:
        verdict = "FITS_WITH_MARGIN"
        verdict_label = f"FITS WITH MARGIN <{threshold_pct:g}%"
    else:
        verdict = "FITS"
        verdict_label = "FITS"

    margin_pct = round(float(limiting_margin_dec), 4)
    if margin_pct == 0.0:
        margin_pct = 0.0

    return TargetVerdictEntry(
        target_name=target.name,
        verdict=verdict,
        verdict_label=verdict_label,
        margin_pct=margin_pct,
        margin_threshold_pct=threshold_pct,
        limiting_resource=limiting_resource,
        flash_used_bytes=flash_used_bytes,
        flash_budget_bytes=flash_budget_bytes,
        sram_used_bytes=sram_used_bytes,
        sram_available_bytes=sram_available_bytes,
    )


def evaluate_targets(
    targets: list[McuTargetProfile],
    *,
    flash_used_bytes: int,
    arena: ArenaEstimateResult,
    reserved_sram_pct_override: float | None = None,
    margin_threshold_pct_override: float | None = None,
) -> list[TargetVerdictEntry]:
    """Evaluate static Flash/SRAM fit across MCU targets (Flash never folded into SRAM)."""
    sram_used_bytes = arena.planned_bytes + arena.persistent_buffers_bytes
    return [
        evaluate_target_verdict(
            target,
            flash_used_bytes=flash_used_bytes,
            sram_used_bytes=sram_used_bytes,
            reserved_sram_pct_override=reserved_sram_pct_override,
            margin_threshold_pct_override=margin_threshold_pct_override,
        )
        for target in targets
    ]
