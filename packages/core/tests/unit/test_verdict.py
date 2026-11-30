"""Unit tests for MCU target fit verdicts, boundary matrix, and multi-target divergence."""

from __future__ import annotations

import pytest

from edgeforge_core.arena_estimator import estimate_tensor_arena
from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.mcu_targets import McuTargetProfile, resolve_mcu_targets
from edgeforge_core.tflite_flatbuffer import inspect_tflite_bytes
from edgeforge_core.verdict import evaluate_target_verdict, evaluate_targets
from tests.fixtures.tflite_graphs import build_sized_target_model_bytes


def _make_target(
    *,
    name: str = "boundary_mcu",
    flash_bytes: int = 100_000,
    sram_bytes: int = 125_000,
    reserved_sram_pct: float = 20.0,
    margin_threshold_pct: float = 15.0,
) -> McuTargetProfile:
    # 125_000 * (1 - 20/100) = 100_000 exact available SRAM bytes
    return McuTargetProfile(
        schema_version="1.3.0",
        name=name,
        core="M4",
        total_flash_bytes=flash_bytes,
        total_sram_bytes=sram_bytes,
        reserved_sram_pct=reserved_sram_pct,
        margin_threshold_pct=margin_threshold_pct,
        cmsis_nn_available=True,
        dsp_available=True,
    )


@pytest.mark.parametrize(
    ("sram_used", "expected_verdict", "expected_label", "expected_margin"),
    [
        (84_999, "FITS", "FITS", 15.001),
        (85_000, "FITS", "FITS", 15.0),
        (85_001, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 14.999),
        (99_999, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 0.001),
        (100_000, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 0.0),
        (100_001, "DOES_NOT_FIT", "DOES NOT FIT", -0.001),
    ],
)
def test_sram_boundary_truth_table(
    sram_used: int,
    expected_verdict: str,
    expected_label: str,
    expected_margin: float,
) -> None:
    """Every SRAM boundary (-1 B, exact, +1 B, <15%, ==15%) resolves with 0 off-by-one errors."""
    target = _make_target()
    res = evaluate_target_verdict(
        target,
        flash_used_bytes=10_000,
        sram_used_bytes=sram_used,
    )
    assert res.verdict == expected_verdict
    assert res.verdict_label == expected_label
    assert res.limiting_resource == "SRAM"
    assert res.margin_pct == expected_margin
    assert res.sram_used_bytes == sram_used
    assert res.sram_available_bytes == 100_000


@pytest.mark.parametrize(
    ("flash_used", "expected_verdict", "expected_label", "expected_margin"),
    [
        (84_999, "FITS", "FITS", 15.001),
        (85_000, "FITS", "FITS", 15.0),
        (85_001, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 14.999),
        (99_999, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 0.001),
        (100_000, "FITS_WITH_MARGIN", "FITS WITH MARGIN <15%", 0.0),
        (100_001, "DOES_NOT_FIT", "DOES NOT FIT", -0.001),
    ],
)
def test_flash_boundary_truth_table(
    flash_used: int,
    expected_verdict: str,
    expected_label: str,
    expected_margin: float,
) -> None:
    """Every Flash boundary (-1 B, exact, +1 B, <15%, ==15%) resolves with 0 off-by-one errors."""
    target = _make_target()
    res = evaluate_target_verdict(
        target,
        flash_used_bytes=flash_used,
        sram_used_bytes=10_000,
    )
    assert res.verdict == expected_verdict
    assert res.verdict_label == expected_label
    assert res.limiting_resource == "Flash"
    assert res.margin_pct == expected_margin
    assert res.flash_used_bytes == flash_used
    assert res.flash_budget_bytes == 100_000


def test_dual_overflow_and_exact_tie_break_behavior() -> None:
    """Dual overflow selects worse margin; exact margin ties prefer SRAM deterministically."""
    target = _make_target()

    # Flash -25% vs SRAM -10% -> limiting_resource is Flash (-25.0%)
    worse_flash = evaluate_target_verdict(
        target,
        flash_used_bytes=125_000,
        sram_used_bytes=110_000,
    )
    assert worse_flash.verdict == "DOES_NOT_FIT"
    assert worse_flash.limiting_resource == "Flash"
    assert worse_flash.margin_pct == -25.0

    # Exact tie (-10% each) -> SRAM breaks ties deterministically
    exact_tie = evaluate_target_verdict(
        target,
        flash_used_bytes=110_000,
        sram_used_bytes=110_000,
    )
    assert exact_tie.verdict == "DOES_NOT_FIT"
    assert exact_tie.limiting_resource == "SRAM"
    assert exact_tie.margin_pct == -10.0

    # Runtime overrides for reserved SRAM % and tight-margin threshold %
    overridden = evaluate_target_verdict(
        target,
        flash_used_bytes=10_000,
        sram_used_bytes=50_000,
        reserved_sram_pct_override=50.0,  # 125_000 * 0.50 = 62_500 -> 20% headroom
        margin_threshold_pct_override=25.0,
    )
    assert overridden.sram_available_bytes == 62_500
    assert overridden.verdict == "FITS_WITH_MARGIN"
    assert overridden.verdict_label == "FITS WITH MARGIN <25%"
    assert overridden.margin_pct == 20.0

    with pytest.raises(EdgeForgeConvertError):
        evaluate_target_verdict(target, flash_used_bytes=-1, sram_used_bytes=100)
    with pytest.raises(EdgeForgeConvertError):
        evaluate_target_verdict(target, flash_used_bytes=100, sram_used_bytes=-1)


def test_same_model_diverges_across_committed_targets() -> None:
    """Same synthetic .tflite model yields distinct verdicts across 64K/256K/AT32/512K targets."""
    targets = [
        prof
        for prof, _ in resolve_mcu_targets(
            ["cortex_m4_64k", "cortex_m33_256k", "at32f435zmt7", "cortex_m7_512k"]
        )
    ]

    # Case 1: SRAM-dominant model (~192 KB activations + 48 B overhead = 196,656 B SRAM)
    sram_heavy_bytes = build_sized_target_model_bytes(activation_bytes=98_304, weight_bytes=131_072)
    sram_insp = inspect_tflite_bytes(sram_heavy_bytes)
    sram_arena = estimate_tensor_arena(sram_insp)
    sram_verdicts = {
        v.target_name: v
        for v in evaluate_targets(
            targets,
            flash_used_bytes=sram_insp.file_size_bytes,
            arena=sram_arena,
        )
    }

    assert sram_verdicts["cortex_m4_64k"].verdict == "DOES_NOT_FIT"
    assert sram_verdicts["cortex_m4_64k"].limiting_resource == "SRAM"
    assert sram_verdicts["cortex_m33_256k"].verdict == "FITS_WITH_MARGIN"
    assert sram_verdicts["cortex_m33_256k"].limiting_resource == "SRAM"
    assert sram_verdicts["at32f435zmt7"].verdict == "FITS"
    assert sram_verdicts["at32f435zmt7"].limiting_resource == "SRAM"
    assert sram_verdicts["cortex_m7_512k"].verdict == "FITS"
    assert sram_verdicts["cortex_m7_512k"].limiting_resource == "SRAM"

    # Case 2: Flash-dominant model (>2.0 MB weights, tiny ~2 KB SRAM)
    flash_heavy_bytes = build_sized_target_model_bytes(
        activation_bytes=1024,
        weight_bytes=2_200_000,
    )
    flash_insp = inspect_tflite_bytes(flash_heavy_bytes)
    flash_arena = estimate_tensor_arena(flash_insp)
    flash_verdicts = {
        v.target_name: v
        for v in evaluate_targets(
            targets,
            flash_used_bytes=flash_insp.file_size_bytes,
            arena=flash_arena,
        )
    }

    assert flash_verdicts["cortex_m4_64k"].verdict == "DOES_NOT_FIT"
    assert flash_verdicts["cortex_m4_64k"].limiting_resource == "Flash"
    assert flash_verdicts["cortex_m33_256k"].verdict == "DOES_NOT_FIT"
    assert flash_verdicts["cortex_m33_256k"].limiting_resource == "Flash"
    assert flash_verdicts["cortex_m7_512k"].verdict == "DOES_NOT_FIT"
    assert flash_verdicts["cortex_m7_512k"].limiting_resource == "Flash"
    assert flash_verdicts["at32f435zmt7"].verdict == "FITS"
    assert flash_verdicts["at32f435zmt7"].limiting_resource == "Flash"

    # Case 3: Persistent buffers count toward SRAM while Flash stays strictly separated
    pers_bytes = build_sized_target_model_bytes(
        activation_bytes=1024,
        weight_bytes=512,
        persistent_bytes=4096,
    )
    pers_insp = inspect_tflite_bytes(pers_bytes)
    pers_arena = estimate_tensor_arena(pers_insp)
    assert pers_arena.persistent_buffers_bytes == 4096
    pers_verdict = evaluate_targets(
        [targets[0]],
        flash_used_bytes=pers_insp.file_size_bytes,
        arena=pers_arena,
    )[0]
    assert pers_verdict.sram_used_bytes == pers_arena.planned_bytes + 4096
    assert pers_verdict.flash_used_bytes == pers_insp.file_size_bytes
