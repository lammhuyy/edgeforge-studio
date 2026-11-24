"""Unit tests for MCU target profiles, YAML validation, and Decimal SRAM budgeting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from referencing import Registry

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.mcu_targets import (
    DEFAULT_MCU_TARGETS_DIR,
    McuTargetProfile,
    list_mcu_targets,
    load_mcu_target,
    load_mcu_target_by_name,
    resolve_mcu_targets,
)
from tests.conftest import validate_against_contract_schema


def test_committed_mcu_targets_load_and_validate_against_contract(
    contracts_registry: Registry[Any],
) -> None:
    """All four committed MCU target profiles validate against mcu-target.schema.json."""
    loaded = list_mcu_targets(DEFAULT_MCU_TARGETS_DIR)
    names = [profile.name for profile, _ in loaded]
    assert set(names) >= {
        "cortex_m4_64k",
        "cortex_m33_256k",
        "cortex_m7_512k",
        "at32f435zmt7",
    }

    by_name = {profile.name: (profile, path) for profile, path in loaded}
    assert by_name["cortex_m4_64k"][0].core == "M4"
    assert by_name["cortex_m4_64k"][0].total_sram_bytes == 65_536
    assert by_name["cortex_m33_256k"][0].core == "M33"
    assert by_name["cortex_m33_256k"][0].total_sram_bytes == 262_144
    assert by_name["cortex_m7_512k"][0].core == "M7"
    assert by_name["cortex_m7_512k"][0].total_sram_bytes == 524_288

    for profile, path in loaded:
        raw_yaml = yaml.safe_load(path.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            raw_yaml,
            "zoo-manifest/schemas/mcu-target.schema.json",
            contracts_registry,
        )
        validate_against_contract_schema(
            profile.model_dump(mode="json"),
            "zoo-manifest/schemas/mcu-target.schema.json",
            contracts_registry,
        )


def test_artery_at32f435zmt7_datasheet_values_and_yaml_comments() -> None:
    """at32f435zmt7.yaml stores exact datasheet values and cites datasheet URL in comments."""
    profile, path = load_mcu_target_by_name("at32f435zmt7")
    expected_url = "https://www.arterychip.com/download/DS/DS_AT32F435_437_V2.12_EN.pdf"

    assert profile.part_number == "AT32F435ZMT7"
    assert profile.core == "M4"
    assert profile.total_flash_bytes == 4032 * 1024
    assert profile.total_sram_bytes == 384 * 1024
    assert profile.reserved_sram_pct == 20.0
    assert profile.effective_sram_available_bytes() == 314_572
    assert profile.cmsis_nn_available is True
    assert profile.dsp_available is True
    assert profile.datasheet_url == expected_url

    raw_text = path.read_text(encoding="utf-8")
    comment_lines = [line for line in raw_text.splitlines() if line.lstrip().startswith("#")]
    comment_blob = "\n".join(comment_lines)
    assert expected_url in comment_blob
    assert "AT32F435ZMT7" in comment_blob
    assert "no physical mcu board" in comment_blob.lower() or "endorsement" in comment_blob.lower()


def test_decimal_floor_sram_available_bytes() -> None:
    """Decimal floor calculation avoids float rounding errors on exact percentages."""
    base = McuTargetProfile(
        schema_version="1.3.0",
        name="exact_pct_test",
        core="M4",
        total_flash_bytes=262_144,
        total_sram_bytes=1000,
        reserved_sram_pct=20.0,
        cmsis_nn_available=True,
        dsp_available=True,
    )
    assert base.effective_sram_available_bytes() == 800
    assert base.effective_sram_available_bytes(0.0) == 1000
    assert base.effective_sram_available_bytes(90.0) == 100

    assert load_mcu_target_by_name("cortex_m7_512k")[0].effective_sram_available_bytes() == 419_430
    assert load_mcu_target_by_name("cortex_m33_256k")[0].effective_sram_available_bytes() == 209_715
    assert load_mcu_target_by_name("cortex_m4_64k")[0].effective_sram_available_bytes() == 49_152


def _write_target_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_mcu_target_validation_failures_emit_structured_errors(tmp_path: Path) -> None:
    """Malformed YAML, invalid fields, overrides, mismatches, and unknown names fail cleanly."""
    targets_dir = tmp_path / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    # Valid anchor target to ensure available-target hints list real profiles
    _write_target_yaml(
        targets_dir / "valid_m4.yaml",
        {
            "schema_version": "1.3.0",
            "name": "valid_m4",
            "core": "M4",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
    )

    # 1. Invalid YAML syntax
    bad_syntax = targets_dir / "bad_syntax.yaml"
    bad_syntax.write_text("schema_version: [broken\n", encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as exc_syntax:
        load_mcu_target(bad_syntax)
    assert exc_syntax.value.structured_error.stage == "profile"

    # 2. Schema violations (core, reserved_sram_pct, margin_threshold_pct, URL, bool, extra)
    invalid_cases: list[dict[str, Any]] = [
        {
            "schema_version": "1.3.0",
            "name": "bad_core",
            "core": "M0",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "cmsis_nn_available": False,
            "dsp_available": False,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_res_high",
            "core": "M4",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 90.1,
            "cmsis_nn_available": False,
            "dsp_available": False,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_res_low",
            "core": "M4",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": -0.1,
            "cmsis_nn_available": False,
            "dsp_available": False,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_margin",
            "core": "M7",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "margin_threshold_pct": 0.0,
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_url",
            "core": "M7",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "datasheet_url": "ftp://invalid.local/ds.pdf",
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_bool",
            "core": "M7",
            "total_flash_bytes": True,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
        {
            "schema_version": "1.3.0",
            "name": "bad_extra",
            "core": "M7",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "extra_field": "disallowed",
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
    ]
    for idx, payload in enumerate(invalid_cases):
        bad_file = _write_target_yaml(tmp_path / f"invalid_{idx}.yaml", payload)
        with pytest.raises(EdgeForgeConvertError) as exc_bad:
            load_mcu_target(bad_file)
        assert exc_bad.value.structured_error.stage == "profile"

    # 3. Override errors
    valid_prof, _ = load_mcu_target_by_name("valid_m4", targets_dir)
    for bad_pct in (-1.0, 91.0, float("nan"), True):
        with pytest.raises(EdgeForgeConvertError):
            valid_prof.effective_reserved_sram_pct(bad_pct)
    for bad_margin in (0.0, 91.0, float("inf"), True):
        with pytest.raises(EdgeForgeConvertError):
            valid_prof.effective_margin_threshold_pct(bad_margin)

    # 4. Path traversal and unknown target listing available targets
    with pytest.raises(EdgeForgeConvertError) as exc_trav:
        load_mcu_target_by_name("../escape", targets_dir)
    assert exc_trav.value.structured_error.stage == "profile"

    with pytest.raises(EdgeForgeConvertError) as exc_unk:
        load_mcu_target_by_name("does_not_exist", targets_dir)
    assert "valid_m4" in exc_unk.value.structured_error.message
    assert "valid_m4" in exc_unk.value.structured_error.remediation

    # 5. Filename vs declared name mismatch
    _write_target_yaml(
        targets_dir / "wrong_stem.yaml",
        {
            "schema_version": "1.3.0",
            "name": "other_name",
            "core": "M4",
            "total_flash_bytes": 262_144,
            "total_sram_bytes": 65_536,
            "reserved_sram_pct": 20.0,
            "cmsis_nn_available": True,
            "dsp_available": True,
        },
    )
    with pytest.raises(EdgeForgeConvertError) as exc_mis:
        load_mcu_target_by_name("wrong_stem", targets_dir)
    assert "declares name='other_name'" in exc_mis.value.structured_error.message

    # 6. Duplicate target names across separate files
    dup_dir = tmp_path / "dup_targets"
    for fname in ("a.yaml", "b.yaml"):
        _write_target_yaml(
            dup_dir / fname,
            {
                "schema_version": "1.3.0",
                "name": "same_name",
                "core": "M4",
                "total_flash_bytes": 262_144,
                "total_sram_bytes": 65_536,
                "reserved_sram_pct": 20.0,
                "cmsis_nn_available": True,
                "dsp_available": True,
            },
        )
    with pytest.raises(EdgeForgeConvertError) as exc_dup:
        list_mcu_targets(dup_dir)
    assert "Duplicate MCU target name 'same_name'" in exc_dup.value.structured_error.message


def test_resolve_mcu_targets_supports_all_and_deduplicates() -> None:
    """resolve_mcu_targets resolves 'all', deduplicates names, and rejects blank entries."""
    all_targets = resolve_mcu_targets(["all"])
    all_names = [prof.name for prof, _ in all_targets]
    assert set(all_names) >= {
        "cortex_m4_64k",
        "cortex_m33_256k",
        "cortex_m7_512k",
        "at32f435zmt7",
    }

    deduped = resolve_mcu_targets(["cortex_m7_512k", "at32f435zmt7", "cortex_m7_512k"])
    assert [prof.name for prof, _ in deduped] == ["cortex_m7_512k", "at32f435zmt7"]

    with pytest.raises(EdgeForgeConvertError):
        resolve_mcu_targets(["   "])
