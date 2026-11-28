"""Contract tests for model-metadata v1.1.0 schema, root fixtures, and produced metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from referencing import Registry

from edgeforge_core.arena_estimator import estimate_tensor_arena
from edgeforge_core.export_metadata import ModelMetadataReport, build_model_metadata
from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.mcu_targets import load_mcu_target_by_name
from edgeforge_core.ops_compat import (
    analyze_model_compatibility,
    discover_default_catalog_path,
    load_tflm_ops_catalog,
)
from edgeforge_core.profile_report import build_profile_report
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_flatbuffer,
)
from edgeforge_core.verdict import evaluate_targets
from tests.conftest import CONTRACTS_ROOT, validate_against_contract_schema

METADATA_CONTRACT_DIR = CONTRACTS_ROOT / "model-metadata"
METADATA_SCHEMA_REL = "model-metadata/schemas/model-metadata.schema.json"
VALID_FIXTURES = sorted((METADATA_CONTRACT_DIR / "fixtures" / "valid").glob("*.json"))
INVALID_FIXTURES = sorted((METADATA_CONTRACT_DIR / "fixtures" / "invalid").glob("*.json"))


@pytest.mark.parametrize("fixture_path", VALID_FIXTURES, ids=lambda p: p.name)
def test_root_valid_model_metadata_fixtures_validate(
    fixture_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Every valid model-metadata fixture passes both root JSON Schema and Pydantic validation."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(raw, METADATA_SCHEMA_REL, contracts_registry)
    parsed = ModelMetadataReport.model_validate(raw)
    validate_against_contract_schema(
        parsed.model_dump(mode="json"),
        METADATA_SCHEMA_REL,
        contracts_registry,
    )


@pytest.mark.parametrize("fixture_path", INVALID_FIXTURES, ids=lambda p: p.name)
def test_root_invalid_model_metadata_fixtures_rejected(
    fixture_path: Path,
) -> None:
    """Every invalid model-metadata fixture is rejected by ModelMetadataReport."""
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        ModelMetadataReport.model_validate(raw)


def test_emitted_model_metadata_conforms_to_contract(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Metadata emitted by build_model_metadata conforms strictly to model-metadata v1.1.0."""
    raw_tflite = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input_0",
                shape=[1, 16, 16, 3],
                dtype="INT8",
                scales=[0.007843137718737125],
                zero_points=[-1],
            ),
            FlatBufferTensorSpec(
                name="output_0",
                shape=[1, 16, 16, 3],
                dtype="INT8",
                scales=[0.00390625],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="contract_meta_fixture",
    )
    tflite_path = tmp_path / "model.tflite"
    tflite_path.write_bytes(raw_tflite)

    inspection = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(inspection)
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    target, _ = load_mcu_target_by_name("cortex_m7_512k")
    compat = analyze_model_compatibility(
        inspection,
        catalog=catalog,
        catalog_sha256=catalog_sha256,
        variant="int8_full",
        targets=[target],
    )
    verdicts = evaluate_targets(
        [target],
        flash_used_bytes=inspection.file_size_bytes,
        arena=arena,
    )
    profile = build_profile_report(
        inspection=inspection,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id="run_contract_001",
        variant="int8_full",
        compatibility=compat,
        target_verdicts=verdicts,
    )
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")

    metadata = build_model_metadata(
        inspection=inspection,
        profile=profile,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )
    payload = metadata.model_dump(mode="json")
    validate_against_contract_schema(payload, METADATA_SCHEMA_REL, contracts_registry)
