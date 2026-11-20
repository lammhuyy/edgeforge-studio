"""Contract tests for consumed zoo-manifest schemas and fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from referencing import Registry

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.manifest import load_zoo_manifest
from tests.conftest import CONTRACTS_ROOT, PACKAGE_ROOT, validate_against_contract_schema

ZOO_CONTRACT_DIR = CONTRACTS_ROOT / "zoo-manifest"
VALID_FIXTURES = sorted((ZOO_CONTRACT_DIR / "fixtures" / "valid").glob("model-manifest--*.yaml"))
INVALID_FIXTURES = sorted(
    (ZOO_CONTRACT_DIR / "fixtures" / "invalid").glob("model-manifest--*.yaml")
)


@pytest.mark.parametrize("fixture_path", VALID_FIXTURES, ids=lambda p: p.name)
def test_contract_valid_zoo_manifests_load_cleanly(
    fixture_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Every valid zoo-manifest fixture passes both contract schema and ZooModelManifest."""
    raw = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw,
        "zoo-manifest/schemas/model-manifest.schema.json",
        contracts_registry,
    )
    manifest = load_zoo_manifest(fixture_path)
    assert manifest.id == raw["id"]
    assert manifest.source.weights.committed_to_repo is False


@pytest.mark.parametrize("fixture_path", INVALID_FIXTURES, ids=lambda p: p.name)
def test_contract_invalid_zoo_manifests_fail_clearly(fixture_path: Path) -> None:
    """Every invalid zoo-manifest fixture fails validation with stage='zoo' diagnostic."""
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        load_zoo_manifest(fixture_path)
    assert exc_info.value.structured_error.stage == "zoo"
    assert exc_info.value.structured_error.message


def test_curated_mobilenetv2_and_keras_manifest_conform(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Curated mobilenetv2_035_96.yaml and a Keras source manifest satisfy zoo-manifest schema."""
    curated = PACKAGE_ROOT / "zoo" / "models" / "mobilenetv2_035_96.yaml"
    raw_curated = yaml.safe_load(curated.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw_curated,
        "zoo-manifest/schemas/model-manifest.schema.json",
        contracts_registry,
    )
    m_curated = load_zoo_manifest(curated)
    assert m_curated.id == "mobilenetv2_035_96"
    assert m_curated.input.shape == [1, 96, 96, 3]
    assert m_curated.input.layout_source == "NCHW"
    assert m_curated.export.parity_atol == 0.0001

    keras_yaml = tmp_path / "keras_dscnn.yaml"
    keras_data = {
        "schema_version": "1.1.0",
        "id": "dscnn_keras_sample",
        "display_name": "DS-CNN Keras Sample",
        "task": "audio_classification",
        "source": {
            "framework": "keras",
            "entrypoint": "edgeforge_core.zoo.entrypoints:dscnn_keras",
            "weights": {
                "location": "/var/lib/edgeforge/weights/dscnn.keras",
                "location_type": "local_path",
                "sha256": None,
                "committed_to_repo": False,
            },
            "license": "Apache-2.0",
        },
        "input": {"shape": [1, 49, 10, 1], "dtype": "float32", "layout_source": "NHWC"},
        "preprocess": {
            "resize_mode": "none",
            "keep_aspect": False,
            "color_order": "NONE",
            "mean": [0.0],
            "std": [1.0],
            "scale": 1.0,
        },
        "output": {"kind": "logits", "num_classes": 2, "labels": ["yes", "no"]},
        "datasets": {
            "calibration": {
                "path": "/var/lib/edgeforge/ds",
                "split": "train",
                "count": 10,
                "seed": 1,
            },
            "evaluation": {
                "path": "/var/lib/edgeforge/ds",
                "split": "val",
                "count": 10,
                "seed": 1,
            },
        },
        "metrics": ["audio_top1"],
        "quantization": {"default_modes": ["fp32"], "io_type": "float32"},
        "export": {"opset": 15, "mcu_targets": ["cortex_m4_512k"], "parity_atol": 1e-4},
    }
    keras_yaml.write_text(yaml.safe_dump(keras_data, sort_keys=False), encoding="utf-8")
    validate_against_contract_schema(
        keras_data,
        "zoo-manifest/schemas/model-manifest.schema.json",
        contracts_registry,
    )
    m_keras = load_zoo_manifest(keras_yaml)
    assert m_keras.source.framework == "keras"
