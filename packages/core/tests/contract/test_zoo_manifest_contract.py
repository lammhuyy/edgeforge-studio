"""Contract tests for consumed zoo-manifest schemas and fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from referencing import Registry

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.manifest import load_zoo_manifest
from edgeforge_core.mcu_targets import (
    DEFAULT_MCU_TARGETS_DIR,
    list_mcu_targets,
    load_mcu_target,
    load_mcu_target_by_name,
)
from tests.conftest import CONTRACTS_ROOT, PACKAGE_ROOT, validate_against_contract_schema

ZOO_CONTRACT_DIR = CONTRACTS_ROOT / "zoo-manifest"
VALID_FIXTURES = sorted((ZOO_CONTRACT_DIR / "fixtures" / "valid").glob("model-manifest--*.yaml"))
INVALID_FIXTURES = sorted(
    (ZOO_CONTRACT_DIR / "fixtures" / "invalid").glob("model-manifest--*.yaml")
)
VALID_TARGET_FIXTURES = sorted((ZOO_CONTRACT_DIR / "fixtures" / "valid").glob("mcu-target--*.yaml"))
INVALID_TARGET_FIXTURES = sorted(
    (ZOO_CONTRACT_DIR / "fixtures" / "invalid").glob("mcu-target--*.yaml")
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


def test_zoo_manifest_v120_quantization_policy_and_floatio(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """zoo-manifest v1.2.0 supports int8_full_floatio, leak_policy, and correlation_min."""
    policy_fixture = (
        ZOO_CONTRACT_DIR / "fixtures" / "valid" / "model-manifest--quantize-policy.yaml"
    )
    manifest = load_zoo_manifest(policy_fixture)
    assert "int8_full_floatio" in manifest.quantization.default_modes
    assert manifest.quantization.leak_policy == "fail"
    assert manifest.quantization.correlation_min == 0.92

    # Default values when omitted in v1.1.0 manifests
    legacy_fixture = ZOO_CONTRACT_DIR / "fixtures" / "valid" / "model-manifest--parity-atol.yaml"
    legacy = load_zoo_manifest(legacy_fixture)
    assert legacy.quantization.leak_policy == "flag"
    assert legacy.quantization.correlation_min == 0.90

    # Invalid correlation_min (> 1.0) and invalid leak_policy fail both schema & loader
    raw = yaml.safe_load(policy_fixture.read_text(encoding="utf-8"))
    raw["quantization"]["correlation_min"] = 1.25
    bad_corr_path = tmp_path / "bad_corr.yaml"
    bad_corr_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as exc_corr:
        load_zoo_manifest(bad_corr_path)
    assert exc_corr.value.structured_error.stage == "zoo"
    assert "correlation_min" in exc_corr.value.structured_error.message

    raw["quantization"]["correlation_min"] = 0.9
    raw["quantization"]["leak_policy"] = "ignore"
    bad_policy_path = tmp_path / "bad_policy.yaml"
    bad_policy_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as exc_pol:
        load_zoo_manifest(bad_policy_path)
    assert exc_pol.value.structured_error.stage == "zoo"
    assert "leak_policy" in exc_pol.value.structured_error.message

    # Ensure valid policy fixture also validates against contract schema directly
    validate_against_contract_schema(
        yaml.safe_load(policy_fixture.read_text(encoding="utf-8")),
        "zoo-manifest/schemas/model-manifest.schema.json",
        contracts_registry,
    )


@pytest.mark.parametrize("fixture_path", VALID_TARGET_FIXTURES, ids=lambda p: p.name)
def test_contract_valid_mcu_target_fixtures_conform(
    fixture_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Every valid zoo-manifest MCU target fixture passes schema and McuTargetProfile."""
    assert VALID_TARGET_FIXTURES
    raw = yaml.safe_load(fixture_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw,
        "zoo-manifest/schemas/mcu-target.schema.json",
        contracts_registry,
    )
    target = load_mcu_target(fixture_path)
    assert target.name == raw["name"]


@pytest.mark.parametrize("fixture_path", INVALID_TARGET_FIXTURES, ids=lambda p: p.name)
def test_contract_invalid_mcu_target_fixtures_fail_clearly(fixture_path: Path) -> None:
    """Every invalid zoo-manifest MCU target fixture raises structured profile validation error."""
    assert INVALID_TARGET_FIXTURES
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        load_mcu_target(fixture_path)
    assert exc_info.value.structured_error.stage == "profile"
    assert exc_info.value.structured_error.message


def test_committed_mcu_targets_and_mobilenet_export_targets_conform(
    contracts_registry: Registry[Any],
) -> None:
    """Committed zoo/mcu_targets/*.yaml and mobilenetv2_035_96 export.mcu_targets align cleanly."""
    targets = list_mcu_targets(DEFAULT_MCU_TARGETS_DIR)
    assert len(targets) >= 4
    for profile, path in targets:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            raw,
            "zoo-manifest/schemas/mcu-target.schema.json",
            contracts_registry,
        )
        validate_against_contract_schema(
            profile.model_dump(mode="json"),
            "zoo-manifest/schemas/mcu-target.schema.json",
            contracts_registry,
        )

    curated = load_zoo_manifest(PACKAGE_ROOT / "zoo" / "models" / "mobilenetv2_035_96.yaml")
    assert curated.export.mcu_targets == ["cortex_m7_512k", "at32f435zmt7"]
    for target_name in curated.export.mcu_targets:
        loaded_profile, _ = load_mcu_target_by_name(target_name)
        assert loaded_profile.name == target_name


def test_curated_yolov8n_320_manifest_conforms(
    contracts_registry: Registry[Any],
) -> None:
    """Curated yolov8n_320.yaml conforms to zoo-manifest v1.4.0, AGPL-3.0, and MCU targets."""
    yolo_path = PACKAGE_ROOT / "zoo" / "models" / "yolov8n_320.yaml"
    raw_yolo = yaml.safe_load(yolo_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        raw_yolo,
        "zoo-manifest/schemas/model-manifest.schema.json",
        contracts_registry,
    )
    m_yolo = load_zoo_manifest(yolo_path)
    assert m_yolo.id == "yolov8n_320"
    assert m_yolo.task == "detection"
    assert m_yolo.source.license == "AGPL-3.0"
    assert m_yolo.source.weights.committed_to_repo is False
    assert m_yolo.input.shape == [1, 320, 320, 3]
    assert m_yolo.preprocess.resize_mode == "letterbox"
    assert m_yolo.output.kind == "yolo_split_norm"
    assert m_yolo.output.num_classes == 80
    assert len(m_yolo.output.labels) == 80
    assert m_yolo.output.tensors is not None
    assert [t.role for t in m_yolo.output.tensors] == ["boxes_norm", "class_scores"]
    assert m_yolo.export.opset == 12
    assert set(m_yolo.export.mcu_targets) == {
        "cortex_m4_64k",
        "cortex_m33_256k",
        "cortex_m7_512k",
        "at32f435zmt7",
    }
    for target_name in m_yolo.export.mcu_targets:
        loaded_profile, _ = load_mcu_target_by_name(target_name)
        assert loaded_profile.name == target_name
