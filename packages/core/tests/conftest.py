"""Shared pytest fixtures for edgeforge_core contract, unit, and integration tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator
from referencing import Registry
from referencing.jsonschema import DRAFT202012

from edgeforge_core.store import compute_sha256
from edgeforge_core.zoo.entrypoints import build_deterministic_tiny_cnn_weights

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
CONTRACTS_ROOT = REPO_ROOT / "contracts"


@pytest.fixture(scope="session")
def contracts_registry() -> Registry[Any]:
    """Build an offline referencing.Registry across all repo contracts/ schemas."""
    resources: list[tuple[str, Any]] = []
    for contract_dir in sorted(CONTRACTS_ROOT.iterdir()):
        schemas_dir = contract_dir / "schemas"
        if not contract_dir.is_dir() or not schemas_dir.is_dir():
            continue
        for schema_path in sorted(schemas_dir.glob("*.schema.json")):
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            resource = DRAFT202012.create_resource(schema)
            resources.append((schema_path.resolve().as_uri(), resource))
            schema_id = schema.get("$id")
            if isinstance(schema_id, str) and schema_id:
                resources.append((schema_id, resource))
    return Registry().with_resources(resources).crawl()


def validate_against_contract_schema(
    payload: Any,
    schema_rel_path: str,
    registry: Registry[Any],
) -> None:
    """Assert payload validates cleanly against a schema under ../../contracts/."""
    schema_path = CONTRACTS_ROOT / schema_rel_path
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(
        schema,
        registry=registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    assert not errors, "\n".join(f"{list(e.path)}: {e.message}" for e in errors)


@dataclass
class TinyCnnWorkspace:
    workspace_root: Path
    zoo_dir: Path
    artifacts_dir: Path
    weights_path: Path
    manifest_path: Path
    model_id: str


def write_test_manifest(
    *,
    zoo_dir: Path,
    model_id: str,
    entrypoint: str,
    weights_path: Path,
    weights_sha256: str | None = None,
    parity_atol: float = 1e-4,
) -> Path:
    """Create a schema-valid YAML manifest in zoo_dir for a test model."""
    manifest_data = {
        "schema_version": "1.1.0",
        "id": model_id,
        "display_name": f"Test Model ({model_id})",
        "task": "classification",
        "source": {
            "framework": "pytorch",
            "entrypoint": entrypoint,
            "weights": {
                "location": str(weights_path),
                "location_type": "local_path",
                "sha256": weights_sha256,
                "committed_to_repo": False,
            },
            "license": "MIT",
        },
        "input": {
            "shape": [1, 16, 16, 3],
            "dtype": "float32",
            "layout_source": "NCHW",
        },
        "preprocess": {
            "resize_mode": "none",
            "keep_aspect": False,
            "color_order": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "scale": 1.0 / 255.0,
        },
        "output": {
            "kind": "logits",
            "num_classes": 4,
            "labels": ["class_0", "class_1", "class_2", "class_3"],
        },
        "datasets": {
            "calibration": {
                "path": "/var/lib/edgeforge/test_ds",
                "split": "train",
                "count": 16,
                "seed": 42,
            },
            "evaluation": {
                "path": "/var/lib/edgeforge/test_ds",
                "split": "val",
                "count": 16,
                "seed": 42,
            },
        },
        "metrics": ["top1"],
        "quantization": {
            "default_modes": ["fp32"],
            "io_type": "float32",
        },
        "export": {
            "opset": 17,
            "mcu_targets": ["cortex_m7_1m"],
            "parity_atol": parity_atol,
        },
    }
    manifest_path = zoo_dir / f"{model_id}.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest_data, sort_keys=False), encoding="utf-8")
    return manifest_path


@pytest.fixture
def tiny_cnn_env(tmp_path: Path) -> TinyCnnWorkspace:
    """Create a self-contained workspace with tiny_cnn_nhwc_test manifest and seeded weights."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    weights_sha = compute_sha256(weights_path)
    manifest_path = write_test_manifest(
        zoo_dir=zoo_dir,
        model_id="tiny_cnn_nhwc_test",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=weights_sha,
    )
    return TinyCnnWorkspace(
        workspace_root=ws,
        zoo_dir=zoo_dir,
        artifacts_dir=artifacts_dir,
        weights_path=weights_path,
        manifest_path=manifest_path,
        model_id="tiny_cnn_nhwc_test",
    )
