"""Unit tests for typed YAML zoo manifest loading and field-level validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.manifest import load_zoo_manifest, load_zoo_model_by_id


def _base_manifest_dict() -> dict[str, Any]:
    return {
        "schema_version": "1.1.0",
        "id": "valid_model",
        "display_name": "Valid Model",
        "task": "classification",
        "source": {
            "framework": "pytorch",
            "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
            "weights": {
                "location": "/var/lib/edgeforge/weights/weights.pt",
                "location_type": "local_path",
                "sha256": None,
                "committed_to_repo": False,
            },
            "license": "MIT",
        },
        "input": {"shape": [1, 16, 16, 3], "dtype": "float32", "layout_source": "NCHW"},
        "preprocess": {
            "resize_mode": "bilinear",
            "keep_aspect": False,
            "color_order": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "scale": 1.0 / 255.0,
        },
        "output": {"kind": "logits", "num_classes": 4, "labels": ["a", "b", "c", "d"]},
        "datasets": {
            "calibration": {
                "path": "/var/lib/edgeforge/ds",
                "split": "train",
                "count": 16,
                "seed": 42,
            },
            "evaluation": {
                "path": "/var/lib/edgeforge/ds",
                "split": "val",
                "count": 16,
                "seed": 42,
            },
        },
        "metrics": ["top1"],
        "quantization": {"default_modes": ["fp32"], "io_type": "float32"},
        "export": {"opset": 17, "mcu_targets": ["cortex_m7_1m"], "parity_atol": 1e-4},
    }


def _write_yaml(path: Path, data: Any) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def test_default_parity_atol_when_omitted(tmp_path: Path) -> None:
    """Omitting export.parity_atol preserves 1.0.0 compatibility and defaults to 1e-4."""
    data = _base_manifest_dict()
    del data["export"]["parity_atol"]
    manifest = load_zoo_manifest(_write_yaml(tmp_path / "m.yaml", data))
    assert manifest.export.parity_atol == 1e-4


@pytest.mark.parametrize(
    ("mutator", "expected_fragment"),
    [
        (lambda d: d["source"].pop("license"), "source.license"),
        (
            lambda d: d["source"]["weights"].__setitem__("committed_to_repo", True),
            "committed_to_repo",
        ),
        (
            lambda d: d["datasets"]["evaluation"].__setitem__("split", "train"),
            "disjoint",
        ),
        (
            lambda d: (
                d["datasets"]["calibration"].pop("split"),
                d["datasets"]["evaluation"].pop("split"),
            ),
            "disjoint",
        ),
        (lambda d: d["export"].__setitem__("parity_atol", 0.0), "parity_atol"),
        (lambda d: d["export"].__setitem__("parity_atol", -1e-5), "parity_atol"),
        (lambda d: d["preprocess"].__setitem__("mean", [0.0, 0.0]), "preprocess.mean"),
        (lambda d: d["preprocess"].__setitem__("std", [1.0, 0.0, 1.0]), "preprocess.std"),
        (lambda d: d["input"].__setitem__("shape", [1, 0, 16, 3]), "input.shape"),
        (lambda d: d.__setitem__("metrics", ["top1", "top1"]), "metrics"),
        (lambda d: d.__setitem__("unexpected_key", 123), "unexpected_key"),
    ],
)
def test_invalid_manifest_rejected_with_field_diagnostic(
    tmp_path: Path,
    mutator: Any,
    expected_fragment: str,
) -> None:
    """Invalid manifest fields raise EdgeForgeConvertError(stage='zoo') naming the bad field."""
    data = copy.deepcopy(_base_manifest_dict())
    mutator(data)
    p = _write_yaml(tmp_path / "bad.yaml", data)
    with pytest.raises(EdgeForgeConvertError) as exc_info:
        load_zoo_manifest(p)
    err = exc_info.value.structured_error
    assert err.stage == "zoo"
    assert expected_fragment in err.message


def test_malformed_yaml_and_unknown_model_id(tmp_path: Path) -> None:
    """Syntax-invalid YAML and unknown/path-traversal model IDs fail cleanly."""
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("schema_version: [unclosed\n", encoding="utf-8")
    with pytest.raises(EdgeForgeConvertError) as exc_yaml:
        load_zoo_manifest(bad_yaml)
    assert exc_yaml.value.structured_error.stage == "zoo"

    with pytest.raises(EdgeForgeConvertError) as exc_id:
        load_zoo_model_by_id("../../etc/passwd", zoo_dir=tmp_path)
    assert exc_id.value.structured_error.stage == "zoo"

    _write_yaml(tmp_path / "valid_model.yaml", _base_manifest_dict())
    with pytest.raises(EdgeForgeConvertError) as exc_missing:
        load_zoo_model_by_id("missing_model", zoo_dir=tmp_path)
    assert "valid_model" in exc_missing.value.structured_error.message
