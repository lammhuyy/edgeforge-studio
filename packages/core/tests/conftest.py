"""Shared pytest fixtures for edgeforge_core contract, unit, and integration tests."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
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
    schema_version: str = "1.2.0",
    calibration_path: Path | str = "/var/lib/edgeforge/test_ds",
    evaluation_path: Path | str = "/var/lib/edgeforge/test_ds",
    calibration_split: str = "train",
    evaluation_split: str = "val",
    calibration_count: int = 16,
    evaluation_count: int = 16,
    calibration_seed: int = 42,
    evaluation_seed: int = 42,
    default_modes: list[str] | None = None,
    io_type: str = "float32",
    leak_policy: str | None = None,
    correlation_min: float | None = None,
    metrics: list[str] | None = None,
    task: str = "classification",
) -> Path:
    """Create a schema-valid YAML manifest in zoo_dir for a test model."""
    quant_block: dict[str, Any] = {
        "default_modes": default_modes or ["fp32"],
        "io_type": io_type,
    }
    if leak_policy is not None:
        quant_block["leak_policy"] = leak_policy
    if correlation_min is not None:
        quant_block["correlation_min"] = correlation_min

    manifest_data = {
        "schema_version": schema_version,
        "id": model_id,
        "display_name": f"Test Model ({model_id})",
        "task": task,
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
                "path": str(calibration_path),
                "split": calibration_split,
                "count": calibration_count,
                "seed": calibration_seed,
            },
            "evaluation": {
                "path": str(evaluation_path),
                "split": evaluation_split,
                "count": evaluation_count,
                "seed": evaluation_seed,
            },
        },
        "metrics": metrics or ["top1"],
        "quantization": quant_block,
        "export": {
            "opset": 17,
            "mcu_targets": ["cortex_m7_512k"],
            "parity_atol": parity_atol,
        },
    }
    manifest_path = zoo_dir / f"{model_id}.yaml"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(yaml.safe_dump(manifest_data, sort_keys=False), encoding="utf-8")
    return manifest_path


def create_synthetic_dataset_split(
    split_dir: Path,
    *,
    count: int,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 100,
    prefix: str = "sample",
    write_index: bool = False,
) -> list[Path]:
    """Generate deterministic uint8 HWC .npy samples in split_dir for fast CI calibration/eval."""
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    index_entries: list[dict[str, str]] = []
    for idx in range(count):
        arr = rng.integers(0, 256, size=shape_hwc, dtype=np.uint8)
        # Stamp unique index bytes into top-left pixel to guarantee distinct content hashes
        arr[0, 0, 0] = np.uint8(idx % 256)
        arr[0, 0, 1] = np.uint8((idx // 256) % 256)
        arr[0, 0, 2] = np.uint8((seed % 251) + 1)
        filename = f"{prefix}_{idx:04d}.npy"
        sample_path = split_dir / filename
        with sample_path.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        paths.append(sample_path)
        index_entries.append({"sample_id": f"{prefix}_{idx:04d}", "path": filename})
    if write_index:
        (split_dir / "samples.json").write_text(
            json.dumps(index_entries, indent=2) + "\n",
            encoding="utf-8",
        )
    return paths


def create_disjoint_calibration_eval_datasets(
    root: Path,
    *,
    cal_count: int = 100,
    eval_count: int = 20,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 42,
    write_index: bool = False,
) -> tuple[Path, Path]:
    """Create guaranteed disjoint synthetic train/ (calibration) and val/ (evaluation) splits."""
    cal_dir = root / "train"
    eval_dir = root / "val"
    create_synthetic_dataset_split(
        cal_dir,
        count=cal_count,
        shape_hwc=shape_hwc,
        seed=seed,
        prefix="cal",
        write_index=write_index,
    )
    create_synthetic_dataset_split(
        eval_dir,
        count=eval_count,
        shape_hwc=shape_hwc,
        seed=seed + 10_000,
        prefix="eval",
        write_index=write_index,
    )
    return cal_dir, eval_dir


def create_overlapping_calibration_eval_datasets(
    root: Path,
    *,
    overlap_kind: Literal["content_hash", "sample_id"] = "content_hash",
    cal_count: int = 100,
    eval_count: int = 20,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create deliberately overlapping calibration/evaluation splits by content hash or ID."""
    write_index = overlap_kind == "sample_id"
    cal_dir, eval_dir = create_disjoint_calibration_eval_datasets(
        root,
        cal_count=cal_count,
        eval_count=eval_count,
        shape_hwc=shape_hwc,
        seed=seed,
        write_index=write_index,
    )
    if overlap_kind == "content_hash":
        shutil.copyfile(cal_dir / "cal_0000.npy", eval_dir / "eval_duplicate_bytes.npy")
    else:
        eval_index_path = eval_dir / "samples.json"
        entries = json.loads(eval_index_path.read_text(encoding="utf-8"))
        entries[0]["sample_id"] = "cal_0000"
        eval_index_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return cal_dir, eval_dir


@dataclass
class TinyCnnQuantizeWorkspace:
    base: TinyCnnWorkspace
    dataset_root: Path
    cal_dir: Path
    eval_dir: Path
    leaky_model_id: str
    leaky_manifest_path: Path


@pytest.fixture
def tiny_cnn_quantize_env(tmp_path: Path) -> TinyCnnQuantizeWorkspace:
    """Create tiny_cnn workspace with 100-sample disjoint calibration/eval sets & leaky fixture."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    dataset_root = ws / "datasets" / "tiny_synth"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    weights_sha = compute_sha256(weights_path)
    cal_dir, eval_dir = create_disjoint_calibration_eval_datasets(
        dataset_root,
        cal_count=100,
        eval_count=20,
        seed=42,
    )
    manifest_path = write_test_manifest(
        zoo_dir=zoo_dir,
        model_id="tiny_cnn_nhwc_test",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=weights_sha,
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_dynamic", "int8_full"],
        io_type="int8",
    )
    leaky_manifest_path = write_test_manifest(
        zoo_dir=zoo_dir,
        model_id="leaky_int8_op_test",
        entrypoint="edgeforge_core.zoo.entrypoints:leaky_int8_op_test",
        weights_path=weights_path,
        weights_sha256=weights_sha,
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_dynamic", "int8_full"],
        io_type="int8",
        leak_policy="flag",
    )
    base = TinyCnnWorkspace(
        workspace_root=ws,
        zoo_dir=zoo_dir,
        artifacts_dir=artifacts_dir,
        weights_path=weights_path,
        manifest_path=manifest_path,
        model_id="tiny_cnn_nhwc_test",
    )
    return TinyCnnQuantizeWorkspace(
        base=base,
        dataset_root=dataset_root,
        cal_dir=cal_dir,
        eval_dir=eval_dir,
        leaky_model_id="leaky_int8_op_test",
        leaky_manifest_path=leaky_manifest_path,
    )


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


def create_labeled_synthetic_split(
    split_dir: Path,
    *,
    count: int,
    num_classes: int = 4,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 200,
    prefix: str = "eval",
    labels_as_names: bool = False,
) -> list[Path]:
    """Generate deterministic uint8 HWC .npy samples with labeled samples.json."""
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    entries: list[dict[str, Any]] = []
    for idx in range(count):
        arr = rng.integers(0, 256, size=shape_hwc, dtype=np.uint8)
        arr[0, 0, 0] = np.uint8(idx % 256)
        arr[0, 0, 1] = np.uint8((idx // 256) % 256)
        arr[0, 0, 2] = np.uint8((seed % 251) + 1)
        filename = f"{prefix}_{idx:04d}.npy"
        sample_path = split_dir / filename
        with sample_path.open("wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        paths.append(sample_path)
        label_idx = idx % num_classes
        label_val: int | str = f"class_{label_idx}" if labels_as_names else label_idx
        entries.append(
            {
                "sample_id": f"{prefix}_{idx:04d}",
                "path": filename,
                "label": label_val,
            }
        )
    (split_dir / "samples.json").write_text(
        json.dumps(entries, indent=2) + "\n",
        encoding="utf-8",
    )
    return paths


def create_labeled_imagefolder_split(
    split_dir: Path,
    *,
    class_names: list[str],
    samples_per_class: int = 4,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 300,
    prefix: str = "img",
) -> list[Path]:
    """Generate deterministic ImageFolder-layout uint8 .npy samples under <split>/<class>/."""
    rng = np.random.default_rng(seed)
    paths: list[Path] = []
    for c_idx, cls_name in enumerate(class_names):
        cls_dir = split_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for s_idx in range(samples_per_class):
            arr = rng.integers(0, 256, size=shape_hwc, dtype=np.uint8)
            arr[0, 0, 0] = np.uint8(c_idx % 256)
            arr[0, 0, 1] = np.uint8(s_idx % 256)
            arr[0, 0, 2] = np.uint8((seed % 251) + 1)
            sample_path = cls_dir / f"{prefix}_{c_idx:02d}_{s_idx:04d}.npy"
            with sample_path.open("wb") as fh:
                np.save(fh, arr, allow_pickle=False)
            paths.append(sample_path)
    return paths


def create_disjoint_labeled_eval_datasets(
    root: Path,
    *,
    cal_count: int = 100,
    eval_count: int = 20,
    num_classes: int = 4,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 42,
    dataset_name: str = "tiny_synth_eval",
    is_fallback_dataset: bool = True,
    fallback_label: str | None = "Fallback dataset: synthetic classification test fixture",
    write_meta: bool = True,
) -> tuple[Path, Path]:
    """Create disjoint train/ calibration and labeled val/ evaluation splits with dataset_meta."""
    cal_dir = root / "train"
    eval_dir = root / "val"
    create_synthetic_dataset_split(
        cal_dir,
        count=cal_count,
        shape_hwc=shape_hwc,
        seed=seed,
        prefix="cal",
        write_index=True,
    )
    create_labeled_synthetic_split(
        eval_dir,
        count=eval_count,
        num_classes=num_classes,
        shape_hwc=shape_hwc,
        seed=seed + 10_000,
        prefix="eval",
    )
    if write_meta:
        meta = {
            "name": dataset_name,
            "is_fallback_dataset": is_fallback_dataset,
            "fallback_label": fallback_label,
        }
        (root / "dataset_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n",
            encoding="utf-8",
        )
    return cal_dir, eval_dir


def create_overlapping_labeled_eval_datasets(
    root: Path,
    *,
    overlap_kind: Literal["content_hash", "sample_id"] = "content_hash",
    cal_count: int = 100,
    eval_count: int = 20,
    num_classes: int = 4,
    shape_hwc: tuple[int, int, int] = (16, 16, 3),
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create deliberately overlapping labeled calibration/eval splits by content hash or ID."""
    cal_dir, eval_dir = create_disjoint_labeled_eval_datasets(
        root,
        cal_count=cal_count,
        eval_count=eval_count,
        num_classes=num_classes,
        shape_hwc=shape_hwc,
        seed=seed,
    )
    eval_index_path = eval_dir / "samples.json"
    entries = json.loads(eval_index_path.read_text(encoding="utf-8"))
    if overlap_kind == "content_hash":
        dup_name = "eval_duplicate_bytes.npy"
        shutil.copyfile(cal_dir / "cal_0000.npy", eval_dir / dup_name)
        entries[0]["path"] = dup_name
    else:
        entries[0]["sample_id"] = "cal_0000"
    eval_index_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return cal_dir, eval_dir


@dataclass
class TinyCnnEvaluateWorkspace:
    base: TinyCnnWorkspace
    dataset_root: Path
    cal_dir: Path
    eval_dir: Path


@pytest.fixture
def tiny_cnn_evaluate_env(tmp_path: Path) -> TinyCnnEvaluateWorkspace:
    """Create tiny_cnn workspace with labeled disjoint eval dataset and top1+top5 metrics."""
    ws = tmp_path / "workspace"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    weights_dir = ws / "local_weights"
    dataset_root = ws / "datasets" / "tiny_synth_eval"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / "tiny_cnn.json"
    weights_path.write_text(
        json.dumps(build_deterministic_tiny_cnn_weights(seed=7), indent=2),
        encoding="utf-8",
    )
    weights_sha = compute_sha256(weights_path)
    cal_dir, eval_dir = create_disjoint_labeled_eval_datasets(
        dataset_root,
        cal_count=100,
        eval_count=20,
        num_classes=4,
        seed=42,
    )
    manifest_path = write_test_manifest(
        zoo_dir=zoo_dir,
        model_id="tiny_cnn_nhwc_test",
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=weights_path,
        weights_sha256=weights_sha,
        calibration_path=dataset_root,
        evaluation_path=dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "fp16", "int8_dynamic", "int8_full"],
        io_type="int8",
        metrics=["top1", "top5"],
    )
    base = TinyCnnWorkspace(
        workspace_root=ws,
        zoo_dir=zoo_dir,
        artifacts_dir=artifacts_dir,
        weights_path=weights_path,
        manifest_path=manifest_path,
        model_id="tiny_cnn_nhwc_test",
    )
    return TinyCnnEvaluateWorkspace(
        base=base,
        dataset_root=dataset_root,
        cal_dir=cal_dir,
        eval_dir=eval_dir,
    )
