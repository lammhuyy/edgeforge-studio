"""Slow integration test for real mobilenetv2_035_96 multi-variant classification evaluation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from referencing import Registry

from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.evaluate import run_evaluate_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.stages.runner import resolve_worker_python
from tests.conftest import (
    create_disjoint_labeled_eval_datasets,
    validate_against_contract_schema,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
@pytest.mark.gpu
def test_mobilenetv2_035_96_full_evaluation_suite(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Evaluate real mobilenetv2_035_96 across fp32, fp16, int8_dynamic, and int8_full."""
    curated_zoo_root = PACKAGE_ROOT / "zoo" / "models"
    manifest, manifest_path = load_zoo_model_by_id("mobilenetv2_035_96", zoo_dir=curated_zoo_root)

    torch_py = resolve_worker_python("source_to_onnx")
    tf_py = resolve_worker_python("quantize_int8_full")

    ws_root = tmp_path / "workspace"
    zoo_root = ws_root / "zoo" / "models"
    zoo_root.mkdir(parents=True, exist_ok=True)
    dataset_root = ws_root / "datasets" / "imagenette2"
    create_disjoint_labeled_eval_datasets(
        dataset_root,
        cal_count=200,
        eval_count=32,
        num_classes=manifest.output.num_classes,
        shape_hwc=(96, 96, 3),
        seed=42,
        dataset_name="imagenette2",
        is_fallback_dataset=True,
        fallback_label="Fallback dataset: Imagenette2 validation split (10-class subset)",
    )

    raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw_manifest["datasets"]["calibration"]["path"] = str(dataset_root)
    raw_manifest["datasets"]["calibration"]["count"] = 200
    raw_manifest["datasets"]["evaluation"]["path"] = str(dataset_root)
    raw_manifest["datasets"]["evaluation"]["count"] = 32
    (zoo_root / "mobilenetv2_035_96.yaml").write_text(
        yaml.safe_dump(raw_manifest, sort_keys=False),
        encoding="utf-8",
    )

    weights_path = ws_root / "cache" / "weights" / "mobilenetv2_035_96.pth"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    gen_script = (
        "import sys, torch, torchvision.models as tv; "
        "torch.manual_seed(7); "
        "m = tv.mobilenet_v2(weights=None, width_mult=0.35, num_classes=int(sys.argv[2])); "
        "torch.save(m.state_dict(), sys.argv[1])"
    )
    subprocess.run(  # noqa: S603 - explicit arg list with shell=False
        [torch_py, "-c", gen_script, str(weights_path), str(manifest.output.num_classes)],
        shell=False,
        check=True,
        capture_output=True,
        text=True,
    )

    artifacts_root = ws_root / "artifacts"
    conv_env = run_convert_stage(
        "mobilenetv2_035_96",
        seed=42,
        workspace_root=ws_root,
        zoo_root=zoo_root,
        artifacts_root=artifacts_root,
        torch_python=torch_py,
        tf_python=tf_py,
    )
    assert conv_env.ok is True and conv_env.data is not None, conv_env.error

    q_env = run_quantize_stage(
        "mobilenetv2_035_96",
        modes=["fp16", "int8_dynamic", "int8_full"],
        run_id=conv_env.data.run_id,
        seed=42,
        workspace_root=ws_root,
        zoo_root=zoo_root,
        artifacts_root=artifacts_root,
        tf_python=tf_py,
    )
    assert q_env.ok is True and q_env.data is not None, q_env.error

    ev_env = run_evaluate_stage(
        "mobilenetv2_035_96",
        run_id=conv_env.data.run_id,
        workspace_root=ws_root,
        zoo_root=zoo_root,
        artifacts_root=artifacts_root,
        torch_python=torch_py,
    )
    assert ev_env.ok is True and ev_env.data is not None, ev_env.error

    validate_against_contract_schema(
        ev_env.model_dump(mode="json"),
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    eval_path = ws_root / ev_env.data.evaluation_path_rel
    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        eval_payload,
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    assert eval_payload["execution_device"] == "cpu"
    assert eval_payload["dataset_provenance"]["is_fallback_dataset"] is True
    assert "imagenette2" in eval_payload["dataset_provenance"]["name"].lower()
    assert [v["variant"] for v in eval_payload["variants"]] == [
        "fp32",
        "fp16",
        "int8_dynamic",
        "int8_full",
    ]
