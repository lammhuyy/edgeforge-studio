"""GPU / slow integration tests for real mobilenetv2_035_96 multi-mode quantization."""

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
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.stages.runner import resolve_worker_python
from edgeforge_core.store import compute_sha256
from tests.conftest import (
    create_disjoint_calibration_eval_datasets,
    validate_against_contract_schema,
)

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
@pytest.mark.slow
def test_mobilenetv2_035_96_full_quantization_suite(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Verify real mobilenetv2_035_96 quantization across fp16, int8_dynamic, int8_full, floatio."""
    curated_zoo_root = PACKAGE_ROOT / "zoo" / "models"
    manifest, manifest_path = load_zoo_model_by_id("mobilenetv2_035_96", zoo_dir=curated_zoo_root)
    assert manifest.input.shape == [1, 96, 96, 3]
    assert manifest.quantization.io_type == "int8"

    torch_py = resolve_worker_python("source_to_onnx")
    tf_py = resolve_worker_python("quantize_int8_full")

    ws_root = tmp_path / "workspace"
    zoo_root = ws_root / "zoo" / "models"
    zoo_root.mkdir(parents=True, exist_ok=True)
    dataset_root = ws_root / "datasets" / "mobilenet_synth"
    create_disjoint_calibration_eval_datasets(
        dataset_root,
        cal_count=200,
        eval_count=20,
        shape_hwc=(96, 96, 3),
        seed=42,
    )

    raw_manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    raw_manifest["datasets"]["calibration"]["path"] = str(dataset_root)
    raw_manifest["datasets"]["calibration"]["count"] = 200
    raw_manifest["datasets"]["evaluation"]["path"] = str(dataset_root)
    raw_manifest["datasets"]["evaluation"]["count"] = 20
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
    assert conv_env.ok is True, conv_env.error
    assert conv_env.data is not None

    modes = ["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]
    q_env = run_quantize_stage(
        "mobilenetv2_035_96",
        modes=modes,
        run_id=conv_env.data.run_id,
        seed=42,
        workspace_root=ws_root,
        zoo_root=zoo_root,
        artifacts_root=artifacts_root,
        tf_python=tf_py,
    )
    assert q_env.ok is True, q_env.error
    assert q_env.data is not None

    validate_against_contract_schema(
        q_env.model_dump(mode="json"),
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )

    run_dir = artifacts_root / "mobilenetv2_035_96" / conv_env.data.run_id
    for stage_name in (*(f"quantize_{m}" for m in modes), "quantize"):
        mf_path = run_dir / stage_name / "manifest.json"
        assert mf_path.is_file(), f"Missing manifest for {stage_name}"
        payload = json.loads(mf_path.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            payload,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )
        assert "-fixture" not in payload["tool_versions"].get("tensorflow", "")

    by_mode = {v.variant: v for v in q_env.data.variants}
    assert by_mode["fp16"].mcu_deployable is False
    assert by_mode["int8_dynamic"].mcu_deployable is False
    assert by_mode["int8_full"].mcu_deployable is True
    assert by_mode["int8_full"].float_ops_detected == []
    assert by_mode["int8_full"].compression_ratio > 2.0
    assert by_mode["int8_full_floatio"].mcu_deployable is False

    for v in q_env.data.variants:
        tflite_file = ws_root / v.tflite_path_rel
        assert tflite_file.is_file()
        assert tflite_file.read_bytes()[4:8] == b"TFL3"
        assert compute_sha256(tflite_file) == v.model_sha256
