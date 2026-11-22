"""GPU / full-toolchain integration tests for real mobilenetv2_035_96 conversion & parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from referencing import Registry

from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.provenance import ParityReport
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.runner import resolve_worker_python
from edgeforge_core.store import compute_sha256
from tests.conftest import validate_against_contract_schema

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
@pytest.mark.slow
def test_mobilenetv2_035_96_full_conversion_and_parity(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Verify real mobilenetv2_035_96 (0.35x, 96x96 NCHW -> NHWC) conversion and parity."""
    zoo_root = PACKAGE_ROOT / "zoo" / "models"
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96", zoo_dir=zoo_root)
    assert manifest.input.shape == [1, 96, 96, 3]
    assert manifest.input.layout_source == "NCHW"
    assert manifest.output.num_classes == 10

    torch_py = resolve_worker_python("source_to_onnx")
    tf_py = resolve_worker_python("onnx_to_tflite_fp32")

    ws_root = tmp_path / "workspace"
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
    env = run_convert_stage(
        "mobilenetv2_035_96",
        seed=42,
        workspace_root=ws_root,
        zoo_root=zoo_root,
        artifacts_root=artifacts_root,
        torch_python=torch_py,
        tf_python=tf_py,
    )
    assert env.ok is True, env.error
    assert env.data is not None

    validate_against_contract_schema(
        env.model_dump(mode="json"),
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )

    run_dir = artifacts_root / "mobilenetv2_035_96" / env.data.run_id
    for stage_name in ("source_to_onnx", "onnx_to_tflite_fp32", "convert"):
        stage_manifest_path = run_dir / stage_name / "manifest.json"
        assert stage_manifest_path.is_file(), f"Missing manifest for {stage_name}"
        stage_payload = json.loads(stage_manifest_path.read_text(encoding="utf-8"))
        validate_against_contract_schema(
            stage_payload,
            "run-record/schemas/manifest.schema.json",
            contracts_registry,
        )

    versions = env.data.manifest.tool_versions
    for pkg in ("torch", "onnx", "onnxruntime", "tensorflow", "onnx2tf"):
        assert pkg in versions, f"Missing {pkg} in tool_versions: {versions}"
        assert "-fixture" not in versions[pkg], f"Expected real stack, got fixture: {versions}"

    tflite_path = ws_root / env.data.tflite_fp32_path_rel
    assert tflite_path.is_file()
    assert tflite_path.read_bytes()[4:8] == b"TFL3"
    tflite_sha = compute_sha256(tflite_path)
    assert tflite_sha == env.data.model_sha256
    cas_blob = artifacts_root / ".cas" / "sha256" / tflite_sha[:2] / tflite_sha
    assert cas_blob.is_file() and compute_sha256(cas_blob) == tflite_sha

    for stage_name, boundary in (
        ("source_to_onnx", "source_vs_onnx"),
        ("onnx_to_tflite_fp32", "onnx_vs_tflite_fp32"),
    ):
        report_path = run_dir / stage_name / "parity_report.json"
        assert report_path.is_file()
        report = ParityReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        assert report.boundary == boundary
        assert report.sample_count == 16
        assert report.all_finite is True
        assert report.passed is True
        assert report.max_abs_diff <= manifest.export.parity_atol
