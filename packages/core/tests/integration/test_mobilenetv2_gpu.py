"""GPU / full-toolchain integration tests for real mobilenetv2_035_96 conversion & parity."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.stages.convert import run_convert_stage

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.gpu
@pytest.mark.slow
def test_mobilenetv2_035_96_full_conversion_and_parity(tmp_path: Path) -> None:
    """Verify real mobilenetv2_035_96 (0.35x, 96x96 NCHW -> NHWC) conversion and parity."""
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")
    assert manifest.input.shape == [1, 96, 96, 3]
    assert manifest.input.layout_source == "NCHW"

    env = run_convert_stage(
        "mobilenetv2_035_96",
        seed=42,
        workspace_root=PACKAGE_ROOT,
        artifacts_root=tmp_path / "artifacts",
    )
    assert env.ok is True, env.error
    assert env.data is not None
    max_diff = env.data.manifest.parameters["parity_summary"]["onnx_vs_tflite_fp32_max_abs_diff"]
    assert max_diff <= manifest.export.parity_atol
