"""Fast integration tests for end-to-end tiny-CNN FP32 conversion."""

from __future__ import annotations

import json

from edgeforge_core.cli import invoke_cli
from edgeforge_core.provenance import ParityReport
from edgeforge_core.store import compute_sha256
from tests.conftest import TinyCnnWorkspace


def test_tiny_cnn_end_to_end_conversion_human_and_json(tiny_cnn_env: TinyCnnWorkspace) -> None:
    """Runs Source -> ONNX -> TFLite FP32, validates 16-sample parity, CAS integrity, and CLI outputs."""
    code, stdout, stderr = invoke_cli(
        [
            "convert",
            tiny_cnn_env.model_id,
            "--seed",
            "42",
            "--run-id",
            "run_e2e_001",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    payload = json.loads(stdout)
    assert payload["ok"] is True
    data = payload["data"]

    run_dir = tiny_cnn_env.artifacts_dir / tiny_cnn_env.model_id / "run_e2e_001"
    s1_parity = ParityReport.model_validate_json(
        (run_dir / "source_to_onnx" / "parity_report.json").read_text(encoding="utf-8")
    )
    s2_parity = ParityReport.model_validate_json(
        (run_dir / "onnx_to_tflite_fp32" / "parity_report.json").read_text(encoding="utf-8")
    )

    assert s1_parity.boundary == "source_vs_onnx"
    assert s1_parity.sample_count == 16
    assert s1_parity.all_finite is True
    assert s1_parity.passed is True

    assert s2_parity.boundary == "onnx_vs_tflite_fp32"
    assert s2_parity.sample_count == 16
    assert s2_parity.all_finite is True
    assert s2_parity.passed is True

    tflite_path = tiny_cnn_env.workspace_root / data["tflite_fp32_path_rel"]
    onnx_path = tiny_cnn_env.workspace_root / data["onnx_path_rel"]
    assert tflite_path.is_file()
    assert onnx_path.is_file()
    assert tflite_path.read_bytes()[4:8] == b"TFL3"

    tflite_sha = compute_sha256(tflite_path)
    assert tflite_sha == data["model_sha256"]
    cas_blob = tiny_cnn_env.artifacts_dir / ".cas" / "sha256" / tflite_sha[:2] / tflite_sha
    assert cas_blob.is_file()
    assert compute_sha256(cas_blob) == tflite_sha

    # Verify default human-readable output mode also works cleanly
    h_code, h_stdout, h_stderr = invoke_cli(
        [
            "convert",
            tiny_cnn_env.model_id,
            "--seed",
            "42",
            "--run-id",
            "run_e2e_human",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
        ]
    )
    assert h_code == 0, h_stderr
    assert f"Converted {tiny_cnn_env.model_id}" in h_stdout
    assert "TFLite:" in h_stdout
