"""Fast integration tests for end-to-end tiny-CNN multi-mode quantization."""

from __future__ import annotations

import json
import sys

from edgeforge_core.cli import invoke_cli
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.store import compute_sha256
from tests.conftest import TinyCnnQuantizeWorkspace, write_test_manifest


def test_tiny_cnn_quantize_all_modes_human_and_json(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """Produces fp16, int8_dynamic, int8_full, int8_full_floatio after convert with verdicts."""
    ws = tiny_cnn_quantize_env.base
    conv_code, conv_out, conv_err = invoke_cli(
        [
            "convert",
            ws.model_id,
            "--seed",
            "42",
            "--run-id",
            "run_q_e2e_001",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert conv_code == 0, conv_err
    conv_payload = json.loads(conv_out)
    fp32_path = ws.workspace_root / conv_payload["data"]["tflite_fp32_path_rel"]
    fp32_sha_before = compute_sha256(fp32_path)
    fp32_size = fp32_path.stat().st_size

    q_code, q_out, q_err = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--modes",
            "fp16,int8_dynamic,int8_full,int8_full_floatio,fp16",
            "--run-id",
            "run_q_e2e_001",
            "--seed",
            "42",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert q_code == 0, q_err
    assert q_err == ""
    payload = json.loads(q_out)
    assert payload["ok"] is True
    assert payload["error"] is None

    # FP32 baseline remains completely unmodified
    assert compute_sha256(fp32_path) == fp32_sha_before

    # Duplicate mode entry deduplicated preserving first-seen order
    variants = payload["data"]["variants"]
    assert [v["variant"] for v in variants] == [
        "fp16",
        "int8_dynamic",
        "int8_full",
        "int8_full_floatio",
    ]
    by_mode = {v["variant"]: v for v in variants}

    for mode, v in by_mode.items():
        tflite_path = ws.workspace_root / v["tflite_path_rel"]
        assert tflite_path.is_file(), f"Missing {mode} artifact at {tflite_path}"
        assert tflite_path.read_bytes()[4:8] == b"TFL3"
        digest = compute_sha256(tflite_path)
        assert digest == v["model_sha256"]
        assert tflite_path.stat().st_size == v["file_size_bytes"]
        expected_ratio = round(fp32_size / v["file_size_bytes"], 4)
        assert v["compression_ratio"] == expected_ratio
        cas_blob = ws.artifacts_dir / ".cas" / "sha256" / digest[:2] / digest
        assert cas_blob.is_file() and compute_sha256(cas_blob) == digest

    assert by_mode["fp16"]["mcu_deployable"] is False
    assert "float" in by_mode["fp16"]["mcu_deployable_reason"].lower()

    assert by_mode["int8_dynamic"]["mcu_deployable"] is False
    assert "float" in by_mode["int8_dynamic"]["mcu_deployable_reason"].lower()

    assert by_mode["int8_full"]["mcu_deployable"] is True
    assert "int8" in by_mode["int8_full"]["mcu_deployable_reason"].lower()
    assert by_mode["int8_full"]["io_type"] == "int8"

    assert by_mode["int8_full_floatio"]["mcu_deployable"] is False
    assert "partial" in by_mode["int8_full_floatio"]["mcu_deployable_reason"].lower()
    assert by_mode["int8_full_floatio"]["io_type"] == "float32"

    # Human-readable CLI output with omitted --modes defaults to non-FP32 manifest default_modes
    h_code, h_out, h_err = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
        ]
    )
    assert h_code == 0, h_err
    assert f"Quantized {ws.model_id}" in h_out
    assert "fp16" in h_out
    assert "int8_dynamic" in h_out
    assert "int8_full" in h_out
    assert "MCU-deployable" in h_out or "mcu_deployable" in h_out.lower()


def test_int8_full_with_manifest_float32_io_type_marks_partial_mcu_suitability(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
) -> None:
    """int8_full with manifest io_type='float32' keeps zero internal float ops & partial verdict."""
    ws = tiny_cnn_quantize_env.base
    model_id = "tiny_cnn_float32_io_test"
    write_test_manifest(
        zoo_dir=ws.zoo_dir,
        model_id=model_id,
        entrypoint="edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
        weights_path=ws.weights_path,
        weights_sha256=None,
        calibration_path=tiny_cnn_quantize_env.dataset_root,
        evaluation_path=tiny_cnn_quantize_env.dataset_root,
        calibration_count=100,
        evaluation_count=20,
        default_modes=["fp32", "int8_full"],
        io_type="float32",
        leak_policy="fail",
    )
    conv = run_convert_stage(
        model_id,
        run_id="run_f32_io_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error

    q_env = run_quantize_stage(
        model_id,
        modes=["int8_full"],
        run_id="run_f32_io_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert q_env.ok is True and q_env.data is not None, q_env.error
    variant = q_env.data.variants[0]
    assert variant.variant == "int8_full"
    assert variant.io_type == "float32"
    assert variant.float_ops_detected == []
    assert variant.mcu_deployable is False
    assert "partial" in variant.mcu_deployable_reason.lower()
