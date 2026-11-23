"""Integration tests profiling converted FP32 and quantized INT8 .tflite artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from tests.conftest import TinyCnnQuantizeWorkspace, validate_against_contract_schema
from tests.fixtures.tflite_graphs import write_tflite_fixture


def _build_converted_fp32_tiny_cnn_bytes() -> bytes:
    """Build a valid TFLite v3 FlatBuffer equivalent to the FP32 tiny CNN topology."""
    return build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="input_f32", shape=[1, 16, 16, 3], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="conv_w_f32",
                shape=[8, 3, 3, 3],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * (8 * 3 * 3 * 3 * 4)),
            ),
            FlatBufferTensorSpec(
                name="conv_b_f32",
                shape=[8],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * (8 * 4)),
            ),
            FlatBufferTensorSpec(name="conv_out_f32", shape=[1, 8, 8, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="pool_out_f32", shape=[1, 1, 1, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(
                name="fc_w_f32",
                shape=[4, 8],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * (4 * 8 * 4)),
            ),
            FlatBufferTensorSpec(
                name="fc_b_f32",
                shape=[4],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * (4 * 4)),
            ),
            FlatBufferTensorSpec(name="logits_f32", shape=[1, 4], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="CONV_2D",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="Conv2DOptions",
                builtin_options={
                    "padding": "SAME",
                    "stride_w": 2,
                    "stride_h": 2,
                    "fused_activation_function": "RELU",
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="AVERAGE_POOL_2D",
                inputs=[3],
                outputs=[4],
                builtin_options_type="Pool2DOptions",
                builtin_options={
                    "padding": "VALID",
                    "stride_w": 8,
                    "stride_h": 8,
                    "filter_width": 8,
                    "filter_height": 8,
                },
            ),
            FlatBufferOperatorSpec(
                opcode_name="FULLY_CONNECTED",
                inputs=[4, 5, 6],
                outputs=[7],
            ),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[7],
        description="tiny_cnn_fp32_converted",
    )


def test_profile_converted_fp32_and_quantized_int8_models_without_tensorflow(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Profile FP32 and quantized INT8 .tflite artifacts without importing TensorFlow."""
    assert "tensorflow" not in sys.modules
    ws = tiny_cnn_quantize_env.base
    run_id = "run_converted_prof_001"

    conv = run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        torch_python=sys.executable,
        tf_python=sys.executable,
    )
    assert conv.ok is True, conv.error

    quant = run_quantize_stage(
        ws.model_id,
        modes=["fp16", "int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert quant.ok is True, quant.error
    assert quant.data is not None

    fp16_rel = next(v.tflite_path_rel for v in quant.data.variants if v.variant == "fp16")
    int8_rel = next(v.tflite_path_rel for v in quant.data.variants if v.variant == "int8_full")
    fp16_tflite = ws.workspace_root / fp16_rel
    int8_tflite = ws.workspace_root / int8_rel
    fp32_tflite = write_tflite_fixture(
        tmp_path / "tiny_cnn_fp32.tflite",
        _build_converted_fp32_tiny_cnn_bytes(),
    )

    for variant_tag, artifact_path in (
        ("fp32", fp32_tflite),
        ("fp16", fp16_tflite),
        ("int8_full", int8_tflite),
    ):
        assert artifact_path.is_file()
        out_json = tmp_path / f"{variant_tag}.profile.json"
        code, stdout_text, stderr_text = invoke_cli(
            [
                "profile",
                str(artifact_path),
                "--variant",
                variant_tag,
                "--output",
                str(out_json),
                "--json",
            ]
        )
        assert code == 0, stderr_text
        assert stderr_text == ""
        envelope = json.loads(stdout_text)
        validate_against_contract_schema(
            envelope,
            "core-facade/schemas/cli-profile.schema.json",
            contracts_registry,
        )
        profile = envelope["data"]["profile"]
        validate_against_contract_schema(
            profile,
            "run-record/schemas/profile.schema.json",
            contracts_registry,
        )
        assert profile["parameter_count"] > 0
        assert profile["total_buffer_bytes"] > 0
        assert profile["flash_estimate"]["label"] == "estimate"
        assert profile["flash_estimate"]["folded_into_arena"] is False
        assert profile["arena_estimates"]["scratch_and_interpreter_captured"] is False
        lb = profile["arena_estimates"]["lower_bound"]["bytes"]
        pe = profile["arena_estimates"]["planned_estimate"]["bytes"]
        assert lb <= pe
        assert profile["arena_estimates"]["planned_estimate"]["alignment_bytes"] == 16

    int8_profile = json.loads((tmp_path / "int8_full.profile.json").read_text(encoding="utf-8"))
    per_ch_tensors = [
        t
        for t in int8_profile["tensors"]
        if t["quantization"] is not None and t["quantization"]["per_channel"] is True
    ]
    assert len(per_ch_tensors) >= 1
    assert "tensorflow" not in sys.modules
