"""Unit tests for TensorFlow-free per-output collapse detection and Flex-op gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from edgeforge_core.manifest import OutputTensorSpec
from edgeforge_core.provenance import OutputTensorQuantizationReport, RunStageManifest
from edgeforge_core.quantize_collapse import (
    evaluate_output_tensor_collapse,
    inspect_multi_output_quantization,
)
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    verify_quantized_tflite,
)
from edgeforge_core.zoo.entrypoints import build_deterministic_tiny_det_weights


def _write_det_split_tflite(
    path: Path,
    *,
    boxes_scale: float = 0.004,
    boxes_zp: int = -128,
    scores_scale: float = 0.003921569,
    scores_zp: int = -128,
    dtype: str = "INT8",
    custom_flex_op: str | None = None,
) -> Path:
    in_zp = -128 if dtype == "INT8" else 0
    tensors = [
        FlatBufferTensorSpec(
            name="input",
            shape=[1, 16, 16, 3],
            dtype=dtype,
            scales=[0.003921569] if dtype in ("INT8", "UINT8") else [],
            zero_points=[in_zp] if dtype in ("INT8", "UINT8") else [],
        ),
        FlatBufferTensorSpec(
            name="w_i8",
            shape=[8, 3, 3, 3],
            dtype="INT8",
            scales=[0.02] * 8,
            zero_points=[0] * 8,
            buffer_bytes=b"\x01" * 216,
        ),
        FlatBufferTensorSpec(
            name="boxes",
            shape=[1, 4, 12],
            dtype=dtype,
            scales=[boxes_scale] if dtype in ("INT8", "UINT8") else [],
            zero_points=[boxes_zp] if dtype in ("INT8", "UINT8") else [],
        ),
        FlatBufferTensorSpec(
            name="scores",
            shape=[1, 4, 12],
            dtype=dtype,
            scales=[scores_scale] if dtype in ("INT8", "UINT8") else [],
            zero_points=[scores_zp] if dtype in ("INT8", "UINT8") else [],
        ),
    ]
    ops = [
        FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0, 1], outputs=[2]),
        FlatBufferOperatorSpec(
            opcode_name=(f"CUSTOM:{custom_flex_op}" if custom_flex_op else "RELU"),
            inputs=[2],
            outputs=[3],
        ),
    ]
    raw = build_minimal_tflite_flatbuffer(
        tensors=tensors,
        operators=ops,
        subgraph_inputs=[0],
        subgraph_outputs=[2, 3],
    )
    path.write_bytes(raw)
    return path


def test_evaluate_output_tensor_collapse_clean_and_collapsed_cases() -> None:
    """Catch single-bin collapse, oversized score scale, invalid qparams, and NaN outputs."""
    rng = np.random.default_rng(7)
    fp32_scores = rng.uniform(0.0, 0.9, size=(4, 4, 12)).astype(np.float32)
    q_scores = np.clip(np.rint(fp32_scores / 0.004) - 128, -128, 127).astype(np.int8)
    deq_scores = ((q_scores.astype(np.float32) + 128.0) * 0.004).astype(np.float32)

    clean = evaluate_output_tensor_collapse(
        tensor_name="scores",
        role="class_scores",
        shape=[1, 4, 12],
        dtype="int8",
        scale=0.004,
        zero_point=-128,
        quant_params_valid=True,
        fp32_output=fp32_scores,
        variant_output=deq_scores,
        variant_quantized_output=q_scores,
        min_unique_bins=2,
    )
    assert isinstance(clean, OutputTensorQuantizationReport)
    assert clean.collapsed is False
    assert clean.collapse_reason is None
    assert clean.unique_quantized_values is not None and clean.unique_quantized_values >= 2
    assert clean.max_abs_diff is not None and clean.max_abs_diff < 0.01
    assert clean.pearson_r is not None and clean.pearson_r > 0.99
    assert clean.all_finite is True

    # Deliberately collapsed single-bin fixture
    single_bin_q = np.full((4, 4, 12), -128, dtype=np.int8)
    single_bin_deq = np.zeros((4, 4, 12), dtype=np.float32)
    single_bin = evaluate_output_tensor_collapse(
        tensor_name="scores",
        role="class_scores",
        shape=[1, 4, 12],
        dtype="int8",
        scale=0.004,
        zero_point=-128,
        quant_params_valid=True,
        fp32_output=fp32_scores,
        variant_output=single_bin_deq,
        variant_quantized_output=single_bin_q,
        min_unique_bins=2,
    )
    assert single_bin.collapsed is True
    assert single_bin.unique_quantized_values == 1
    assert single_bin.collapse_reason is not None and "scores" in single_bin.collapse_reason

    # Large scale class_scores (>= 0.5)
    overscale = evaluate_output_tensor_collapse(
        tensor_name="scores",
        role="class_scores",
        shape=[1, 4, 12],
        dtype="int8",
        scale=2.57,
        zero_point=-128,
        quant_params_valid=True,
        fp32_output=fp32_scores,
        variant_output=deq_scores,
        variant_quantized_output=q_scores,
        min_unique_bins=2,
    )
    assert overscale.collapsed is True
    assert overscale.collapse_reason is not None
    assert "scores" in overscale.collapse_reason
    assert "2.57" in overscale.collapse_reason

    # Non-finite variant outputs + invalid qparams
    nan_out = deq_scores.copy()
    nan_out[0, 0, 0] = np.nan
    nan_rep = evaluate_output_tensor_collapse(
        tensor_name="boxes",
        role="boxes_norm",
        shape=[1, 4, 12],
        dtype="int8",
        scale=0.0,
        zero_point=-128,
        quant_params_valid=False,
        fp32_output=fp32_scores,
        variant_output=nan_out,
        variant_quantized_output=q_scores,
        min_unique_bins=2,
    )
    assert nan_rep.collapsed is True
    assert nan_rep.all_finite is False
    assert nan_rep.collapse_reason is not None and "boxes" in nan_rep.collapse_reason


def test_inspect_multi_output_quantization_distinguishes_clean_and_collapsed_head(
    tmp_path: Path,
) -> None:
    """Multi-output inspector reports independent scales and catches collapsed scores tensor."""
    specs = [
        OutputTensorSpec(name="boxes", role="boxes_norm", shape=[1, 4, 12], value_range=[0.0, 1.0]),
        OutputTensorSpec(
            name="scores", role="class_scores", shape=[1, 4, 12], value_range=[0.0, 1.0]
        ),
    ]
    rng = np.random.default_rng(19)
    fp32_boxes = rng.uniform(0.05, 0.95, size=(4, 4, 12)).astype(np.float32)
    fp32_scores = rng.uniform(0.01, 0.99, size=(4, 4, 12)).astype(np.float32)

    q_boxes = np.clip(np.rint(fp32_boxes / 0.004) - 128, -128, 127).astype(np.int8)
    q_scores = np.clip(np.rint(fp32_scores / 0.003921569) - 128, -128, 127).astype(np.int8)
    clean_tflite = _write_det_split_tflite(tmp_path / "clean_det.tflite")
    reports, any_collapsed = inspect_multi_output_quantization(
        clean_tflite,
        output_specs=specs,
        fp32_outputs={"boxes": fp32_boxes, "scores": fp32_scores},
        variant_outputs={
            "boxes": ((q_boxes.astype(np.float32) + 128.0) * 0.004).astype(np.float32),
            "scores": ((q_scores.astype(np.float32) + 128.0) * 0.003921569).astype(np.float32),
        },
        variant_quantized_outputs={"boxes": q_boxes, "scores": q_scores},
        min_unique_bins=2,
    )
    assert any_collapsed is False
    assert [r.tensor_name for r in reports] == ["boxes", "scores"]
    assert reports[0].scale != reports[1].scale
    assert all(not r.collapsed for r in reports)

    # Collapsed scores tensor only
    bad_tflite = _write_det_split_tflite(tmp_path / "collapsed_det.tflite", scores_scale=2.57)
    bad_q_scores = np.full_like(q_scores, -128)
    bad_reports, bad_collapsed = inspect_multi_output_quantization(
        bad_tflite,
        output_specs=specs,
        fp32_outputs={"boxes": fp32_boxes, "scores": fp32_scores},
        variant_outputs={
            "boxes": ((q_boxes.astype(np.float32) + 128.0) * 0.004).astype(np.float32),
            "scores": np.zeros_like(fp32_scores),
        },
        variant_quantized_outputs={"boxes": q_boxes, "scores": bad_q_scores},
        min_unique_bins=2,
    )
    assert bad_collapsed is True
    by_name = {r.tensor_name: r for r in bad_reports}
    assert by_name["boxes"].collapsed is False
    assert by_name["scores"].collapsed is True
    assert by_name["scores"].collapse_reason is not None
    assert "scores" in by_name["scores"].collapse_reason


def test_verify_quantized_tflite_detects_flex_ops(tmp_path: Path) -> None:
    """verify_quantized_tflite flags/fails Flex* custom ops and certifies 0 float + 0 Flex clean."""
    clean_path = _write_det_split_tflite(tmp_path / "clean.tflite")
    clean_rep = verify_quantized_tflite(
        clean_path, mode="int8_full", manifest_io_type="int8", leak_policy="fail"
    )
    assert clean_rep.status == "passed"
    assert clean_rep.float_ops_detected == []
    assert clean_rep.flex_ops_detected == []
    assert clean_rep.mcu_deployable is True

    flex_path = _write_det_split_tflite(tmp_path / "flex.tflite", custom_flex_op="FlexSoftmax")
    flex_fail = verify_quantized_tflite(
        flex_path, mode="int8_full", manifest_io_type="int8", leak_policy="fail"
    )
    assert flex_fail.status == "failed"
    assert flex_fail.flex_ops_detected == ["FlexSoftmax"]
    assert flex_fail.mcu_deployable is False
    assert "FlexSoftmax" in flex_fail.mcu_deployable_reason

    flex_flag = verify_quantized_tflite(
        flex_path, mode="int8_full", manifest_io_type="int8", leak_policy="flag"
    )
    assert flex_flag.status == "flagged"
    assert flex_flag.flex_ops_detected == ["FlexSoftmax"]
    assert flex_flag.mcu_deployable is False


def _setup_det_fixture_workspace(
    tmp_path: Path,
    *,
    model_id: str,
    entrypoint_name: str,
    leak_policy: str = "fail",
) -> dict[str, Path]:
    ws = tmp_path / f"ws_{model_id}"
    zoo_dir = ws / "zoo" / "models"
    artifacts_dir = ws / "artifacts"
    cal_dir = ws / "cal_imgs"
    eval_dir = ws / "eval_imgs"
    zoo_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cal_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Create 4 tiny binary image files for disjoint calibration & eval
    for idx in range(4):
        ppm_header = b"P6\n16 16\n255\n"
        ppm_body = bytes([((idx * 37 + j) % 256) for j in range(16 * 16 * 3)])
        (cal_dir / f"cal_{idx:03d}.ppm").write_bytes(ppm_header + ppm_body)
        (eval_dir / f"eval_{idx:03d}.ppm").write_bytes(ppm_header + ppm_body[::-1])

    weights_path = ws / f"{model_id}.json"
    weights_path.write_text(
        json.dumps(
            build_deterministic_tiny_det_weights(
                seed=11,
                num_classes=6,
                num_anchors=12,
                collapse_scores=(entrypoint_name == "collapsed_det_test"),
            )
        ),
        encoding="utf-8",
    )

    manifest_dict: dict[str, Any] = {
        "schema_version": "1.4.0",
        "id": model_id,
        "display_name": f"Fixture {model_id}",
        "task": "detection",
        "source": {
            "framework": "pytorch",
            "entrypoint": f"edgeforge_core.zoo.entrypoints:{entrypoint_name}",
            "weights": {
                "location": str(weights_path),
                "location_type": "local_path",
                "sha256": None,
                "committed_to_repo": False,
            },
            "license": "MIT",
        },
        "input": {"shape": [1, 16, 16, 3], "dtype": "float32", "layout_source": "NCHW"},
        "preprocess": {
            "resize_mode": "letterbox",
            "keep_aspect": True,
            "color_order": "RGB",
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "scale": 1.0 / 255.0,
        },
        "output": {
            "kind": "yolo_split_norm",
            "num_classes": 6,
            "labels": ["c0", "c1", "c2", "c3", "c4", "c5"],
            "tensors": [
                {
                    "name": "boxes",
                    "role": "boxes_norm",
                    "shape": [1, 4, 12],
                    "value_range": [0.0, 1.0],
                },
                {
                    "name": "scores",
                    "role": "class_scores",
                    "shape": [1, 6, 12],
                    "value_range": [0.0, 1.0],
                },
            ],
            "postprocess": {
                "box_format": "cxcywh_norm",
                "conf_threshold": 0.25,
                "eval_conf_threshold": 0.001,
                "iou_threshold": 0.45,
                "eval_iou_threshold": 0.65,
                "max_detections": 50,
            },
        },
        "datasets": {
            "calibration": {"path": str(cal_dir), "split": "train", "count": 4, "seed": 42},
            "evaluation": {"path": str(eval_dir), "split": "val", "count": 4, "seed": 42},
        },
        "metrics": ["mAP@50"],
        "quantization": {
            "default_modes": ["fp32", "fp16", "int8_full"],
            "io_type": "int8",
            "leak_policy": leak_policy,
            "min_unique_bins": 2,
        },
        "export": {"opset": 12, "mcu_targets": ["cortex_m7_512k"], "parity_atol": 1e-3},
    }
    (zoo_dir / f"{model_id}.yaml").write_text(
        yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8"
    )
    return {"ws": ws, "zoo": zoo_dir, "artifacts": artifacts_dir}


def test_quantize_stage_multi_output_replaces_global_cosine_and_catches_collapse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detection quantization skips global cosine, writes per_output_check, and fails collapsed."""

    def _forbid_global_cosine(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Global cosine/correlation MUST NEVER be computed for detection heads")

    monkeypatch.setattr(
        "edgeforge_core.stages.quantize.compute_output_correlation", _forbid_global_cosine
    )
    paths = _setup_det_fixture_workspace(
        tmp_path,
        model_id="tiny_det_split_test",
        entrypoint_name="tiny_det_split_test",
        leak_policy="fail",
    )
    from edgeforge_core.calibration import CalibrationProvenance

    def _fake_cal(
        manifest_arg: Any, *, dest_npy_path: Path, calibration_count: int | None = None
    ) -> tuple[Path, CalibrationProvenance]:
        _ = calibration_count
        arr = np.random.default_rng(42).random((4, 16, 16, 3), dtype=np.float32)
        np.save(dest_npy_path, arr, allow_pickle=False)
        return dest_npy_path, CalibrationProvenance(
            calibration_path=str(manifest_arg.datasets.calibration.path),
            evaluation_path=str(manifest_arg.datasets.evaluation.path),
            requested_count=100,
            available_calibration_count=100,
            evaluation_checked_count=4,
            seed=42,
            calibration_set_sha256="a" * 64,
        )

    monkeypatch.setattr("edgeforge_core.stages.quantize.prepare_calibration_dataset", _fake_cal)

    conv_env = run_convert_stage(
        "tiny_det_split_test",
        run_id="run_det_001",
        workspace_root=paths["ws"],
        zoo_root=paths["zoo"],
        artifacts_root=paths["artifacts"],
    )
    assert conv_env.ok is True, conv_env.error
    assert conv_env.data is not None
    assert conv_env.data.manifest.parameters["converting_opset"] == 12

    q_env = run_quantize_stage(
        "tiny_det_split_test",
        run_id="run_det_001",
        modes=["fp16", "int8_full"],
        workspace_root=paths["ws"],
        zoo_root=paths["zoo"],
        artifacts_root=paths["artifacts"],
    )
    assert q_env.ok is True, q_env.error
    assert q_env.data is not None
    assert all(v.correlation_sanity is None for v in q_env.data.variants)
    assert q_env.data.manifest is not None
    assert q_env.data.manifest.collapse_detected is False

    int8_stage_dir = (
        paths["artifacts"] / "tiny_det_split_test" / "run_det_001" / "quantize_int8_full"
    )
    per_out_file = int8_stage_dir / "per_output_check.json"
    assert per_out_file.is_file()
    mode_manifest = RunStageManifest.model_validate_json(
        (int8_stage_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert mode_manifest.collapse_detected is False
    assert mode_manifest.output_tensors is not None
    assert [r.tensor_name for r in mode_manifest.output_tensors] == ["boxes", "scores"]
    for out_rep in mode_manifest.output_tensors:
        assert out_rep.quant_params_valid is True
        assert out_rep.scale is not None and 0.0 < out_rep.scale < 0.01
        assert out_rep.unique_quantized_values is not None and out_rep.unique_quantized_values >= 2
        assert out_rep.collapsed is False

    # Collapsed fixture with leak_policy="fail" must fail naming "scores" without .tflite
    bad_paths = _setup_det_fixture_workspace(
        tmp_path,
        model_id="collapsed_det_test",
        entrypoint_name="collapsed_det_test",
        leak_policy="fail",
    )
    bad_conv = run_convert_stage(
        "collapsed_det_test",
        run_id="run_bad_001",
        workspace_root=bad_paths["ws"],
        zoo_root=bad_paths["zoo"],
        artifacts_root=bad_paths["artifacts"],
    )
    assert bad_conv.ok is True, bad_conv.error
    bad_q = run_quantize_stage(
        "collapsed_det_test",
        run_id="run_bad_001",
        modes=["int8_full"],
        workspace_root=bad_paths["ws"],
        zoo_root=bad_paths["zoo"],
        artifacts_root=bad_paths["artifacts"],
    )
    assert bad_q.ok is False
    assert bad_q.error is not None
    assert "scores" in bad_q.error.message
    bad_tflite = (
        bad_paths["artifacts"]
        / "collapsed_det_test"
        / "run_bad_001"
        / "quantize_int8_full"
        / "collapsed_det_test_int8_full.tflite"
    )
    assert not bad_tflite.exists()

    # Collapsed fixture with leak_policy="flag" preserves report with collapse_detected=True
    flag_paths = _setup_det_fixture_workspace(
        tmp_path,
        model_id="collapsed_flag_test",
        entrypoint_name="collapsed_det_test",
        leak_policy="flag",
    )
    flag_conv = run_convert_stage(
        "collapsed_flag_test",
        run_id="run_flag_001",
        workspace_root=flag_paths["ws"],
        zoo_root=flag_paths["zoo"],
        artifacts_root=flag_paths["artifacts"],
    )
    assert flag_conv.ok is True, flag_conv.error
    flag_q = run_quantize_stage(
        "collapsed_flag_test",
        run_id="run_flag_001",
        modes=["int8_full"],
        workspace_root=flag_paths["ws"],
        zoo_root=flag_paths["zoo"],
        artifacts_root=flag_paths["artifacts"],
    )
    assert flag_q.ok is True, flag_q.error
    assert flag_q.data is not None
    assert flag_q.data.manifest is not None
    assert flag_q.data.manifest.collapse_detected is True
    flag_stage_manifest = RunStageManifest.model_validate_json(
        (
            flag_paths["artifacts"]
            / "collapsed_flag_test"
            / "run_flag_001"
            / "quantize_int8_full"
            / "manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert flag_stage_manifest.collapse_detected is True
    assert flag_stage_manifest.output_tensors is not None
    by_name_flag = {r.tensor_name: r for r in flag_stage_manifest.output_tensors}
    assert by_name_flag["boxes"].collapsed is False
    assert by_name_flag["scores"].collapsed is True
    assert by_name_flag["scores"].collapse_reason is not None
    assert "scores" in by_name_flag["scores"].collapse_reason


def test_single_output_yolo_raw_detection_head_flags_collapse_without_global_cosine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy single-output yolo_raw detection heads run collapse checks, never global cosine."""
    single_tflite = tmp_path / "yolo_raw_int8.tflite"
    single_tflite.write_bytes(
        build_minimal_tflite_flatbuffer(
            tensors=[
                FlatBufferTensorSpec(
                    name="input",
                    shape=[1, 16, 16, 3],
                    dtype="INT8",
                    scales=[1.0 / 255.0],
                    zero_points=[-128],
                ),
                FlatBufferTensorSpec(
                    name="yolo_raw_out",
                    shape=[1, 84, 16],
                    dtype="INT8",
                    scales=[0.25],
                    zero_points=[-128],
                ),
            ],
            operators=[FlatBufferOperatorSpec(opcode_name="CONV_2D", inputs=[0], outputs=[1])],
            subgraph_inputs=[0],
            subgraph_outputs=[1],
        )
    )
    direct_reports, direct_collapsed = inspect_multi_output_quantization(
        single_tflite,
        output_specs=[],
        unique_quantized_counts={"yolo_raw_out": 8},
        require_split_detection_head=True,
    )
    assert direct_collapsed is True
    assert len(direct_reports) == 1
    assert direct_reports[0].tensor_name == "yolo_raw_out"
    assert direct_reports[0].collapsed is True
    assert direct_reports[0].collapse_reason is not None
    assert "yolo_raw_out" in direct_reports[0].collapse_reason

    def _forbid_global_cosine(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Global cosine/correlation MUST NEVER be computed for yolo_raw")

    monkeypatch.setattr(
        "edgeforge_core.stages.quantize.compute_output_correlation", _forbid_global_cosine
    )
    from edgeforge_core.calibration import CalibrationProvenance
    from edgeforge_core.zoo.entrypoints import build_deterministic_tiny_cnn_weights

    def _fake_cal(
        manifest_arg: Any, *, dest_npy_path: Path, calibration_count: int | None = None
    ) -> tuple[Path, CalibrationProvenance]:
        _ = calibration_count
        arr = np.random.default_rng(42).random((4, 16, 16, 3), dtype=np.float32)
        np.save(dest_npy_path, arr, allow_pickle=False)
        return dest_npy_path, CalibrationProvenance(
            calibration_path=str(manifest_arg.datasets.calibration.path),
            evaluation_path=str(manifest_arg.datasets.evaluation.path),
            requested_count=100,
            available_calibration_count=100,
            evaluation_checked_count=4,
            seed=42,
            calibration_set_sha256="b" * 64,
        )

    monkeypatch.setattr("edgeforge_core.stages.quantize.prepare_calibration_dataset", _fake_cal)

    for leak_policy in ("fail", "flag"):
        ws_root = tmp_path / f"raw_{leak_policy}_ws"
        zoo_dir = ws_root / "zoo" / "models"
        artifacts_dir = ws_root / "artifacts"
        zoo_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        cal_dir = ws_root / "ds" / "train"
        eval_dir = ws_root / "ds" / "val"
        for split_d, prefix in ((cal_dir, "cal"), (eval_dir, "val")):
            split_d.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                np.save(split_d / f"{prefix}_{idx}.npy", np.zeros((16, 16, 3), dtype=np.uint8))

        weights_path = ws_root / "weights" / "raw_det.json"
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        weights_path.write_text(
            json.dumps(build_deterministic_tiny_cnn_weights(seed=11)),
            encoding="utf-8",
        )
        model_id = f"yolo_raw_{leak_policy}_test"
        manifest_dict: dict[str, Any] = {
            "schema_version": "1.4.0",
            "id": model_id,
            "display_name": "YOLO Raw Detection Test",
            "task": "detection",
            "source": {
                "framework": "pytorch",
                "entrypoint": "edgeforge_core.zoo.entrypoints:tiny_cnn_nhwc_test",
                "license": "MIT",
                "weights": {
                    "location": str(weights_path),
                    "location_type": "local_path",
                    "sha256": None,
                    "committed_to_repo": False,
                },
            },
            "input": {"shape": [1, 16, 16, 3], "dtype": "float32", "layout_source": "NCHW"},
            "preprocess": {
                "resize_mode": "letterbox",
                "keep_aspect": True,
                "color_order": "RGB",
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "scale": 1.0 / 255.0,
            },
            "output": {
                "kind": "yolo_raw",
                "num_classes": 4,
                "labels": [f"cls_{i}" for i in range(4)],
            },
            "datasets": {
                "calibration": {"path": str(cal_dir), "split": "train", "count": 4, "seed": 42},
                "evaluation": {"path": str(eval_dir), "split": "val", "count": 4, "seed": 42},
            },
            "metrics": ["mAP@50"],
            "quantization": {
                "default_modes": ["fp32", "fp16", "int8_full"],
                "io_type": "int8",
                "leak_policy": leak_policy,
                "min_unique_bins": 2,
            },
            "export": {"opset": 12, "mcu_targets": ["cortex_m7_512k"], "parity_atol": 1e-3},
        }
        (zoo_dir / f"{model_id}.yaml").write_text(
            yaml.safe_dump(manifest_dict, sort_keys=False), encoding="utf-8"
        )
        conv_env = run_convert_stage(
            model_id,
            run_id=f"run_{leak_policy}",
            workspace_root=ws_root,
            zoo_root=zoo_dir,
            artifacts_root=artifacts_dir,
        )
        assert conv_env.ok is True, conv_env.error
        q_env = run_quantize_stage(
            model_id,
            run_id=f"run_{leak_policy}",
            modes=["fp16", "int8_full"],
            workspace_root=ws_root,
            zoo_root=zoo_dir,
            artifacts_root=artifacts_dir,
        )
        if leak_policy == "fail":
            assert q_env.ok is False
            assert q_env.error is not None
            assert "single-output detection tensor" in q_env.error.message
        else:
            assert q_env.ok is True, q_env.error
            assert q_env.data is not None
            assert all(v.correlation_sanity is None for v in q_env.data.variants)
            assert q_env.data.manifest is not None
            assert q_env.data.manifest.schema_version == "1.5.0"
            assert q_env.data.manifest.collapse_detected is True
            raw_stage_manifest = RunStageManifest.model_validate_json(
                (
                    artifacts_dir
                    / model_id
                    / f"run_{leak_policy}"
                    / "quantize_int8_full"
                    / "manifest.json"
                ).read_text(encoding="utf-8")
            )
            assert raw_stage_manifest.schema_version == "1.5.0"
            assert raw_stage_manifest.collapse_detected is True
            assert raw_stage_manifest.output_tensors is not None
            offending = raw_stage_manifest.output_tensors[0]
            assert offending.tensor_name != ""
            assert offending.collapsed is True
            assert offending.collapse_reason is not None
            assert offending.tensor_name in offending.collapse_reason
