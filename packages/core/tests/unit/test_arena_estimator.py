"""Unit tests for static TFLite activation liveness, greedy arena planner, and MACs/FLOPs."""

from __future__ import annotations

from edgeforge_core.arena_estimator import (
    ARENA_ALIGNMENT_BYTES,
    PER_TENSOR_OVERHEAD_BYTES,
    estimate_tensor_arena,
)
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_bytes,
)
from tests.fixtures.tflite_graphs import (
    build_cnn_with_options_and_optional_bias_bytes,
    build_concat_branch_unaligned_bytes,
    build_custom_and_extended_ops_bytes,
    build_greedy_fragmentation_bytes,
    build_linear_chain_unaligned_bytes,
    build_residual_branch_bytes,
    build_scalar_and_dynamic_shape_model_bytes,
    build_variable_tensor_model_bytes,
    build_zero_op_passthrough_bytes,
)


def test_linear_chain_unaligned_matches_hand_computed_peak() -> None:
    """Linear unaligned chain matches data-model.md §3.1 (50 B lower / 144 B planned)."""
    insp = inspect_tflite_bytes(build_linear_chain_unaligned_bytes())
    res = estimate_tensor_arena(insp)

    assert res.peak_operator_index == 0
    assert res.lower_bound_bytes == 50
    assert res.packed_activation_bytes == 80
    assert res.per_tensor_overhead_bytes == 16
    assert res.overhead_bytes == 64
    assert res.planned_bytes == 144
    assert res.alignment_bytes == 16
    assert res.persistent_buffers_bytes == 0
    assert res.scratch_buffers_estimate_bytes == 0

    assert [s.live_set_bytes for s in res.operator_steps] == [50, 46, 23]
    assert [s.output_size_bytes for s in res.operator_steps] == [33, 13, 10]
    assert [s.is_peak for s in res.operator_steps] == [True, False, False]

    placements = {
        item.tensor_index: (item.aligned_bytes, item.offset_bytes) for item in res.liveness
    }
    assert placements == {0: (32, 48), 1: (48, 0), 2: (16, 48), 3: (16, 0)}


def test_residual_branch_matches_hand_computed_peak() -> None:
    """Residual/skip branch graph matches data-model.md §3.2 (256 B lower / 336 B planned)."""
    insp = inspect_tflite_bytes(build_residual_branch_bytes())
    res = estimate_tensor_arena(insp)

    assert res.peak_operator_index == 2
    assert res.lower_bound_bytes == 256
    assert res.packed_activation_bytes == 256
    assert res.overhead_bytes == 80
    assert res.planned_bytes == 336

    assert [s.live_set_bytes for s in res.operator_steps] == [128, 192, 256, 192]
    assert [s.output_size_bytes for s in res.operator_steps] == [64, 128, 64, 64]
    assert [s.is_peak for s in res.operator_steps] == [False, False, True, False]

    placements = {
        item.tensor_index: (item.aligned_bytes, item.offset_bytes) for item in res.liveness
    }
    assert placements == {
        0: (64, 0),
        1: (64, 128),
        2: (128, 0),
        3: (64, 192),
        4: (64, 0),
    }


def test_greedy_fragmentation_proof_matches_hand_computed_peak() -> None:
    """Greedy fragmentation topology matches data-model.md §3.3 (144 B lower / 256 B planned)."""
    insp = inspect_tflite_bytes(build_greedy_fragmentation_bytes())
    res = estimate_tensor_arena(insp)

    assert res.peak_operator_index == 0
    assert res.lower_bound_bytes == 144
    assert res.packed_activation_bytes == 192
    assert res.overhead_bytes == 64
    assert res.planned_bytes == 256
    assert res.lower_bound_bytes < res.packed_activation_bytes < res.planned_bytes

    placements = {
        item.tensor_index: (item.aligned_bytes, item.offset_bytes) for item in res.liveness
    }
    assert placements == {0: (80, 0), 1: (64, 80), 2: (48, 144), 3: (80, 0)}


def test_concat_branch_unaligned_matches_hand_computed_peak() -> None:
    """Unaligned concat topology matches data-model.md §3.4 (480 B lower / 560 B planned)."""
    insp = inspect_tflite_bytes(build_concat_branch_unaligned_bytes())
    res = estimate_tensor_arena(insp)

    assert res.peak_operator_index == 2
    assert res.lower_bound_bytes == 480
    assert res.packed_activation_bytes == 496
    assert res.overhead_bytes == 64
    assert res.planned_bytes == 560

    assert [s.live_set_bytes for s in res.operator_steps] == [164, 304, 480]
    assert [s.output_size_bytes for s in res.operator_steps] == [100, 140, 240]
    assert [s.is_peak for s in res.operator_steps] == [False, False, True]
    assert res.operator_steps[2].builtin_code == "CONCATENATION"
    assert res.operator_steps[2].macs == 0
    assert res.operator_steps[2].flops == 0


def test_cnn_excludes_constants_handles_optional_inputs_and_exact_macs_flops() -> None:
    """Constant buffers never enter SRAM liveness; -1 absent biases & MACs/FLOPs are exact."""
    insp = inspect_tflite_bytes(build_cnn_with_options_and_optional_bias_bytes())
    res = estimate_tensor_arena(insp)

    assert {item.tensor_index for item in res.liveness} == {0, 3, 5, 6, 7, 9}
    assert res.lower_bound_bytes <= res.packed_activation_bytes <= res.planned_bytes
    assert res.persistent_buffers_bytes == 0

    conv_s, dw_s, pool_s, reshape_s, fc_s = res.operator_steps
    assert (conv_s.builtin_code, conv_s.macs, conv_s.flops) == ("CONV_2D", 13_824, 27_648)
    assert (dw_s.builtin_code, dw_s.macs, dw_s.flops) == ("DEPTHWISE_CONV_2D", 4_608, 9_216)
    assert (pool_s.builtin_code, pool_s.macs, pool_s.flops) == ("MAX_POOL_2D", 0, 512)
    assert (reshape_s.builtin_code, reshape_s.macs, reshape_s.flops) == ("RESHAPE", 0, 0)
    assert (fc_s.builtin_code, fc_s.macs, fc_s.flops) == ("FULLY_CONNECTED", 512, 1_024)
    assert res.total_macs == 18_944
    assert res.total_flops == 38_400


def test_transpose_conv_batch_matmul_relu_and_custom_macs_flops() -> None:
    """TRANSPOSE_CONV, RELU, BATCH_MATMUL (adj_y), GELU, CUMSUM, and CUSTOM compute accurately."""
    tc_raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="output_shape",
                shape=[4],
                dtype="INT32",
                buffer_bytes=bytes([0] * 16),
            ),
            FlatBufferTensorSpec(
                name="weights",
                shape=[8, 3, 3, 4],
                dtype="FLOAT32",
                buffer_bytes=bytes([0] * (8 * 3 * 3 * 4 * 4)),
            ),
            FlatBufferTensorSpec(name="in_act", shape=[1, 4, 4, 4], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="tc_out", shape=[1, 8, 8, 8], dtype="FLOAT32"),
            FlatBufferTensorSpec(name="relu_out", shape=[1, 8, 8, 8], dtype="FLOAT32"),
        ],
        operators=[
            FlatBufferOperatorSpec(
                opcode_name="TRANSPOSE_CONV",
                inputs=[0, 1, 2],
                outputs=[3],
                builtin_options_type="TransposeConvOptions",
                builtin_options={"padding": "SAME", "stride_w": 2, "stride_h": 2},
            ),
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[3], outputs=[4]),
        ],
        subgraph_inputs=[2],
        subgraph_outputs=[4],
    )
    tc_res = estimate_tensor_arena(inspect_tflite_bytes(tc_raw))
    assert (tc_res.operator_steps[0].macs, tc_res.operator_steps[0].flops) == (4_608, 9_216)
    assert (tc_res.operator_steps[1].macs, tc_res.operator_steps[1].flops) == (0, 512)
    assert {item.tensor_index for item in tc_res.liveness} == {2, 3, 4}

    custom_res = estimate_tensor_arena(inspect_tflite_bytes(build_custom_and_extended_ops_bytes()))
    gelu_s, cumsum_s, bmm_s, c_named_s, c_unnamed_s = custom_res.operator_steps
    assert (gelu_s.builtin_code, gelu_s.macs, gelu_s.flops) == ("GELU", 0, 32)
    assert (cumsum_s.builtin_code, cumsum_s.macs, cumsum_s.flops) == ("CUMSUM", 0, 32)
    assert (bmm_s.builtin_code, bmm_s.macs, bmm_s.flops) == ("BATCH_MATMUL", 128, 256)
    assert (c_named_s.builtin_code, c_named_s.macs, c_named_s.flops) == ("CUSTOM", 0, 0)
    assert (c_unnamed_s.builtin_code, c_unnamed_s.macs, c_unnamed_s.flops) == ("CUSTOM", 0, 0)


def test_persistent_variable_tensors_reported_separately() -> None:
    """Variable tensors are segregated into persistent_buffers_bytes (16-byte aligned)."""
    var_res = estimate_tensor_arena(inspect_tflite_bytes(build_variable_tensor_model_bytes()))
    assert {item.tensor_index for item in var_res.liveness} == {0, 2}
    assert var_res.persistent_buffers_bytes == 128
    assert var_res.scratch_buffers_estimate_bytes == 0

    unaligned_var_raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(name="x", shape=[1, 17], dtype="INT8"),
            FlatBufferTensorSpec(name="state", shape=[1, 17], dtype="INT8", is_variable=True),
            FlatBufferTensorSpec(name="y", shape=[1, 17], dtype="INT8"),
        ],
        operators=[FlatBufferOperatorSpec(opcode_name="ADD", inputs=[0, 1], outputs=[2])],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
    )
    unaligned_var_res = estimate_tensor_arena(inspect_tflite_bytes(unaligned_var_raw))
    assert {item.tensor_index for item in unaligned_var_res.liveness} == {0, 2}
    assert unaligned_var_res.persistent_buffers_bytes == 32
    assert unaligned_var_res.lower_bound_bytes == 34


def test_zero_op_dynamic_shape_and_scalar_edge_cases() -> None:
    """Zero-op pass-through, dynamic (-1), and 0-D scalar graphs remain monotonic and clean."""
    zero_res = estimate_tensor_arena(inspect_tflite_bytes(build_zero_op_passthrough_bytes()))
    assert zero_res.operator_steps == []
    assert zero_res.peak_operator_index is None
    assert zero_res.lower_bound_bytes == 24
    assert zero_res.packed_activation_bytes == 32
    assert zero_res.overhead_bytes == 16
    assert zero_res.planned_bytes == 48

    sd_res = estimate_tensor_arena(
        inspect_tflite_bytes(build_scalar_and_dynamic_shape_model_bytes())
    )
    assert sd_res.has_dynamic_shapes is True
    assert sd_res.lower_bound_bytes == 132
    assert sd_res.packed_activation_bytes == 144
    assert sd_res.overhead_bytes == 48
    assert sd_res.planned_bytes == 192


def test_planner_invariants_across_all_canonical_fixtures() -> None:
    """Every canonical fixture satisfies monotonicity, 16-byte alignment, and non-overlap."""
    builders = [
        build_linear_chain_unaligned_bytes,
        build_residual_branch_bytes,
        build_greedy_fragmentation_bytes,
        build_concat_branch_unaligned_bytes,
        build_cnn_with_options_and_optional_bias_bytes,
        build_custom_and_extended_ops_bytes,
        build_variable_tensor_model_bytes,
        build_scalar_and_dynamic_shape_model_bytes,
        build_zero_op_passthrough_bytes,
    ]
    for builder_fn in builders:
        insp = inspect_tflite_bytes(builder_fn())
        res = estimate_tensor_arena(insp)
        assert res.lower_bound_bytes <= res.packed_activation_bytes <= res.planned_bytes
        assert res.alignment_bytes == ARENA_ALIGNMENT_BYTES
        assert res.per_tensor_overhead_bytes == PER_TENSOR_OVERHEAD_BYTES
        assert res.overhead_bytes == len(insp.primary_subgraph_tensors) * PER_TENSOR_OVERHEAD_BYTES

        for item in res.liveness:
            assert item.aligned_bytes % ARENA_ALIGNMENT_BYTES == 0
            assert item.offset_bytes % ARENA_ALIGNMENT_BYTES == 0
            assert item.first_live_step <= item.last_live_step

        # Verify no two time-overlapping activations share any byte offset range
        for i, left in enumerate(res.liveness):
            left_end = left.offset_bytes + left.aligned_bytes
            for right in res.liveness[i + 1 :]:
                life_overlaps = (
                    left.first_live_step <= right.last_live_step
                    and right.first_live_step <= left.last_live_step
                )
                if life_overlaps:
                    right_end = right.offset_bytes + right.aligned_bytes
                    addr_overlaps = left.offset_bytes < right_end and right.offset_bytes < left_end
                    assert not addr_overlaps
