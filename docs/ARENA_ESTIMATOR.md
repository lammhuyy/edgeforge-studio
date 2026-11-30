# Static TFLite Arena & Compute Estimator (`edgeforge profile`)

**Status**: Active Specification (`run-record` v1.4.0)  
**Modules**: `edgeforge_core.tflite_flatbuffer`, `edgeforge_core.arena_estimator`, `edgeforge_core.profile_report`

EdgeForge Studio establishes MCU memory suitability through **pure static analysis** of `.tflite` FlatBuffer binaries—**without importing TensorFlow or running a live TFLite Micro interpreter**. This document records the exact mathematical rules, heuristics, alignment/overhead assumptions, exclusions, and worked verification examples behind every number emitted by `edgeforge profile`.

---

## 1. Static Parsing & Zero-TensorFlow Guarantee

- `.tflite` files are decoded directly using the `flatbuffers` Python runtime over vendored v3 schema bindings (`packages/core/src/edgeforge_core/_tflite_schema/`, pinned to upstream TensorFlow `v2.18.0` `tensorflow/lite/schema/schema.fbs`, schema v3 `"TFL3"`, Apache License 2.0).
- The shared quantization reader in `packages/core/src/edgeforge_core/tflite_flatbuffer.py` is extended in place—never duplicated—to extract:
  - Execution-ordered operators (`builtin_code`, extended opcodes `>= 127`, `version >= 1`, `custom_op_name`, `-1` optional input sentinels, and `BuiltinOptions`).
  - Per-tensor metadata (`shape`, `dtype`, `buffer_size_bytes`, `is_variable`, `is_constant`, `byte_size`, and affine quantization `scale`, `zero_point`, `per_channel`).
  - Primary subgraph (`index == 0`) input/output tensor indices, file Flash size (`model_file_size_bytes`), total buffer bytes (`total_buffer_bytes`), and total `parameter_count`.

---

## 2. Tensor Classification & Byte Sizing

Each tensor in the primary subgraph falls into exactly one of three disjoint roles:

1. **Constant Parameter Tensor (`buffer_size_bytes > 0`)**:
   - Weights, biases, and constant lookup tables backed by a non-empty FlatBuffer `Buffer`.
   - Resides in Flash/ROM, counts toward `parameter_count` and `total_buffer_bytes`, and **never** enters SRAM activation liveness or the tensor arena.
2. **Persistent / Variable Tensor (`buffer_size_bytes == 0` and `is_variable == True`)**:
   - Stateful RNN/streaming tensors whose contents must survive across invocations.
   - Reported separately in `arena_estimates.persistent_buffers_bytes` (each rounded up to 16-byte alignment) and excluded from transient activation recycling.
3. **Transient Activation Tensor (`buffer_size_bytes == 0` and `is_variable == False`, referenced by subgraph I/O or an operator)**:
   - Dynamically reused in the SRAM tensor arena across execution steps.

### Element Count & Edge Cases
- **`0-D` scalar (`shape == []`)**: treated as `1` element (`dtype_byte_width` bytes), not `0` bytes.
- **Dynamic dimensions (`dim <= 0`, such as `-1`)**: clamped to `1` per unknown dimension for deterministic static estimation, flagging `has_dynamic_shapes = True` and appending a dynamic-shape disclosure to `estimate_disclaimer`.
- **`INT4` sub-byte packing**: `byte_size = ceil(element_count / 2)`. All other fixed-width dtypes use `element_count * dtype_byte_width(dtype)`.

---

## 3. Activation Liveness Semantics (`[first_live_step, last_live_step]`)

Liveness uses **conservative, non-in-place inclusive intervals** over execution steps `0 .. N - 1`:

- Every subgraph input tensor enters life at step `0` (`first_live_step = 0`).
- For every operator step `t`, every valid (`index >= 0`) non-constant, non-variable input tensor and output tensor is live at step `t` (`first_live_step <= t <= last_live_step`). Optional absent inputs encoded as `-1` are skipped safely.
- Every subgraph output tensor remains live through the final operator step (`last_live_step = N - 1`, with `first_live_step = 0` if never produced by an operator).
- For **zero-operator pass-through models** (`N == 0`), referenced subgraph I/O activations have liveness `[0, 0]`.
- In-place aliasing between an operator's input and output is deliberately **not assumed**, because kernel in-place support depends on target backend and alignment constraints.

---

## 4. Dual Labeled Arena Estimates & Monotonicity Invariant

Every Flash and SRAM figure carries `"label": "estimate"`.

### 4.1 Lower Bound (`lower_bound`, `method = "max_live_activation_sum"`)

```text
live_set_bytes(t) = sum(raw_bytes(k) for k live at step t)
lower_bound.bytes = max_{t in 0..N-1} live_set_bytes(t)
```

For zero-operator graphs (`N == 0`), `lower_bound.bytes = sum(raw_bytes(k) for live activations)`.
The earliest operator step achieving `live_set_bytes(t) == lower_bound.bytes` is marked as `peak_operator_index` (`is_peak = True`).

### 4.2 Planned Estimate (`planned_estimate`, `method = "greedy_by_size"`, `alignment_bytes = 16`)

Our pure-Python memory planner emulates TFLite Micro's `GreedyMemoryPlanner` rules:

1. **16-Byte Size Alignment**:
   Each transient activation tensor size is rounded up to a 16-byte multiple:
   ```text
   aligned_bytes(k) = ((raw_bytes(k) + 15) // 16) * 16   # (0 when raw_bytes == 0)
   ```
2. **Deterministic Greedy Sort & Tie-Breaking**:
   Activations are sorted by:
   ```text
   (-aligned_bytes, -(last_live_step - first_live_step), first_live_step, tensor_index)
   ```
   Largest buffers are placed first, breaking ties by longer lifetime span, then earlier birth step, then lower tensor index.
3. **16-Byte Aligned Offset Placement**:
   Each tensor `k` is placed at the lowest non-negative 16-byte-aligned byte offset `offset >= 0` whose range `[offset, offset + aligned_bytes(k))` does not overlap `[p_offset, p_offset + aligned_bytes(p))` for any previously placed tensor `p` with intersecting lifetime (`p.first_live_step <= k.last_live_step and k.first_live_step <= p.last_live_step`).
   ```text
   packed_activation_bytes = max(p.offset_bytes + p.aligned_bytes for placed p)   # 0 if empty
   ```
4. **Per-Tensor Arena Metadata Overhead Assumption**:
   TFLite Micro stores `TfLiteEvalTensor` / runtime evaluation tensor metadata structures inside the tail of the arena alongside activation buffers. The estimator charges an explicit fixed **per-tensor overhead** of:
   ```text
   PER_TENSOR_OVERHEAD_BYTES = 16
   overhead_bytes = len(primary_subgraph_tensors) * 16
   planned_estimate.bytes = packed_activation_bytes + overhead_bytes
   ```
   All three components (`packed_activation_bytes`, `per_tensor_overhead_bytes`, and `overhead_bytes`) are emitted explicitly in `profile.json`.

### 4.3 Strict Monotonicity Guarantee
Because `raw_bytes(k) <= aligned_bytes(k)`, every tensor placed without address overlap across concurrent lifetimes forces `packed_activation_bytes >= max_t sum_{k live at t} aligned_bytes(k) >= lower_bound.bytes`, and `overhead_bytes >= 0`:

```text
lower_bound.bytes <= packed_activation_bytes <= planned_estimate.bytes
```

---

## 5. Flash Segregation & Uncaptured Runtime Overheads

- **Flash vs. SRAM Segregation (`flash_estimate.folded_into_arena = false`)**:
  `flash_estimate.bytes == model_file_size_bytes` measures the `.tflite` FlatBuffer footprint on disk/Flash and is **never** added into `lower_bound` or `planned_estimate`.
- **What Is NOT Captured (`scratch_and_interpreter_captured = false`)**:
  1. **Kernel scratch buffers** requested dynamically at `Prepare()` time by optimized backends such as **CMSIS-NN** (for example, `im2col` / quantized matmul scratch buffers).
  2. **TFLite Micro interpreter overhead** (`MicroInterpreter` control structs, node registration state, `MicroAllocator` bookkeeping headers beyond the modeled 16 B/`TfLiteEvalTensor` tail).
  Every report surfaces `persistent_buffers_bytes`, `scratch_buffers_estimate_bytes` (`0` when not statically embedded in the FlatBuffer), and an explicit warning noting these exclusions.

---

## 6. Per-Operator Analytical MACs & FLOPs Equations

Multiply-Accumulate operations (`MACs`) and Floating-Point / Arithmetic Operations (`FLOPs`) are computed purely from static tensor shapes and decoded `BuiltinOptions`:

| Operator Family | MACs Equation | FLOPs Equation |
|---|---|---|
| `CONV_2D` | `N * H_out * W_out * C_out * K_h * K_w * C_in_per_group` (`filter_shape[3]`) | `2 * MACs` |
| `DEPTHWISE_CONV_2D` | `N * H_out * W_out * C_out * K_h * K_w` | `2 * MACs` |
| `TRANSPOSE_CONV` | `N * H_in * W_in * C_in * K_h * K_w * C_out` | `2 * MACs` |
| `FULLY_CONNECTED` | `batch_elems * C_out * C_in` | `2 * MACs` |
| `BATCH_MATMUL` | `batch_elems * M * N * K` (respecting `adj_x`, `adj_y`) | `2 * MACs` |
| `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `L2_POOL_2D` | `0` | `output_elems * filter_h * filter_w` |
| Elementwise / Activations (`ADD`, `MUL`, `RELU`, `GELU`, `SOFTMAX`, `CUMSUM`, etc.) & Reductions (`MEAN`, `SUM`, `REDUCE_*`) | `0` | `output_elems` (or `input_elems` for reductions) |
| Data layout, quantization casts (`CONCATENATION`, `RESHAPE`, `QUANTIZE`, `DEQUANTIZE`), & `CUSTOM` ops | `0` | `0` |

---

## 7. Worked Numeric Verification Examples

### 7.1 Unaligned Linear Chain (`T0=17B -> T1=33B -> T2=13B -> T3=10B`)
- Live sets: Step `0` (`{T0, T1} = 50 B`, Peak), Step `1` (`{T1, T2} = 46 B`), Step `2` (`{T2, T3} = 23 B`).
- Aligned packing: `T1[0,1](48 B)@[0,48)`, `T0[0,0](32 B)@[48,80)`, `T2[1,2](16 B)@[48,64)`, `T3[2,2](16 B)@[0,16)`.
- **Result**: `lower_bound = 50 B`, `packed_activation_bytes = 80 B`, `overhead = 4 * 16 = 64 B`, `planned_estimate = 144 B`.

### 7.2 Residual / Skip Branch (`T0=64B -> T1=64B -> T2=128B -> T3=64B`, `ADD(T1, T3)->T4=64B`)
- Live sets: Step `0` (`128 B`), Step `1` (`192 B`), Step `2` (`{T1, T2, T3} = 256 B`, Peak), Step `3` (`192 B`).
- Aligned packing: `T2@[0,128)`, `T1@[128,192)`, `T3@[192,256)`, `T0@[0,64)`, `T4@[0,64)`.
- **Result**: `lower_bound = 256 B`, `packed_activation_bytes = 256 B`, `overhead = 5 * 16 = 80 B`, `planned_estimate = 336 B`.

### 7.3 Greedy Fragmentation Proof (`T_a=80B -> T_c=64B -> T_d=48B -> T_b=80B`)
- Live sets: Peak Step `0` (`{T_a, T_c} = 144 B`).
- Aligned packing: `T_a@[0,80)`, `T_b@[0,80)`, `T_c@[80,144)`, `T_d@[144,192)`.
- **Result**: `lower_bound = 144 B`, `packed_activation_bytes = 192 B`, `overhead = 64 B`, `planned_estimate = 256 B`.

### 7.4 Unaligned Multi-Branch Concatenation (`T0=64B -> T1=100B, T2=140B -> T3=240B`)
- Live sets: Step `0` (`164 B`), Step `1` (`304 B`), Step `2` (`{T1, T2, T3} = 480 B`, Peak).
- Aligned packing: `T3[2,2](240 B)@[0,240)`, `T2[1,2](144 B)@[240,384)`, `T1[0,2](112 B)@[384,496)`, `T0[0,1](64 B)@[0,64)`.
- **Result**: `lower_bound = 480 B`, `packed_activation_bytes = 496 B`, `overhead = 64 B`, `planned_estimate = 560 B`.

---

## 8. Empirical TFLite Micro Validation (Optional / Cuttable P3)

Empirical calibration against real TFLite Micro arena allocations is intentionally isolated in the optional standalone script [`packages/core/scripts/validate_arena_tflm.py`](../packages/core/scripts/validate_arena_tflm.py) (User Story 4, lowest priority, excluded from default CI and core package dependencies):

```bash
cd packages/core
python3 scripts/validate_arena_tflm.py --output artifacts/tflm_arena_validation.json
# Or point explicitly at a compiled local TFLite Micro arena probe binary:
python3 scripts/validate_arena_tflm.py --tflm-binary /path/to/tflm_arena_probe --output artifacts/tflm_arena_validation.json
```

When executed against local TFLite Micro harnesses for at least two small models (or using its two built-in synthetic `.tflite` models `small_int8_cnn_16x16` and `small_int8_residual_mlp`), the script writes atomic JSON recording:
- `lower_bound_bytes`, `packed_activation_bytes`, `overhead_bytes`, and `planned_estimate_bytes`
- `measured_tflm_arena_bytes` reported by TFLite Micro
- `error_metrics` (`planned_error_bytes`, `planned_signed_error_pct`, `planned_abs_error_pct`, `lower_bound_signed_error_pct`, `lower_bound_abs_error_pct`, `within_15pct_band`)

If an observed error falls outside the `+/-15%` target band, the script and documentation preserve the raw percentage error honestly and explain contributing runtime causes (such as `MicroInterpreter` state, allocator headers, or backend kernel scratch buffers) without tuning away honesty or substituting TensorFlow/LiteRT numbers.

- **Current Environment Status**: `status: "tflm_harness_unavailable"` — neither the `tflite_micro` Python runtime nor a native `tflm_arena_probe` / `tflite_micro_benchmark` binary is installed in this environment, so live TFLM arena measurements remain pending rather than fabricated; running the command above generates the provenance JSON with setup instructions cleanly.
