# Phase 1 Data Model: Static TFLite Parser and Peak Tensor Arena Estimator

**Feature**: `004-profile-tflite-arena` | **Date**: 2026-11-23 | **Spec**: [spec.md](spec.md)

## 1. Domain Entities & Relationships

```text
Input Target:
  ├── Direct .tflite path (e.g. `edgeforge profile model.tflite`)
  └── Run-store variant   (e.g. `run_stage(model_id, "profile", run_id=..., variant=...)`)
        │
        ▼
tflite_flatbuffer.inspect_tflite_flatbuffer(path)  [flatbuffers + _tflite_schema v3, NO TF]
  ├── TfliteModelInspection (file_size_bytes, model_sha256, schema_version, subgraph I/O)
  ├── primary_subgraph_tensors[]   (shape, dtype, quant scale/zp/per_channel, buffer_size, is_variable, byte_size)
  └── primary_subgraph_operators[] (builtin_code, version, custom_op_name, raw/valid inputs, outputs, builtin_options)
        │
        ▼
arena_estimator.estimate_tensor_arena(inspection)  [pure Python + NumPy]
  ├── Tensor classification: constant (Flash) | persistent/variable | transient activation
  ├── Activation liveness intervals: [first_live_step, last_live_step]
  ├── Lower bound ("estimate"): max_t sum(live raw activation bytes at step t)
  ├── Planned estimate ("estimate"): greedy_by_size (16B alignment) + 16B/tensor overhead
  └── Per-operator metrics: output_size_bytes, live_set_bytes, macs, flops, peak_operator_index
        │
        ▼
ProfileOutput (atomic via ArtifactStore / temp+fsync+replace)
  ├── profile.json  ◄── ProfileReport (run-record v1.4.0; target_verdicts=[], classification="UNKNOWN")
  ├── summary.md    ◄── Human-readable report (model/Flash/dual arenas/scratch caveat/op table/tensor table)
  ├── manifest.json ◄── RunStageManifest (stage="profile", run-record v1.4.0; when run-backed)
  └── error.json    ◄── StructuredError (ONLY on failure; never alongside partial profile.json)
```

---

## 2. Core Data Models

### 2.1 Extended Static FlatBuffer Models (`src/edgeforge_core/tflite_flatbuffer.py`)

| Model | Field | Type | Description & Rules |
|-------|-------|------|---------------------|
| `FlatBufferQuantParams` | `scales` | `list[float]` | Quantization scale factors decoded from `QuantizationParameters.ScaleAsNumpy()` / accessor |
| `FlatBufferQuantParams` | `zero_points` | `list[int]` | Integer zero-points decoded from `QuantizationParameters.ZeroPointAsNumpy()` / accessor |
| `FlatBufferQuantParams` | `quantized_dimension` | `int` | Channel axis (`0` default) |
| `FlatBufferQuantParams` | `per_channel` *(new)* | `bool` | `len(scales) > 1 or len(zero_points) > 1` |
| `FlatBufferTensorInfo` | `index`, `name`, `shape`, `dtype`, `buffer_index`, `buffer_size_bytes`, `quantization` | *(existing)* | Preserved 100% compatible with quantization callers |
| `FlatBufferTensorInfo` | `is_variable` *(new)* | `bool` | Decoded from `Tensor.IsVariable()` (`False` default) |
| `FlatBufferTensorInfo` | `is_constant` *(new)* | `bool` | `buffer_size_bytes > 0` (Flash-resident constant parameter/buffer) |
| `FlatBufferTensorInfo` | `has_dynamic_shape` *(new)* | `bool` | `any(dim <= 0 for dim in shape)` (`True` when dynamic dims present) |
| `FlatBufferTensorInfo` | `element_count` *(new)* | `int` | `1` when `shape == []` (0-D scalar); `prod(max(1, d) for d in shape)` otherwise |
| `FlatBufferTensorInfo` | `byte_size` *(new)* | `int` | `ceil(element_count / 2)` for `INT4`; `element_count * dtype_byte_width(dtype)` otherwise (`>= 0`) |
| `FlatBufferOperatorInfo` | `index`, `opcode_name`, `is_custom`, `input_indices`, `output_indices`, `input_dtypes`, `output_dtypes`, `has_float_tensor` | *(existing)* | `input_indices` keeps only non-negative tensor indices (`>= 0`) for backward compatibility |
| `FlatBufferOperatorInfo` | `builtin_code` *(new)* | `str` | Canonical TFLite opcode name (e.g., `"CONV_2D"`, `"GELU"`, `"CUSTOM"`) |
| `FlatBufferOperatorInfo` | `version` *(new)* | `int` | `max(1, OperatorCode.Version())` |
| `FlatBufferOperatorInfo` | `custom_op_name` *(new)* | `str \| None` | Custom operator name when `is_custom` is True, else `None` |
| `FlatBufferOperatorInfo` | `raw_input_indices` *(new)* | `list[int]` | Raw input indices preserving `-1` sentinel for optional absent inputs (e.g., no bias) |
| `FlatBufferOperatorInfo` | `builtin_options` *(new)* | `dict[str, Any]` | Decoded options from `BuiltinOptions` union (strides, filter sizes, depth multiplier, adjoint flags, etc.) |
| `TfliteModelInspection` | `schema_version`, `subgraph_count`, `inputs`, `outputs`, `tensors`, `operators`, `float_operator_names`, `internal_float_operator_names`, `has_fp16_weights`, `has_quantized_weights` | *(existing)* | Preserved 100% compatible |
| `TfliteModelInspection` | `file_size_bytes` *(new)* | `int` | Exact `.tflite` byte length (`>= 1` on file inspection) |
| `TfliteModelInspection` | `model_sha256` *(new)* | `str` | Lowercase 64-char SHA-256 hex digest of `.tflite` bytes |
| `TfliteModelInspection` | `subgraph_input_indices` *(new)* | `list[int]` | Primary subgraph (`0`) input tensor indices |
| `TfliteModelInspection` | `subgraph_output_indices` *(new)* | `list[int]` | Primary subgraph (`0`) output tensor indices |
| `TfliteModelInspection` | `primary_subgraph_tensors` *(new)* | `list[FlatBufferTensorInfo]` | Tensors belonging strictly to subgraph `0` |
| `TfliteModelInspection` | `primary_subgraph_operators` *(new)* | `list[FlatBufferOperatorInfo]` | Execution-ordered operators belonging strictly to subgraph `0` |
| `TfliteModelInspection` | `total_buffer_bytes` *(new)* | `int` | Sum of `buffer_size_bytes` across all model buffers (`>= 0`) |
| `TfliteModelInspection` | `parameter_count` *(new)* | `int` | Sum of `element_count` across constant parameter tensors (`is_constant == True`) |

### 2.2 Arena Estimator Internal Models (`src/edgeforge_core/arena_estimator.py`)

| Model | Fields | Rules |
|-------|--------|-------|
| `TensorLiveness` | `tensor_index: int`, `name: str`, `raw_bytes: int`, `aligned_bytes: int`, `first_live_step: int`, `last_live_step: int`, `offset_bytes: int` | Only for transient activation tensors (`not is_constant and not is_variable`). `aligned_bytes = ((raw_bytes + 15) // 16) * 16`. `offset_bytes >= 0` and `offset_bytes % 16 == 0`. |
| `OperatorStepEstimate` | `index: int`, `builtin_code: str`, `version: int`, `custom_op_name: str \| None`, `output_size_bytes: int`, `live_set_bytes: int`, `macs: int`, `flops: int`, `is_peak: bool` | `output_size_bytes` sums `byte_size` over valid non-constant outputs of operator `index`. `live_set_bytes` sums `raw_bytes` over all activations live at step `index`. |
| `ArenaEstimateResult` | `lower_bound_bytes: int`, `planned_bytes: int`, `packed_activation_bytes: int`, `per_tensor_overhead_bytes: int`, `overhead_bytes: int`, `alignment_bytes: int`, `persistent_buffers_bytes: int`, `scratch_buffers_estimate_bytes: int`, `peak_operator_index: int \| None`, `total_macs: int`, `total_flops: int`, `has_dynamic_shapes: bool`, `liveness: list[TensorLiveness]`, `operator_steps: list[OperatorStepEstimate]` | Enforces `lower_bound_bytes <= packed_activation_bytes <= planned_bytes`, `alignment_bytes == 16`, `per_tensor_overhead_bytes == 16`, `overhead_bytes == len(primary_subgraph_tensors) * 16`. |

### 2.3 Contract Models (`src/edgeforge_core/provenance.py` & `errors.py` — `run-record` & `core-facade` v1.4.0)

| Model | Key Fields | Contract Rules |
|-------|------------|----------------|
| `TensorQuantizationEntry` | `scale: list[float]`, `zero_point: list[int]`, `per_channel: bool` | `scale` elements finite & `> 0` |
| `ProfileTensorEntry` | `index: int`, `name: str`, `shape: list[int]`, `dtype: str`, `quantization: TensorQuantizationEntry \| None`, `buffer_size_bytes: int`, `is_variable: bool \| None`, `is_constant: bool \| None`, `byte_size: int \| None` | `shape` permits `[]` (0-D scalar) in v1.4.0; `None` optionals omitted on serialization |
| `ProfileOperatorEntry` | `index: int`, `builtin_code: str`, `version: int`, `custom_op_name: str \| None`, `classification: Literal["OPTIMIZED", "REFERENCE", "UNSUPPORTED", "UNKNOWN"]`, `remediation_hint: str \| None`, `output_size_bytes: int`, `live_set_bytes: int`, `macs: int`, `flops: int \| None`, `is_peak: bool \| None` | Out-of-scope profiler sets `classification = "UNKNOWN"`, `remediation_hint = None` |
| `ArenaLowerBoundEstimate` | `label: Literal["estimate"]`, `method: Literal["max_live_activation_sum"]`, `bytes: int` | Always `"estimate"` |
| `ArenaPlannedEstimate` | `label: Literal["estimate"]`, `method: Literal["greedy_by_size"]`, `alignment_bytes: Literal[16]`, `bytes: int`, `packed_activation_bytes: int \| None`, `per_tensor_overhead_bytes: int \| None`, `overhead_bytes: int \| None` | Always `"estimate"`, `alignment_bytes == 16`, `bytes >= lower_bound.bytes` |
| `ArenaEstimatesSection` | `lower_bound`, `planned_estimate`, `scratch_and_interpreter_captured: Literal[False]`, `persistent_buffers_bytes: int \| None`, `scratch_buffers_estimate_bytes: int \| None`, `persistent_and_scratch_note: str \| None` | Enforces `lower_bound.bytes <= planned_estimate.bytes` |
| `FlashEstimateSection` | `label: Literal["estimate"]`, `bytes: int`, `folded_into_arena: Literal[False]` | Strictly separated from tensor arena |
| `ProfileReport` | `schema_version: "1.4.0"`, `model_id`, `run_id`, `variant`, `model_sha256`, `analysis_mode: "static_analysis_only"`, `estimate_disclaimer`, `tflm_ops_list_version: "not_evaluated"`, `model_file_size_bytes`, `parameter_count`, `total_buffer_bytes`, `subgraph_inputs`, `subgraph_outputs`, `peak_operator_index`, `total_macs`, `total_flops`, `operators`, `tensors`, `arena_estimates`, `flash_estimate`, `target_verdicts: []` | Validates against `contracts/run-record/schemas/profile.schema.json` v1.4.0 |
| `ProfileCliData` / `ProfileCliEnvelope` | `schema_version: "1.4.0"`, `command: "profile"`, `ok: bool`, `data: {profile_path_rel, profile, manifest?} \| None`, `error: StructuredError \| None` | Validates against `contracts/core-facade/schemas/cli-profile.schema.json` v1.4.0 |

---

## 3. Worked Synthetic Graph Verification Reference

Every hand-computed calculation uses the exact rules implemented in `arena_estimator.py`:
- Aligned size: `aligned(b) = ((b + 15) // 16) * 16`
- Sort key: `(-aligned_bytes, -lifetime_span, first_live_step, tensor_index)`
- Per-tensor metadata overhead: `16 B * len(primary_subgraph_tensors)` (representing aligned `TfLiteEvalTensor` metadata entries)

### 3.1 Linear Chain (Unaligned Sizes)

- Tensors (all `is_constant=False`, `is_variable=False`): `T0(17 B)`, `T1(33 B)`, `T2(13 B)`, `T3(10 B)`; Subgraph inputs `[0]`, outputs `[3]`
- Operators: `Op0: RELU(T0)->T1`, `Op1: RELU(T1)->T2`, `Op2: RELU(T2)->T3`

| Step `t` | Op | Live Tensors | Live-Set Bytes | Output Bytes |
|----------|----|--------------|----------------|--------------|
| `0` | `RELU` | `T0(17), T1(33)` | **`50`** *(Peak)* | `33` |
| `1` | `RELU` | `T1(33), T2(13)` | `46` | `13` |
| `2` | `RELU` | `T2(13), T3(10)` | `23` | `10` |

- **Packing trace**: `T1[0,1](48B)->[0,48)`, `T0[0,0](32B)->[48,80)`, `T2[1,2](16B)->[48,64)`, `T3[2,2](16B)->[0,16)`.
- **Expected Results**: `peak_operator_index = 0`, `lower_bound = 50 B`, `packed_activation_bytes = 80 B`, `overhead_bytes = 64 B` (`4 * 16`), `planned_estimate = 144 B`.

### 3.2 Residual / Skip Branch

- Tensors: `T0(64 B)`, `T1(64 B)`, `T2(128 B)`, `T3(64 B)`, `T4(64 B)`; Subgraph inputs `[0]`, outputs `[4]`
- Operators: `Op0: RELU(T0)->T1`, `Op1: RELU(T1)->T2`, `Op2: RELU(T2)->T3`, `Op3: ADD(T1, T3)->T4`

| Step `t` | Op | Live Tensors | Live-Set Bytes | Output Bytes |
|----------|----|--------------|----------------|--------------|
| `0` | `RELU` | `T0(64), T1(64)` | `128` | `64` |
| `1` | `RELU` | `T1(64), T2(128)` | `192` | `128` |
| `2` | `RELU` | `T1(64), T2(128), T3(64)` | **`256`** *(Peak)* | `64` |
| `3` | `ADD` | `T1(64), T3(64), T4(64)` | `192` | `64` |

- **Packing trace**: `T2[1,2](128B)->[0,128)`, `T1[0,3](64B)->[128,192)`, `T3[2,3](64B)->[192,256)`, `T0[0,0](64B)->[0,64)`, `T4[3,3](64B)->[0,64)`.
- **Expected Results**: `peak_operator_index = 2`, `lower_bound = 256 B`, `packed_activation_bytes = 256 B`, `overhead_bytes = 80 B` (`5 * 16`), `planned_estimate = 336 B`.

### 3.3 Greedy Fragmentation Proof (All 16-Byte Aligned)

- Tensors: `T_a(80 B)`, `T_c(64 B)`, `T_d(48 B)`, `T_b(80 B)`; Subgraph inputs `[0]`, outputs `[3]`
- Operators: `Op0: RELU(T_a)->T_c`, `Op1: RELU(T_c)->T_d`, `Op2: RELU(T_d)->T_b`
- Live sets: Step `0` (`{T_a, T_c}` = `144 B`, Peak), Step `1` (`{T_c, T_d}` = `112 B`), Step `2` (`{T_d, T_b}` = `128 B`).
- **Packing trace**: `T_a[0,0](80B)->[0,80)`, `T_b[2,2](80B)->[0,80)`, `T_c[0,1](64B)->[80,144)`, `T_d[1,2](48B)->[144,192)`.
- **Expected Results**: `peak_operator_index = 0`, `lower_bound = 144 B`, `packed_activation_bytes = 192 B` (`+48 B` pure fragmentation), `overhead_bytes = 64 B` (`4 * 16`), `planned_estimate = 256 B`.

### 3.4 Multi-Branch Concatenation (Unaligned Sizes)

- Tensors: `T0(64 B)`, `T1(100 B, aligned 112 B)`, `T2(140 B, aligned 144 B)`, `T3(240 B)`; Subgraph inputs `[0]`, outputs `[3]`
- Operators: `Op0: RELU(T0)->T1`, `Op1: RELU(T0)->T2`, `Op2: CONCATENATION(T1, T2)->T3`

| Step `t` | Op | Live Tensors | Live-Set Bytes | Output Bytes |
|----------|----|--------------|----------------|--------------|
| `0` | `RELU` | `T0(64), T1(100)` | `164` | `100` |
| `1` | `RELU` | `T0(64), T1(100), T2(140)` | `304` | `140` |
| `2` | `CONCATENATION` | `T1(100), T2(140), T3(240)` | **`480`** *(Peak)* | `240` |

- **Packing trace**: `T3[2,2](240B)->[0,240)`, `T2[1,2](144B)->[240,384)`, `T1[0,2](112B)->[384,496)`, `T0[0,1](64B)->[0,64)`.
- **Expected Results**: `peak_operator_index = 2`, `lower_bound = 480 B`, `packed_activation_bytes = 496 B`, `overhead_bytes = 64 B` (`4 * 16`), `planned_estimate = 560 B`.

---

## 4. Stage State Machine & Failure Isolation

```text
[PRE-FLIGHT]
  1. Resolve mode:
     - Direct file path (`edgeforge profile model.tflite`): validate file exists & readable; sanitize stem -> model_id, generate/accept run_id, infer variant from tensor dtypes unless passed.
     - Run-store target (`run_stage(model_id, "profile", run_id=..., variant=...)`): validate SAFE_ID_PATTERN, resolve .tflite artifact from convert/quantize manifest & verify SHA-256.
  2. Compute canonical stage_input_hash over (model_sha256, model_file_size, model_id, variant, core version, flatbuffers version, planner_version="1.0.0").
  3. [Run mode & not --force]: check ArtifactStore stage cache; restore profile.json & summary.md atomically if hit and rewrite run_id if needed.

[EXECUTION — Zero TensorFlow]
  1. Call `inspect_tflite_flatbuffer(tflite_path)` -> TfliteModelInspection (raises ValueError on corrupt/missing TFL3).
  2. Call `estimate_tensor_arena(inspection)` -> ArenaEstimateResult (asserts lower_bound <= planned_bytes).
  3. Build `ProfileReport` (schema_version="1.4.0", analysis_mode="static_analysis_only", tflm_ops_list_version="not_evaluated", target_verdicts=[], operators[].classification="UNKNOWN").
  4. Render human-readable summary & tables.

[ATOMIC COMMIT]
  1. Write `profile.json` and `summary.md` via temp file + fsync + os.replace (into CAS & stage dir for run mode, or requested `--output` / default sidecar `.profile.json` in standalone file mode).
  2. Persist stage cache entry & `manifest.json` (run mode).
  3. Return `ProfileCliEnvelope(ok=True, data=ProfileCliData(...), error=None)`.

[FAILURE ISOLATION]
  On missing file, invalid ID, corrupt FlatBuffer, or schema error:
    ──► Clean temp files; NEVER write partial `profile.json` or `manifest.json`.
    ──► Return `ProfileCliEnvelope(ok=False, data=None, error=StructuredError(stage="profile", ...))` without raw traceback.
```
