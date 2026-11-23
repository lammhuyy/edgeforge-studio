# Phase 0 Research: Static TFLite Parser and Peak Tensor Arena Estimator

**Feature**: `004-profile-tflite-arena` | **Date**: 2026-11-23 | **Spec**: [spec.md](spec.md)

## Research Decisions

### 1. Extending `tflite_flatbuffer.py` via `flatbuffers` + Vendored Schema Bindings

- **Decision**: Refactor the existing `src/edgeforge_core/tflite_flatbuffer.py` internals in place to parse `.tflite` binaries and build synthetic `.tflite` fixtures using the official `flatbuffers` Python runtime (`flatbuffers>=24.3,<26`) paired with generated TFLite v3 Python schema bindings vendored privately under `src/edgeforge_core/_tflite_schema/`.
- **Rationale**:
  - Satisfies the user's explicit technical constraint ("Python 3.11, flatbuffers with generated TFLite schema bindings vendored with a version note") while directly honoring FR-001 ("extend the existing minimal parser module that already exists from quantization, do not duplicate it").
  - Preserves 100% backward compatibility with all existing callers (`stages/quantize.py`, `tests/unit/test_tflite_flatbuffer.py`) via the existing symbols `inspect_tflite_bytes`, `inspect_tflite_flatbuffer`, `verify_quantized_tflite`, `primary_offending_float_op`, and `build_minimal_tflite_flatbuffer`.
  - Using generated schema bindings eliminates brittle manual vtable field-index offsets (e.g., decoding `OperatorCode.Version`, `OperatorCode.BuiltinCode`, `Operator.BuiltinOptions`, `Tensor.IsVariable`, and `QuantizationParameters` cleanly via official TFLite schema accessors).
- **Alternatives Considered**:
  - *Creating a separate `tflite_schema_parser.py` alongside `tflite_flatbuffer.py`*: Rejected because FR-001 explicitly forbids duplicating the quantization parser module.
  - *Continuing with raw `struct`-only field-index decoding*: Rejected because decoding `BuiltinOptions` union tables (`Conv2DOptions`, `DepthwiseConv2DOptions`, `Pool2DOptions`, `FullyConnectedOptions`, `TransposeConvOptions`, `ConcatenationOptions`, `BatchMatMulOptions`) for accurate MACs/FLOPs and adhering to the user's `flatbuffers` + vendored schema bindings requirement is far cleaner and less error-prone with generated schema classes.
  - *Reading schemas from `tensorflow.lite.python.schema_py_generated`*: Rejected because importing TensorFlow violates Core Constitution Principle IV and fails in environments where TensorFlow is not installed.

### 2. Vendoring Provenance, License Hygiene & Strict Typing Compliance (`_tflite_schema`)

- **Decision**: Vendor only the minimal TFLite v3 schema modules required for static profiling and synthetic fixture construction under `src/edgeforge_core/_tflite_schema/`, document exact upstream provenance in `src/edgeforge_core/_tflite_schema/SCHEMA_VERSION.md` (upstream file `tensorflow/lite/schema/schema.fbs`, TensorFlow release tag `v2.18.0` matching `tf-convert` in `toolchain.lock`, `flatc` generator version `24.3.25`, Apache-2.0 license notice), and apply strict Python 3.11 typing annotations (`from __future__ import annotations`, complete parameter and return annotations) across every generated module.
- **Rationale**:
  - `tests/unit/test_import_boundaries.py::test_strict_type_annotations_across_src_and_tests` strictly requires every `.py` file under `src/edgeforge_core/` to declare `from __future__ import annotations` and full parameter/return type annotations, and `pyproject.toml` enforces `mypy --strict` and `ruff`.
  - Annotating the vendored schema modules cleanly preserves uniform static-typing discipline without punching exclusions into CI tests or linters.
  - `SCHEMA_VERSION.md` makes schema upgrades auditable and prevents drift against the `tf-convert` TensorFlow `2.18.0` version pinned in `toolchain.lock`.
- **Alternatives Considered**:
  - *Adding path exclusions to `test_import_boundaries.py` and `pyproject.toml` for `_tflite_schema`*: Rejected because weakening strict typing checks risks letting unannotated code slip through and adds unnecessary test special-casing.

### 3. Extended Builtin Opcodes, Operator Versions & `CUSTOM` Ops

- **Decision**: Decode `OperatorCode` using both `DeprecatedBuiltinCode()` and `BuiltinCode()` (`eff_code = ext_code if (dep_code == 127 or ext_code > 0) else (dep_code & 0xFF)`), extract `version = max(1, opcode.Version())` (because TFLite FlatBuffers default omitted `version` to `0` whereas canonical TFLite schema minimum version is `1`), normalize `builtin_code` to canonical `BUILTIN_OPERATOR_NAMES` (falling back to `f"BUILTIN_{eff_code}"` for future opcodes), and set `builtin_code = "CUSTOM"` with `custom_op_name = CustomCode() or ""` whenever `eff_code == 32`.
- **Rationale**:
  - Matches TFLite FlatBuffer schema evolution (`BuiltinOperator` extended past `int8` max `127`, e.g., `CUMSUM = 128`, `GELU = 150`, `CONV_3D = 132`) and satisfies `profile.schema.json` constraints (`version >= 1`, `builtin_code` non-empty string, `custom_op_name: string | null`).
  - Keeping `opcode_name = f"CUSTOM:{custom_op_name}"` internally on `FlatBufferOperatorInfo` preserves backward compatibility with existing quantization diagnostics while exposing clean `builtin_code` and `custom_op_name` fields for `profile.json`.
- **Alternatives Considered**:
  - *Reading only `DeprecatedBuiltinCode()`*: Rejected because opcodes `>= 127` all read as `127` (`PLACEHOLDER_FOR_GREATER_OP_CODES`), misidentifying modern operators.

### 4. Tensor Classification, Byte Sizing, Dynamic Shapes & Liveness Semantics

- **Decision**: Classify primary subgraph (index `0`) tensors into three mutually exclusive roles:
  1. **Constant Parameter Tensor** (`buffer_size_bytes > 0`): stored in Flash; counted toward `parameter_count` (exact element count, or buffer bytes when shape is empty/unknown) and `total_buffer_bytes`; never enters SRAM liveness.
  2. **Persistent / Variable Tensor** (`buffer_size_bytes == 0` and `is_variable == True`): tracked separately in `persistent_buffers_bytes` because TFLM allocates variable tensors persistently across inferences rather than recycling them in transient activation planning.
  3. **Activation Tensor** (`buffer_size_bytes == 0` and `is_variable == False` and referenced as a subgraph I/O or operator input/output): arena-planned with conservative inclusive liveness `[first_live_step, last_live_step]`.
  For element/byte sizing: `shape == []` (0-D scalar) represents `1` element; dynamic dimensions (`d <= 0` in shape) default to `1` for static byte calculation while recording `has_dynamic_shape = True` and emitting a prominent dynamic-shape caveat in `estimate_disclaimer`; `INT4` uses `ceil(element_count / 2)`; all other TFLite dtypes use an explicit fixed bit/byte-width map.
- **Rationale**:
  - Prevents `-1` dynamic dimensions or `0-D` scalars from producing negative or zero arena sizes.
  - Strictly segregates Flash parameters and persistent state from transient activation planning (FR-005).
  - Conservative inclusive liveness (`inputs` and `outputs` of operator `t` are both live at step `t`, plus subgraph inputs starting at `0` and subgraph outputs staying live through `N - 1`) safely avoids underestimating memory without claiming speculative in-place op optimizations that depend on runtime kernel alignment.
- **Alternatives Considered**:
  - *Allowing in-place input/output buffer aliasing on elementwise ops (`RELU`, `ADD`)*: Rejected because whether TFLM/CMSIS-NN executes an op in place is kernel-implementation-dependent; conservative simultaneous liveness prevents optimistic lower-bound under-reporting and is documented transparently in `docs/ARENA_ESTIMATOR.md`.

### 5. Greedy-by-Size Planner, 16-Byte Alignment & Documented Per-Tensor Overhead

- **Decision**: Implement a pure-Python greedy-by-size interval-packing planner emulating TFLite Micro's `GreedyMemoryPlanner`:
  - Align every activation tensor size upward to 16 bytes: `aligned_size = ((raw_bytes + 15) // 16) * 16`.
  - Sort tensors deterministically by `(-aligned_size, -(last_live_step - first_live_step), first_live_step, tensor_index)`.
  - Place each tensor at the lowest 16-byte-aligned non-negative byte offset `[offset, offset + aligned_size)` whose address range does not intersect any already-placed tensor with an overlapping lifetime (`first_a <= last_b and first_b <= last_a`).
  - Record `packed_activation_bytes = max(offset + aligned_size)`.
  - Account transparently for documented per-tensor arena metadata overhead: `PER_TENSOR_OVERHEAD_BYTES = 16` (`overhead_bytes = len(primary_subgraph_tensors) * 16`, modeling aligned `TfLiteEvalTensor` metadata structs stored by TFLM inside the arena tail), yielding `planned_estimate.bytes = packed_activation_bytes + overhead_bytes`.
- **Rationale**:
  - Mirrors TFLM's real greedy-by-size strategy (largest buffers placed first at lowest valid offsets, reducing fragmentation relative to naive first-fit-in-time).
  - Deterministic secondary/tertiary tie-breaking guarantees 100% reproducible outputs across runs.
  - Because `raw_bytes <= aligned_size` and non-overlapping interval packing requires `packed_activation_bytes >= max_t sum_{k live at t} aligned_size(k) >= lower_bound.bytes`, and `overhead_bytes >= 0`, the invariant `lower_bound.bytes <= packed_activation_bytes <= planned_estimate.bytes` holds unconditionally by mathematical construction.
- **Alternatives Considered**:
  - *Zero per-tensor overhead (`overhead_bytes = 0`)*: Rejected because the specification explicitly requires "documented per-tensor overhead assumptions" reflecting that TFLM places per-tensor evaluation structs in the arena alongside activation buffers. Exposing `packed_activation_bytes`, `per_tensor_overhead_bytes`, and `overhead_bytes` separately keeps both contributions auditable.

### 6. Analytical Per-Operator MACs and FLOPs Estimation

- **Decision**: Compute analytical MACs and FLOPs per operator strictly from static tensor shapes and decoded `BuiltinOptions`:
  - `CONV_2D`: `N * H_out * W_out * C_out * K_h * K_w * C_in_per_group` MACs (inferring `C_in_per_group = filter_shape[3]` so grouped convolutions are exact); `FLOPs = 2 * MACs`.
  - `DEPTHWISE_CONV_2D`: `N * H_out * W_out * C_out * K_h * K_w` MACs; `FLOPs = 2 * MACs`.
  - `TRANSPOSE_CONV`: `N * H_in * W_in * C_in * K_h * K_w * C_out` MACs; `FLOPs = 2 * MACs`.
  - `FULLY_CONNECTED`: `batch_elems * C_out * C_in` MACs (handling multi-dim batch shapes via `prod(out_shape[:-1])`); `FLOPs = 2 * MACs`.
  - `BATCH_MATMUL`: `batch_elems * M * N * K` MACs (respecting `adj_x`, `adj_y` options); `FLOPs = 2 * MACs`.
  - `AVERAGE_POOL_2D`, `MAX_POOL_2D`, `L2_POOL_2D`: `0` MACs; `output_elems * filter_h * filter_w` FLOPs (using decoded `Pool2DOptions`).
  - Elementwise arithmetic/activation/reduction (`ADD`, `SUB`, `MUL`, `DIV`, `RELU`, `RELU6`, `LEAKY_RELU`, `LOGISTIC`, `TANH`, `SOFTMAX`, `HARD_SWISH`, `GELU`, `MEAN`, `SUM`, `PRELU`, etc.): `0` MACs; element count FLOPs.
  - Data-movement / quantization metadata / `CUSTOM` ops (`RESHAPE`, `CONCATENATION`, `SPLIT`, `TRANSPOSE`, `PAD`, `QUANTIZE`, `DEQUANTIZE`, `CAST`, `CUSTOM`, etc.): `0` MACs and `0` FLOPs (documented explicitly in `docs/ARENA_ESTIMATOR.md`).
- **Rationale**:
  - Gives embedded engineers accurate compute intensity alongside peak live-set SRAM at every operator step using zero framework execution.
- **Alternatives Considered**:
  - *Approximating `FLOPs = 2 * MACs` only for `CONV_2D`/`FC` and reporting `0` everywhere else*: Considered; adding clean elementwise/pooling FLOPs with explicit `MACs = 0` provides complete per-operator visibility and aligns with `docs/ARENA_ESTIMATOR.md`.

### 7. Enforcing & Proving TensorFlow Non-Importability and Non-Import

- **Decision**: Enforce TensorFlow independence through two complementary automated test layers:
  1. **AST Static Boundary Check (`tests/unit/test_import_boundaries.py`)**: Add `_tflite_schema/*`, `arena_estimator.py`, `profile_report.py`, and `stages/profile.py` alongside `tflite_flatbuffer.py` to the audited module list forbidding `tensorflow`, `tf_lite`, `tflite_runtime`, `ai_edge_litert`, `torch`, `onnx`, and web frameworks.
  2. **Runtime Absence & Import Blocker Test (`tests/unit/test_profile_no_tensorflow.py`)**: Run `inspect_tflite_flatbuffer`, `estimate_tensor_arena`, `run_profile_stage`, and `invoke_cli(["profile", ...])` while (a) asserting `importlib.util.find_spec("tensorflow") is None` (or blocking `tensorflow`, `tf_lite`, `tflite_runtime`, and `ai_edge_litert` via a `sys.meta_path` import blocker raising `ImportError` if any module attempts to import them) AND (b) asserting `"tensorflow"`, `"ai_edge_litert"`, and `"tflite_runtime"` are absent from `sys.modules` before and after profiling.
- **Rationale**:
  - Directly satisfies the user prompt ("Add a test that asserts TensorFlow is not importable or not imported during profiling") regardless of whether a local developer runs pytest inside a venv that happens to have `ai-edge-litert` installed or a clean TensorFlow-free CI environment.
- **Alternatives Considered**:
  - *Checking only `sys.modules` without a `sys.meta_path` blocker*: Rejected because testing with an active import trap proves profiling succeeds even when TensorFlow is actively non-importable, matching a stripped production/CI environment.

### 8. Contract-First Additive Schema Update (`1.3.0 -> 1.4.0`) & Cuttable P3 TFLM Harness

- **Decision**: Land a dedicated prerequisite repo-root `contracts/` commit bumping `run-record` and `core-facade` from `1.3.0` to `1.4.0`:
  - `run-record/schemas/profile.schema.json`: relax `target_verdicts.minItems` (`1 -> 0`), `operators.minItems` (`1 -> 0`), and `tensor_entry.shape.minItems` (`1 -> 0`); add `"int8_full_floatio"` and `"unknown"` to `variant.enum`; add strictly optional fields (`subgraph_inputs`, `subgraph_outputs`, `peak_operator_index`, `total_macs`, `total_flops`, `persistent_buffers_bytes`, `scratch_buffers_estimate_bytes`, `persistent_and_scratch_note`, `packed_activation_bytes`, `per_tensor_overhead_bytes`, `overhead_bytes`, `operator_entry.flops`, `operator_entry.is_peak`, `tensor_entry.is_variable`, `tensor_entry.is_constant`, `tensor_entry.byte_size`). Keep every `required` array unchanged.
  - `contracts/tools/validate_contracts.py`: add semantic check enforcing `arena_estimates.lower_bound.bytes <= arena_estimates.planned_estimate.bytes`.
  - `core-facade/schemas/cli-profile.schema.json`: add strictly optional `manifest` under `data.oneOf[1].properties` (keeping `required: ["profile_path_rel", "profile"]` unchanged) and document `variant`/`model_path` kwargs on `run_stage` in `CONTRACT.md`.
  - Keep User Story 4 (actual TFLite Micro arena comparison on >=2 small models) isolated as an optional standalone validation script (`packages/core/scripts/validate_arena_tflm.py`, gated outside default CI) so it remains trivially cuttable without affecting P1 deliverables.
- **Rationale**:
  - Honors Root Constitution Principle I (**Contract-First Interfaces**), Principle II (zero fabricated `target_verdicts` or TFLM compatibility claims when out of scope), and preserves 100% compatibility with all existing `1.0.0`–`1.3.0` contract fixtures.
- **Alternatives Considered**:
  - *Emitting a dummy `target_verdicts` entry to satisfy `minItems: 1`*: Rejected because fabricating an MCU verdict violates spec FR-012/FR-013 and Root Constitution Principle II (**Honesty & Claim Discipline**).
