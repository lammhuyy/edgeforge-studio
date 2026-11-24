---

description: "Dependency-ordered task list for statically parsing a .tflite file and estimating its peak tensor arena"
---

# Tasks: Static TFLite Parser and Peak Tensor Arena Estimator

**Input**: Design documents from `/specs/004-profile-tflite-arena/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Automated test tasks (contract validation, static FlatBuffer parser tests, hand-computed synthetic linear/residual/concat/fragmentation arena tests, TensorFlow non-importability/non-import proof, report/disclaimer checks, standalone CLI + converted-model integration tests, and AST strict-typing/import-boundary checks) are explicitly included per [spec.md](spec.md) and [plan.md](plan.md).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., `US1`, `US2`, `US3`, `US4`)
- Exact file paths are included in every task description; `packages/core/` paths are relative to the repository root, `../../contracts/` and `../../docs/` are relative to `packages/core/` (i.e., repository root `contracts/` and `docs/`), and `specs/004-profile-tflite-arena/` links refer to this feature's design documents.

## Path Conventions

- **Package root**: `packages/core/`
- **Source code**: `packages/core/src/edgeforge_core/`
- **Tests**: `packages/core/tests/` (`fixtures/`, `contract/`, `unit/`, `integration/`)
- **Cross-component contracts**: `../../contracts/` (repo root `contracts/`)
- **Estimator documentation**: `../../docs/` (repo root `docs/`)

---

## Phase 1: Setup (Prerequisite `1.4.0` Contracts Commit & `flatbuffers` Core Dependency)

**Purpose**: Land the prerequisite strictly additive `1.4.0` schema updates and `lower_bound <= planned_estimate` invariant in `../../contracts/` at the repository root per Root Constitution Principle I (`make contracts-check` gate) and add the `flatbuffers` Python runtime to `packages/core` before implementation begins.

- [X] T001 Update `run-record` from `1.3.0` to `1.4.0` in `../../contracts/run-record/schemas/profile.schema.json` and `../../contracts/run-record/CONTRACT.md` (relaxing `target_verdicts.minItems` `1->0`, `operators.minItems` `1->0`, `tensor_entry.shape.minItems` `1->0`; adding `"int8_full_floatio"` and `"unknown"` to `variant.enum`; adding strictly optional `subgraph_inputs`, `subgraph_outputs`, `peak_operator_index`, `total_macs`, `total_flops`, `persistent_buffers_bytes`, `scratch_buffers_estimate_bytes`, `persistent_and_scratch_note`, `packed_activation_bytes`, `per_tensor_overhead_bytes`, `overhead_bytes`, `operator_entry.flops`, `operator_entry.is_peak`, `tensor_entry.is_variable`, `tensor_entry.is_constant`, `tensor_entry.byte_size` while keeping every `required` array unchanged), enforce `arena_estimates.lower_bound.bytes <= arena_estimates.planned_estimate.bytes` in `../../contracts/tools/validate_contracts.py` with a unit self-test in `../../contracts/tools/test_validator_self.py`, and add `../../contracts/run-record/fixtures/valid/profile--v1.4-static-no-verdicts.json` and `../../contracts/run-record/fixtures/invalid/profile--v1.4-lower-exceeds-planned.json` per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T002 [P] Update `core-facade` from `1.3.0` to `1.4.0` adding strictly optional `manifest` to `data` in `../../contracts/core-facade/schemas/cli-profile.schema.json` (keeping `required: ["profile_path_rel", "profile"]` unchanged), documenting optional `variant: str | None = None` and `model_path: Path | None = None` on `run_stage(...)` in `../../contracts/core-facade/CONTRACT.md`, adding fixtures `../../contracts/core-facade/fixtures/valid/cli-profile--ok-v1.4-with-manifest.json` and `../../contracts/core-facade/fixtures/invalid/cli-profile--invalid-empty-profile-path.json`, and running `make contracts-check` at repository root per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T003 [P] Add `flatbuffers>=24.3,<26` runtime dependency and `flatbuffers` / `flatbuffers.*` mypy override (if needed) to `packages/core/pyproject.toml` and pin exact `"flatbuffers": "25.12.19"` in `environments.core.packages` inside `packages/core/toolchain.lock` (keeping zero `tensorflow` or web dependencies in `core`)

---

## Phase 2: Foundational (Vendored TFLite v3 Schema Bindings & Contract Pydantic Models)

**Purpose**: Vendor strictly typed generated TFLite v3 FlatBuffer Python bindings with upstream version provenance and implement shared contract Pydantic models (`provenance.py`, `errors.py`) required by all profiling user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T004 Vendor minimal generated TFLite v3 FlatBuffer Python bindings (`__init__.py`, enums `BuiltinOperator.py`, `TensorType.py`, `BuiltinOptions.py`, `ActivationFunctionType.py`, `Padding.py`, and tables `Model.py`, `SubGraph.py`, `OperatorCode.py`, `Operator.py`, `Tensor.py`, `QuantizationParameters.py`, `Buffer.py`, `Conv2DOptions.py`, `DepthwiseConv2DOptions.py`, `Pool2DOptions.py`, `FullyConnectedOptions.py`, `TransposeConvOptions.py`, `ConcatenationOptions.py`, `ReshapeOptions.py`, `BatchMatMulOptions.py`) with `from __future__ import annotations` and full parameter/return type annotations passing `mypy --strict`, `ruff`, and `test_strict_type_annotations_across_src_and_tests`, accompanied by `packages/core/src/edgeforge_core/_tflite_schema/SCHEMA_VERSION.md` (recording upstream `tensorflow/lite/schema/schema.fbs` `v2.18.0`, schema v3, Apache-2.0 attribution, `flatc 24.3.25` generation provenance, and strict-typing pass) in `packages/core/src/edgeforge_core/_tflite_schema/`
- [X] T005 [P] Implement `TensorQuantizationEntry` (`TensorQuantizationEntry.scale`, `TensorQuantizationEntry.zero_point`, `TensorQuantizationEntry.per_channel`), `ProfileTensorEntry` (`ProfileTensorEntry.index`, `ProfileTensorEntry.name`, `ProfileTensorEntry.shape`, `ProfileTensorEntry.dtype`, `ProfileTensorEntry.quantization`, `ProfileTensorEntry.buffer_size_bytes`, `ProfileTensorEntry.is_variable`, `ProfileTensorEntry.is_constant`, `ProfileTensorEntry.byte_size`), `ProfileOperatorEntry` (`ProfileOperatorEntry.index`, `ProfileOperatorEntry.builtin_code`, `ProfileOperatorEntry.version`, `ProfileOperatorEntry.custom_op_name`, `ProfileOperatorEntry.classification`, `ProfileOperatorEntry.remediation_hint`, `ProfileOperatorEntry.output_size_bytes`, `ProfileOperatorEntry.live_set_bytes`, `ProfileOperatorEntry.macs`, `ProfileOperatorEntry.flops`, `ProfileOperatorEntry.is_peak`), `ArenaLowerBoundEstimate` (`ArenaLowerBoundEstimate.label`, `ArenaLowerBoundEstimate.method`, `ArenaLowerBoundEstimate.bytes`), `ArenaPlannedEstimate` (`ArenaPlannedEstimate.label`, `ArenaPlannedEstimate.method`, `ArenaPlannedEstimate.alignment_bytes`, `ArenaPlannedEstimate.bytes`, `ArenaPlannedEstimate.packed_activation_bytes`, `ArenaPlannedEstimate.per_tensor_overhead_bytes`, `ArenaPlannedEstimate.overhead_bytes`), `ArenaEstimatesSection` (`ArenaEstimatesSection.lower_bound`, `ArenaEstimatesSection.planned_estimate`, `ArenaEstimatesSection.scratch_and_interpreter_captured`, `ArenaEstimatesSection.persistent_buffers_bytes`, `ArenaEstimatesSection.scratch_buffers_estimate_bytes`, `ArenaEstimatesSection.persistent_and_scratch_note`), `FlashEstimateSection` (`FlashEstimateSection.label`, `FlashEstimateSection.bytes`, `FlashEstimateSection.folded_into_arena`), and `ProfileReport` (`ProfileReport.schema_version`, `ProfileReport.model_id`, `ProfileReport.run_id`, `ProfileReport.variant`, `ProfileReport.model_sha256`, `ProfileReport.analysis_mode`, `ProfileReport.estimate_disclaimer`, `ProfileReport.tflm_ops_list_version`, `ProfileReport.model_file_size_bytes`, `ProfileReport.parameter_count`, `ProfileReport.total_buffer_bytes`, `ProfileReport.subgraph_inputs`, `ProfileReport.subgraph_outputs`, `ProfileReport.peak_operator_index`, `ProfileReport.total_macs`, `ProfileReport.total_flops`, `ProfileReport.operators`, `ProfileReport.tensors`, `ProfileReport.arena_estimates`, `ProfileReport.flash_estimate`, `ProfileReport.target_verdicts`) omitting `None` optionals on serialization in `packages/core/src/edgeforge_core/provenance.py` per [data-model.md](data-model.md)
- [X] T006 [P] Implement `ProfileCliData` (`ProfileCliData.profile_path_rel`, `ProfileCliData.profile`, `ProfileCliData.manifest`) and `ProfileCliEnvelope` (`ProfileCliEnvelope.schema_version`, `ProfileCliEnvelope.command`, `ProfileCliEnvelope.ok`, `ProfileCliEnvelope.data`, `ProfileCliEnvelope.error`) omitting `None` optionals on serialization in `packages/core/src/edgeforge_core/errors.py` per [data-model.md](data-model.md)

**Checkpoint**: Vendored TFLite schema bindings and `1.4.0` Pydantic contract models are ready; user story work can now proceed.

---

## Phase 3: User Story 1 - Statically Parse a `.tflite` Model Without TensorFlow and Inspect Structure & Flash Size (Priority: P1) 🎯 MVP

**Goal**: Extend the existing minimal FlatBuffer parser (`tflite_flatbuffer.py`) in place onto `flatbuffers` + `_tflite_schema` so any `.tflite` model (hand-built fixture or converter-produced binary) is statically decoded into execution-ordered operators (`builtin_code`, `version`, `custom_op_name`, options), tensors (`shape`, `dtype`, quantization `scale`/`zero_point`/`per_channel`, `buffer_size_bytes`, `is_variable`, `byte_size`), subgraph I/O indices, model file size (separate Flash baseline), total buffer bytes, and total parameter count—with zero TensorFlow imports or interpreter execution.

**Independent Test**: Run `pytest tests/unit/test_tflite_flatbuffer.py tests/unit/test_profile_no_tensorflow.py`, confirming all existing quantization checks still pass alongside full extraction of operator versions, extended opcodes (`>= 127`), custom ops, per-channel quantization, variable tensors, parameter counts, subgraph I/O, and synthetic `.tflite` fixture building even when `tensorflow`, `tflite_runtime`, and `ai_edge_litert` are blocked from import.

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T007 [P] [US1] Create `packages/core/tests/unit/test_profile_no_tensorflow.py` verifying that `tensorflow`, `tflite_runtime`, `tf_lite`, and `ai_edge_litert` are unimportable (blocked via a `sys.meta_path` import trap and asserting `importlib.util.find_spec("tensorflow") is None` when absent) and absent from `sys.modules` before and after FlatBuffer inspection, arena estimation, `run_stage("profile")`, and `edgeforge profile` CLI execution
- [X] T008 [P] [US1] Extend `packages/core/tests/unit/test_tflite_flatbuffer.py` to test operator `version` extraction, extended builtin opcodes (`>= 127` such as `GELU` / `CUMSUM`), `CUSTOM` operator `builtin_code` + `custom_op_name`, `BuiltinOptions` decoding (`Conv2DOptions`, `DepthwiseConv2DOptions`, `Pool2DOptions`, `BatchMatMulOptions`), per-channel vs. per-tensor vs. unquantized `per_channel` flags, optional `-1` input sentinels, `is_variable` persistent tensors, 0-D scalar `[]` and dynamic `-1` shapes, `parameter_count`, `total_buffer_bytes`, `file_size_bytes`, `subgraph_input_indices`/`subgraph_output_indices`, and truncated/corrupted FlatBuffer rejection

### Implementation for User Story 1

- [X] T009 [US1] Extend `packages/core/src/edgeforge_core/tflite_flatbuffer.py` in place (do not create a duplicate parser) using `flatbuffers` + `_tflite_schema` for parsing and `build_minimal_tflite_flatbuffer` fixture construction, preserving 100% compatibility with `stages/quantize.py` while implementing `FlatBufferQuantParams` (`FlatBufferQuantParams.scales`, `FlatBufferQuantParams.zero_points`, `FlatBufferQuantParams.quantized_dimension`, `FlatBufferQuantParams.per_channel`), `FlatBufferTensorInfo` (`FlatBufferTensorInfo.index`, `FlatBufferTensorInfo.name`, `FlatBufferTensorInfo.shape`, `FlatBufferTensorInfo.dtype`, `FlatBufferTensorInfo.buffer_index`, `FlatBufferTensorInfo.buffer_size_bytes`, `FlatBufferTensorInfo.quantization`, `FlatBufferTensorInfo.is_variable`, `FlatBufferTensorInfo.is_constant`, `FlatBufferTensorInfo.has_dynamic_shape`, `FlatBufferTensorInfo.element_count`, `FlatBufferTensorInfo.byte_size`), `FlatBufferOperatorInfo` (`FlatBufferOperatorInfo.index`, `FlatBufferOperatorInfo.opcode_name`, `FlatBufferOperatorInfo.is_custom`, `FlatBufferOperatorInfo.input_indices`, `FlatBufferOperatorInfo.output_indices`, `FlatBufferOperatorInfo.input_dtypes`, `FlatBufferOperatorInfo.output_dtypes`, `FlatBufferOperatorInfo.has_float_tensor`, `FlatBufferOperatorInfo.builtin_code`, `FlatBufferOperatorInfo.version`, `FlatBufferOperatorInfo.custom_op_name`, `FlatBufferOperatorInfo.raw_input_indices`, `FlatBufferOperatorInfo.builtin_options`), and `TfliteModelInspection` (`TfliteModelInspection.schema_version`, `TfliteModelInspection.subgraph_count`, `TfliteModelInspection.inputs`, `TfliteModelInspection.outputs`, `TfliteModelInspection.tensors`, `TfliteModelInspection.operators`, `TfliteModelInspection.float_operator_names`, `TfliteModelInspection.internal_float_operator_names`, `TfliteModelInspection.has_fp16_weights`, `TfliteModelInspection.has_quantized_weights`, `TfliteModelInspection.file_size_bytes`, `TfliteModelInspection.model_sha256`, `TfliteModelInspection.subgraph_input_indices`, `TfliteModelInspection.subgraph_output_indices`, `TfliteModelInspection.primary_subgraph_tensors`, `TfliteModelInspection.primary_subgraph_operators`, `TfliteModelInspection.total_buffer_bytes`, `TfliteModelInspection.parameter_count`) per [data-model.md](data-model.md), and wrapping truncated/invalid FlatBuffers in `ValueError`
- [X] T010 [P] [US1] Create synthetic `.tflite` fixture builder module `packages/core/tests/fixtures/tflite_graphs.py` constructing valid `.tflite` files via `build_minimal_tflite_flatbuffer` for canonical topologies (unaligned linear chain, residual/skip branch, greedy fragmentation proof, unaligned multi-branch concatenation, CONV_2D + DEPTHWISE_CONV_2D + FULLY_CONNECTED + POOL_2D CNN with bias/no-bias `-1` inputs, `CUSTOM` op, extended opcode `>= 127`, variable tensor, 0-D scalar, dynamic `-1` dim, and zero-op pass-through)

**Checkpoint**: User Story 1 passes static FlatBuffer parsing tests, quantization compatibility checks, and TensorFlow non-importability checks independently.

---

## Phase 4: User Story 2 - Estimate Peak Tensor Arena with Dual Labeled Estimates, 16-Byte Alignment, and Per-Operator Breakdown (Priority: P1)

**Goal**: Implement the pure-Python activation liveness analyzer, theoretical `lower_bound` (`max_live_activation_sum`), greedy-by-size 16-byte-aligned `planned_estimate` with documented 16-byte/tensor `TfLiteEvalTensor` metadata overhead, separate persistent/variable buffer accounting, and analytical per-operator MACs/FLOPs + peak operator identification—strictly satisfying `lower_bound <= packed_activation_bytes <= planned_estimate` across all graphs.

**Independent Test**: Run `pytest tests/unit/test_arena_estimator.py` and verify 0-byte exact matches against all hand-computed synthetic graphs in [data-model.md](data-model.md) (unaligned linear chain `50 B` / `144 B`, residual branch `256 B` / `336 B`, greedy fragmentation `144 B` / `256 B`, unaligned concatenation `480 B` / `560 B`), strict `lower_bound <= planned_estimate`, 16-byte size/offset alignment, Flash-vs-SRAM and persistent-buffer separation, and exact MACs/FLOPs per operator.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T011 [P] [US2] Write comprehensive unit tests in `packages/core/tests/unit/test_arena_estimator.py` asserting exact 0-byte matches against the hand-computed expected peaks and peak operator indices in [data-model.md](data-model.md) §3 for linear chain, residual branch, greedy fragmentation, and multi-branch concatenation graphs, 16-byte alignment on every tensor offset and aligned size (`% 16 == 0`), `lower_bound_bytes <= packed_activation_bytes <= planned_bytes`, exclusion of constant parameter tensors (`buffer_size_bytes > 0`) from activation liveness, separate `persistent_buffers_bytes` for `is_variable=True` tensors, `-1` absent inputs, 0-op / dynamic-shape / 0-D scalar edge cases, and analytical MACs/FLOPs for `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `TRANSPOSE_CONV`, `BATCH_MATMUL`, `MAX_POOL_2D`, `RELU`, `CONCATENATION`, and `CUSTOM`

### Implementation for User Story 2

- [X] T012 [US2] Implement pure-Python static estimator (`estimate_tensor_arena`, `compute_operator_macs_flops`, `PER_TENSOR_OVERHEAD_BYTES = 16`, `ARENA_ALIGNMENT_BYTES = 16`) in `packages/core/src/edgeforge_core/arena_estimator.py`, populating `TensorLiveness` (`TensorLiveness.tensor_index`, `TensorLiveness.name`, `TensorLiveness.raw_bytes`, `TensorLiveness.aligned_bytes`, `TensorLiveness.first_live_step`, `TensorLiveness.last_live_step`, `TensorLiveness.offset_bytes`), `OperatorStepEstimate` (`OperatorStepEstimate.index`, `OperatorStepEstimate.builtin_code`, `OperatorStepEstimate.version`, `OperatorStepEstimate.custom_op_name`, `OperatorStepEstimate.output_size_bytes`, `OperatorStepEstimate.live_set_bytes`, `OperatorStepEstimate.macs`, `OperatorStepEstimate.flops`, `OperatorStepEstimate.is_peak`), and `ArenaEstimateResult` (`ArenaEstimateResult.lower_bound_bytes`, `ArenaEstimateResult.planned_bytes`, `ArenaEstimateResult.packed_activation_bytes`, `ArenaEstimateResult.per_tensor_overhead_bytes`, `ArenaEstimateResult.overhead_bytes`, `ArenaEstimateResult.alignment_bytes`, `ArenaEstimateResult.persistent_buffers_bytes`, `ArenaEstimateResult.scratch_buffers_estimate_bytes`, `ArenaEstimateResult.peak_operator_index`, `ArenaEstimateResult.total_macs`, `ArenaEstimateResult.total_flops`, `ArenaEstimateResult.has_dynamic_shapes`, `ArenaEstimateResult.liveness`, `ArenaEstimateResult.operator_steps`) per [data-model.md](data-model.md) and enforcing `lower_bound_bytes <= planned_bytes`

**Checkpoint**: User Stories 1 AND 2 pass independently with 0-byte verified hand-computed arena peaks and zero TensorFlow dependencies.

---

## Phase 5: User Story 3 - Emit Contract-Valid `profile.json`, Human & `--json` CLI Outputs, and Estimator Documentation (Priority: P1)

**Goal**: Deliver `profile_report.py`, `stages/profile.py`, `facade.py` (`run_stage(..., "profile")`, `get_profile`), and `edgeforge profile <target>` CLI (`model.tflite` standalone or pipeline run variant, human-readable output, `--json`, `--output`, atomic persistence, structured errors with zero partial artifacts) alongside comprehensive estimator documentation in `../../docs/ARENA_ESTIMATOR.md`.

**Independent Test**: Run `pytest tests/contract/test_run_record_contract.py tests/contract/test_core_facade_contract.py tests/unit/test_profile_report.py tests/integration/test_profile_cli.py tests/integration/test_profile_converted_model.py`, confirming `profile.json`, `manifest.json`, and `--json` validate against `run-record` and `core-facade` v1.4.0, every memory value is labeled `"estimate"`, Flash is segregated (`folded_into_arena: false`), CMSIS-NN/interpreter caveats appear, malformed `.tflite` files leave zero partial artifacts, and `docs/ARENA_ESTIMATOR.md` documents all estimator assumptions.

### Tests for User Story 3

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T013 [P] [US3] Extend `packages/core/tests/contract/test_run_record_contract.py` to validate produced `profile.json` and `profile/manifest.json` against `../../contracts/run-record/schemas/profile.schema.json` and `manifest.schema.json` (v1.4.0), asserting `"estimate"` labels, `folded_into_arena is False`, `scratch_and_interpreter_captured is False`, `lower_bound.bytes <= planned_estimate.bytes`, `target_verdicts == []`, and `classification == "UNKNOWN"`
- [X] T014 [P] [US3] Extend `packages/core/tests/contract/test_core_facade_contract.py` to validate `run_stage(..., "profile")`, `get_profile(model_id, run_id, variant)`, and `edgeforge profile <target> --json` (both `ok=True` and `ok=False` structured errors) against `../../contracts/core-facade/schemas/cli-profile.schema.json` (v1.4.0) and `structured-error.schema.json`
- [X] T015 [P] [US3] Write unit tests in `packages/core/tests/unit/test_profile_report.py` verifying `"estimate"` labeling on every Flash and arena row/field, separate Flash & persistent/scratch reporting, CMSIS-NN scratch & interpreter overhead caveats, dynamic-shape disclosure when applicable, peak operator highlighting in the per-operator table, quantization `per_channel` rendering in the tensor table, out-of-scope honesty (`target_verdicts=[]`, `classification="UNKNOWN"`, `tflm_ops_list_version="not_evaluated"`), and completeness of `../../docs/ARENA_ESTIMATOR.md`
- [X] T016 [P] [US3] Write CLI and facade integration tests in `packages/core/tests/integration/test_profile_cli.py` covering standalone `edgeforge profile model.tflite` (default human stdout, `--output` sidecar JSON, `--json` envelope purity with zero stray stdout), pipeline run profiling + `stage_input_hash` cache hit / `--force` recomputation / `rerun_comparison`, and missing or corrupted `.tflite` fail-fast emitting structured errors with zero partial `profile.json` or `manifest.json`
- [X] T017 [P] [US3] Write converted-model integration test in `packages/core/tests/integration/test_profile_converted_model.py` profiling tiny-CNN converted FP32 and quantized INT8 `.tflite` artifacts produced by `convert`/`quantize` (or a valid converted fixture), confirming accurate operator/tensor/per-channel quantization extraction, `lower_bound <= planned_estimate`, and zero TensorFlow imports

### Implementation for User Story 3

- [X] T018 [P] [US3] Implement `ProfileReport` builder (`build_profile_report`, setting honest out-of-scope defaults `target_verdicts=[]`, `tflm_ops_list_version="not_evaluated"`, `operators[].classification="UNKNOWN"`, `remediation_hint=None`, `analysis_mode="static_analysis_only"`, `scratch_and_interpreter_captured=False`, `folded_into_arena=False`) and human-readable summary/table formatter (`format_profile_summary` displaying model/subgraph I/O/parameter summary, separate Flash `"estimate"`, dual arena `"estimate"` rows, persistent/scratch notes + CMSIS-NN/interpreter caveat, per-operator table with peak operator marker, and tensor table) in `packages/core/src/edgeforge_core/profile_report.py`
- [X] T019 [P] [US3] Author `../../docs/ARENA_ESTIMATOR.md` documenting tensor classification (Flash constant vs. persistent/variable vs. transient activation), conservative non-in-place liveness boundaries `[first_live_step, last_live_step]`, lower-bound formula, greedy-by-size packing sort order and tie-breaking, 16-byte size/offset alignment, 16-byte/tensor `TfLiteEvalTensor` metadata overhead assumption, persistent/scratch buffer exclusions (CMSIS-NN kernel scratch and TFLM interpreter overhead), dynamic-shape handling, analytical MACs/FLOPs equations, worked numeric examples, and placeholder section for optional P3 TFLM empirical comparison
- [X] T020 [US3] Implement static profiling stage orchestrator (`run_profile_stage`: supporting both direct `.tflite` file paths and pipeline run-store model/variant resolution with SHA-256 verification, canonical `stage_input_hash` caching + `--force` + `rerun_comparison`, atomic CAS & `--output` persistence via `ArtifactStore`/`atomic_write_json`/`atomic_write_text`, temp cleanup on failure, and `StructuredError(stage="profile", ...)` with zero raw tracebacks) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/stages/profile.py`
- [X] T021 [US3] Wire `stage == "profile"` in `run_stage` (adding backward-compatible `variant: str | None = None` and `model_path: Path | None = None` kwargs) and implement `get_profile(model_id, run_id, variant, *, artifacts_root=...)` (loading and validating persisted `profile.json`, raising structured `stage="profile"` not-found/validation errors when missing or corrupted) in `packages/core/src/edgeforge_core/facade.py`
- [X] T022 [US3] Add `edgeforge profile <target>` Typer command supporting direct `.tflite` path or zoo `model_id`, `--run` / `--run-id`, `--variant`, `--output` / `-o`, `--force`, `--json`, `--zoo-dir`, `--artifacts-dir`, and `--workspace-dir` (emitting formatted human report by default or single `cli-profile` JSON envelope on `stdout` under `--json`, and structured error on `stderr` / JSON on failure) in `packages/core/src/edgeforge_core/cli.py`

**Checkpoint**: All three P1 user stories pass independently; `edgeforge profile model.tflite`, `profile.json`, `core-facade`, and `docs/ARENA_ESTIMATOR.md` are complete and verified.

---

## Phase 6: User Story 4 - Validate Arena Estimates Against Actual TFLite Micro Requirements (Priority: P3 — Cuttable / Lowest Priority)

**Goal**: Provide a standalone, cuttable lowest-priority empirical validation harness measuring real TFLite Micro arena allocation vs. static estimator outputs on at least two small models and honestly reporting actual observed errors (even if exceeding +/-15%) in a raw JSON artifact referenced by `docs/ARENA_ESTIMATOR.md`.

**Independent Test**: Optional manual/non-CI validation (`python3 scripts/validate_arena_tflm.py --output artifacts/tflm_arena_validation.json` when a TFLite Micro runtime/binary is available locally), producing raw JSON comparing static `lower_bound` and `planned_estimate` against actual TFLM arena usage for >=2 small models.

- [X] T023 [US4] Implement optional, cuttable P3 empirical validation script (`packages/core/scripts/validate_arena_tflm.py`, excluded from default CI and core package dependencies) that runs `inspect_tflite_flatbuffer` + `estimate_tensor_arena` alongside a local TFLite Micro arena-size measurement runner on at least two small `.tflite` models, records raw static-vs-TFLM bytes and signed/absolute percentage errors in JSON (honestly reporting error even if outside +/-15%, or exiting gracefully with clear setup instructions when TFLM harness binaries are unavailable), and update `../../docs/ARENA_ESTIMATOR.md` to cite the script and observed/pending JSON provenance

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Lock down AST import boundaries and strict-typing coverage across all new source/test files and execute the full validation suite end-to-end.

- [X] T024 [P] Extend `packages/core/tests/unit/test_import_boundaries.py` to add `arena_estimator.py`, `profile_report.py`, `stages/profile.py`, and all `_tflite_schema/*.py` modules to the TensorFlow/LiteRT/Torch/ONNX-forbidden audit list and verify complete strict type annotations (`from __future__ import annotations`, parameter and return annotations) across all new `src/` and `tests/` files
- [X] T025 Execute all repository and package validation gates per [quickstart.md](quickstart.md) (`make contracts-check` at repository root, `ruff check src tests`, `ruff format --check src tests`, `mypy --strict src tests`, and `pytest -m "not slow and not gpu and not hardware"` in `packages/core`) and verify clean headless CLI smoke output on a synthetic `.tflite` fixture

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Starts immediately. `T001`–`T002` land the prerequisite additive `1.4.0` commit in `../../contracts/` (`make contracts-check` MUST pass before `packages/core` implementation commits). `T003` adds `flatbuffers` in `pyproject.toml` and `toolchain.lock`.
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories (`T004`–`T006`).
- **User Stories (Phases 3–6)**:
  - **US1 (Phase 3, P1 — MVP Parser)**: Depends on Phase 2 (`T004`–`T006`). Delivers `tflite_flatbuffer.py` refactored onto `flatbuffers` + `_tflite_schema`, synthetic `.tflite` fixture builder (`tflite_graphs.py`), and `test_profile_no_tensorflow.py`.
  - **US2 (Phase 4, P1 — Arena Estimator)**: Depends on Phase 3 (`T009`, `T010`). Delivers `arena_estimator.py` and verified hand-computed synthetic topology tests.
  - **US3 (Phase 5, P1 — Outputs, CLI, Facade & Docs)**: Depends on Phase 4 (`T012`). Delivers `profile_report.py`, `docs/ARENA_ESTIMATOR.md`, `stages/profile.py`, `facade.py`, `cli.py`, and full contract + integration tests.
  - **US4 (Phase 6, P3 — Cuttable TFLM Validation)**: Depends on Phase 4 (`T012`). Lowest priority and explicitly cuttable without blocking any P1 deliverable (`T023`).
- **Polish (Phase 7)**: Depends on Phases 3–5 completion (`T024`–`T025`).

### Within Each User Story

- Tests (`T007`–`T008`, `T011`, `T013`–`T017`) MUST be written first and observed failing before implementing production modules.
- Parser extension (`T009`) precedes estimator (`T012`), which precedes report/stage orchestration (`T018`, `T020`), which precedes `facade.py` (`T021`) and `cli.py` (`T022`).
- `profile_report.py` (`T018`) and `../../docs/ARENA_ESTIMATOR.md` (`T019`) can execute in parallel before/alongside `stages/profile.py` (`T020`).

---

## Parallel Examples

### Parallel Example: Phase 1 Prerequisite Contracts & Setup

```bash
# Author both additive 1.4.0 contract updates and core dependency pin in parallel:
Task: "T001 Update run-record 1.3.0 -> 1.4.0 & validate_contracts.py in ../../contracts/run-record/ and ../../contracts/tools/"
Task: "T002 [P] Update core-facade 1.3.0 -> 1.4.0 in ../../contracts/core-facade/"
Task: "T003 [P] Add flatbuffers dependency and pin in packages/core/pyproject.toml and toolchain.lock"
```

### Parallel Example: Phase 2 Foundational Contracts & Schema Bindings

```bash
# Vendor typed TFLite schema bindings alongside contract Pydantic models:
Task: "T004 Vendor strictly typed TFLite v3 schema bindings & SCHEMA_VERSION.md in packages/core/src/edgeforge_core/_tflite_schema/"
Task: "T005 [P] Add ProfileReport models in packages/core/src/edgeforge_core/provenance.py"
Task: "T006 [P] Add ProfileCliData & ProfileCliEnvelope in packages/core/src/edgeforge_core/errors.py"
```

### Parallel Example: Phase 5 (`US3`) Tests & Independent Deliverables

```bash
# Author all US3 contract, unit, and integration tests in parallel first:
Task: "T013 [P] [US3] Extend contract tests in packages/core/tests/contract/test_run_record_contract.py"
Task: "T014 [P] [US3] Extend contract tests in packages/core/tests/contract/test_core_facade_contract.py"
Task: "T015 [P] [US3] Write report & doc checks in packages/core/tests/unit/test_profile_report.py"
Task: "T016 [P] [US3] Write CLI & resumability integration tests in packages/core/tests/integration/test_profile_cli.py"
Task: "T017 [P] [US3] Write converted-model profile tests in packages/core/tests/integration/test_profile_converted_model.py"

# Build report renderer & estimator documentation in parallel:
Task: "T018 [P] [US3] Implement profile_report.py in packages/core/src/edgeforge_core/profile_report.py"
Task: "T019 [P] [US3] Author estimator assumptions doc in ../../docs/ARENA_ESTIMATOR.md"
```

---

## Implementation Strategy

### MVP First (Phase 1–3: Static Parser Without TensorFlow, then Phase 4–5: Complete P1 Profiler)

1. Complete **Phase 1** (`T001`–`T003`): land the dedicated repo-root additive `1.4.0` `contracts/` commit (`make contracts-check` passing) and add `flatbuffers` to `core`.
2. Complete **Phase 2** (`T004`–`T006`): vendor strictly typed `_tflite_schema/` bindings with `SCHEMA_VERSION.md` and add `ProfileReport` / `ProfileCliEnvelope` Pydantic models.
3. Complete **Phase 3 (`US1`)** (`T007`–`T010`): extend `tflite_flatbuffer.py` in place, build synthetic `.tflite` graph fixtures, and prove TensorFlow is never importable or imported (**Parser MVP**).
4. Complete **Phase 4 (`US2`)** (`T011`–`T012`): deliver `arena_estimator.py` and verify 0-byte match against hand-computed linear, residual, fragmentation, and concat fixtures.
5. Complete **Phase 5 (`US3`)** (`T013`–`T022`) and **Phase 7** (`T024`–`T025`): ship `edgeforge profile`, `core-facade`, `profile.json`, `docs/ARENA_ESTIMATOR.md`, AST boundaries, and passing CI gates.

### Incremental / Cuttable Delivery (`US4`)

- Phase 6 (`US4`: `T023`) delivers the optional empirical TFLite Micro arena comparison script (`validate_arena_tflm.py`) and can be deferred or cut cleanly if TFLM build/harness time is constrained without affecting any P1 deliverable.

---

## Notes

- All `[P]` tasks operate on disjoint files with zero unfulfilled dependencies.
- Every constrained entity field in [data-model.md](data-model.md) is explicitly cited by `Entity.field` in its implementing task (`T005`, `T006`, `T009`, `T012`).
- Existing quantization callers (`stages/quantize.py`, `tests/unit/test_tflite_flatbuffer.py`) must remain 100% passing after refactoring `tflite_flatbuffer.py` onto `flatbuffers` + `_tflite_schema`.

---

## Phase 8: Convergence

- [X] T026 Emit an explicit unestimated-compute note in `ProfileReport.estimate_disclaimer` (and `format_profile_summary`) whenever any operator has `builtin_code == "CUSTOM"` in `packages/core/src/edgeforge_core/profile_report.py`, and add a unit test in `packages/core/tests/unit/test_profile_report.py` covering `build_custom_and_extended_ops_bytes()` per spec: Edge Cases (CUSTOM operators) (partial)
- [X] T027 Export the vendored TFLite schema version identifier in `packages/core/src/edgeforge_core/_tflite_schema/__init__.py`, record `"tflite_schema"` in `tool_versions` inside `packages/core/src/edgeforge_core/stages/profile.py` so `profile/manifest.json` captures `flatbuffers` + schema + `core` versions, and assert its presence in `packages/core/tests/contract/test_run_record_contract.py` per plan: Constitution IV (partial)
- [X] T028 Remove the obsolete Phase 3 `pytest.skip(...)` guards for `edgeforge_core.arena_estimator` and `edgeforge_core.stages.profile` in `packages/core/tests/unit/test_profile_no_tensorflow.py` so missing modules fail CI instead of silently skipping per FR-001 (partial)
- [X] T029 Add a 2-subgraph `.tflite` test fixture and unit tests in `packages/core/tests/unit/test_tflite_flatbuffer.py` and `packages/core/tests/unit/test_profile_report.py` verifying primary subgraph (`0`) profiling, model-wide buffer/parameter totals, and `MULTI_SUBGRAPH_DISCLAIMER_NOTE` disclosure per spec: Edge Cases (Multi-subgraph models) (partial)
