---

description: "Dependency-ordered task list for quantizing a converted zoo model into FP16, INT8-dynamic, INT8-full-integer, and optional INT8-full-floatio TFLite variants"
---

# Tasks: Quantize Converted Zoo Model into Precision Variants

**Input**: Design documents from `/specs/002-quantize-zoo-variants/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Automated test tasks (contract, unit, fast tiny-CNN integration with synthetic disjoint calibration set, overlap/leaky-model failure isolation, resumability, and `@pytest.mark.gpu` + `@pytest.mark.slow` real `mobilenetv2_035_96` quantization) are explicitly included per [spec.md](spec.md) and [plan.md](plan.md).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., `US1`, `US2`, `US3`, `US4`)
- Exact file paths are included in every task description; `packages/core/` paths are relative to the repository root and `specs/002-quantize-zoo-variants/` paths refer to this feature's design documents.

## Path Conventions

- **Package root**: `packages/core/`
- **Source code**: `packages/core/src/edgeforge_core/`
- **Tests**: `packages/core/tests/` (`contract/`, `unit/`, `integration/`)
- **Cross-component contracts**: `../../contracts/` (from `packages/core/`, i.e. repo root `contracts/`)

---

## Phase 1: Setup (Prerequisite `1.2.0` Contracts Commit & Core Dependencies)

**Purpose**: Land the prerequisite strictly additive `1.2.0` schema updates in `../../contracts/` at the repository root per Root Constitution Principle I (`make contracts-check` gate) and update `packages/core` dependency pins and curated manifest defaults before implementation begins.

- [X] T001 Update `run-record` from `1.1.0` to `1.2.0` adding per-mode stage enum values (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and optional `variants` array (`file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `float_ops_detected`, `correlation_sanity`) in `../../contracts/run-record/schemas/manifest.schema.json`, `../../contracts/run-record/CONTRACT.md`, `../../contracts/run-record/fixtures/valid/manifest--quantize-int8-full-substage.json`, `../../contracts/run-record/fixtures/valid/manifest--quantize-aggregate.json`, and `../../contracts/run-record/fixtures/invalid/manifest--quantize-nonpositive-compression.json` per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T002 [P] Update `core-facade` from `1.1.0` to `1.2.0` adding `"int8_full_floatio"`, optional per-variant deployability/compression/inspection fields, and optional `manifest` to `../../contracts/core-facade/schemas/cli-quantize.schema.json`, adding `quantize_*` stages to `../../contracts/core-facade/schemas/structured-error.schema.json`, updating `../../contracts/core-facade/CONTRACT.md` (including documenting optional backward-compatible `force: bool = False` and `calibration_count: int | None = None` kwargs on `run_stage`), and adding fixtures in `../../contracts/core-facade/fixtures/valid/cli-quantize--variants-with-deployability.json`, `../../contracts/core-facade/fixtures/valid/structured-error--quantize-leak.json`, and `../../contracts/core-facade/fixtures/invalid/cli-quantize--invalid-compression.json` per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T003 [P] Update `zoo-manifest` from `1.1.0` to `1.2.0` adding `"int8_full_floatio"`, optional `quantization.leak_policy`, and optional `quantization.correlation_min` in `../../contracts/zoo-manifest/schemas/model-manifest.schema.json`, `../../contracts/zoo-manifest/CONTRACT.md`, `../../contracts/zoo-manifest/fixtures/valid/model-manifest--quantize-policy.yaml`, and `../../contracts/zoo-manifest/fixtures/invalid/model-manifest--invalid-leak-policy.yaml`, then verify all contracts via `make contracts-check` from repository root
- [X] T004 [P] Add lightweight `Pillow` imaging dependency to `packages/core/pyproject.toml` and pin its version in `core` environment inside `packages/core/toolchain.lock` (keeping zero web/ML packages in `core`)
- [X] T005 [P] Update `datasets.calibration.count` to `200` (default within `[100, 300]`) and `schema_version` to `"1.2.0"` in `packages/core/zoo/models/mobilenetv2_035_96.yaml`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Extend shared typed schemas (`manifest.py`, `provenance.py`, `errors.py`), the `shell=False` subprocess runner (`stages/runner.py`), and shared pytest fixtures (`tests/conftest.py`) required by all quantization user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T006 [P] Extend `QuantizationSpec` (`QuantizationSpec.default_modes`, `QuantizationSpec.io_type`, `QuantizationSpec.leak_policy`, `QuantizationSpec.correlation_min`) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/manifest.py`
- [X] T007 [P] Extend `StageName` with `QuantizeMode` and `QuantizeStageName` (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`), implement `QuantizedVariantRecord` (`QuantizedVariantRecord.variant`, `QuantizedVariantRecord.tflite_path_rel`, `QuantizedVariantRecord.model_sha256`, `QuantizedVariantRecord.file_size_bytes`, `QuantizedVariantRecord.compression_ratio`, `QuantizedVariantRecord.mcu_deployable`, `QuantizedVariantRecord.mcu_deployable_reason`, `QuantizedVariantRecord.io_type`, `QuantizedVariantRecord.float_ops_detected`, `QuantizedVariantRecord.correlation_sanity`), `QuantizationCheckReport` (`QuantizationCheckReport.schema_version`, `QuantizationCheckReport.mode`, `QuantizationCheckReport.expected_io_dtype`, `QuantizationCheckReport.actual_input_dtypes`, `QuantizationCheckReport.actual_output_dtypes`, `QuantizationCheckReport.io_dtype_valid`, `QuantizationCheckReport.quant_params_valid`, `QuantizationCheckReport.quant_param_violations`, `QuantizationCheckReport.float_ops_detected`, `QuantizationCheckReport.leak_policy`, `QuantizationCheckReport.status`, `QuantizationCheckReport.mcu_deployable`, `QuantizationCheckReport.mcu_deployable_reason`), `CorrelationSanityReport` (`CorrelationSanityReport.schema_version`, `CorrelationSanityReport.mode`, `CorrelationSanityReport.disclaimer`, `CorrelationSanityReport.seed`, `CorrelationSanityReport.sample_count`, `CorrelationSanityReport.metric`, `CorrelationSanityReport.correlation`, `CorrelationSanityReport.threshold_min`, `CorrelationSanityReport.all_finite`, `CorrelationSanityReport.non_degenerate`, `CorrelationSanityReport.passed`), and optional `RunStageManifest.variants` (with `RunStageManifest.schema_version` default `"1.2.0"` and `RunStageManifest.stage`) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/provenance.py`
- [X] T008 [P] Extend `ErrorStage` with `quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio` for `StructuredError.stage` (updating `StructuredError.schema_version` default to `"1.2.0"`), implement `QuantizeCliData` (`QuantizeCliData.model_id`, `QuantizeCliData.run_id`, `QuantizeCliData.variants`, `QuantizeCliData.manifest`) and `QuantizeCliEnvelope` (`QuantizeCliEnvelope.schema_version`, `QuantizeCliEnvelope.command`, `QuantizeCliEnvelope.ok`, `QuantizeCliEnvelope.data`, `QuantizeCliEnvelope.error`) per [data-model.md](data-model.md), and add TFLite quantization converter operator-extraction patterns in `packages/core/src/edgeforge_core/errors.py`
- [X] T009 Implement `QuantizeWorkerRequest` (`QuantizeWorkerRequest.schema_version`, `QuantizeWorkerRequest.stage`, `QuantizeWorkerRequest.mode`, `QuantizeWorkerRequest.model_id`, `QuantizeWorkerRequest.run_id`, `QuantizeWorkerRequest.seed`, `QuantizeWorkerRequest.entrypoint`, `QuantizeWorkerRequest.input_shape_nhwc`, `QuantizeWorkerRequest.io_type`, `QuantizeWorkerRequest.leak_policy`, `QuantizeWorkerRequest.input_onnx_path`, `QuantizeWorkerRequest.fp32_tflite_path`, `QuantizeWorkerRequest.calibration_samples_npy_path`, `QuantizeWorkerRequest.sanity_samples_npy_path`, `QuantizeWorkerRequest.output_artifact_path`, `QuantizeWorkerRequest.fp32_outputs_npy_path`, `QuantizeWorkerRequest.variant_outputs_npy_path`, `QuantizeWorkerRequest.log_file_path`) per [data-model.md](data-model.md) and `run_quantize_worker` (`shell=False`, `tf-convert` venv mapping, JSON-lines `stdout` parsing, atomic `stage.log` persistence, temp cleanup on error) per [contracts/subprocess-stage-protocol.md](contracts/subprocess-stage-protocol.md) in `packages/core/src/edgeforge_core/stages/runner.py`
- [X] T010 [P] Extend shared pytest fixtures with deterministic synthetic disjoint calibration (`100` samples) and evaluation (`20` samples) dataset builders, overlapping calibration/evaluation dataset helpers, and leaky-model manifest helpers in `packages/core/tests/conftest.py`

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 - Produce Quantized TFLite Precision Variants with Clear MCU-Deployability Verdicts (Priority: P1) 🎯 MVP

**Goal**: Deliver end-to-end `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full[,int8_full_floatio]` (human and `--json`) and `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` executing in the isolated `tf-convert` subprocess worker, preserving the `fp32` baseline from `convert`, and persisting one `.tflite` artifact per mode with file size, compression ratio vs FP32, and MCU-deployable flag and reason conforming to `run-record` v1.2.0 and `core-facade` v1.2.0.

**Independent Test**: Run `pytest tests/contract/test_run_record_contract.py tests/contract/test_core_facade_contract.py tests/integration/test_quantize_tiny_cnn.py` on the tiny CNN fixture with a 100-image synthetic calibration set (and `pytest -m "gpu or slow" tests/integration/test_mobilenetv2_quantize_gpu.py` on demand for real `mobilenetv2_035_96`), confirming all requested `.tflite` variants, compression ratios, MCU-deployable verdicts, and schema-valid `run-record` / `core-facade` outputs.

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T011 [P] [US1] Extend produced `run-record` contract tests to validate per-mode manifests (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and aggregate `quantize/manifest.json` (`variants[]` with `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, and `"python"` in `tool_versions`) against `../../contracts/run-record/schemas/manifest.schema.json` in `packages/core/tests/contract/test_run_record_contract.py`
- [X] T012 [P] [US1] Extend produced `core-facade` contract tests to validate `run_stage(..., "quantize", modes=...)` and `edgeforge quantize --json` (both `ok=True` with variants and `ok=False` structured errors) against `../../contracts/core-facade/schemas/cli-quantize.schema.json` and `structured-error.schema.json` in `packages/core/tests/contract/test_core_facade_contract.py`
- [X] T013 [P] [US1] Write fast end-to-end tiny-CNN quantization integration test verifying `fp16`, `int8_dynamic`, `int8_full`, and `int8_full_floatio` production after `convert`, untouched `fp32` baseline, compression ratios, MCU-deployability verdicts, and human + `--json` CLI outputs in `packages/core/tests/integration/test_quantize_tiny_cnn.py`
- [X] T014 [P] [US1] Write `@pytest.mark.gpu` and `@pytest.mark.slow` real `mobilenetv2_035_96` end-to-end quantization integration test (`fp16,int8_dynamic,int8_full,int8_full_floatio` with 200 disjoint calibration images in real `tf-convert` venv) in `packages/core/tests/integration/test_mobilenetv2_quantize_gpu.py`

### Implementation for User Story 1

- [X] T015 [P] [US1] Implement isolated `tf-convert` subprocess quantization worker (`fp16` FP16 weight quantization, `int8_dynamic` dynamic-range quantization, `int8_full` per-channel full-integer PTQ with `representative_dataset` and manifest `io_type`, `int8_full_floatio` float-I/O convenience mode, CPU sanity inference emitting FP32 & dequantized variant `.npy` outputs, deterministic fixture mode emitting real TFLite v3 FlatBuffers, and strict `redirect_framework_io` + JSON-lines `stdout`) per [contracts/subprocess-stage-protocol.md](contracts/subprocess-stage-protocol.md) in `packages/core/src/edgeforge_core/workers/tf_quantize_worker.py`
- [X] T016 [US1] Implement quantization stage orchestrator (`run_quantize_stage`: strict upfront `SAFE_ID_PATTERN` `run_id`, `seed >= 0`, and `--modes` validation—defaulting to non-FP32 modes from `manifest.quantization.default_modes` when `--modes` is omitted, deterministically deduplicating duplicate mode entries preserving first-seen order, and rejecting unknown modes or `fp32` with zero side effects; prior `convert` baseline resolution by `--run-id` or chronological latest run; per-mode `tf_quantize_worker` execution; CAS `.tflite` promotion; compression ratio vs FP32 calculation; and atomic per-mode + aggregate `quantize/manifest.json` emission) in `packages/core/src/edgeforge_core/stages/quantize.py`
- [X] T017 [US1] Wire `stage == "quantize"` in `run_stage` (forwarding `modes`, `run_id`, `seed`, `force`, and optional `calibration_count` override) returning `core-facade` v1.2.0 envelopes in `packages/core/src/edgeforge_core/facade.py`
- [X] T018 [US1] Add standalone Typer CLI command `edgeforge quantize <model_id>` (`--modes` defaulting to non-FP32 manifest `default_modes` when omitted, `--seed`, `--force`, `--run-id`, `--calibration-count`, `--json`, `--zoo-dir`, `--artifacts-dir`, `--workspace-dir`) rendering a human-readable summary table (size, compression ratio, MCU-deployable flag & reason) and strict single-JSON `--json` output in `packages/core/src/edgeforge_core/cli.py`

**Checkpoint**: User Story 1 is functional and independently testable (MVP ready).

---

## Phase 4: User Story 2 - Disjoint Calibration Governance and Single-Path Preprocessing (Priority: P1)

**Goal**: Enforce calibration sample count bounds (`[100, 300]`, default `200`, fixed seed), verify calibration vs. evaluation disjointness by content SHA-256 hash, canonical path, and sample ID before any quantization work starts, route all calibration/sanity preprocessing through the single manifest-driven `preprocess` path, honor manifest `io_type`, and verify `golden-vectors` affine INT8 quantization parity.

**Independent Test**: Run `pytest tests/contract/test_zoo_manifest_contract.py tests/contract/test_golden_vectors_contract.py tests/unit/test_calibration.py` plus overlap/out-of-range checks, confirming zero quantization work starts when calibration and evaluation overlap or calibration count is out of `[100, 300]`.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T019 [P] [US2] Extend consumed `zoo-manifest` contract tests to validate `1.2.0` optional `quantization.leak_policy`, `quantization.correlation_min`, and `"int8_full_floatio"` (plus invalid value rejection) against `../../contracts/zoo-manifest/schemas/model-manifest.schema.json` in `packages/core/tests/contract/test_zoo_manifest_contract.py`
- [X] T020 [P] [US2] Extend consumed `golden-vectors` contract tests to validate `quantize_affine_int8` outputs against `../../contracts/golden-vectors/schemas/quantize-vector.schema.json` and `fixtures/valid/quantize-vector--*.json` in `packages/core/tests/contract/test_golden_vectors_contract.py`
- [X] T021 [P] [US2] Write unit tests for calibration count bounds (`< 100` and `> 300` rejected, default `200`), missing/insufficient calibration or evaluation dataset failure, byte-SHA-256 + canonical-path + sample-ID overlap fail-fast (including identical files across distinct directories/splits), deterministic seeded sampling, and single `preprocess_image_array` delegation in `packages/core/tests/unit/test_calibration.py`

### Implementation for User Story 2

- [X] T022 [P] [US2] Implement `CalibrationSampleRecord` (`CalibrationSampleRecord.sample_id`, `CalibrationSampleRecord.path`, `CalibrationSampleRecord.content_sha256`) and `CalibrationProvenance` (`CalibrationProvenance.calibration_path`, `CalibrationProvenance.evaluation_path`, `CalibrationProvenance.requested_count`, `CalibrationProvenance.available_calibration_count`, `CalibrationProvenance.evaluation_checked_count`, `CalibrationProvenance.seed`, `CalibrationProvenance.disjoint_verified`, `CalibrationProvenance.verification_method`, `CalibrationProvenance.calibration_set_sha256`) consuming `DatasetsSpec.calibration` and `DatasetsSpec.evaluation` (`DatasetSplit.path`, `DatasetSplit.split`, `DatasetSplit.count`, `DatasetSplit.seed`) per [data-model.md](data-model.md), including `.npy`/image/`samples.json` loading (with lazy `PIL.Image` import for image files raising `StructuredError(stage="quantize")` if Pillow is absent so `.npy` fixtures run with zero Pillow requirement), strict SHA-256/path/sample-ID disjointness verification, deterministic seeded sampling (`[100, 300]`), and single-path preprocessing via `preprocess_image_array` in `packages/core/src/edgeforge_core/calibration.py`
- [X] T023 [P] [US2] Implement `GoldenQuantizeVector` (`GoldenQuantizeVector.schema_version`, `GoldenQuantizeVector.vector_id`, `GoldenQuantizeVector.description`, `GoldenQuantizeVector.scale`, `GoldenQuantizeVector.zero_point`, `GoldenQuantizeVector.input_float`, `GoldenQuantizeVector.expected_int8`, `GoldenQuantizeVector.rounding_mode`) per [data-model.md](data-model.md) and `quantize_affine_int8` / `dequantize_affine` helpers in `packages/core/src/edgeforge_core/quantize_math.py`
- [X] T024 [US2] Integrate preflight calibration disjointness verification (resolving `effective_calibration_count = calibration_count if calibration_count is not None else manifest.datasets.calibration.count` and enforcing `[100, 300]` whenever `int8_full` or `int8_full_floatio` is requested), manifest `io_type` propagation, and preprocessed calibration `.npy` + `CalibrationProvenance` handoff into `packages/core/src/edgeforge_core/stages/quantize.py` so overlapping sets or out-of-range calibration counts fail fast before any quantization subprocess launches

**Checkpoint**: User Stories 1 AND 2 both pass contract, unit, and calibration-governance checks independently.

---

## Phase 5: User Story 3 - Post-Quantization Verification, TensorFlow-Free Leak Detection, and Sanity Correlation (Priority: P1)

**Goal**: Inspect every produced `.tflite` binary directly in `core` without TensorFlow to verify output/input dtypes, quantization parameters (`scale > 0`, finite, zero-point in dtype range), and floating-point operator leaks (enforcing manifest `flag` vs `fail` policy), and verify dequantized INT8-vs-FP32 output correlation above the configurable sanity threshold (explicitly labeled as a sanity check, not an accuracy claim).

**Independent Test**: Run `pytest tests/unit/test_tflite_flatbuffer.py tests/unit/test_quantize_math.py tests/integration/test_quantize_failures.py` in the TensorFlow-free `core` environment to verify FlatBuffer parameter validation, clean `int8_full` zero-float-op certification, deliberately leaky model detection under both `flag` and `fail` policies, and correlation sanity gating.

### Tests for User Story 3

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T025 [P] [US3] Write unit tests for pure-Python TFLite v3 FlatBuffer parsing (zero TensorFlow import), I/O dtype checks, quantization parameter checks (`scale <= 0`, `NaN`/`Inf` scale, out-of-range `int8`/`uint8` zero-points, per-channel weights), clean `int8_full` (`mcu_deployable=True`, `"all ops INT8"`), `int8_full_floatio` boundary vs internal float-op checks, and deliberately leaky `int8_full` under `flag` and `fail` policies in `packages/core/tests/unit/test_tflite_flatbuffer.py`
- [X] T026 [P] [US3] Write unit tests for `compute_output_correlation` covering strong correlation pass, below-threshold failure, `NaN`/`Inf` output failure, zero-variance constant output failure, and explicit `"sanity_check_only_not_accuracy_claim"` disclaimer in `packages/core/tests/unit/test_quantize_math.py`
- [X] T027 [P] [US3] Write integration tests covering deliberately leaky `int8_full` model detection under `leak_policy="flag"` (flagged NOT MCU-deployable with offending op names) and `leak_policy="fail"` (fails `quantize_int8_full` with `StructuredError` naming the offending op), invalid quantization parameters, and correlation sanity failure in `packages/core/tests/integration/test_quantize_failures.py`

### Implementation for User Story 3

- [X] T028 [P] [US3] Implement pure-Python stdlib `struct` TFLite v3 FlatBuffer reader (`FlatBufferQuantParams.scales`, `FlatBufferQuantParams.zero_points`, `FlatBufferQuantParams.quantized_dimension`, `FlatBufferTensorInfo.index`, `FlatBufferTensorInfo.name`, `FlatBufferTensorInfo.shape`, `FlatBufferTensorInfo.dtype`, `FlatBufferTensorInfo.buffer_index`, `FlatBufferTensorInfo.buffer_size_bytes`, `FlatBufferTensorInfo.quantization`, `FlatBufferOperatorInfo.index`, `FlatBufferOperatorInfo.opcode_name`, `FlatBufferOperatorInfo.is_custom`, `FlatBufferOperatorInfo.input_indices`, `FlatBufferOperatorInfo.output_indices`, `FlatBufferOperatorInfo.input_dtypes`, `FlatBufferOperatorInfo.output_dtypes`, `FlatBufferOperatorInfo.has_float_tensor`, `TfliteModelInspection.schema_version`, `TfliteModelInspection.subgraph_count`, `TfliteModelInspection.inputs`, `TfliteModelInspection.outputs`, `TfliteModelInspection.tensors`, `TfliteModelInspection.operators`, `TfliteModelInspection.float_operator_names`, `TfliteModelInspection.internal_float_operator_names`, `TfliteModelInspection.has_fp16_weights`, `TfliteModelInspection.has_quantized_weights`) per [data-model.md](data-model.md), a minimal real FlatBuffer v3 fixture builder, and `verify_quantized_tflite(...)` returning `QuantizationCheckReport` with zero TensorFlow imports in `packages/core/src/edgeforge_core/tflite_flatbuffer.py`
- [X] T029 [P] [US3] Implement `compute_output_correlation(...)` returning `CorrelationSanityReport` (Pearson correlation, finiteness check, non-degenerate variance check, configurable `threshold_min`, explicit `"sanity_check_only_not_accuracy_claim"` label) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/quantize_math.py`
- [X] T030 [US3] Add deliberately-leaky test model entrypoint (`leaky_int8_op_test`) and worker handling (producing a real TFLite v3 FlatBuffer containing a float operator during `int8_full` under both real `tf-convert` and fixture mode) in `packages/core/src/edgeforge_core/zoo/entrypoints.py` and `packages/core/src/edgeforge_core/workers/tf_quantize_worker.py`
- [X] T031 [US3] Wire the TensorFlow-free FlatBuffer verification gate (`quantization_check.json`) and INT8-vs-FP32 correlation sanity gate (`correlation_sanity.json`) into per-mode execution prior to CAS blob promotion in `packages/core/src/edgeforge_core/stages/quantize.py`

**Checkpoint**: All three P1 user stories pass independently; quantization leaks, invalid quantization params, and correlation anomalies are guaranteed caught without TensorFlow in `core`.

---

## Phase 6: User Story 4 - Per-Mode Stage Provenance, Input-Hash Resumability, and Failure Isolation (Priority: P2)

**Goal**: Key each quantization mode's cache independently by canonical `stage_input_hash` (with selective calibration invalidation and `--force` override), record chronological `rerun_comparison` on per-mode and aggregate manifests, and isolate per-mode failures so a failed mode writes `error.json` + `stage.log` with zero partial artifacts without damaging sibling modes.

**Independent Test**: Run `pytest tests/integration/test_quantize_resumability.py tests/integration/test_quantize_failures.py` to verify 100% cache reuse on unchanged re-runs, selective calibration invalidation (`fp16`/`int8_dynamic` stay cached when calibration changes), `--force` recomputation with `rerun_comparison`, and intact sibling modes when one mode fails.

### Tests for User Story 4

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T032 [P] [US4] Write integration tests for per-mode input-hash skipping (`cache_hit=True`), selective cache invalidation on calibration dataset/count changes (`fp16`/`int8_dynamic` reused while `int8_full`/`int8_full_floatio` recomputed), `toolchain.lock` / seed invalidation, `--force` override, and chronological `rerun_comparison` across per-mode and aggregate manifests in `packages/core/tests/integration/test_quantize_resumability.py`
- [X] T033 [P] [US4] Extend `packages/core/tests/integration/test_quantize_failures.py` with multi-mode failure-isolation tests (one mode fails while sibling modes retain valid `.tflite` CAS blobs and `manifest.json`; failed mode leaves `error.json` + `stage.log`, zero partial `.tflite` files, non-zero exit, and zero raw tracebacks), missing `convert` baseline failure, and invalid `--modes` (`fp32` / unknown mode) tests

### Implementation for User Story 4

- [X] T034 [US4] Implement per-mode canonical `stage_input_hash` computation (covering input digests, `core` + `tf-convert` `toolchain.lock` versions, `seed`, and selectively including `calibration_set_sha256` / `io_type` / `leak_policy` only for full-integer modes), verified CAS cache lookup/restore, `--force` bypass, and chronological `rerun_comparison` (by `timestamp_utc`) for every per-mode and aggregate manifest in `packages/core/src/edgeforge_core/stages/quantize.py`
- [X] T035 [US4] Implement per-mode failure containment, mode-scoped temp-file cleanup, atomic `error.json` + `stage.log` persistence, non-destructive continuation across remaining independent modes, and aggregate failure reporting in `packages/core/src/edgeforge_core/stages/quantize.py`

**Checkpoint**: All four user stories work independently and pass all acceptance scenarios.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Strengthen static import-boundary/security tests and run all verification gates across `../../contracts/` and `packages/core/`.

- [X] T036 [P] Extend static AST import-boundary tests in `packages/core/tests/unit/test_import_boundaries.py` to additionally forbid `ai_edge_litert`, `tflite_runtime`, and `tf_lite` across all non-worker `core` modules (including `tflite_flatbuffer.py`, `calibration.py`, `quantize_math.py`, and `stages/quantize.py`) and confirm `shell=False` + strict type annotations on all new files
- [X] T037 Run full validation gates (`make contracts-check` at repository root, `mypy --strict src tests`, `ruff check src tests`, and `pytest -m "not gpu and not slow"`) per [quickstart.md](quickstart.md)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Starts immediately. `T001`–`T003` land the prerequisite additive `1.2.0` commit in `../../contracts/` (`make contracts-check` MUST pass before `packages/core` implementation commits). `T004`–`T005` update `packages/core` dependencies and curated manifest defaults.
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories (`T006`–`T010`).
- **User Stories (Phases 3–6)**: All depend on Foundational (Phase 2).
  - **US1 (Phase 3, P1)**, **US2 (Phase 4, P1)**, and **US3 (Phase 5, P1)** are co-equal P1 pillars: their leaf modules (`tf_quantize_worker.py` in `T015`, `calibration.py` in `T022`, `quantize_math.py` in `T023`/`T029`, `tflite_flatbuffer.py` in `T028`) and unit/contract test suites can be built in parallel, then integrated into `stages/quantize.py` (`T016` -> `T024` -> `T031`) and exposed via `facade.py` / `cli.py` (`T017`–`T018`).
  - **US4 (Phase 6, P2)**: Builds on `stages/quantize.py` (`T016`/`T024`/`T031`) to add selective per-mode input-hash resumability, `--force`, chronological `rerun_comparison`, and multi-mode failure isolation (`T032`–`T035`).
- **Polish (Phase 7)**: Depends on Phases 3–6 completion (`T036`–`T037`).

### User Story Dependencies

- **User Story 1 (P1)**: Depends on Phase 2; delivers the core end-to-end quantization pipeline, worker, facade, and CLI.
- **User Story 2 (P1)**: Depends strictly on Phase 2 for `calibration.py` & `quantize_math.py` (`T019`–`T023`), then integrates into `stages/quantize.py` (`T024`).
- **User Story 3 (P1)**: Depends strictly on Phase 2 for `tflite_flatbuffer.py` & `quantize_math.py` (`T025`–`T029`), then integrates into `workers/tf_quantize_worker.py` and `stages/quantize.py` (`T030`–`T031`).
- **User Story 4 (P2)**: Depends on Phase 2 + `stages/quantize.py` (`US1`–`US3`); independently tested via `test_quantize_resumability.py` and multi-mode isolation tests in `test_quantize_failures.py`.

### Within Each User Story

- Contract, unit, and integration tests MUST be written and observed failing before implementing production modules.
- Leaf pure-Python modules (`calibration.py`, `quantize_math.py`, `tflite_flatbuffer.py`, `tf_quantize_worker.py`) precede orchestrator wiring (`stages/quantize.py`).
- Orchestrator precedes public facade (`facade.py`) and CLI (`cli.py`).

---

## Parallel Examples

### Parallel Example: Phase 1 Prerequisite Contracts & Setup

```bash
# Author all three additive 1.2.0 contract updates and core setup in parallel:
Task: "T001 Update run-record 1.1.0 -> 1.2.0 in ../../contracts/run-record/"
Task: "T002 [P] Update core-facade 1.1.0 -> 1.2.0 in ../../contracts/core-facade/"
Task: "T003 [P] Update zoo-manifest 1.1.0 -> 1.2.0 in ../../contracts/zoo-manifest/"
Task: "T004 [P] Pin Pillow in packages/core/pyproject.toml and toolchain.lock"
Task: "T005 [P] Update packages/core/zoo/models/mobilenetv2_035_96.yaml"
```

### Parallel Example: Phase 2 Foundational Models

```bash
# Extend typed schemas and test fixtures in parallel before runner integration:
Task: "T006 [P] Extend QuantizationSpec in src/edgeforge_core/manifest.py"
Task: "T007 [P] Add QuantizedVariantRecord & reports in src/edgeforge_core/provenance.py"
Task: "T008 [P] Add QuantizeCliEnvelope & quantize_* ErrorStage in src/edgeforge_core/errors.py"
Task: "T010 [P] Add synthetic calibration & leaky-model fixtures in tests/conftest.py"
```

### Parallel Example: P1 Leaf Modules Across US1, US2 & US3

```bash
# Build all isolated leaf modules in parallel once Phase 2 completes:
Task: "T015 [P] [US1] Implement src/edgeforge_core/workers/tf_quantize_worker.py"
Task: "T022 [P] [US2] Implement src/edgeforge_core/calibration.py"
Task: "T023 [P] [US2] Implement affine quantize/dequantize in src/edgeforge_core/quantize_math.py"
Task: "T028 [P] [US3] Implement TensorFlow-free FlatBuffer inspector in src/edgeforge_core/tflite_flatbuffer.py"
```

---

## Implementation Strategy

### MVP First (P1 Core Quantization Pipeline — US1 + US2 + US3)

1. Complete Phase 1 (`T001`–`T005`): land the dedicated repo-root additive `1.2.0` `contracts/` commit (`make contracts-check` passing) and pin `Pillow` in `core`.
2. Complete Phase 2 (`T006`–`T010`): typed schemas, `QuantizeWorkerRequest` runner, and shared synthetic dataset fixtures.
3. Build P1 leaf modules in parallel (`tf_quantize_worker.py`, `calibration.py`, `quantize_math.py`, `tflite_flatbuffer.py`), then wire `stages/quantize.py`, `facade.py`, and `cli.py` (`T011`–`T031`).
4. **STOP and VALIDATE**: Run `pytest -m "not gpu and not slow"` across all P1 contract, unit, and tiny-CNN integration tests to confirm all 4 precision modes, disjointness fail-fast, TensorFlow-free leak detection, and correlation sanity checks pass end-to-end.

### Incremental Delivery

1. Add Phase 6 (`US4`: `T032`–`T035`) for per-mode canonical input-hash resumability, selective calibration invalidation, `--force`, chronological `rerun_comparison`, and multi-mode failure isolation.
2. Complete Phase 7 (`T036`–`T037`): strengthen static AST import-boundary checks (forbidding `tensorflow`/`ai_edge_litert`/`tflite_runtime` in `core`), run `mypy --strict`, `ruff`, `pytest -m "not gpu and not slow"`, and `make contracts-check` (plus `@pytest.mark.gpu` / `@pytest.mark.slow` MobileNetV2 quantization on demand).

---

## Notes

- All `[P]` tasks operate on disjoint files with zero unfulfilled dependencies.
- Every constrained entity field in [data-model.md](data-model.md) is explicitly cited in its implementing task (`T006`, `T007`, `T008`, `T009`, `T022`, `T023`, `T028`, `T029`).
- Default fast CI runs `pytest -m "not gpu and not slow"` using the tiny CNN fixture and a 100-sample synthetic disjoint calibration set; real `mobilenetv2_035_96` quantization is isolated behind `@pytest.mark.gpu` and `@pytest.mark.slow`.

---

## Phase 8: Convergence

- [X] T038 CRITICAL: Enforce path-traversal containment (`is_relative_to`) on `DatasetSplit.split` and `samples.json` entry paths in `packages/core/src/edgeforge_core/calibration.py` (failing with `StructuredError(stage="quantize")`) and add traversal-rejection unit tests in `packages/core/tests/unit/test_calibration.py` per Root Constitution IX (partial)
- [X] T039 Fix Pillow-decoded calibration image channel-order propagation in `packages/core/src/edgeforge_core/calibration.py` so `_load_sample_hwc` reports actual decoded order (`"RGB"`/`"GRAY"`) for `preprocess_image_array` (preserving RGB-to-BGR conversion when `manifest.preprocess.color_order == "BGR"`), and add Pillow image-loading (RGB/BGR) and missing-Pillow fallback unit tests in `packages/core/tests/unit/test_calibration.py` per FR-005 (partial)
- [X] T040 Require quantization parameters (`required=True`) on all `INT8`/`UINT8` quantized weight and internal activation tensors in `verify_quantized_tflite` in `packages/core/src/edgeforge_core/tflite_flatbuffer.py`, and add unit tests covering missing quantization parameters on I/O and weight tensors plus `+inf` scale rejection in `packages/core/tests/unit/test_tflite_flatbuffer.py` per FR-007 (partial)
- [X] T041 Emit boundary `QUANTIZE`/`DEQUANTIZE` adapters around integer internal ops in `_build_fixture_tflite_for_mode` in `packages/core/src/edgeforge_core/workers/tf_quantize_worker.py` when `mode == "int8_full"` and `io_type == "float32"`, and add a test verifying `int8_full` with `manifest.quantization.io_type == "float32"` records `mcu_deployable=False` (partial MCU suitability) with `float_ops_detected == []` in `packages/core/tests/integration/test_quantize_tiny_cnn.py` per FR-006 (partial)
