---

description: "Dependency-ordered task list for quantizing a converted zoo model into FP16, INT8-dynamic, INT8-full-integer, and optional INT8-full-floatio TFLite variants"
---

# Tasks: Quantize Converted Zoo Model into TFLite Variants

**Input**: Design documents from `/specs/002-quantize-zoo-variants/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Automated test tasks (contract, unit, fast tiny-CNN integration, leak/overlap failure isolation, resumability, static import-boundary checks, and `@pytest.mark.slow`/`@pytest.mark.gpu` real `mobilenetv2_035_96` quantization) are explicitly included per [spec.md](spec.md), [plan.md](plan.md), and Root Constitution Principle VII.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (`US1`, `US2`, `US3`, `US4`, `US5`)
- Exact file paths are included in every task description; paths are relative to the repository root (`contracts/...`, `packages/core/...`).

## Path Conventions

- **Cross-component contracts (repo root)**: `contracts/`
- **Package root**: `packages/core/`
- **Source code**: `packages/core/src/edgeforge_core/`
- **Tests**: `packages/core/tests/` (`contract/`, `unit/`, `integration/`)

---

## Phase 1: Setup (Prerequisite Repo-Root `1.2.0` Additive Contracts Commit)

**Purpose**: Land the strictly additive, backward-compatible `1.2.0` schema updates in repository-root `contracts/` and verify `make contracts-check` passes before any `packages/core` implementation commits land (Root Constitution Principle I; see [contract-traceability.md](contracts/contract-traceability.md)).

- [ ] T001 Update `run-record` to `1.2.0` adding per-mode stage names (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and optional `variants` array (`variant`, `tflite_path_rel`, `model_sha256`, `file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `cache_hit`, `quantization_checks`) in `contracts/run-record/schemas/manifest.schema.json`, adding `int8_full_floatio` to `variant` enum in `contracts/run-record/schemas/evaluation.schema.json` and `contracts/run-record/schemas/profile.schema.json`, updating `contracts/run-record/CONTRACT.md`, and adding valid/invalid fixtures under `contracts/run-record/fixtures/valid/manifest--quantize-int8-full.json` and `contracts/run-record/fixtures/invalid/manifest--quantize-bad-compression.json`
- [ ] T002 [P] Update `core-facade` to `1.2.0` adding `int8_full_floatio`, optional variant fields (`compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `cache_hit`, `float_ops_detected`, `sanity_correlation`), and optional `manifest` ref in `contracts/core-facade/schemas/cli-quantize.schema.json`, adding per-mode `quantize_*` stages in `contracts/core-facade/schemas/structured-error.schema.json`, updating `contracts/core-facade/CONTRACT.md`, and adding valid/invalid fixtures in `contracts/core-facade/fixtures/valid/cli-quantize--multi-mode.json`, `contracts/core-facade/fixtures/invalid/cli-quantize--invalid-compression.json`, and `contracts/core-facade/fixtures/valid/structured-error--quantize-leak.json`
- [ ] T003 [P] Update `zoo-manifest` to `1.2.0` adding `int8_full_floatio` to `quantization.default_modes` and optional `quantization.leak_policy` and `quantization.sanity_correlation_min` in `contracts/zoo-manifest/schemas/model-manifest.schema.json`, updating `contracts/zoo-manifest/CONTRACT.md`, and adding valid/invalid fixtures in `contracts/zoo-manifest/fixtures/valid/model-manifest--quantize-policy.yaml` and `contracts/zoo-manifest/fixtures/invalid/model-manifest--invalid-leak-policy.yaml`
- [ ] T004 Run `make contracts-check` (`contracts/tools/validate_contracts.py`) across all 8 contract packages to confirm all legacy `1.0.0`/`1.1.0` and new `1.2.0` fixtures pass before starting `packages/core` implementation

**Checkpoint**: Dedicated repo-root `1.2.0` contracts commit validated and green.

---

## Phase 2: Foundational (Blocking Core Models, Quantization Math, Runner & Shared Fixtures)

**Purpose**: Core typed models, affine quantization/correlation helpers, `tf-convert` worker runner extension, pure-Python `TFL3` fixture builder, and shared test fixtures required by all user stories.

**⚠️ CRITICAL**: No user story implementation can begin until this phase is complete.

- [ ] T005 [P] Extend `QuantizationSpec` (`QuantizationSpec.default_modes`, `QuantizationSpec.io_type`, `QuantizationSpec.leak_policy`, `QuantizationSpec.sanity_correlation_min`) and export `QuantizationMode`, `VariantName`, and `LeakPolicy` per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/manifest.py`
- [ ] T006 [P] Extend `StageName` with `QuantizeStageName` (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and implement `SanityCorrelationReport` (`SanityCorrelationReport.metric`, `SanityCorrelationReport.value`, `SanityCorrelationReport.threshold`, `SanityCorrelationReport.sample_count`, `SanityCorrelationReport.all_finite`, `SanityCorrelationReport.passed`, `SanityCorrelationReport.label`), `QuantizationChecksSummary`, `VariantQuantizationRecord` (`VariantQuantizationRecord.variant`, `VariantQuantizationRecord.tflite_path_rel`, `VariantQuantizationRecord.model_sha256`, `VariantQuantizationRecord.file_size_bytes`, `VariantQuantizationRecord.compression_ratio`, `VariantQuantizationRecord.mcu_deployable`, `VariantQuantizationRecord.mcu_deployable_reason`, `VariantQuantizationRecord.io_type`, `VariantQuantizationRecord.cache_hit`, `VariantQuantizationRecord.quantization_checks`), and optional `RunStageManifest.variants` per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/provenance.py`
- [ ] T007 [P] Extend `ErrorStage` with per-mode `quantize_*` stages and implement `QuantizeCliVariant`, `QuantizeCliData` (`QuantizeCliData.model_id`, `QuantizeCliData.run_id`, `QuantizeCliData.variants`, `QuantizeCliData.manifest`), and `QuantizeCliEnvelope` (`QuantizeCliEnvelope.schema_version`, `QuantizeCliEnvelope.command`, `QuantizeCliEnvelope.ok`, `QuantizeCliEnvelope.data`, `QuantizeCliEnvelope.error`) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/errors.py`
- [ ] T008 [P] Implement affine float-to-int8/uint8 quantization and dequantization (`round_half_to_even`, `round_half_away_from_zero`, dtype clamping) plus Pearson/cosine correlation and finiteness helpers in `packages/core/src/edgeforge_core/quantize_math.py`
- [ ] T009 Extend `WorkerStageName` and implement `QuantizeWorkerRequest` plus `run_quantize_worker` (`shell=False`, files + JSON-lines `stdout`) per [quantize-worker-protocol.md](contracts/quantize-worker-protocol.md) in `packages/core/src/edgeforge_core/stages/runner.py`
- [ ] T010 [P] Implement deterministic pure-Python `TFL3` FlatBuffer binary writer supporting `fp32`, `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`, per-channel conv quantization params, and optional injected float-op leaks for fast CI fixtures in `packages/core/src/edgeforge_core/workers/_fixture_tflite_builder.py`
- [ ] T011 [P] Extend shared pytest fixtures with synthetic disjoint calibration (`>=100` `.npy` samples) and evaluation (`>=16` `.npy` samples) builders, overlapping dataset builders, and leaky CNN manifest helpers in `packages/core/tests/conftest.py`

**Checkpoint**: Foundation ready — user story phases can now proceed in priority order (or in parallel across independent modules).

---

## Phase 3: User Story 1 - Quantize a Converted Model into Precision Variants with MCU Deployability Verdicts (Priority: P1) 🎯 MVP

**Goal**: Produce one `.tflite` per requested precision mode (`fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`) from a converted FP32 baseline in the content-addressed artifact store, preserving `fp32` untouched and recording file size, compression ratio vs. FP32, and honest `mcu_deployable` flag + human-readable reason for every variant.

**Independent Test**: Run `edgeforge_core.facade.run_stage(..., "quantize", modes=["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"])` on the converted tiny CNN fixture with a synthetic disjoint calibration set, confirming all four `.tflite` artifacts exist in CAS and stage directories, `fp32` is preserved, `fp16`/`int8_dynamic`/`int8_full_floatio` report `mcu_deployable: false` with expected reasons, `int8_full` reports `mcu_deployable: true`, compression ratios > 1.0x are recorded, and emitted `manifest.json` files validate against `run-record` `1.2.0`.

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T012 [P] [US1] Extend `run-record` contract tests to validate `quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`, and aggregate `quantize` stage manifests (including `variants[]` with `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`) against `contracts/run-record/schemas/manifest.schema.json` in `packages/core/tests/contract/test_run_record_contract.py`
- [ ] T013 [P] [US1] Write fast tiny-CNN multi-mode quantization integration tests (`fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`, `fp32` baseline preserved, compression ratios, MCU deployability verdicts/reasons, `int8`/`uint8`/`float32` manifest `io_type`) in `packages/core/tests/integration/test_quantize_tiny_cnn.py`
- [ ] T014 [P] [US1] Write `@pytest.mark.slow` / `@pytest.mark.gpu` real `mobilenetv2_035_96` quantization integration test (plus a fast real-`TFLiteConverter` tiny CNN test gated on `tf-convert` venv availability) in `packages/core/tests/integration/test_quantize_mobilenetv2_slow.py`

### Implementation for User Story 1

- [ ] T015 [P] [US1] Add `leaky_int8_cnn_test` entrypoint alongside `tiny_cnn_nhwc_test` for deterministic quantization and leak testing in `packages/core/src/edgeforge_core/zoo/entrypoints.py`
- [ ] T016 [US1] Implement isolated `tf-convert` subprocess worker (`onnx2tf` -> SavedModel -> `tf.lite.TFLiteConverter` for `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio` with per-channel weights & manifest `io_type`, deterministic real-`TFL3` fixture path, and CPU-only FP32-vs-quantized correlation evaluation) per [quantize-worker-protocol.md](contracts/quantize-worker-protocol.md) in `packages/core/src/edgeforge_core/workers/tf_quantize_worker.py`
- [ ] T017 [US1] Implement core quantization orchestrator (FP32 baseline & ONNX resolution from `--run-id` or latest convert run, mode parsing/deduplication, MCU deployability decision matrix per [data-model.md](data-model.md) §2, compression ratio computation, per-mode stage manifest & aggregate `quantize/manifest.json` atomic emission) in `packages/core/src/edgeforge_core/stages/quantize.py`
- [ ] T018 [US1] Wire `stage="quantize"` (forwarding `run_id`, `modes`, `seed`, `force`, `calibration_count`, and directory overrides) returning `core-facade` envelopes in `packages/core/src/edgeforge_core/facade.py`

**Checkpoint**: User Story 1 (MVP) produces all precision variants with MCU deployability verdicts, compression ratios, and `run-record` stage manifests.

---

## Phase 4: User Story 2 - Verify Quantization Parameters, Detect Quantization Leaks Without Core TensorFlow, and Sanity-Check Correlation (Priority: P1)

**Goal**: Parse every produced `.tflite` binary directly in the TensorFlow-free `core` environment to verify output dtype, I/O quantization parameters (`scale > 0`, `zero_point` in dtype range), per-channel weights, and float-operator quantization leaks (enforcing manifest `leak_policy: fail | flag`), and validate INT8-vs-FP32 output correlation above the configurable threshold labeled explicitly as a non-accuracy sanity check.

**Independent Test**: Run `pytest tests/unit/test_tflite_inspector.py tests/unit/test_quantize_math.py tests/contract/test_golden_vectors_contract.py` (with zero TensorFlow imported) plus `tests/integration/test_quantize_failures.py` on a deliberately leaky model under both `fail` and `flag` policies and on a low-correlation/non-finite failure case.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T019 [P] [US2] Extend `golden-vectors` contract tests to validate `edgeforge_core.quantize_math` against `contracts/golden-vectors/fixtures/valid/quantize-vector--*.json` in `packages/core/tests/contract/test_golden_vectors_contract.py`
- [ ] T020 [P] [US2] Write unit tests for pure-Python `TFL3` FlatBuffer parsing, output dtype checks, `scale > 0` / `zero_point` range validation, per-channel weight verification, boundary `QUANTIZE`/`DEQUANTIZE` allowance for `int8_full_floatio`, and float-op leak detection (verifying zero TensorFlow import) in `packages/core/tests/unit/test_tflite_inspector.py`
- [ ] T021 [P] [US2] Write unit tests for affine quantization rounding/clipping and Pearson/cosine correlation sanity check edge cases (`NaN`/`Inf`, constant vectors, threshold pass/fail) in `packages/core/tests/unit/test_quantize_math.py`
- [ ] T022 [P] [US2] Write integration tests verifying deliberately leaky `int8_full` model detection under both `leak_policy: fail` (structured error naming offending float op) and `leak_policy: flag` (`mcu_deployable: false` listing offending op names) plus failed correlation sanity diagnostics in `packages/core/tests/integration/test_quantize_failures.py`

### Implementation for User Story 2

- [ ] T023 [P] [US2] Implement pure-Python `struct`-based `TFL3` FlatBuffer parser and verifier (`TensorQuantParams.scales`, `TensorQuantParams.zero_points`, `TensorQuantParams.quantized_dimension`, `TensorInfo.index`, `TensorInfo.name`, `TensorInfo.shape`, `TensorInfo.dtype`, `TensorInfo.quantization`, `OperatorInfo.index`, `OperatorInfo.op_name`, `OperatorInfo.input_indices`, `OperatorInfo.output_indices`, `OperatorInfo.touches_float_tensor`, `TfliteInspectionReport.schema_version`, `TfliteInspectionReport.tflite_version`, `TfliteInspectionReport.input_tensors`, `TfliteInspectionReport.output_tensors`, `TfliteInspectionReport.operators`, `TfliteInspectionReport.float_ops`, `TfliteInspectionReport.per_channel_weights`, `TfliteInspectionReport.io_params_valid`, `TfliteInspectionReport.violations`) per [data-model.md](data-model.md) with zero TensorFlow/LiteRT imports in `packages/core/src/edgeforge_core/tflite_inspector.py`
- [ ] T024 [US2] Integrate `tflite_inspector` post-quantization checks, manifest `leak_policy` (`fail` vs `flag`) handling, `SanityCorrelationReport` threshold & finiteness enforcement, and atomic `verification_report.json` persistence into `packages/core/src/edgeforge_core/stages/quantize.py` (depends on T017, T023)

**Checkpoint**: Every produced variant is verified via direct FlatBuffer parsing in `core` without TensorFlow, quantization leaks are detected and enforced per manifest policy, and INT8-vs-FP32 correlation sanity checks are validated.

---

## Phase 5: User Story 3 - Enforce Disjoint Calibration/Evaluation Data and Single-Source Manifest Preprocessing (Priority: P1)

**Goal**: Load the representative calibration set declared in `datasets.calibration` (default `200`, strictly validated in `[100, 300]`, deterministic fixed seed), verify strict calibration/evaluation disjointness by canonical path, sample ID, and content SHA-256 hash before any quantization stage starts, and preprocess all calibration samples strictly through the single `golden-vectors`-verified `edgeforge_core.preprocess` code path.

**Independent Test**: Run `pytest tests/unit/test_calibration.py tests/contract/test_zoo_manifest_contract.py` and overlap tests in `tests/integration/test_quantize_failures.py`, verifying immediate pre-flight failure (with zero quantization stage directories created) on sample-ID overlap, content-hash overlap across distinct folders, missing evaluation split, or out-of-range calibration count (`<100` or `>300`).

### Tests for User Story 3

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T025 [P] [US3] Extend `zoo-manifest` contract tests covering `1.2.0` `int8_full_floatio`, `quantization.leak_policy`, and `quantization.sanity_correlation_min` valid and invalid fixtures in `packages/core/tests/contract/test_zoo_manifest_contract.py`
- [ ] T026 [P] [US3] Write unit tests for calibration count `[100, 300]` validation (default `200`), deterministic seeded selection, single-source `preprocess_image_array` delegation, and fast pre-flight failure on canonical path overlap, sample-ID overlap, content-SHA-256 overlap, insufficient samples, or missing evaluation split in `packages/core/tests/unit/test_calibration.py`

### Implementation for User Story 3

- [ ] T027 [P] [US3] Implement calibration dataset loader (`.npy`, `.ppm`/`.pgm`, lazy Pillow for JPEG/PNG), strict pre-flight disjointness verifier (`CalibrationSampleRef.sample_id`, `CalibrationSampleRef.abs_path`, `CalibrationSampleRef.content_sha256`, `CalibrationVerificationResult.calibration_count`, `CalibrationVerificationResult.seed`, `CalibrationVerificationResult.selected_samples`, `CalibrationVerificationResult.evaluation_sample_count`, `CalibrationVerificationResult.disjoint_verified`, `CalibrationVerificationResult.selection_sha256`, `CalibrationVerificationResult.preprocessed_batch_sha256`), and manifest-driven calibration batch preparation delegating exclusively to `edgeforge_core.preprocess.preprocess_image_array` per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/calibration.py`
- [ ] T028 [US3] Wire pre-flight calibration disjointness check and `.tmp/calibration_nhwc.npy` generation into `packages/core/src/edgeforge_core/stages/quantize.py` prior to launching any quantization mode stage (depends on T017, T027)

**Checkpoint**: Disjoint calibration/evaluation enforcement and single-source manifest preprocessing are active and verified before any quantization work runs.

---

## Phase 6: User Story 4 - Per-Mode Resumable Stages, Atomic Provenance, and Isolated Failure Diagnostics (Priority: P2)

**Goal**: Ensure every quantization mode runs as an isolated stage with canonical `stage_input_hash` caching (covering FP32 baseline, manifest subset, calibration selection & preprocessed batch digests, seed, and pinned toolchain versions), skips completed modes on unchanged re-runs unless `--force` is passed, tracks `rerun_comparison`, and isolates mode failures so sibling modes remain intact and zero partial artifacts are left behind.

**Independent Test**: Run `pytest tests/integration/test_quantize_resumability.py tests/integration/test_quantize_failures.py tests/unit/test_subprocess_runner.py`, verifying 100% cache-hit skip on second run, full recomputation with `rerun_comparison` on `--force`, cache invalidation on calibration image modification, and undamaged sibling mode artifacts when one mode fails.

### Tests for User Story 4

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T029 [P] [US4] Write integration tests for per-mode input-hash resumability (cache-hit skip on unchanged inputs, `--force` full recompute with `rerun_comparison`, cache invalidation on changed calibration pixel/seed/manifest) in `packages/core/tests/integration/test_quantize_resumability.py`
- [ ] T030 [P] [US4] Extend `packages/core/tests/integration/test_quantize_failures.py` with multi-mode isolation tests (when `int8_full` fails, `fp16` and `int8_dynamic` still succeed with valid CAS blobs and `manifest.json`, failed stage leaves `error.json` + `stage.log` and zero `.tmp` leftovers, and re-run skips previously succeeded modes)
- [ ] T031 [P] [US4] Extend `packages/core/tests/unit/test_subprocess_runner.py` with unit tests for `QuantizeWorkerRequest` (`shell=False`, JSON-lines parsing, worker crash and stray-stdout `.tmp` cleanup)

### Implementation for User Story 4

- [ ] T032 [US4] Complete per-mode canonical `stage_input_hash` caching (folding `selection_sha256` & `preprocessed_batch_sha256`), CAS restore + `tflite_inspector` re-check on cache hit, `--force` override, `rerun_comparison`, and per-mode `error.json` isolation without aborting sibling modes in `packages/core/src/edgeforge_core/stages/quantize.py` (depends on T024, T028)
- [ ] T033 [P] [US4] Add quantization operator and leak diagnostic extraction patterns (`TFLITE_BUILTINS_INT8`, `quantize`, float-op names) to `extract_op_name` and remediation builders in `packages/core/src/edgeforge_core/errors.py`

**Checkpoint**: Per-mode resumability, atomic provenance, `--force` override, and multi-mode failure isolation pass all tests.

---

## Phase 7: User Story 5 - Standalone CLI Output for Humans and Machine Consumers (`--json`) (Priority: P2)

**Goal**: Provide the standalone `edgeforge quantize <model_id>` Typer CLI command supporting `--modes`, `--run-id`, `--seed`, `--calibration-count`, `--force`, and `--json`, rendering a clear human-readable table by default and a strict `core-facade`-compliant single JSON document on `--json` (for both success and failure).

**Independent Test**: Invoke `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full` via `invoke_cli` both with and without `--json` in `tests/contract/test_core_facade_contract.py` and `tests/integration/test_quantize_tiny_cnn.py`, validating `--json` stdout against `contracts/core-facade/schemas/cli-quantize.schema.json` and `structured-error.schema.json` with zero stray stdout text.

### Tests for User Story 5

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [ ] T034 [P] [US5] Extend `core-facade` contract tests validating `edgeforge quantize --json` (success and structured-error failure envelopes) and `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` against `contracts/core-facade/schemas/cli-quantize.schema.json` and `contracts/core-facade/schemas/structured-error.schema.json` in `packages/core/tests/contract/test_core_facade_contract.py`
- [ ] T035 [P] [US5] Add standalone CLI human-readable summary assertions (mode, artifact path, file size, compression ratio, `mcu_deployable` flag/reason, cache-hit indicator) and `--json` strict single-document assertions in `packages/core/tests/integration/test_quantize_tiny_cnn.py`

### Implementation for User Story 5

- [ ] T036 [US5] Implement `edgeforge quantize <model_id>` command (`--modes`, `--run-id`, `--seed`, `--calibration-count`, `--force`, `--json`, `--zoo-dir`, `--artifacts-dir`, `--workspace-dir`) with human-readable variant summary renderer and single-JSON-object `--json` output in `packages/core/src/edgeforge_core/cli.py` (depends on T017, T018)

**Checkpoint**: All 5 user stories are independently implemented and testable through both the Python `core-facade` and standalone `edgeforge` CLI.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Enforce static import-boundary, typing, formatting, security, and end-to-end validation gates across the full codebase.

- [ ] T037 [P] Extend `FORBIDDEN_ORCHESTRATOR_ML_MODULES` (adding `ai_edge_litert`, `tflite_runtime`, `flatbuffers`) and add explicit assertions that `tflite_inspector.py`, `calibration.py`, `quantize_math.py`, and `stages/quantize.py` import zero TensorFlow/LiteRT/web modules in `packages/core/tests/unit/test_import_boundaries.py`
- [ ] T038 Run full static and fast CI verification suite (`make contracts-check`, `ruff check src tests`, `ruff format --check src tests`, `mypy src tests`, `pytest -m "not gpu and not slow and not hardware"`) from `packages/core` and fix any remaining lint, strict-typing, or test diagnostics
- [ ] T039 Run real `tf-convert` tiny CNN / marked `mobilenetv2_035_96` quantization verification and confirm every command and flag in [quickstart.md](quickstart.md) matches actual `edgeforge quantize` CLI behavior

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup / Repo-Root `1.2.0` Contracts)**: No dependencies — MUST land and pass `make contracts-check` before Phase 2 implementation begins (Root Constitution Principle I).
- **Phase 2 (Foundational)**: Depends on Phase 1 — BLOCKS all user stories (`T005`–`T011`).
- **Phases 3–5 (P1 User Stories — US1, US2, US3)**: Depend on Phase 2 completion.
  - Standalone modules `tflite_inspector.py` (`T023`, US2) and `calibration.py` (`T027`, US3) have zero dependency on `stages/quantize.py` (`T017`, US1) and can be built and unit-tested in parallel with US1!
  - Wiring tasks `T024` (US2) and `T028` (US3) integrate cleanly into `stages/quantize.py` right after `T017`.
- **Phase 6 (P2 — US4 Resumability & Failure Isolation)**: Depends on `T024` and `T028` (finalizing caching and per-mode isolation in `stages/quantize.py`).
- **Phase 7 (P2 — US5 Standalone CLI)**: Depends on `T017` and `T018` (`cli.py` delegates to `run_quantize_stage`).
- **Phase 8 (Polish & Cross-Cutting)**: Depends on Phases 3–7 completion.

### User Story Dependencies

- **US1 (P1)**: Starts immediately after Phase 2. Delivers core multi-mode quantization (`tf_quantize_worker.py`, `stages/quantize.py`, `facade.py`).
- **US2 (P1)**: `tflite_inspector.py` (`T023`) and unit/contract tests (`T019`–`T021`) start immediately after Phase 2 in parallel with US1; wires into `stages/quantize.py` in `T024`.
- **US3 (P1)**: `calibration.py` (`T027`) and unit/contract tests (`T025`–`T026`) start immediately after Phase 2 in parallel with US1/US2; wires into `stages/quantize.py` in `T028`.
- **US4 (P2)**: Finalizes input-hash caching (including calibration hashes) and multi-mode failure isolation in `stages/quantize.py` (`T032`) after US1–US3 core hooks are in place.
- **US5 (P2)**: Wires Typer `edgeforge quantize` CLI (`T036`) after `T017`/`T018` exist; contract tests (`T034`) can be authored in parallel.

### Parallel Opportunities

- **Phase 1**: `T001`, `T002`, and `T003` modify independent contract directories (`run-record`, `core-facade`, `zoo-manifest`) and can run in parallel before `T004`.
- **Phase 2**: `T005`, `T006`, `T007`, `T008`, `T010`, and `T011` touch separate files and can run in parallel (`T009` follows `T006`/`T007`).
- **Phases 3–5**: After Phase 2, `T015`/`T016` (US1 worker), `T023` (US2 `tflite_inspector.py`), and `T027` (US3 `calibration.py`) — plus all their respective test files — can run in parallel!
- **Phases 6–7**: `T033` (`errors.py`) and `T036` (`cli.py`) plus test files (`T029`, `T031`, `T034`, `T035`) can execute in parallel once `stages/quantize.py` interfaces stabilize.

---

## Parallel Example: Foundational + P1 Core Modules

```bash
# Phase 1 — Parallel additive 1.2.0 contract updates (before T004 make contracts-check):
Task: "T001 Update contracts/run-record/ to 1.2.0"
Task: "T002 Update contracts/core-facade/ to 1.2.0"
Task: "T003 Update contracts/zoo-manifest/ to 1.2.0"

# Phase 2 — Parallel foundational core modules:
Task: "T005 Extend QuantizationSpec in packages/core/src/edgeforge_core/manifest.py"
Task: "T006 Extend provenance models in packages/core/src/edgeforge_core/provenance.py"
Task: "T007 Extend error & QuantizeCliEnvelope models in packages/core/src/edgeforge_core/errors.py"
Task: "T008 Implement affine quantize & correlation math in packages/core/src/edgeforge_core/quantize_math.py"
Task: "T010 Implement TFL3 fixture FlatBuffer builder in packages/core/src/edgeforge_core/workers/_fixture_tflite_builder.py"

# Phases 3–5 — Parallel independent P1 implementation modules after Phase 2:
Task: "T016 [US1] Implement tf_quantize_worker.py"
Task: "T023 [US2] Implement pure-Python FlatBuffer tflite_inspector.py"
Task: "T027 [US3] Implement disjointness verifier & manifest calibration loader in calibration.py"
```

---

## Implementation Strategy

### MVP First (Phase 1 + Phase 2 + P1 Stories US1–US3)

1. Complete **Phase 1** and land the standalone repo-root `contracts/` `1.2.0` commit (`make contracts-check` green).
2. Complete **Phase 2** foundational models, math helpers, runner protocol, and `TFL3` fixture builder.
3. Complete **Phase 3 (US1)** for core multi-mode quantization (`fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`), **Phase 4 (US2)** for TensorFlow-free FlatBuffer leak detection & sanity correlation, and **Phase 5 (US3)** for calibration/evaluation disjointness & single-source preprocessing.
4. **STOP and VALIDATE**: Run unit, contract, and tiny-CNN integration tests to prove the core quantization safety invariants hold end-to-end.

### Incremental Completion (P2 Stories US4–US5 + Polish)

5. Complete **Phase 6 (US4)** for per-mode input-hash resumability, `--force`, and isolated multi-mode failure handling.
6. Complete **Phase 7 (US5)** for the standalone `edgeforge quantize` Typer CLI (human table + `--json` contract envelope).
7. Complete **Phase 8 (Polish)** running static import-boundary checks, `ruff`, `mypy --strict`, fast CI `pytest`, and real `tf-convert` smoke verification per [quickstart.md](quickstart.md).

---

## Notes

- `[P]` tasks touch distinct files with no unfinished dependencies and can be executed in parallel.
- `[US#]` labels trace each task to its owning user story in [spec.md](spec.md).
- Every constrained entity field from [data-model.md](data-model.md) is explicitly cited by `Entity.field` in its implementing task (`T005`, `T006`, `T007`, `T023`, `T027`).
- Commit Phase 1 (`contracts/` `1.2.0`) as its own standalone repo-root commit using Conventional Commits (e.g., `feat(contracts): add 1.2.0 quantization stage and variant metadata schemas`) prior to committing any `packages/core/` implementation code.
