---

description: "Dependency-ordered task list for converting a zoo model to a validated FP32 TFLite artifact"
---

# Tasks: Convert Zoo Model to Validated FP32 TFLite

**Input**: Design documents from `/specs/001-convert-zoo-fp32/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Automated test tasks (contract, unit, fast tiny-CNN integration, broken-model failure path, resumability, and `@pytest.mark.gpu` MobileNetV2 parity) are explicitly included per [spec.md](spec.md) and [plan.md](plan.md).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., `US1`, `US2`, `US3`, `US4`)
- Exact file paths are included in every task description; `packages/core/` paths are relative to the repository root and `specs/001-convert-zoo-fp32/` paths refer to this feature's design documents.

## Path Conventions

- **Package root**: `packages/core/`
- **Source code**: `packages/core/src/edgeforge_core/`
- **Tests**: `packages/core/tests/` (`contract/`, `unit/`, `integration/`)
- **Cross-component contracts**: `../../contracts/` (from `packages/core/`, i.e. repo root `contracts/`)

---

## Phase 1: Setup (Shared Infrastructure & Prerequisite `1.1.0` Contracts Commit)

**Purpose**: Land the prerequisite additive `1.1.0` schema updates in `../../contracts/` per Root Constitution Principle I (`make contracts-check` gate) and initialize the `packages/core` Python 3.11 project and `toolchain.lock`.

- [X] T001 Update `zoo-manifest` to `1.1.0` adding optional `export.parity_atol` in `../../contracts/zoo-manifest/schemas/model-manifest.schema.json`, `../../contracts/zoo-manifest/CONTRACT.md`, `../../contracts/zoo-manifest/fixtures/valid/model-manifest--parity-atol.yaml`, and `../../contracts/zoo-manifest/fixtures/invalid/model-manifest--nonpositive-parity-atol.yaml`
- [X] T002 [P] Update `run-record` to `1.1.0` adding `"source_to_onnx"` and `"onnx_to_tflite_fp32"` to `stage` enum in `../../contracts/run-record/schemas/manifest.schema.json`, `../../contracts/run-record/CONTRACT.md`, and valid fixtures in `../../contracts/run-record/fixtures/valid/`
- [X] T003 [P] Update `core-facade` to `1.1.0` adding `"source_to_onnx"` and `"onnx_to_tflite_fp32"` to `stage` enum in `../../contracts/core-facade/schemas/structured-error.schema.json`, `../../contracts/core-facade/CONTRACT.md`, and `../../contracts/core-facade/fixtures/valid/structured-error--onnx2tf-op.json`, then verify all schemas via `../../contracts/tools/validate_contracts.py`
- [X] T004 Initialize Python 3.11 package metadata (Typer, Pydantic, PyYAML, NumPy, jsonschema, referencing; zero web/ML deps in `core`; `pytest` `gpu`/`slow` markers; `mypy --strict` and `ruff` config; `edgeforge` CLI entrypoint) in `packages/core/pyproject.toml` and package marker in `packages/core/src/edgeforge_core/__init__.py`
- [X] T005 [P] Author pinned three-environment runtime lock manifest (`core`, `torch-export`, `tf-convert`) in `packages/core/toolchain.lock`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure (provenance models, structured error extraction, content-addressed atomic artifact store, `shell=False` subprocess runner, and shared test fixtures) required before any user story can execute.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T006 [P] Implement `ToolchainLock` (`ToolchainLock.schema_version`, `ToolchainLock.environments`, `EnvironmentLockSpec.python_version`, `EnvironmentLockSpec.packages`), `ParityReport` (`ParityReport.schema_version`, `ParityReport.boundary`, `ParityReport.seed`, `ParityReport.sample_count`, `ParityReport.layout_compared`, `ParityReport.max_abs_diff`, `ParityReport.mean_abs_diff`, `ParityReport.threshold_atol`, `ParityReport.all_finite`, `ParityReport.passed`, `ParityReport.failing_sample_indices`), and `RunStageManifest` (`RunStageManifest.schema_version`, `RunStageManifest.model_id`, `RunStageManifest.run_id`, `RunStageManifest.stage`, `RunStageManifest.inputs`, `RunStageManifest.outputs`, `RunStageManifest.tool_versions`, `RunStageManifest.parameters`, `RunStageManifest.seed`, `RunStageManifest.git`, `RunStageManifest.timestamp_utc`, `RunStageManifest.duration_sec`, `RunStageManifest.rerun_comparison`, `ArtifactDigest.name`, `ArtifactDigest.path_rel`, `ArtifactDigest.sha256`, `ArtifactDigest.size_bytes`, `GitProvenance.commit_sha`, `GitProvenance.dirty`, `RerunComparison.reference_run_id`, `RerunComparison.output_hashes_matched`, `RerunComparison.mismatched_files`) per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/provenance.py`
- [X] T007 [P] Implement `StructuredError` (`StructuredError.schema_version`, `StructuredError.stage`, `StructuredError.op_name_if_known`, `StructuredError.message`, `StructuredError.log_excerpt`, `StructuredError.remediation`) and `ConvertCliEnvelope` (`ConvertCliEnvelope.schema_version`, `ConvertCliEnvelope.command`, `ConvertCliEnvelope.ok`, `ConvertCliEnvelope.data`, `ConvertCliEnvelope.error`) per [data-model.md](data-model.md) with `EdgeForgeConvertError` exception mapping in `packages/core/src/edgeforge_core/errors.py`
- [X] T008 [P] Implement content-addressed artifact store (`artifacts/.cas/sha256/`) with same-filesystem temp write, `os.fsync`, atomic `os.replace`, and SHA-256 verification helpers in `packages/core/src/edgeforge_core/store.py`
- [X] T009 Implement `StageWorkerRequest` (`StageWorkerRequest.schema_version`, `StageWorkerRequest.stage`, `StageWorkerRequest.model_id`, `StageWorkerRequest.run_id`, `StageWorkerRequest.seed`, `StageWorkerRequest.entrypoint`, `StageWorkerRequest.weights_path`, `StageWorkerRequest.input_shape_nhwc`, `StageWorkerRequest.input_dtype`, `StageWorkerRequest.layout_source`, `StageWorkerRequest.opset`, `StageWorkerRequest.parity_atol`, `StageWorkerRequest.input_artifact_path`, `StageWorkerRequest.parity_samples_npy_path`, `StageWorkerRequest.reference_outputs_npy_path`, `StageWorkerRequest.output_artifact_path`, `StageWorkerRequest.parity_report_path`, `StageWorkerRequest.log_file_path`) and `WorkerJsonLineEvent` (`WorkerJsonLineEvent.event`, `WorkerJsonLineEvent.stage`, `WorkerJsonLineEvent.timestamp_utc`, `WorkerJsonLineEvent.payload`) per [data-model.md](data-model.md) plus `shell=False` subprocess executor in `packages/core/src/edgeforge_core/stages/runner.py`
- [X] T010 [P] Create shared pytest fixtures (`tmp_path` artifact store, deterministic tiny PyTorch CNN generator, broken-op model generator, worker Python selector) in `packages/core/tests/conftest.py`

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 - Convert a Curated Zoo Model to Validated FP32 TFLite (Priority: P1) 🎯 MVP

**Goal**: Deliver end-to-end `edgeforge convert <model_id>` (human and `--json`) and `edgeforge_core.facade.run_stage(..., "convert")` orchestrating `source_to_onnx` (`torch-export`) and `onnx_to_tflite_fp32` (`tf-convert`), verifying 16-sample numerical parity at each boundary, and emitting contract-validated `run-record` and `core-facade` artifacts.

**Independent Test**: Run `edgeforge convert` (human and `--json`) in an isolated environment without web/API servers using the tiny CNN fixture (`pytest -m "not gpu and not slow"`) and real `mobilenetv2_035_96` (`pytest -m gpu`), confirming valid FP32 `.tflite`, `parity_report.json`, and `manifest.json` outputs conforming to `run-record` and `core-facade`.

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T011 [P] [US1] Write produced `run-record` contract tests validating `source_to_onnx`, `onnx_to_tflite_fp32`, and `convert` manifests against `../../contracts/run-record/schemas/manifest.schema.json` in `packages/core/tests/contract/test_run_record_contract.py`
- [X] T012 [P] [US1] Write produced `core-facade` contract tests validating `edgeforge convert --json` and `edgeforge_core.facade.run_stage` envelopes against `../../contracts/core-facade/schemas/cli-convert.schema.json` in `packages/core/tests/contract/test_core_facade_contract.py`
- [X] T013 [P] [US1] Write fast end-to-end tiny-CNN conversion integration test (verifying 16-sample parity at `source_to_onnx` and `onnx_to_tflite_fp32`, CAS blobs, and human/`--json` CLI output) in `packages/core/tests/integration/test_convert_tiny_cnn.py`
- [X] T014 [P] [US1] Write `@pytest.mark.gpu` real `mobilenetv2_035_96` conversion and 16-sample numerical parity integration test in `packages/core/tests/integration/test_mobilenetv2_gpu.py`

### Implementation for User Story 1

- [X] T015 [P] [US1] Implement curated model entrypoint factories (`mobilenetv2_035_96` PyTorch MobileNetV2 width_mult 0.35 and tiny CNN test model) in `packages/core/src/edgeforge_core/zoo/entrypoints.py`
- [X] T016 [P] [US1] Author curated YAML manifest for `mobilenetv2_035_96` (`NCHW` source, `[1, 96, 96, 3]` canonical `NHWC`, `opset: 17`, `parity_atol: 0.0001`, `committed_to_repo: false`) in `packages/core/zoo/models/mobilenetv2_035_96.yaml`
- [X] T017 [P] [US1] Implement `torch-export` subprocess worker (`source_to_onnx`: PyTorch ONNX export, `onnx.checker.check_model`, `onnx.shape_inference.infer_shapes`, 16-sample PyTorch vs. ONNX Runtime parity, JSON-lines `stdout` protocol) in `packages/core/src/edgeforge_core/workers/torch_export_worker.py`
- [X] T018 [P] [US1] Implement `tf-convert` subprocess worker (`onnx_to_tflite_fp32`: `onnx2tf` / `TFLiteConverter` `NCHW -> NHWC` conversion, 16-sample ONNX Runtime vs. TFLite FP32 CPU interpreter parity, JSON-lines `stdout` protocol) in `packages/core/src/edgeforge_core/workers/tf_convert_worker.py`
- [X] T019 [US1] Implement two-stage conversion orchestrator (`source_to_onnx` -> `onnx_to_tflite_fp32`, seeded 16-sample tensor preparation via manifest preprocessing, CAS artifact storage, and stage/aggregate `manifest.json` emission) in `packages/core/src/edgeforge_core/stages/convert.py`
- [X] T020 [US1] Implement public Python facade (`run_stage` supporting `"convert"`, `list_models`, and `doctor` toolchain check) returning `core-facade` envelopes in `packages/core/src/edgeforge_core/facade.py`
- [X] T021 [US1] Implement standalone Typer CLI `edgeforge convert <model_id>` (`--seed`, `--force`, `--json`) supporting human summary and single-JSON-object `--json` output in `packages/core/src/edgeforge_core/cli.py`

**Checkpoint**: At this point, User Story 1 is functional and independently testable (MVP ready).

---

## Phase 4: User Story 2 - Manifest Validation and Single-Source Preprocessing (Priority: P1)

**Goal**: Enforce strict typed validation of YAML zoo manifests (`ZOO-4`, `ZOO-1` PyTorch & Keras schema support) and establish the single manifest-driven NumPy preprocessing path verified by `golden-vectors` (`ZOO-5`).

**Independent Test**: Run `pytest tests/contract/test_zoo_manifest_contract.py tests/contract/test_golden_vectors_contract.py tests/unit/test_manifest.py` to verify invalid manifests fail with exact field diagnostics before conversion and preprocessing matches all golden reference vectors within tolerances.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T022 [P] [US2] Write consumed `zoo-manifest` contract tests validating valid (`pytorch`, `keras`) and invalid YAML manifests against `../../contracts/zoo-manifest/schemas/model-manifest.schema.json` in `packages/core/tests/contract/test_zoo_manifest_contract.py`
- [X] T023 [P] [US2] Write consumed `golden-vectors` contract tests verifying `edgeforge_core.preprocess` outputs against `../../contracts/golden-vectors/fixtures/valid/preprocess-vector--*.json` in `packages/core/tests/contract/test_golden_vectors_contract.py`
- [X] T024 [P] [US2] Write unit tests covering field-level manifest rejection (missing license, `committed_to_repo: true`, overlapping `calibration`/`evaluation` datasets, non-positive `parity_atol`, channel mismatch) in `packages/core/tests/unit/test_manifest.py`

### Implementation for User Story 2

- [X] T025 [P] [US2] Implement `ZooModelManifest` (`ZooModelManifest.schema_version`, `ZooModelManifest.id`, `ZooModelManifest.display_name`, `ZooModelManifest.task`, `ZooModelManifest.source`, `ZooModelManifest.input`, `ZooModelManifest.preprocess`, `ZooModelManifest.output`, `ZooModelManifest.datasets`, `ZooModelManifest.metrics`, `ZooModelManifest.quantization`, `ZooModelManifest.export`, `SourceSpec.framework`, `SourceSpec.entrypoint`, `SourceSpec.weights`, `SourceSpec.license`, `SourceSpec.weights.location`, `SourceSpec.weights.location_type`, `SourceSpec.weights.sha256`, `SourceSpec.weights.committed_to_repo`, `InputSpec.shape`, `InputSpec.dtype`, `InputSpec.layout_source`, `PreprocessSpec.resize_mode`, `PreprocessSpec.keep_aspect`, `PreprocessSpec.color_order`, `PreprocessSpec.mean`, `PreprocessSpec.std`, `PreprocessSpec.scale`, `OutputSpec.kind`, `OutputSpec.num_classes`, `OutputSpec.labels`, `DatasetsSpec.calibration`, `DatasetsSpec.evaluation`, `DatasetSplit.path`, `DatasetSplit.split`, `DatasetSplit.count`, `DatasetSplit.seed`, `QuantizationSpec.default_modes`, `QuantizationSpec.io_type`, `ExportSpec.opset`, `ExportSpec.mcu_targets`, `ExportSpec.parity_atol`) per [data-model.md](data-model.md) with YAML loading and field-level `StructuredError(stage="zoo")` reporting in `packages/core/src/edgeforge_core/manifest.py`
- [X] T026 [P] [US2] Implement `GoldenPreprocessVector` (`GoldenPreprocessVector.schema_version`, `GoldenPreprocessVector.vector_id`, `GoldenPreprocessVector.input_image`, `GoldenPreprocessVector.preprocess`, `GoldenPreprocessVector.expected_tensor`, `GoldenPreprocessVector.tolerance`, `GoldenInputImage.width`, `GoldenInputImage.height`, `GoldenInputImage.channels`, `GoldenInputImage.color_order`, `GoldenInputImage.dtype`, `GoldenInputImage.data`, `GoldenPreprocessConfig.resize_mode`, `GoldenPreprocessConfig.target_height`, `GoldenPreprocessConfig.target_width`, `GoldenPreprocessConfig.keep_aspect`, `GoldenPreprocessConfig.color_order`, `GoldenPreprocessConfig.mean`, `GoldenPreprocessConfig.std`, `GoldenPreprocessConfig.scale`, `GoldenExpectedTensor.shape`, `GoldenExpectedTensor.dtype`, `GoldenExpectedTensor.data`, `ToleranceSpec.atol`, `ToleranceSpec.rtol`) per [data-model.md](data-model.md) and the single manifest-driven NumPy preprocessing path plus 16-sample deterministic input generator in `packages/core/src/edgeforge_core/preprocess.py`

**Checkpoint**: User Stories 1 AND 2 both pass contract, unit, and conversion checks independently.

---

## Phase 5: User Story 3 - Actionable Failure Diagnostics and Atomic Rollback on Errors (Priority: P2)

**Goal**: Ensure every conversion, validation, or parity failure surfaces an actionable `StructuredError` (identifying `stage`, `op_name_if_known`, bounded `log_excerpt`, and `remediation` with zero raw tracebacks) and cleans up all temp files so zero half-written artifacts exist.

**Independent Test**: Run `pytest tests/unit/test_store.py tests/unit/test_errors.py tests/unit/test_subprocess_runner.py tests/integration/test_convert_failures.py` using deliberately broken models and mid-write fault injection, verifying actionable error payloads and clean artifact directories.

### Tests for User Story 3

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T027 [P] [US3] Write unit tests for atomic temp-file writes, mid-write fault injection, and clean rollback with zero partial CAS files in `packages/core/tests/unit/test_store.py`
- [X] T028 [P] [US3] Write unit tests for converter op-name regex extraction, 40-line / 4 KB log excerpt truncation, and `shell=False` command validation in `packages/core/tests/unit/test_errors.py` and `packages/core/tests/unit/test_subprocess_runner.py`
- [X] T029 [P] [US3] Write integration tests using deliberately broken models (unsupported operator in `source_to_onnx` / `onnx_to_tflite_fp32`, `NaN`/`Inf` output, and parity threshold violation) asserting valid `StructuredError`, zero raw tracebacks, and zero partial artifacts in `packages/core/tests/integration/test_convert_failures.py`

### Implementation for User Story 3

- [X] T030 [US3] Implement converter diagnostic log parsers (`torch.onnx`, `onnx.checker`, `onnx2tf`, `TFLiteConverter`) and parity/non-finite diagnostic formatters populating `StructuredError.stage`, `StructuredError.op_name_if_known`, `StructuredError.log_excerpt`, and `StructuredError.remediation` per [data-model.md](data-model.md) in `packages/core/src/edgeforge_core/errors.py`
- [X] T031 [US3] Implement staging workspace cleanup and atomic `error.json` + `stage.log` failure persistence without touching CAS blobs in `packages/core/src/edgeforge_core/store.py` and `packages/core/src/edgeforge_core/stages/convert.py`

**Checkpoint**: Failure paths produce actionable diagnostics and leave the artifact store uncorrupted.

---

## Phase 6: User Story 4 - Resumable Stages, Determinism, and `--force` Override (Priority: P2)

**Goal**: Key sub-stage caching by canonical `stage_input_hash` so unchanged re-runs skip completed stages (including partial resume after stage-2 failure), support `--force` recomputation, guarantee identical parity metrics for identical inputs + seed, and populate `rerun_comparison`.

**Independent Test**: Run `pytest tests/integration/test_convert_resumability.py` to verify stage skip on second run, partial resume from `onnx_to_tflite_fp32`, cache invalidation on manifest/seed/`toolchain.lock` change, and identical parity metrics + `rerun_comparison` under `--force`.

### Tests for User Story 4

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T032 [P] [US4] Write integration tests for stage skip on unchanged re-run, partial resume after stage-2 fix, cache invalidation on seed/manifest/toolchain changes, `--force` override, deterministic metrics, and `rerun_comparison` in `packages/core/tests/integration/test_convert_resumability.py`

### Implementation for User Story 4

- [X] T033 [US4] Implement canonical `stage_input_hash` computation (over input artifact SHA-256s, manifest preprocess/export config, pinned `toolchain.lock` versions, and `seed`) and verified CAS cache-index lookup in `packages/core/src/edgeforge_core/store.py`
- [X] T034 [US4] Implement per-sub-stage cache skipping (`parameters.cache_hit`), `--force` bypass, deterministic worker seeding, and `RunStageManifest.rerun_comparison` comparison against the prior completed run in `packages/core/src/edgeforge_core/stages/convert.py` and `packages/core/src/edgeforge_core/provenance.py`

**Checkpoint**: All four user stories work independently and pass their acceptance criteria.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Static boundary/security enforcement and full quality-gate validation across `packages/core`.

- [X] T035 [P] Add static AST import-boundary and security test rejecting web/FastAPI imports in `edgeforge_core`, rejecting `torch`/`tensorflow`/`onnx2tf` imports in non-worker `core` modules, and rejecting `shell=True` subprocess calls in `packages/core/tests/unit/test_import_boundaries.py`
- [X] T036 Run final validation gates (`mypy --strict src tests`, `ruff check src tests`, `pytest -m "not gpu and not slow"`, and `make contracts-check`) per [quickstart.md](quickstart.md)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Starts immediately. `T001`–`T003` land the prerequisite additive `1.1.0` commit in `../../contracts/` (`make contracts-check` MUST pass before code tasks). `T004`–`T005` initialize `packages/core/`.
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories (`T006`–`T010`).
- **User Stories (Phases 3–6)**: All depend on Foundational (Phase 2).
  - **US1 (Phase 3, P1)** & **US2 (Phase 4, P1)**: Both are P1 core foundations. `US2` tasks (`T025` `manifest.py`, `T026` `preprocess.py`) are cleanly parallelizable with `US1` leaf tasks (`T015`–`T018`) and are consumed by `T019` (`stages/convert.py`); test suites for `US2` (`T022`–`T024`) execute independently of `US1`.
  - **US3 (Phase 5, P2)** & **US4 (Phase 6, P2)**: Build incrementally on Phase 2 and `US1`'s `stages/convert.py` and `store.py`, each independently testable via dedicated failure and resumability suites.
- **Polish (Phase 7)**: Depends on Phases 3–6 completion (`T035`–`T036`).

### User Story Dependencies

- **User Story 1 (P1)**: Depends on Phase 2 (and imports `manifest.py`/`preprocess.py` from `US2` at `T019`).
- **User Story 2 (P1)**: Depends strictly on Phase 2 only — zero dependency on `US1` workers or CLI.
- **User Story 3 (P2)**: Depends on Phase 2 + `US1` orchestrator (`T019`); tests broken-model failures independently.
- **User Story 4 (P2)**: Depends on Phase 2 + `US1` orchestrator (`T019`); tests caching, `--force`, and determinism independently.

### Within Each User Story

- Tests (`contract/`, `unit/`, `integration/`) MUST be written and confirmed failing before implementing production modules.
- Models and worker scripts precede the orchestrator (`stages/convert.py`).
- Orchestrator precedes public facade (`facade.py`) and CLI (`cli.py`).

---

## Parallel Examples

### Parallel Example: Foundational Phase (Phase 2)

```bash
# Run independent foundational modules in parallel after Phase 1:
Task: "T006 [P] provenance.py (ToolchainLock, ParityReport, RunStageManifest)"
Task: "T007 [P] errors.py (StructuredError, ConvertCliEnvelope)"
Task: "T008 [P] store.py (atomic CAS artifact store)"
Task: "T010 [P] tests/conftest.py (shared tiny-CNN & broken-op fixtures)"
```

### Parallel Example: User Story 1 & User Story 2 Tests (Write First)

```bash
# Launch all P1 contract and unit tests before writing implementation:
Task: "T011 [P] [US1] tests/contract/test_run_record_contract.py"
Task: "T012 [P] [US1] tests/contract/test_core_facade_contract.py"
Task: "T013 [P] [US1] tests/integration/test_convert_tiny_cnn.py"
Task: "T014 [P] [US1] tests/integration/test_mobilenetv2_gpu.py"
Task: "T022 [P] [US2] tests/contract/test_zoo_manifest_contract.py"
Task: "T023 [P] [US2] tests/contract/test_golden_vectors_contract.py"
Task: "T024 [P] [US2] tests/unit/test_manifest.py"
```

### Parallel Example: User Story 1 & User Story 2 Leaf Modules

```bash
# Launch isolated workers, entrypoints, YAML manifest, and US2 manifest/preprocess in parallel:
Task: "T015 [P] [US1] src/edgeforge_core/zoo/entrypoints.py"
Task: "T016 [P] [US1] zoo/models/mobilenetv2_035_96.yaml"
Task: "T017 [P] [US1] src/edgeforge_core/workers/torch_export_worker.py"
Task: "T018 [P] [US1] src/edgeforge_core/workers/tf_convert_worker.py"
Task: "T025 [P] [US2] src/edgeforge_core/manifest.py"
Task: "T026 [P] [US2] src/edgeforge_core/preprocess.py"
```

---

## Implementation Strategy

### MVP First (User Stories 1 & 2 — P1 Core Conversion & Validation)

1. Complete Phase 1 (`T001`–`T005`): land additive `1.1.0` `contracts/` update (`make contracts-check` passes) and initialize `packages/core/`.
2. Complete Phase 2 (`T006`–`T010`): core provenance, errors, atomic CAS store, subprocess runner, and test fixtures.
3. Implement `US2` (`T022`–`T026`) alongside `US1` leaf modules (`T015`–`T018`), then wire `US1` orchestrator, facade, and CLI (`T019`–`T021`).
4. **STOP and VALIDATE**: Run `pytest -m "not gpu and not slow"` for `US1` + `US2` tests and verify `edgeforge convert` works end-to-end.

### Incremental Delivery

1. Add Phase 5 (`US3`: `T027`–`T031`) for actionable failure diagnostics and atomic rollback verification.
2. Add Phase 6 (`US4`: `T032`–`T034`) for input-hash resumability, `--force`, determinism, and `rerun_comparison`.
3. Finish with Phase 7 (`T035`–`T036`): static boundary/security tests, `mypy --strict`, `ruff`, and full `quickstart.md` validation (plus `@pytest.mark.gpu` on GPU hosts).

---

## Notes

- All `[P]` tasks operate on disjoint files with no unfulfilled dependencies.
- Every constrained entity field in [data-model.md](data-model.md) is cited explicitly in its implementing task (`T006`, `T007`, `T009`, `T025`, `T026`, `T030`, `T034`).
- Default CI executes `pytest -m "not gpu and not slow"` using tiny-CNN and broken-op fixtures; real `mobilenetv2_035_96` parity tests remain isolated behind `@pytest.mark.gpu`.

---

## Phase 8: Convergence

- [ ] T037 CRITICAL: Align `facade.doctor()`, `cli.doctor_cmd()`, and `facade.list_models()` / `cli.zoo_list_cmd()` with `../../contracts/core-facade/schemas/cli-doctor.schema.json` and `cli-zoo-list.schema.json` (`tools.<name>` as `{available, version}`, `checks[].status` in `{ok, warn, fail}`, structured error handling when `toolchain.lock` or a zoo manifest is invalid) in `packages/core/src/edgeforge_core/facade.py` and `packages/core/src/edgeforge_core/cli.py`, and add schema validation tests in `packages/core/tests/contract/test_core_facade_contract.py` per Constitution X (contradicts)
- [ ] T038 CRITICAL: Redirect framework `stdout`/`stderr` to `log_file_path` and emit progress/log events inside `_run_torch_export` (`packages/core/src/edgeforge_core/workers/torch_export_worker.py`) and `_run_tf_convert` (`packages/core/src/edgeforge_core/workers/tf_convert_worker.py`) so worker `stdout` carries strictly JSON-lines, and update `packages/core/src/edgeforge_core/stages/runner.py` to combine worker error excerpts with `stage.log`/`stderr` for operator extraction, atomically persist captured `stderr`/stray output to `stage.log` on crashes, and reject or log non-JSON stdout pollution with tests in `packages/core/tests/unit/test_subprocess_runner.py` per Constitution II & IX (contradicts)
- [ ] T039 CRITICAL: Validate `run_id` against `SAFE_ID_PATTERN` and `seed >= 0` at entry to `run_convert_stage()` in `packages/core/src/edgeforge_core/stages/convert.py` before creating any run directory, `.tmp` scratch files, or `error.json` (returning `StructuredError(stage="zoo")` with zero filesystem side effects) and add path-traversal `run_id` and negative `seed` regression tests in `packages/core/tests/integration/test_convert_failures.py` per Root Constitution IX (contradicts)
- [ ] T040 Resolve the `mobilenetv2_035_96` checkpoint/architecture shape mismatch across `packages/core/zoo/models/mobilenetv2_035_96.yaml`, `packages/core/src/edgeforge_core/zoo/entrypoints.py`, `packages/core/src/edgeforge_core/stages/runner.py`, and `packages/core/src/edgeforge_core/workers/torch_export_worker.py` (align declared weights/shape-checked loading so `width_mult=0.35` with `num_classes` from the manifest loads without PyTorch `size mismatch`, pass `num_classes` in `StageWorkerRequest`, and expose the `mobilenetv2_035_96` symbol matching `source.entrypoint`) per FR-002 (contradicts)
- [ ] T041 Ensure deliberately broken test models (`broken_tflite_op_test`, `broken_parity_mismatch_test`, `broken_nan_output_test`) reliably trigger their expected stage/op/parity/NaN failures when real `torch-export` and `tf-convert` dependencies are installed (not only in lightweight fixture mode) and enforce `if not report.passed:` in `_run_fixture_export` in `packages/core/src/edgeforge_core/workers/torch_export_worker.py` and `packages/core/src/edgeforge_core/workers/tf_convert_worker.py`, with unit tests covering real-stack failure branches in `packages/core/tests/unit/test_errors.py` or `packages/core/tests/integration/test_convert_failures.py` per US3/AC1 & US3/AC2 (partial)
- [ ] T042 Populate `rerun_comparison` on `source_to_onnx/manifest.json` and `onnx_to_tflite_fp32/manifest.json` (in addition to `convert/manifest.json`), select the prior reference manifest chronologically by `timestamp_utc` rather than lexicographical `run_id` in `packages/core/src/edgeforge_core/stages/convert.py`, include `"python"` in `tool_versions` on every stage manifest, and verify sub-stage `rerun_comparison`, custom non-alphabetical `run_id` ordering, and `"python"` version presence in `packages/core/tests/contract/test_run_record_contract.py` and `packages/core/tests/integration/test_convert_resumability.py` per FR-008 & FR-011 (partial)
- [ ] T043 Include `manifest.preprocess` (or parity sample digest) in `onnx_to_tflite_fp32`'s `stage_input_hash` and include `python_version` and `core` environment pins from `toolchain.lock` in both sub-stage cache keys in `packages/core/src/edgeforge_core/stages/convert.py`, and add cache-invalidation tests for preprocessing constant edits and `toolchain.lock` `python_version` bumps in `packages/core/tests/integration/test_convert_resumability.py` per FR-010 (partial)
- [ ] T044 Pass deterministic seed and single-thread environment variables (`PYTHONHASHSEED`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `TF_DETERMINISTIC_OPS`) via a controlled environment allowlist in `packages/core/src/edgeforge_core/stages/runner.py`, seed `random`/`numpy`/`torch`/`tf` from `req.seed` inside `torch_export_worker.py` and `tf_convert_worker.py`, and verify deterministic worker env vars in `packages/core/tests/unit/test_subprocess_runner.py` per plan: subprocess-stage-protocol §1 & T034 (partial)
- [ ] T045 Vectorize color conversion, resize (`nearest`, `bilinear`, `letterbox`), affine normalization, and `NHWC -> NCHW` transposition in `packages/core/src/edgeforge_core/preprocess.py` using NumPy arrays (accepting both nested lists and `np.ndarray` while preserving exact `golden-vectors` float32 parity) per plan: research Decision 4 & T026 (partial)
- [ ] T046 Add strict Pydantic validators to `ParityReport` in `packages/core/src/edgeforge_core/provenance.py` enforcing finite `max_abs_diff`/`mean_abs_diff` (`allow_inf_nan=False`), `failing_sample_indices` within `0..15`, and consistency of `passed == (all_finite and max_abs_diff <= threshold_atol and len(failing_sample_indices) == 0)`, with unit tests in `packages/core/tests/unit/test_errors.py` per data-model.md §3.1 & T006 (partial)
