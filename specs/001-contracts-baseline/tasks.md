---

description: "Actionable, dependency-ordered task list for EdgeForge Studio contracts baseline"
---

# Tasks: EdgeForge Studio Contracts Baseline

**Input**: Design documents from `/specs/001-contracts-baseline/`

**Prerequisites**: `plan.md` (required), `spec.md` (required for user stories), `research.md`, `data-model.md`, `contracts/validation-runner.md`, `quickstart.md`

**Tests**: Validation tests (`contracts/tools/test_contracts.py` and `contracts/tools/test_validator_self.py`) ARE explicitly requested by the specification and plan (`make contracts-check` running Python 3.11 validation through `pytest`).

**Organization**: Tasks are grouped by user story (P1 → P2) to enable independent implementation, parallel authoring across contracts, and incremental verification. Zero component implementation code (`core`, `api`, `web`, `edge`) is in scope.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (`[US1]`, `[US2]`, `[US3]`, `[US4]`) — used only in User Story phases
- All file paths are repository-relative

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize repository-level contract tooling metadata, `make contracts-check` entry point, and the eight contract directories under `contracts/`.

- [X] T001 Create directory scaffolding for `contracts/tools/` and all eight contract packages (`contracts/run-record`, `contracts/bench-report`, `contracts/golden-vectors`, `contracts/model-metadata`, `contracts/zoo-manifest`, `contracts/core-facade`, `contracts/api-openapi`, `contracts/pi-agent`) with `schemas/`, `fixtures/valid/`, and `fixtures/invalid/` subdirectories per `specs/001-contracts-baseline/plan.md`
- [X] T002 Create pinned validation-only dependency list (`jsonschema[format-nongpl]>=4.23`, `referencing>=0.35`, `openapi-spec-validator>=0.7`, `PyYAML>=6.0`, `pytest>=8.0`) in `contracts/tools/requirements.txt`
- [X] T003 [P] Create root `pyproject.toml` with Python `>=3.11` metadata, contracts validation dependency group, and `[tool.pytest.ini_options]` configured for `contracts/tools`
- [X] T004 [P] Create root `Makefile` defining the `.PHONY: contracts-check` CI target executing `$(PYTEST) -v contracts/tools/test_contracts.py`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Build the offline local `$ref` registry loader and `CONTRACT.md` governance metadata parser required before user-story validation and contract authoring can be verified.

**⚠️ CRITICAL**: No user story validation can run until this phase is complete.

- [X] T005 Implement offline local JSON Schema Draft 2020-12 and OpenAPI 3.1 `components.schemas` loader into a shared `referencing.Registry` (using `yaml.safe_load` and local `https://edgeforge.local/contracts/<name>/...` `$id` URIs) in `contracts/tools/validate_contracts.py` per `specs/001-contracts-baseline/contracts/validation-runner.md`
- [X] T006 Implement `CONTRACT.md` governance parser verifying single valid owner (`core`, `api`, `web`, `edge`, or `contracts`), non-empty consumers, SemVer `Schema Version`, and all six required `##` sections (`Purpose`, `Owner`, `Consumers`, `Versioning Rule`, `Invariants`, `Error Semantics`) in `contracts/tools/validate_contracts.py`

**Checkpoint**: Offline registry and `CONTRACT.md` governance parser are ready; user story work can begin.

---

## Phase 3: User Story 1 - Establish Uniform Contract Governance and Automated Validation Gate (Priority: P1) 🎯 MVP

**Goal**: Deliver the complete Python 3.11 offline contract validation engine, parametrized pytest suite, validator self-tests, and `make contracts-check` CI gate so every contract, schema, OpenAPI spec, `CONTRACT.md`, and valid/invalid fixture is verified automatically with actionable diagnostics.

**Independent Test**: Run `pytest -v contracts/tools/test_validator_self.py` to prove the validation gate rejects missing owners, malformed schemas, broken valid fixtures, and unexpectedly passing invalid fixtures with clear error messages; once contracts are added, `make contracts-check` validates all 8 packages offline in under 15 seconds.

### Implementation for User Story 1

- [X] T007 [US1] Implement JSON Schema Draft 2020-12 meta-validation (`Draft202012Validator.check_schema`), OpenAPI 3.1 validation (`OpenAPIV31SpecValidator`, unique `operationId` enforcement, `info.version` alignment), and deterministic `<target>--<case>.{json,yaml}` fixture discovery and validation with clear JSON-path diagnostics in `contracts/tools/validate_contracts.py`
- [X] T008 [US1] Implement validator-level semantic invariant hooks (`zoo-manifest` calibration/evaluation dataset disjointness check and `yolo-nms-vector` bounding-box `x2 >= x1`, `y2 >= y1` check) and standalone CLI entry point (`--verbose`, exit codes 0/1) in `contracts/tools/validate_contracts.py`
- [X] T009 [US1] Implement parametrized pytest suite asserting the 8-contract inventory, `CONTRACT.md` governance rules, schema/OpenAPI structural validity, valid fixture conformance, and invalid fixture rejection with non-empty diagnostic messages in `contracts/tools/test_contracts.py`
- [X] T010 [P] [US1] Implement unit self-tests (using `tmp_path` synthetic fixtures) verifying that `validate_contracts.py` fails clearly when an invalid fixture unexpectedly passes, when `CONTRACT.md` omits or duplicates owners, or when a fixture references an unknown target schema in `contracts/tools/test_validator_self.py`

**Checkpoint**: User Story 1 validation gate and self-tests are complete and independently testable via `pytest -v contracts/tools/test_validator_self.py`.

---

## Phase 4: User Story 2 - Define Core Pipeline, Model Zoo, and Firmware Export Contracts (Priority: P1)

**Goal**: Author and fixture-test the three core pipeline contracts (`run-record`, `zoo-manifest`, `model-metadata`) capturing provenance, conversion vs quantization accuracy loss, dual labeled static MCU arena estimates, separate Flash footprint, canonical NHWC + single-source-of-truth preprocessing, MCU target profiles, and firmware bundle `mcu_ready` semantics.

**Independent Test**: Run `pytest -v contracts/tools/test_contracts.py -k "run-record or zoo-manifest or model-metadata"` and confirm all schemas, `CONTRACT.md` headers, valid fixtures, and invalid fixtures pass their expected validation outcomes.

### `run-record` Contract (Owner: `core`; Consumers: `api`, `web`)

- [X] T011 [P] [US2] Author `contracts/run-record/CONTRACT.md` declaring owner `core`, consumers `api, web`, `Schema Version: 1.0.0`, canonical artifact layout `artifacts/<model_id>/<run_id>/<stage>/...`, SemVer versioning rule, provenance/honesty invariants, and error semantics
- [X] T012 [P] [US2] Create `contracts/run-record/schemas/manifest.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`CommonPrimitives.schema_version`, `CommonPrimitives.sha256`, `CommonPrimitives.safe_id`, `CommonPrimitives.utc_timestamp`, `StageManifest.schema_version`, `StageManifest.model_id`, `StageManifest.run_id`, `StageManifest.stage`, `StageManifest.inputs`, `StageManifest.outputs`, `StageManifest.tool_versions`, `StageManifest.parameters`, `StageManifest.seed`, `StageManifest.git`, `StageManifest.timestamp_utc`, `StageManifest.duration_sec`, `StageManifest.rerun_comparison`)
- [X] T013 [P] [US2] Create `contracts/run-record/schemas/evaluation.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`CommonPrimitives.variant`, `EvaluationReport.schema_version`, `EvaluationReport.model_id`, `EvaluationReport.run_id`, `EvaluationReport.task`, `EvaluationReport.execution_device`, `EvaluationReport.dataset_provenance`, `EvaluationReport.conversion_loss`, `EvaluationReport.variants`)
- [X] T014 [P] [US2] Create `contracts/run-record/schemas/profile.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`CommonPrimitives.op_classification`, `CommonPrimitives.target_verdict`, `StaticProfileReport.schema_version`, `StaticProfileReport.model_id`, `StaticProfileReport.run_id`, `StaticProfileReport.variant`, `StaticProfileReport.model_sha256`, `StaticProfileReport.analysis_mode`, `StaticProfileReport.estimate_disclaimer`, `StaticProfileReport.tflm_ops_list_version`, `StaticProfileReport.model_file_size_bytes`, `StaticProfileReport.parameter_count`, `StaticProfileReport.total_buffer_bytes`, `StaticProfileReport.operators`, `StaticProfileReport.tensors`, `StaticProfileReport.arena_estimates`, `StaticProfileReport.flash_estimate`, `StaticProfileReport.target_verdicts`)
- [X] T015 [US2] Create valid fixtures (`manifest--convert-first-run.json`, `manifest--convert-rerun-match.json`, `evaluation--mobilenetv2.json`, `evaluation--yolov8n-fallback.json`, `profile--mobilenetv2-int8.json`) in `contracts/run-record/fixtures/valid/` and invalid fixtures (`manifest--missing-git-commit.json`, `evaluation--missing-conversion-loss.json`, `profile--missing-planned-arena.json`, `profile--flash-folded-into-arena.json`) in `contracts/run-record/fixtures/invalid/`

### `zoo-manifest` Contract (Owner: `core`; Consumer: `api`)

- [X] T016 [P] [US2] Author `contracts/zoo-manifest/CONTRACT.md` declaring owner `core`, consumer `api`, `Schema Version: 1.0.0`, single-source-of-truth preprocessing rule, non-committed weights and `AGPL-3.0` licensing disclosure, disjoint calibration/evaluation invariant, SemVer versioning rule, and error semantics
- [X] T017 [P] [US2] Create `contracts/zoo-manifest/schemas/model-manifest.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`ModelManifest.schema_version`, `ModelManifest.id`, `ModelManifest.display_name`, `ModelManifest.task`, `ModelManifest.source`, `ModelManifest.input`, `ModelManifest.preprocess`, `ModelManifest.output`, `ModelManifest.datasets`, `ModelManifest.metrics`, `ModelManifest.quantization`, `ModelManifest.export`)
- [X] T018 [P] [US2] Create `contracts/zoo-manifest/schemas/mcu-target.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`McuTargetProfile.schema_version`, `McuTargetProfile.name`, `McuTargetProfile.core`, `McuTargetProfile.total_flash_bytes`, `McuTargetProfile.total_sram_bytes`, `McuTargetProfile.reserved_sram_pct`, `McuTargetProfile.cmsis_nn_available`, `McuTargetProfile.dsp_available`)
- [X] T019 [US2] Create valid YAML fixtures (`model-manifest--mobilenetv2.yaml`, `model-manifest--yolov8n.yaml`, `model-manifest--dscnn.yaml`, `mcu-target--cortex-m7-1m.yaml`) in `contracts/zoo-manifest/fixtures/valid/` and invalid YAML fixtures (`model-manifest--overlapping-datasets.yaml`, `model-manifest--missing-license.yaml`, `mcu-target--invalid-core.yaml`) in `contracts/zoo-manifest/fixtures/invalid/`

### `model-metadata` Contract (Owner: `core`; Consumers: `edge`, `firmware-users`)

- [X] T020 [P] [US2] Author `contracts/model-metadata/CONTRACT.md` declaring owner `core`, consumers `edge, firmware-users`, `Schema Version: 1.0.0`, static-analysis-only estimate disclosure, `UNSUPPORTED` op → `mcu_ready: false` while permitting export, SemVer versioning rule, and error semantics
- [X] T021 [P] [US2] Create `contracts/model-metadata/schemas/model-metadata.schema.json` (Draft 2020-12) encoding all constrained fields and `if/then` `UNSUPPORTED` op invariant per `specs/001-contracts-baseline/data-model.md` (`FirmwareModelMetadata.schema_version`, `FirmwareModelMetadata.model_id`, `FirmwareModelMetadata.run_id`, `FirmwareModelMetadata.variant`, `FirmwareModelMetadata.model_sha256`, `FirmwareModelMetadata.analysis_mode`, `FirmwareModelMetadata.inputs`, `FirmwareModelMetadata.outputs`, `FirmwareModelMetadata.preprocess`, `FirmwareModelMetadata.labels`, `FirmwareModelMetadata.operators`, `FirmwareModelMetadata.arena_estimates`, `FirmwareModelMetadata.flash_estimate`, `FirmwareModelMetadata.target_verdicts`, `FirmwareModelMetadata.operator_resolver_snippet`, `FirmwareModelMetadata.mcu_ready`, `FirmwareModelMetadata.mcu_ready_reasons`)
- [X] T022 [US2] Create valid fixtures (`model-metadata--dscnn-mcu-ready.json`, `model-metadata--yolov8n-not-mcu-ready.json`) in `contracts/model-metadata/fixtures/valid/` and invalid fixtures (`model-metadata--unsupported-op-marked-ready.json`, `model-metadata--missing-resolver-snippet.json`) in `contracts/model-metadata/fixtures/invalid/`

**Checkpoint**: All three core pipeline/zoo/firmware contracts (`run-record`, `zoo-manifest`, `model-metadata`) validate cleanly with positive and negative fixtures.

---

## Phase 5: User Story 3 - Define Edge Benchmarking and Host-Edge Numerical Parity Contracts (Priority: P1)

**Goal**: Author and fixture-test `bench-report` (Raspberry Pi 5 hardware telemetry with schema-enforced throttled → `INVALID` rule and hash-matching import invariants) and `golden-vectors` (shared preprocessing, YOLO NMS, and int8 quantization vectors owned by `contracts` so `edge` never imports `core`).

**Independent Test**: Run `pytest -v contracts/tools/test_contracts.py -k "bench-report or golden-vectors"` and verify throttled runs marked `VALID` fail schema validation while throttled runs marked `INVALID` pass, and all three numerical parity vector schemas validate their valid/invalid fixtures.

### `bench-report` Contract (Owner: `edge`; Consumers: `core`, `api`, `web`)

- [X] T023 [P] [US3] Author `contracts/bench-report/CONTRACT.md` declaring owner `edge`, consumers `core, api, web`, `Schema Version: 1.0.0`, SHA-256 hash-matching import rule (mismatch rejected), throttled/INVALID flagged-not-hidden invariant, SemVer versioning rule, and error semantics
- [X] T024 [P] [US3] Create `contracts/bench-report/schemas/bench-report.schema.json` (Draft 2020-12) encoding all constrained fields and `if/then` throttled → `INVALID` invariant per `specs/001-contracts-baseline/data-model.md` (`BenchmarkReport.schema_version`, `BenchmarkReport.timestamp_utc`, `BenchmarkReport.device`, `BenchmarkReport.os`, `BenchmarkReport.runtime_versions`, `BenchmarkReport.model`, `BenchmarkReport.config`, `BenchmarkReport.latency_ms`, `BenchmarkReport.preprocess_ms`, `BenchmarkReport.postprocess_ms`, `BenchmarkReport.fps`, `BenchmarkReport.memory_mb`, `BenchmarkReport.thermals`, `BenchmarkReport.throttle_flags`, `BenchmarkReport.provenance`, `BenchmarkReport.validity`, `BenchmarkReport.invalid_reasons`)
- [X] T025 [US3] Create valid fixtures (`bench-report--rpi5-valid.json`, `bench-report--rpi5-throttled-invalid-status.json`) in `contracts/bench-report/fixtures/valid/` and invalid fixtures (`bench-report--throttled-marked-valid.json`, `bench-report--missing-latency-p99.json`) in `contracts/bench-report/fixtures/invalid/`

### `golden-vectors` Contract (Owner: `contracts`; Consumers: `core`, `edge`)

- [X] T026 [P] [US3] Author `contracts/golden-vectors/CONTRACT.md` declaring owner `contracts`, consumers `core, edge` (explicitly enforcing `edge` never imports `core`), `Schema Version: 1.0.0`, numerical tolerance parity rules, synthetic-only fixture hygiene rule, SemVer versioning rule, and error semantics
- [X] T027 [P] [US3] Create `contracts/golden-vectors/schemas/preprocess-vector.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`PreprocessVector.schema_version`, `PreprocessVector.vector_id`, `PreprocessVector.description`, `PreprocessVector.input_image`, `PreprocessVector.preprocess`, `PreprocessVector.expected_tensor`, `PreprocessVector.tolerance`)
- [X] T028 [P] [US3] Create `contracts/golden-vectors/schemas/yolo-nms-vector.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`YoloNmsVector.schema_version`, `YoloNmsVector.vector_id`, `YoloNmsVector.description`, `YoloNmsVector.raw_output`, `YoloNmsVector.params`, `YoloNmsVector.expected_boxes`, `YoloNmsVector.tolerance`)
- [X] T029 [P] [US3] Create `contracts/golden-vectors/schemas/quantize-vector.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`QuantizeVector.schema_version`, `QuantizeVector.vector_id`, `QuantizeVector.description`, `QuantizeVector.scale`, `QuantizeVector.zero_point`, `QuantizeVector.input_float`, `QuantizeVector.expected_int8`, `QuantizeVector.rounding_mode`)
- [X] T030 [US3] Create deterministic synthetic valid fixtures (`preprocess-vector--rgb-2x2-resize.json`, `yolo-nms-vector--two-overlapping-boxes.json`, `quantize-vector--affine-int8.json`) in `contracts/golden-vectors/fixtures/valid/` and invalid fixtures (`preprocess-vector--negative-tolerance.json`, `yolo-nms-vector--invalid-box-coords.json`, `quantize-vector--out-of-int8-range.json`) in `contracts/golden-vectors/fixtures/invalid/`

**Checkpoint**: Edge benchmarking and host-edge numerical parity contracts (`bench-report`, `golden-vectors`) validate cleanly with positive and negative fixtures.

---

## Phase 6: User Story 4 - Define Service Facade, Host API, and Pi Agent Interface Contracts (Priority: P2)

**Goal**: Author and fixture-test `core-facade` (5-function Python surface + 11 CLI `--json` output schemas + structured error schema), `api-openapi` (OpenAPI 3.1.0 `/api/v1` specification + WebSocket event schema for typed TypeScript client generation), and `pi-agent` (OpenAPI 3.1.0 LAN-only single-concurrency benchmark/demo agent preserving manual fallback).

**Independent Test**: Run `pytest -v contracts/tools/test_contracts.py -k "core-facade or api-openapi or pi-agent"` and verify both OpenAPI 3.1 specifications, all 12 `core-facade` schemas, the `ws-event` schema, and all valid/invalid fixtures pass their expected checks.

### `core-facade` Contract (Owner: `core`; Consumer: `api`)

- [X] T031 [P] [US4] Author `contracts/core-facade/CONTRACT.md` declaring owner `core`, consumer `api`, `Schema Version: 1.0.0`, the 5-function stable Python facade (`run_stage`, `get_evaluation`, `get_profile`, `list_models`, `doctor`), strict prohibition against importing `core` internals, CLI `--json` envelope contract, SemVer versioning rule, and structured error semantics
- [X] T032 [P] [US4] Create `contracts/core-facade/schemas/structured-error.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`StructuredError.schema_version`, `StructuredError.stage`, `StructuredError.op_name_if_known`, `StructuredError.message`, `StructuredError.log_excerpt`, `StructuredError.remediation`)
- [X] T033 [P] [US4] Create all 11 CLI `--json` output schemas (`cli-zoo-list.schema.json`, `cli-zoo-show.schema.json`, `cli-convert.schema.json`, `cli-quantize.schema.json`, `cli-evaluate.schema.json`, `cli-profile.schema.json`, `cli-export.schema.json`, `cli-pipeline.schema.json`, `cli-bench-import.schema.json`, `cli-report.schema.json`, `cli-doctor.schema.json`) in `contracts/core-facade/schemas/` referencing `structured-error.schema.json` and encoding `CliEnvelope` fields per `specs/001-contracts-baseline/data-model.md` (`CliEnvelope.schema_version`, `CliEnvelope.command`, `CliEnvelope.ok`, `CliEnvelope.data`, `CliEnvelope.error`)
- [X] T034 [US4] Create valid fixtures (one per schema across `structured-error` and all 11 CLI commands) in `contracts/core-facade/fixtures/valid/` and invalid fixtures (one per schema across `structured-error` and all 11 CLI commands) in `contracts/core-facade/fixtures/invalid/`

### `api-openapi` Contract (Owner: `api`; Consumer: `web`)

- [X] T035 [P] [US4] Author `contracts/api-openapi/CONTRACT.md` declaring owner `api`, consumer `web`, `Schema Version: 1.0.0`, `/api/v1` base path, env-supplied bearer token auth, LAN-only deployment, ID-only parameters (never filesystem paths), single conversion job concurrency with queue, `interrupted` state on API restart, upload limits, WebSocket event stream contract, TypeScript client generation rules, SemVer versioning rule, and error semantics
- [X] T036 [P] [US4] Create `contracts/api-openapi/schemas/ws-event.schema.json` (Draft 2020-12) encoding all constrained fields per `specs/001-contracts-baseline/data-model.md` (`WsEvent.schema_version`, `WsEvent.ts`, `WsEvent.level`, `WsEvent.stage`, `WsEvent.message`, `WsEvent.progress`)
- [X] T037 [P] [US4] Create `contracts/api-openapi/openapi.yaml` (OpenAPI 3.1.0, `jsonSchemaDialect` Draft 2020-12) specifying all `/api/v1` routes (`GET /models`, `GET /models/{id}`, `POST /jobs`, `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `GET /jobs/{id}/logs`, `WS /jobs/{id}/stream` handshake documentation, `GET /runs/{id}/report`, `GET /runs/{id}/profile`, `GET /runs/{id}/export`, `GET/POST /devices`, `POST /devices/{id}/benchmark`, `POST /benchmarks/import`, `GET /health`, `GET /doctor`), unique `operationId`s, `bearerAuth`, `413`/`415` upload responses, and named `components.schemas` encoding `ApiJob.state` and `CreateJobRequest` per `specs/001-contracts-baseline/data-model.md` (`CommonPrimitives.safe_id`, `CommonPrimitives.schema_version`, `CommonPrimitives.variant`, `ApiJob.state`)
- [X] T038 [US4] Create valid fixtures (`CreateJobRequest--mobilenetv2.json`, `Job--interrupted.json`, `DeviceCreateRequest--rpi5.json`, `BenchmarkImportRequest--valid.json`, `ws-event--stage-progress.json`) in `contracts/api-openapi/fixtures/valid/` and invalid fixtures (`CreateJobRequest--path-in-model-id.json`, `Job--invalid-state.json`, `ws-event--progress-over-100.json`) in `contracts/api-openapi/fixtures/invalid/`

### `pi-agent` Contract (Owner: `edge`; Consumer: `api`)

- [X] T039 [P] [US4] Author `contracts/pi-agent/CONTRACT.md` declaring owner `edge`, consumer `api`, `Schema Version: 1.0.0`, LAN-only bearer token auth, single-benchmark exclusivity (`409 Conflict` on concurrent `POST /bench`), `.tflite` upload SHA-256/size/type enforcement, Tier 4 optionality, and preservation of manual CLI + `bench-report` JSON fallback, SemVer versioning rule, and error semantics
- [X] T040 [P] [US4] Create `contracts/pi-agent/openapi.yaml` (OpenAPI 3.1.0, `jsonSchemaDialect` Draft 2020-12) specifying `GET /info`, `POST /models`, `POST /bench`, `GET /bench/{id}`, `POST /demo/start`, and `POST /demo/stop`, with unique `operationId`s, `bearerAuth`, `409` concurrency rejection, `413`/`415` upload constraints, and named `components.schemas` referencing `bench-report.schema.json` per `specs/001-contracts-baseline/data-model.md` (`CommonPrimitives.safe_id`, `CommonPrimitives.sha256`, `CommonPrimitives.schema_version`, `BenchmarkReport`)
- [X] T041 [US4] Create valid fixtures (`PiInfoResponse--rpi5.json`, `BenchStartRequest--int8.json`, `BenchStatusResponse--completed.json`, `DemoStartRequest--yolov8n.json`) in `contracts/pi-agent/fixtures/valid/` and invalid fixtures (`BenchStartRequest--invalid-hash.json`, `BenchConflictError--missing-message.json`, `DemoStartRequest--path-traversal-id.json`) in `contracts/pi-agent/fixtures/invalid/`

**Checkpoint**: All eight contracts exist, carry `schema_version: "1.0.0"`, and validate independently and collectively.

---

## Phase 7: Polish & Cross-Cutting Verification

**Purpose**: End-to-end verification of `make contracts-check`, negative-failure smoke tests, execution timing, and constitutional repository hygiene.

- [X] T042 Run `make contracts-check`, `pytest -v contracts/tools/test_validator_self.py`, and `python3 contracts/tools/validate_contracts.py --verbose` in a Python 3.11+ environment, verifying all 8 contracts pass offline in under 15 seconds with clear diagnostic messages printed for every invalid fixture
- [X] T043 Execute the negative-failure smoke checks in `specs/001-contracts-baseline/quickstart.md` (temporarily break one valid fixture and temporarily fix one invalid fixture, verify `make contracts-check` catches both with clear messages, then restore both files cleanly)
- [X] T044 Audit repository hygiene and scope compliance via `git status` and file scan confirming zero component implementation code under `packages/`, zero binary model weights/datasets/secrets committed, and all eight `contracts/<name>/` packages complete

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — start immediately.
- **Phase 2 (Foundational)**: Depends on Phase 1 (`T001`–`T004`) — blocks validation execution across all user stories.
- **Phase 3 (User Story 1 — Validation Gate, P1)**: Depends on Phase 2 (`T005`–`T006`). Delivers the executable validation gate and pytest suite.
- **Phase 4 (User Story 2 — Core/Zoo/Firmware, P1)**: Can be authored in parallel after Phase 1, verified via US1's `pytest` suite once Phase 3 completes.
- **Phase 5 (User Story 3 — Edge/Golden Vectors, P1)**: Independent of US2; can run in parallel with Phase 4 and verified once Phase 3 completes.
- **Phase 6 (User Story 4 — Facade/API/Pi-Agent, P2)**: `pi-agent/openapi.yaml` (`T040`) references `bench-report.schema.json` (`T024`), and `core-facade` / `api-openapi` reference `run-record` / `zoo-manifest` / `bench-report` concepts; complete `T012`–`T014`, `T017`, and `T024` before validating cross-contract `$ref`s in `T033`, `T037`, `T040`.
- **Phase 7 (Polish & Verification)**: Depends on all Phases 1–6 completing.

### User Story Independence

- **US1 (P1)**: Independently testable via `pytest -v contracts/tools/test_validator_self.py` on temporary synthetic contracts.
- **US2 (P1)**: Independently testable via `pytest -v contracts/tools/test_contracts.py -k "run-record or zoo-manifest or model-metadata"`.
- **US3 (P1)**: Independently testable via `pytest -v contracts/tools/test_contracts.py -k "bench-report or golden-vectors"`.
- **US4 (P2)**: Independently testable via `pytest -v contracts/tools/test_contracts.py -k "core-facade or api-openapi or pi-agent"` (with cross-contract `$ref`s resolved offline by `referencing.Registry`).

---

## Parallel Execution Examples

### Parallel Example: User Story 2 (`run-record`, `zoo-manifest`, `model-metadata`)

```bash
# Author all CONTRACT.md and schema files across the 3 core contracts simultaneously:
Task T011: contracts/run-record/CONTRACT.md
Task T012: contracts/run-record/schemas/manifest.schema.json
Task T013: contracts/run-record/schemas/evaluation.schema.json
Task T014: contracts/run-record/schemas/profile.schema.json
Task T016: contracts/zoo-manifest/CONTRACT.md
Task T017: contracts/zoo-manifest/schemas/model-manifest.schema.json
Task T018: contracts/zoo-manifest/schemas/mcu-target.schema.json
Task T020: contracts/model-metadata/CONTRACT.md
Task T021: contracts/model-metadata/schemas/model-metadata.schema.json
# Then create valid/invalid fixture sets in parallel: T015, T019, T022
```

### Parallel Example: User Story 3 (`bench-report`, `golden-vectors`)

```bash
# Author both contracts' docs and all 4 schemas simultaneously:
Task T023: contracts/bench-report/CONTRACT.md
Task T024: contracts/bench-report/schemas/bench-report.schema.json
Task T026: contracts/golden-vectors/CONTRACT.md
Task T027: contracts/golden-vectors/schemas/preprocess-vector.schema.json
Task T028: contracts/golden-vectors/schemas/yolo-nms-vector.schema.json
Task T029: contracts/golden-vectors/schemas/quantize-vector.schema.json
# Then create fixture sets in parallel: T025, T030
```

### Parallel Example: User Story 4 (`core-facade`, `api-openapi`, `pi-agent`)

```bash
# Author docs, OpenAPI 3.1 specs, and JSON Schemas simultaneously:
Task T031: contracts/core-facade/CONTRACT.md
Task T032: contracts/core-facade/schemas/structured-error.schema.json
Task T033: contracts/core-facade/schemas/cli-*.schema.json (11 files)
Task T035: contracts/api-openapi/CONTRACT.md
Task T036: contracts/api-openapi/schemas/ws-event.schema.json
Task T037: contracts/api-openapi/openapi.yaml
Task T039: contracts/pi-agent/CONTRACT.md
Task T040: contracts/pi-agent/openapi.yaml
# Then create fixture sets in parallel: T034, T038, T041
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (Setup: `T001`–`T004`) and Phase 2 (Foundational: `T005`–`T006`).
2. Complete Phase 3 (User Story 1: `T007`–`T010`).
3. **STOP and VALIDATE**: Run `pytest -v contracts/tools/test_validator_self.py` to confirm the validation gate and `Makefile` target work reliably before authoring the 8 contracts.

### Incremental Contract Delivery

1. Deliver **Phase 4 (US2)** (`run-record`, `zoo-manifest`, `model-metadata`) → validate via `pytest -k "run-record or zoo-manifest or model-metadata"`.
2. Deliver **Phase 5 (US3)** (`bench-report`, `golden-vectors`) → validate via `pytest -k "bench-report or golden-vectors"`.
3. Deliver **Phase 6 (US4)** (`core-facade`, `api-openapi`, `pi-agent`) → validate via `pytest -k "core-facade or api-openapi or pi-agent"`.
4. Run **Phase 7 (Polish)** (`T042`–`T044`): full `make contracts-check`, `quickstart.md` negative smoke checks, and repository hygiene audit.

---

## Notes

- Every task follows `- [ ] TXXX [P?] [Story?] Description with file path`.
- All constrained entity fields defined in `specs/001-contracts-baseline/data-model.md` are explicitly cited by `Entity.field` in their implementing schema tasks (`T012`–`T014`, `T017`–`T018`, `T021`, `T024`, `T027`–`T029`, `T032`–`T033`, `T036`–`T037`, `T040`).
- Zero component implementation files (`packages/core`, `packages/api`, `packages/web`, `packages/edge`) are created or modified by any task.


---

## Phase 8: Convergence

- [X] T045 Fail validation with a clear diagnostic in `contracts/tools/validate_contracts.py` (`check_fixture_coverage` / `validate_all`) and `contracts/tools/test_contracts.py` when a contract directory contains zero machine-readable schemas (no `schemas/*.schema.json` and no `openapi.yaml`), and add a unit self-test covering schema-less contract rejection in `contracts/tools/test_validator_self.py` per FR-002, FR-005 & spec.md Edge Cases (partial)
- [X] T046 Enforce in `contracts/tools/validate_contracts.py` (`validate_json_schema_file` and `validate_fixture` / `validate_all`) and `contracts/tools/test_contracts.py` that every `schemas/*.schema.json` file declares exact `$id` (`https://edgeforge.local/contracts/<name>/<filename>`) and requires a top-level SemVer `schema_version` property, and that valid fixtures declare a `schema_version` compatible with their contract's `CONTRACT.md` `Schema Version` (same major version and not exceeding the declared minor/patch), with unit self-tests in `contracts/tools/test_validator_self.py` per FR-004, FR-005 & contracts/validation-runner.md (partial)
