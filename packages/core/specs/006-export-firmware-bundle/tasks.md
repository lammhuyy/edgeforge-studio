---

description: "Actionable, dependency-ordered task list for Firmware-Ready Bundle Export with Compile-Tested C Array"
---

# Tasks: Firmware-Ready Bundle Export with Compile-Tested C Array

**Input**: Design documents from `/specs/006-export-firmware-bundle/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [quickstart.md](quickstart.md)

**Tests**: Included — the feature specification explicitly mandates host `g++` compile tests, optional `arm-none-eabi-gcc -mcpu=cortex-m4` compile tests (`@pytest.mark.arm_compile`), byte-exact C-array round-trip tests, idempotency tests, `UNSUPPORTED`-op `NOT MCU-READY` export tests, `model-metadata` contract validation tests, and atomic fault-injection tests.

**Organization**: Tasks are grouped by user story (`US1`–`US4`) in priority order so each story can be implemented and validated independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (`[US1]`, `[US2]`, `[US3]`, `[US4]`) — used only in User Story phases
- Exact file paths are relative to `packages/core/` unless prefixed with `../../contracts/` (repository root contracts)

---

## Phase 1: Setup (Contract Governance & Test Infrastructure)

**Purpose**: Land finalized root contracts first (Constitution Principle X / root Principle I) and configure the optional ARM compile pytest marker.

- [X] T001 Finalize `model-metadata` JSON Schema and valid/invalid fixtures in `../../contracts/model-metadata/schemas/model-metadata.schema.json` and `../../contracts/model-metadata/fixtures/` per `contracts/contract-traceability.md` (dedicated root `contracts/` commit first)
- [X] T002 [P] Add/verify `core-facade` export CLI JSON Schema and fixtures in `../../contracts/core-facade/schemas/cli-export.schema.json` and `../../contracts/core-facade/fixtures/` per `contracts/contract-traceability.md` (in the same root `contracts/` commit)
- [X] T003 [P] Register the `arm_compile` pytest marker (`"arm_compile: optional tests requiring arm-none-eabi-gcc cross-compiler"`) in `pyproject.toml`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Shared Pydantic data models, CLI envelope types, and deterministic identifier/timestamp utilities required by all user stories.

**⚠️ CRITICAL**: Complete this phase before beginning user story phases.

- [X] T004 Implement `ModelMetadataTensor` (`data-model.md`: `ModelMetadataTensor.index`, `ModelMetadataTensor.name`, `ModelMetadataTensor.shape`, `ModelMetadataTensor.dtype`, `ModelMetadataTensor.scales`, `ModelMetadataTensor.zero_points`, `ModelMetadataTensor.quantized_dimension`), `ModelMetadataPreprocess` (`data-model.md`: `ModelMetadataPreprocess.resize_mode`, `ModelMetadataPreprocess.keep_aspect`, `ModelMetadataPreprocess.color_order`, `ModelMetadataPreprocess.mean`, `ModelMetadataPreprocess.std`, `ModelMetadataPreprocess.scale`, `ModelMetadataPreprocess.input_layout`, `ModelMetadataPreprocess.description`), `ModelMetadataOperator` (`data-model.md`: `ModelMetadataOperator.index`, `ModelMetadataOperator.name`, `ModelMetadataOperator.custom_op_name`, `ModelMetadataOperator.classification`, `ModelMetadataOperator.resolver_method`, `ModelMetadataOperator.remediation_hint`), and `ModelMetadataReport` (`data-model.md`: `ModelMetadataReport.schema_version`, `ModelMetadataReport.model_id`, `ModelMetadataReport.run_id`, `ModelMetadataReport.mode`, `ModelMetadataReport.model_filename`, `ModelMetadataReport.model_sha256`, `ModelMetadataReport.model_size_bytes`, `ModelMetadataReport.c_symbol_name`, `ModelMetadataReport.c_length_symbol`, `ModelMetadataReport.tool_version`, `ModelMetadataReport.tflm_ops_list_version`, `ModelMetadataReport.generated_at_utc`, `ModelMetadataReport.analysis_mode`, `ModelMetadataReport.estimate_disclaimer`, `ModelMetadataReport.inputs`, `ModelMetadataReport.outputs`, `ModelMetadataReport.preprocessing`, `ModelMetadataReport.labels`, `ModelMetadataReport.operators`, `ModelMetadataReport.arena_estimates`, `ModelMetadataReport.flash_estimate`, `ModelMetadataReport.target_verdicts`, `ModelMetadataReport.op_resolver_snippet`, `ModelMetadataReport.mcu_ready`, `ModelMetadataReport.mcu_ready_status`, `ModelMetadataReport.mcu_ready_reasons`) with all validation invariants in `src/edgeforge_core/export_metadata.py`
- [X] T005 [P] Add `ExportCliData` (`data-model.md`: `ExportCliData.model_id`, `ExportCliData.run_id`, `ExportCliData.mode`, `ExportCliData.bundle_path_rel`, `ExportCliData.out_path`, `ExportCliData.bundle_sha256`, `ExportCliData.bundle_size_bytes`, `ExportCliData.model_sha256`, `ExportCliData.mcu_ready`, `ExportCliData.mcu_ready_status`, `ExportCliData.mcu_ready_reasons`, `ExportCliData.files`, `ExportCliData.metadata_schema_version`, `ExportCliData.manifest`) and `ExportCliEnvelope` (`data-model.md`: `ExportCliEnvelope.schema_version`, `ExportCliEnvelope.command`, `ExportCliEnvelope.ok`, `ExportCliEnvelope.data`, `ExportCliEnvelope.error`) in `src/edgeforge_core/errors.py`
- [X] T006 [P] Implement `ExportBundleFiles` (`data-model.md`: `ExportBundleFiles.tflite_filename`, `ExportBundleFiles.model_data_h`, `ExportBundleFiles.model_data_cc`, `ExportBundleFiles.model_metadata_json`, `ExportBundleFiles.model_ops_resolver_h`, `ExportBundleFiles.readme_integration_md`) and deterministic ZIP date-tuple helper in `src/edgeforge_core/export_bundle.py`
- [X] T007 [P] Implement C identifier sanitization helper (`sanitize_c_identifier`) and header-guard generator in `src/edgeforge_core/export_codegen.py`

**Checkpoint**: Foundation ready — all Pydantic models, envelope types, and base helpers exist and pass `mypy --strict`.

---

## Phase 3: User Story 1 - Export a Complete Firmware-Ready Bundle from a Pipeline Run (Priority: P1) 🎯 MVP

**Goal**: Running `edgeforge export mobilenetv2_035_96 --run <run_id> --mode int8_full --out bundle.zip` produces a complete `.zip` archive containing all five required deliverables (`model_<id>_<mode>.tflite`, `model_data.h` + `model_data.cc`, `model_metadata.json`, `model_ops_resolver.h`, and `README_integration.md`) validated against the `model-metadata` contract.

**Independent Test**: Run `edgeforge export` against a completed run with converted, quantized, and profiled artifacts; verify all five deliverables exist inside `bundle.zip`, `model_metadata.json` validates against `../../contracts/model-metadata/schemas/model-metadata.schema.json`, `model_ops_resolver.h` lists the exact `MicroMutableOpResolver<N>` ops, and `README_integration.md` contains real input scale and zero-point values.

### Tests for User Story 1

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T008 [P] [US1] Write unit tests for `build_model_metadata`, tensor I/O quantization extraction, manifest preprocessing/label mapping, segregated arena/Flash estimates, and `model_ops_resolver.h` + `README_integration.md` generation in `tests/unit/test_export_metadata.py`
- [X] T009 [P] [US1] Write contract tests validating emitted `model_metadata.json` (and root valid/invalid fixtures) against `../../contracts/model-metadata/schemas/model-metadata.schema.json` in `tests/contract/test_model_metadata_contract.py`

### Implementation for User Story 1

- [X] T010 [US1] Implement `build_model_metadata` (combining `TfliteModelInspection`, `ProfileReport`, `ZooModelManifest`, and `TflmOpsCatalog` with zero TensorFlow imports) in `src/edgeforge_core/export_metadata.py`
- [X] T011 [P] [US1] Implement data-driven `render_ops_resolver_h` (using `TflmOpsCatalog.tflm_supported_ops[op].resolver_method` and exact `MicroMutableOpResolver<N>` count, with `<1>` safe floor for zero-op models) and `render_readme_integration_md` (arena allocation with estimate disclaimer, interpreter setup, and real input scale/zero-point quantization or float-input snippet) in `src/edgeforge_core/export_codegen.py`
- [X] T012 [US1] Implement `build_deterministic_zip` and `write_export_bundle` (packing all 6 physical files / 5 logical deliverables in sorted order using stdlib `zipfile` and `atomic_write_bytes`) in `src/edgeforge_core/export_bundle.py`
- [X] T013 [US1] Implement core `run_export_stage` artifact resolution (loading `ZooModelManifest`, verifying `.tflite` digest from `quantize`/`convert` stage manifest, loading `ProfileReport` from `profile` stage, invoking metadata + codegen + bundle writers) in `src/edgeforge_core/stages/export.py`
- [X] T014 [US1] Add `edgeforge export <model_id> --run <run_id> --mode <mode> --out <path>` command and human-readable summary renderer in `src/edgeforge_core/cli.py`

**Checkpoint**: User Story 1 is independently functional and testable (MVP deliverable).

---

## Phase 4: User Story 2 - Guarantee C-Array Compilation, Byte-Exact Round-Trip Fidelity, and Idempotency (Priority: P1)

**Goal**: Generated `model_data.h` and `model_data.cc` feature `alignas(16)`, `const unsigned int <name>_len`, include guards, `extern "C"`, generated-file provenance header comments, and GCC/Keil/IAR-overridable `MODEL_DATA_SECTION` hooks; compile cleanly with host `g++` (and optional `arm-none-eabi-gcc -mcpu=cortex-m4`); match the `.tflite` file byte for byte on round-trip parsing; and generate idempotently.

**Independent Test**: Compile `model_data.h` and `model_data.cc` with host `g++` (including runtime 16-byte alignment check and `-DMODEL_DATA_SECTION=...` override) and optional `arm-none-eabi-gcc -mcpu=cortex-m4`, parse hex bytes back from `model_data.cc` to verify 100% byte-for-byte identity with `model_<id>_<mode>.tflite`, and export twice to verify byte-identical `.zip` and source outputs.

### Tests for User Story 2

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T015 [P] [US2] Write unit tests for `render_model_data_h`, `render_model_data_cc`, `parse_c_array_bytes` byte-exact round-trip fidelity, symbol sanitization (hyphens/leading digits), header provenance comments, GCC/Keil/IAR `MODEL_DATA_SECTION` guards, and export idempotency in `tests/unit/test_export_codegen.py`
- [X] T016 [P] [US2] Write compile tests invoking `g++` (`-std=c++17 -Wall -Wextra -Werror`, explicit arg list with `shell=False`) on `model_data.cc`/`model_data.h`, a C++ runtime harness verifying `alignas(16)` pointer alignment and `<name>_len`, `-DMODEL_DATA_SECTION` override, `model_ops_resolver.h` syntax check against a minimal TFLM mock header, plus an optional `@pytest.mark.arm_compile` test invoking `arm-none-eabi-gcc -mcpu=cortex-m4` (auto-skipped when absent) in `tests/unit/test_export_compile.py`

### Implementation for User Story 2

- [X] T017 [US2] Implement `render_model_data_h`, `render_model_data_cc` (`alignas(16)`, `MODEL_DATA_SECTION` GCC/Keil/IAR macro hooks, include guards, `extern "C"`, generated-file header comment with tool version/model SHA-256/deterministic run date, 12-bytes-per-line hex array, `const unsigned int <name>_len`), and `parse_c_array_bytes` in `src/edgeforge_core/export_codegen.py`
- [X] T018 [US2] Enforce deterministic `ZipInfo` timestamps (sourced from run `timestamp_utc`, clamped `>= 1980-01-01`), fixed POSIX permissions, sorted archive entries, and internal round-trip byte verification guard in `src/edgeforge_core/export_bundle.py`

**Checkpoint**: User Stories 1 and 2 pass all compile, round-trip, and idempotency checks.

---

## Phase 5: User Story 3 - Safely Export Non-MCU-Ready Variants with Explicit `NOT MCU-READY` Markings (Priority: P1)

**Goal**: Variants containing `UNSUPPORTED` (or `UNKNOWN` / `CUSTOM`) operators, blocking static hazards, or zero fitting targets still export all five bundle items cleanly while unambiguously marking `mcu_ready: false` (`NOT MCU-READY`) with concrete reasons across `model_metadata.json`, `README_integration.md`, `model_ops_resolver.h`, and CLI output.

**Independent Test**: Export a profiled synthetic `.tflite` variant containing an `UNSUPPORTED` builtin or `CUSTOM` operator; verify all 5 items are present, `g++` compile and round-trip checks pass, `model_metadata.json` validates with `mcu_ready: false` and explicit reasons naming the unsupported op(s), `model_ops_resolver.h` omits invalid `Add*()` calls while flagging `NOT MCU-READY`, and CLI + `README_integration.md` prominently display `NOT MCU-READY` with reasons.

### Tests for User Story 3

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T019 [P] [US3] Add unit tests covering `evaluate_mcu_readiness` for `UNSUPPORTED` builtin ops, `CUSTOM` ops, `UNKNOWN` ops, dynamic-shape tensors, 64-bit tensors, all-`DOES_NOT_FIT` target verdicts, and `MCU-READY` pass cases in `tests/unit/test_export_metadata.py`
- [X] T020 [P] [US3] Write integration tests exporting an `UNSUPPORTED`-op variant end-to-end and asserting all 5 files exist, `g++` compile and round-trip pass, `model_metadata.json` passes contract schema with `mcu_ready: false` and op-specific reasons, and `README_integration.md`, `model_ops_resolver.h`, and CLI output display `NOT MCU-READY` in `tests/integration/test_export_stage.py`

### Implementation for User Story 3

- [X] T021 [US3] Implement `evaluate_mcu_readiness` in `src/edgeforge_core/export_metadata.py` enforcing the invariant that any `UNSUPPORTED`/`UNKNOWN` op or blocking static hazard unconditionally sets `mcu_ready=False`, `mcu_ready_status="NOT MCU-READY"`, and populated `mcu_ready_reasons`
- [X] T022 [P] [US3] Update `render_ops_resolver_h` and `render_readme_integration_md` in `src/edgeforge_core/export_codegen.py` to emit prominent `NOT MCU-READY` banners with reasons and commented-out unsupported op annotations (never emitting nonexistent `Add*()` calls)
- [X] T023 [US3] Update human-readable CLI output in `src/edgeforge_core/cli.py` to prominently display `MCU-READY` vs `NOT MCU-READY` with each reason listed clearly

**Checkpoint**: User Stories 1, 2, and 3 all pass independently with zero false-positive MCU-ready labels.

---

## Phase 6: User Story 4 - Atomic Persistence, Contract Compliance, and Standalone CLI / Facade Operation (Priority: P2)

**Goal**: Expose export via `core-facade` (`run_stage(..., "export", ...)`) and `edgeforge export --json` completely offline without web/API dependencies, persist bundles atomically in both the content-addressed artifact store (`artifacts/<model_id>/<run_id>/export/` + CAS + `manifest.json`) and `--out`, support input-hash resumability with `--force`, and emit actionable structured errors with zero partial files on failure.

**Independent Test**: Invoke `run_stage(model_id, "export", ...)` and `edgeforge export ... --json` offline; validate envelopes against `cli-export.schema.json` and `manifest.schema.json`; simulate mid-write I/O failure to confirm zero partial `--out` or store files; test missing run/mode/profile inputs for structured actionable errors without raw tracebacks; verify cached stage reuse and `--force` recomputation.

### Tests for User Story 4

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T024 [P] [US4] Extend `tests/contract/test_core_facade_contract.py` with producer contract tests for `run_stage(..., "export", ...)` and `edgeforge export --json` (both `MCU-READY`, `NOT MCU-READY`, and structured error envelopes) against `../../contracts/core-facade/schemas/cli-export.schema.json`
- [X] T025 [P] [US4] Extend `tests/contract/test_run_record_contract.py` to validate `export/manifest.json` against `../../contracts/run-record/schemas/manifest.schema.json`
- [X] T026 [P] [US4] Add integration tests in `tests/integration/test_export_stage.py` for atomic write fault injection (simulated mid-write error leaving zero partial `.zip` or store files), input-hash resumability vs `--force`, and actionable structured errors (unknown `--run`, missing `--mode`, missing `profile.json`, unwritable `--out`) with zero raw tracebacks

### Implementation for User Story 4

- [X] T027 [US4] Complete CAS persistence, `export/manifest.json` provenance writing (with per-stage wall-clock timing and `rerun_comparison`), input-hash stage caching with `--force` override, and structured `EdgeForgeConvertError` error handling in `src/edgeforge_core/stages/export.py`
- [X] T028 [P] [US4] Wire `stage == "export"` into `run_stage()` in `src/edgeforge_core/facade.py` (accepting `run_id`, `mode`, `out_path`, `force`, `workspace_root`, `zoo_root`, `artifacts_root`, `toolchain_lock_path`)
- [X] T029 [US4] Add `--json`, `--force`, `--zoo-dir`, `--artifacts-dir`, and `--workspace-dir` options and JSON/error rendering to `edgeforge export` in `src/edgeforge_core/cli.py`

**Checkpoint**: All 4 user stories are complete, contract-validated, atomic, and independently testable.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Verify constitution gates, static quality checks, and end-to-end quickstart scenarios.

- [X] T030 [P] Verify static import boundaries (no TensorFlow, FastAPI, or web imports in `src/edgeforge_core/export_*.py` and `src/edgeforge_core/stages/export.py`) and zero `shell=True` calls in `tests/unit/test_export_compile.py`
- [X] T031 Run full quality gate suite (`.venvs/core/bin/mypy src tests`, `.venvs/core/bin/ruff check src tests`, `.venvs/core/bin/ruff format --check src tests`, `.venvs/core/bin/pytest`) and validate all scenarios in `specs/006-export-firmware-bundle/quickstart.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — root `contracts/` commit (`T001`, `T002`) MUST land before core contract tests run.
- **Phase 2 (Foundational)**: Depends on Phase 1 — BLOCKS all user story phases (`T004`–`T007`).
- **Phase 3 (US1 — P1 MVP)**: Depends on Phase 2 (`T004`–`T007`).
- **Phase 4 (US2 — P1)**: Depends on Phase 2 (`T006`, `T007`); integrates with US1's `export_codegen.py` and `export_bundle.py`.
- **Phase 5 (US3 — P1)**: Depends on US1 (`T010`, `T011`, `T014`) and US2 (`T017`) for end-to-end `UNSUPPORTED`-op compile/round-trip verification.
- **Phase 6 (US4 — P2)**: Depends on US1 (`T013`, `T014`) and Phase 2 (`T005`).
- **Phase 7 (Polish)**: Depends on Phases 3–6 completion.

### Parallel Opportunities

- **Phase 1**: `T001`, `T002`, and `T003` can run in parallel.
- **Phase 2**: `T004`, `T005`, `T006`, and `T007` touch distinct files and can run in parallel.
- **Phase 3 (US1)**: `T008` and `T009` (tests) can run in parallel; `T010` and `T011` (metadata vs codegen) can run in parallel.
- **Phase 4 (US2)**: `T015` and `T016` (unit + compile tests) can run in parallel.
- **Phase 5 (US3)**: `T019` and `T020` (tests) can run in parallel; `T021` and `T022` can run in parallel once tests are written.
- **Phase 6 (US4)**: `T024`, `T025`, and `T026` (contract + integration tests) can run in parallel; `T027` and `T028` can run in parallel.

---

## Parallel Example: User Story 1 & User Story 2

```bash
# User Story 1 tests in parallel:
Task: "T008 [P] [US1] Write unit tests in tests/unit/test_export_metadata.py"
Task: "T009 [P] [US1] Write contract tests in tests/contract/test_model_metadata_contract.py"

# User Story 1 core modules in parallel:
Task: "T010 [US1] Implement build_model_metadata in src/edgeforge_core/export_metadata.py"
Task: "T011 [P] [US1] Implement render_ops_resolver_h & render_readme_integration_md in src/edgeforge_core/export_codegen.py"

# User Story 2 tests in parallel:
Task: "T015 [P] [US2] Write C-array round-trip & idempotency tests in tests/unit/test_export_codegen.py"
Task: "T016 [P] [US2] Write g++ & optional @arm_compile tests in tests/unit/test_export_compile.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 + User Story 2)

1. Complete Phase 1 (root `contracts/` commit + `arm_compile` pytest marker) and Phase 2 (Foundational models).
2. Complete Phase 3 (US1: complete 5-item `.zip` export with `model_metadata.json` contract validation) and Phase 4 (US2: compile-tested, byte-exact, idempotent `model_data.h`/`.cc`).
3. **STOP and VALIDATE**: Run `pytest tests/unit/test_export_*.py tests/contract/test_model_metadata_contract.py`.

### Incremental Delivery

1. Add Phase 5 (US3: `UNSUPPORTED`-op `NOT MCU-READY` export safety) → validate independently.
2. Add Phase 6 (US4: `core-facade`, `--json`, CAS resumability, atomic fault injection) → validate independently.
3. Run Phase 7 (full `mypy --strict`, `ruff`, `pytest`, and `quickstart.md` validation).

---

## Phase 8: Convergence

- [X] T032 CRITICAL: Fix the 3 `mypy --strict` `[no-any-return]` errors in `src/edgeforge_core/preprocess.py` (lines 103, 117, 197) so `mypy src tests` passes with zero errors per Constitution Core IX (contradicts)
- [X] T033 CRITICAL: Enforce atomic all-or-nothing export persistence in `src/edgeforge_core/export_bundle.py` (`write_export_bundle`) and `src/edgeforge_core/stages/export.py` (`_try_restore_cached_export`, `run_export_stage`) so store/CAS writes complete cleanly before writing `--out`, mid-write failures leave zero partial artifacts in `bundle_dir` or `--out`, and add `bundle_dir`/CAS fault-injection tests in `tests/integration/test_export_stage.py` per Constitution Core VII (contradicts)
- [X] T034 Validate `profile.json` provenance (`model_sha256`, `model_id`, `run_id`, and `tflm_ops_list_version` against the verified `.tflite` binary and loaded TFLM catalog) in `src/edgeforge_core/stages/export.py`, ensure missing `resolver_method` on any operator cannot produce `mcu_ready=True` in `src/edgeforge_core/export_metadata.py`, and add stale-profile and catalog-mismatch tests in `tests/integration/test_export_stage.py` per US2/AC4 (missing)
- [X] T035 Enforce that `ModelMetadataReport._validate_invariants` in `src/edgeforge_core/export_metadata.py` rejects `mcu_ready=True` when any operator has `classification in {"UNSUPPORTED", "UNKNOWN"}` and add a unit test in `tests/unit/test_export_metadata.py` per data-model: ModelMetadataReport invariant 1 (partial)
- [X] T036 Define `kInputElementCount` (computed from primary input shape or `input->bytes`) and guard zero-byte `kTensorArenaSize` in `src/edgeforge_core/export_codegen.py` (`_render_input_prep_snippet`, `render_readme_integration_md`) so `README_integration.md` snippets are directly copy-pasteable, with unit assertions in `tests/unit/test_export_metadata.py` per FR-006 (partial)
- [X] T037 Add an explanatory comment when flooring `MicroMutableOpResolver<1>` for zero supported operators in `render_ops_resolver_h` (`src/edgeforge_core/export_codegen.py`) and add tests covering zero-op/all-unsupported resolver compilation, multi-I/O per-channel tensors, empty `labels=[]`, and `--mode fp32` export in `tests/unit/test_export_metadata.py` and `tests/integration/test_export_stage.py` per spec: Edge Cases (partial)
- [X] T038 Add valid `NOT MCU-READY` and structured-error `cli-export` fixtures under `../../contracts/core-facade/fixtures/valid/` and document `mode` and `out_path` on `run_stage` in `../../contracts/core-facade/CONTRACT.md` in a dedicated `contracts/` commit per plan: contract-traceability.md (partial)
