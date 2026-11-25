---

description: "Actionable, dependency-ordered tasks for 005-mcu-targets-compat"
---

# Tasks: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Input**: Design documents from `/specs/005-mcu-targets-compat/`

**Prerequisites**: `plan.md` (required), `spec.md` (required for user stories), `research.md`, `data-model.md`, `contracts/contract-traceability.md`, `quickstart.md`

**Tests**: Automated unit, contract, integration, and static-boundary tests are MANDATORY per Root Constitution Principle VII and Component Constitution Principles IV, VI, IX, and X.

**Organization**: Tasks are grouped by user story (`US1`, `US2`, `US3`) to enable independent implementation and testing of each slice, preceded by the mandatory contract-first prerequisite commit (Root Constitution Principle I).

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`US1`, `US2`, `US3`); omitted in Setup, Foundational, and Polish phases
- Exact file paths are included in every task description (relative to `packages/core/` unless prefixed with `../../` for repository-root `contracts/`)

---

## Phase 1: Setup (Shared Packaging & Directory Layout)

**Purpose**: Ensure runtime data packaging and target/data directories are configured before feature work begins.

- [X] T001 Configure `[tool.setuptools.package-data]` (`edgeforge_core = ["data/*.json"]`) in `pyproject.toml` and create package/data directories `src/edgeforge_core/data/` and `zoo/mcu_targets/`

---

## Phase 2: Foundational (Prerequisite Additive `zoo-manifest` Contract Commit — Blocking)

**Purpose**: Land the strictly additive `zoo-manifest` `1.2.0 -> 1.3.0` contract update in a dedicated repository-root `contracts/` commit per Root Constitution Principle I before any `packages/core` implementation commits.

**⚠️ CRITICAL**: No user story implementation commits may land until this phase completes and `make contracts-check` passes.

- [X] T002 Update `../../contracts/zoo-manifest/schemas/mcu-target.schema.json` to add strictly optional v1.3.0 metadata properties (`display_name`, `description`, `part_number`, `datasheet_url`, `margin_threshold_pct`) while leaving `required` and `additionalProperties: false` unchanged per `contracts/contract-traceability.md`
- [X] T003 [P] Update `../../contracts/zoo-manifest/CONTRACT.md` to bump `Schema Version` from `1.2.0` to `1.3.0` and document the optional additive MCU target metadata fields
- [X] T004 [P] Add valid v1.3.0 fixture `../../contracts/zoo-manifest/fixtures/valid/mcu-target--at32f435zmt7-v1.3.yaml` and invalid fixture `../../contracts/zoo-manifest/fixtures/invalid/mcu-target--v1.3-bad-margin-threshold.yaml` per `contracts/contract-traceability.md`
- [X] T005 Run `make contracts-check` from repository root (`../../`) and verify all 8 contracts (`zoo-manifest` v1.3.0, `run-record` v1.4.0, `core-facade` v1.4.0, and existing fixtures) pass before starting `packages/core` implementation (depends on T002, T003, T004)

**Checkpoint**: Contract foundation verified (`make contracts-check` green); US1 and US2 can now proceed in parallel.

---

## Phase 3: User Story 1 - Evaluate Model Fit Against Data-Driven MCU Target Profiles (Priority: P1) 🎯 MVP

**Goal**: Deliver declarative MCU target YAML profiles (`zoo/mcu_targets/*.yaml` spanning 64 KB, 256 KB, and 512 KB SRAM classes plus datasheet-sourced Artery `AT32F435ZMT7`), strict Pydantic target validation, and deterministic `Decimal`-floor Flash/SRAM/margin verdict evaluation naming `Flash` or `SRAM` as the limiting resource.

**Independent Test**: Load all 4 committed target profiles, validate them against `McuTargetProfile`, evaluate a single synthetic model across all 4 targets confirming divergent verdicts (`DOES NOT FIT` on smaller target vs `FITS`/`FITS WITH MARGIN` on larger target), and assert 0 off-by-one discrepancies across the exact Flash, usable SRAM, and tight-margin boundary matrix.

### Fixtures & Declarative Target Data for User Story 1

- [X] T006 [P] [US1] Add parameterized `build_sized_target_model_bytes` in-memory `.tflite` fixture builder in `tests/fixtures/tflite_graphs.py` for exact Flash/SRAM boundary and multi-target divergence testing per `data-model.md` §5
- [X] T007 [P] [US1] Create the three generic SRAM-class target profiles `zoo/mcu_targets/cortex_m4_64k.yaml`, `zoo/mcu_targets/cortex_m33_256k.yaml`, and `zoo/mcu_targets/cortex_m7_512k.yaml` with non-endorsement YAML comments per `data-model.md` §1
- [X] T008 [P] [US1] Create the vendor-datasheet-sourced Artery profile `zoo/mcu_targets/at32f435zmt7.yaml` (`AT32F435ZMT7`, core `M4`, `total_flash_bytes: 4128768`, `total_sram_bytes: 393216`, `reserved_sram_pct: 20`, `cmsis_nn_available: true`, `dsp_available: true`, citing `https://www.arterychip.com/download/DS/DS_AT32F435_437_V2.12_EN.pdf` in YAML comments and `datasheet_url` with non-endorsement notice) per `data-model.md` §1

### Implementation for User Story 1

- [X] T009 [US1] Implement strict Pydantic target model, YAML loader, directory discovery, and `Decimal`-floor `effective_sram_available_bytes` in `src/edgeforge_core/mcu_targets.py`, enforcing canonical constraints from `data-model.md` §1 for `McuTargetProfile.schema_version`, `McuTargetProfile.name`, `McuTargetProfile.core`, `McuTargetProfile.total_flash_bytes`, `McuTargetProfile.total_sram_bytes`, `McuTargetProfile.reserved_sram_pct`, `McuTargetProfile.cmsis_nn_available`, `McuTargetProfile.dsp_available`, `McuTargetProfile.display_name`, `McuTargetProfile.description`, `McuTargetProfile.part_number`, `McuTargetProfile.datasheet_url`, and `McuTargetProfile.margin_threshold_pct`
- [X] T010 [US1] Implement deterministic per-(variant x target) fit verdict evaluator (`evaluate_target_verdict`, `evaluate_targets`) in `src/edgeforge_core/verdict.py` enforcing exact Flash/SRAM/margin formulas and tie-breaking from `data-model.md` §4 for `TargetVerdictEntry.target_name`, `TargetVerdictEntry.verdict`, `TargetVerdictEntry.verdict_label`, `TargetVerdictEntry.margin_pct`, `TargetVerdictEntry.margin_threshold_pct`, `TargetVerdictEntry.limiting_resource`, `TargetVerdictEntry.flash_used_bytes`, `TargetVerdictEntry.flash_budget_bytes`, `TargetVerdictEntry.sram_used_bytes`, and `TargetVerdictEntry.sram_available_bytes` (depends on T009)

### Unit Tests for User Story 1

- [X] T011 [P] [US1] Write unit tests in `tests/unit/test_mcu_targets.py` verifying Pydantic validation, invalid YAML/out-of-range `reserved_sram_pct`/`margin_threshold_pct` structured errors, unknown target listing, `Decimal`-floor SRAM calculation, and exact `AT32F435ZMT7` datasheet values + URL comment presence (depends on T007, T008, T009)
- [X] T012 [P] [US1] Write unit tests in `tests/unit/test_verdict.py` verifying all 8 rows of the exact Flash/SRAM/margin boundary truth table (`-1 B`, exact limit, `+1 B`, `<15%`, `==15%`, dual overflow, tie-break) plus same-model multi-target verdict divergence across `cortex_m4_64k`, `cortex_m33_256k`, `at32f435zmt7`, and `cortex_m7_512k` (depends on T006, T010)

**Checkpoint**: User Story 1 is independently functional and testable via `pytest tests/unit/test_mcu_targets.py tests/unit/test_verdict.py`.

---

## Phase 4: User Story 2 - Classify Operators via a Script-Generated TFLM Catalog & Emit Actionable Warnings (Priority: P1)

**Goal**: Deliver the committed TFLite Micro source-tree parser (`scripts/generate_tflm_ops.py`), the generated runtime JSON catalog (`src/edgeforge_core/data/tflm_ops_<version>.json`), and the data-driven compatibility analyzer (`src/edgeforge_core/ops_compat.py`) classifying `OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, and `UNKNOWN` and flagging all 6 deployment hazards with actionable remediations.

**Independent Test**: Regenerate the JSON catalog twice from `scripts/generate_tflm_ops.py` against the committed C++ TFLM-syntax fixture tree verifying byte-identical output and version provenance; run `ops_compat.py` across all 9 classification/hazard `.tflite` fixtures verifying exact classifications, recorded `tflm_ops_list_version`, and non-empty remediation hints.

### Test Fixtures for User Story 2

- [X] T013 [P] [US2] Create compact realistic C++ TFLM-layout fixture tree (`TFLM_VERSION`, `tensorflow/lite/micro/micro_mutable_op_resolver.h`, `tensorflow/lite/micro/kernels/*.cc`, `tensorflow/lite/micro/kernels/cmsis_nn/*.cc`) under `tests/fixtures/tflm_tree/` for deterministic offline generator tests
- [X] T014 [P] [US2] Add all 9 compatibility in-memory `.tflite` fixture builders (`build_cmsis_nn_optimized_int8_bytes`, `build_reference_only_ops_bytes`, `build_unsupported_builtin_op_bytes`, `build_custom_op_bytes`, `build_int8_float_leak_bytes`, `build_tensor_64bit_bytes`, `build_unsupported_dtype_combo_bytes`, `build_dynamic_shape_compat_bytes`, `build_unknown_opcode_bytes`) in `tests/fixtures/tflite_graphs.py` per `data-model.md` §5

### Generator Script, Catalog & Compatibility Implementation for User Story 2

- [X] T015 [US2] Implement committed TFLM source-tree parser and deterministic JSON generator in `scripts/generate_tflm_ops.py` (parsing `micro_mutable_op_resolver.h`, `kernels/*.cc`, and `kernels/cmsis_nn/*.cc` with `shell=False` git provenance detection and zero hardcoded op allowlists), enforcing canonical constraints from `data-model.md` §2 for `TflmOpEntry.builtin_code`, `TflmOpEntry.resolver_method`, `TflmOpEntry.registration_symbol`, `TflmOpEntry.supported_dtypes`, `TflmOpEntry.reference_source`, `CmsisNnKernelEntry.builtin_code`, `CmsisNnKernelEntry.kernel_source`, `CmsisNnKernelEntry.cmsis_nn_apis`, `CmsisNnKernelEntry.supported_dtypes`, `CmsisNnKernelEntry.supported_weight_dtypes`, `CmsisNnKernelEntry.supported_bias_dtypes`, `CmsisNnKernelEntry.requires_dsp`, `CmsisNnKernelEntry.requires_symmetric_weights`, `CmsisNnKernelEntry.constraint_notes`, `TflmOpsCatalog.schema_version`, `TflmOpsCatalog.tflm_version`, `TflmOpsCatalog.tflm_commit`, `TflmOpsCatalog.tflm_source_url`, `TflmOpsCatalog.generator_script`, `TflmOpsCatalog.source_files_sha256`, `TflmOpsCatalog.tflm_supported_ops`, and `TflmOpsCatalog.cmsis_nn_ops`
- [X] T016 [US2] Run `scripts/generate_tflm_ops.py` against the pinned upstream TFLite Micro source tree to generate and commit the runtime catalog `src/edgeforge_core/data/tflm_ops_<version>.json` with recorded upstream TFLM version and commit provenance (depends on T015)
- [X] T017 [US2] Implement runtime catalog loader, 4-class operator classifier (`OPTIMIZED`/`REFERENCE`/`UNSUPPORTED`/`UNKNOWN`), 6-hazard detector (unsupported builtins, custom ops, INT8 float leaks, 64-bit tensors, unsupported dtype combos, dynamic shapes), multi-target capability intersection, and actionable remediation formatter in `src/edgeforge_core/ops_compat.py`, enforcing canonical constraints from `data-model.md` §2–§3 for `TflmOpsCatalog.schema_version`, `TflmOpsCatalog.tflm_version`, `TflmOpsCatalog.tflm_commit`, `TflmOpsCatalog.tflm_source_url`, `TflmOpsCatalog.generator_script`, `TflmOpsCatalog.source_files_sha256`, `TflmOpsCatalog.tflm_supported_ops`, `TflmOpsCatalog.cmsis_nn_ops`, `CompatibilityWarning.code`, `CompatibilityWarning.severity`, `CompatibilityWarning.operator_index`, `CompatibilityWarning.message`, `CompatibilityWarning.remediation`, `OperatorCompatibilityDecision.index`, `OperatorCompatibilityDecision.classification`, `OperatorCompatibilityDecision.warnings`, `ModelCompatibilitySummary.tflm_ops_list_version`, `ModelCompatibilitySummary.catalog_sha256`, `ModelCompatibilitySummary.decisions`, `ModelCompatibilitySummary.model_level_warnings`, and `ModelCompatibilitySummary.counts_by_classification` (depends on T016)

### Unit Tests for User Story 2

- [X] T018 [P] [US2] Write unit tests in `tests/unit/test_tflm_ops_generator.py` verifying C++ resolver/kernel/CMSIS-NN parsing accuracy, byte-identical deterministic regeneration on `tests/fixtures/tflm_tree/`, invalid tree error handling, and Pydantic schema validation of the bundled `src/edgeforge_core/data/tflm_ops_*.json` catalog (depends on T013, T015, T016, T017)
- [X] T019 [P] [US2] Write unit tests in `tests/unit/test_ops_compat.py` verifying all 4 classifications (`OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN`), target CMSIS-NN/DSP degradation, target-less conservative behavior, multi-target capability intersection, all 6 hazard categories + non-empty remediations, multi-hazard accumulation on one op, and zero false-positive float leaks on FP32/FP16 models (depends on T014, T017)

**Checkpoint**: User Story 2 is independently functional and testable via `pytest tests/unit/test_tflm_ops_generator.py tests/unit/test_ops_compat.py`.

---

## Phase 5: User Story 3 - Validate Target Definitions, Extend `profile.json`, and Serve Standalone CLI & Facade Contracts (Priority: P1)

**Goal**: Integrate target verdicts and data-driven operator compatibility into `profile.json`, human/JSON CLI (`edgeforge profile model.tflite --target cortex_m7_512k`), `core-facade` (`run_stage(..., "profile", targets=...)`), and stage caching/provenance, validating cleanly against `zoo-manifest`, `run-record`, and `core-facade`.

**Independent Test**: Run `edgeforge profile model.tflite --target cortex_m7_512k` (human and `--json`) and `facade.run_stage(..., "profile", targets=[...])` offline with no TensorFlow and no API/web server, verifying contract-valid `profile.json` and CLI envelopes, cache invalidation on target change, and actionable structured errors with zero partial files on invalid targets or corrupt catalogs.

### Integration Implementation for User Story 3

- [X] T020 [US3] Extend `src/edgeforge_core/profile_report.py` (`build_profile_report`, `format_profile_summary`) to populate `tflm_ops_list_version`, `operators[].classification`, `operators[].remediation_hint`, `target_verdicts[]`, and model-level hazard disclosures, and render target verdict and compatibility warning tables in human-readable summaries while preserving explicit `"estimate"` labels and Flash/SRAM segregation (depends on T010, T017)
- [X] T021 [US3] Extend `src/edgeforge_core/stages/profile.py` (`run_profile_stage`, `_profile_via_run_store`) to resolve `targets`, `targets_root`, `reserved_sram_pct`, `margin_threshold_pct`, and `ops_catalog_path`, evaluate operator compatibility and target verdicts, include catalog SHA-256 + target YAML digests + runtime overrides in `stage_input_hash` and stage `manifest.json`, and emit `StructuredError(stage="profile", ...)` with zero partial artifacts on unknown targets or invalid catalogs (depends on T020)
- [X] T022 [P] [US3] Extend `profile_cmd` in `src/edgeforge_core/cli.py` with `--target` (repeatable, comma-separated, or `all`), `--targets-dir`, `--reserved-sram-pct`, `--margin-threshold-pct`, and `--ops-catalog` options (depends on T021)
- [X] T023 [P] [US3] Wire `targets` (plus optional `targets_root`, `reserved_sram_pct`, `margin_threshold_pct`, `ops_catalog_path` keyword parameters with `None` defaults) in `run_stage(..., "profile")` inside `src/edgeforge_core/facade.py` (depends on T021)
- [X] T024 [P] [US3] Align `export.mcu_targets` in `zoo/models/mobilenetv2_035_96.yaml` with committed targets (`cortex_m7_512k`, `at32f435zmt7`)

### Contract & Integration Tests for User Story 3

- [X] T025 [P] [US3] Extend `tests/contract/test_zoo_manifest_contract.py` to validate all `../../contracts/zoo-manifest/fixtures/{valid,invalid}/mcu-target--*.yaml` fixtures and all committed `zoo/mcu_targets/*.yaml` profiles against `mcu-target.schema.json` and `McuTargetProfile` (depends on T007, T008, T009, T024)
- [X] T026 [P] [US3] Update and extend `tests/unit/test_profile_report.py`, `tests/contract/test_run_record_contract.py`, and `tests/contract/test_core_facade_contract.py` to verify real `tflm_ops_list_version`, populated `target_verdicts[]`, operator classifications/remediations, `run_stage(..., "profile", targets=...)`, and `edgeforge profile --target ... --json` contract conformance (depends on T020, T022, T023)
- [X] T027 [US3] Extend `tests/integration/test_profile_cli.py` to test `edgeforge profile model.tflite --target cortex_m7_512k`, multi-target divergent verdicts (`cortex_m4_64k` vs `cortex_m7_512k` vs `at32f435zmt7`), `--reserved-sram-pct` / `--margin-threshold-pct` overrides, stage cache invalidation when `--target` changes, and unknown-target / corrupt-catalog structured errors with zero partial `profile.json` artifacts (depends on T022, T023)

**Checkpoint**: All three user stories integrate cleanly end-to-end across CLI, facade, and contracts.

---

## Phase 6: Polish & Cross-Cutting Gates

**Purpose**: Verify strict static boundaries, zero TensorFlow importability, strict typing, formatting, and full quickstart validation across all stories.

- [X] T028 [P] Extend `tests/unit/test_import_boundaries.py` (`REQUIRED_TF_FREE_PROFILE_MODULES`, `REQUIRED_STRICT_TYPED_PROFILE_TESTS`, plus AST scan of `scripts/generate_tflm_ops.py`) and `tests/unit/test_profile_no_tensorflow.py` to prove full target + compatibility profiling executes with TensorFlow blocked/unimportable and zero web imports (depends on T009, T010, T015, T017, T027)
- [X] T029 Run full validation workflow from `specs/005-mcu-targets-compat/quickstart.md` (`make contracts-check`, `pytest -m "not slow and not gpu and not hardware"`, `mypy --strict src tests scripts/generate_tflm_ops.py`, `ruff check src tests scripts/generate_tflm_ops.py`, `ruff format --check src tests scripts/generate_tflm_ops.py`) and verify zero errors (depends on T025, T026, T027, T028)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — starts immediately.
- **Phase 2 (Foundational — `contracts/zoo-manifest/` v1.3.0)**: Depends on Phase 1 (or independent repo-root commit) — **BLOCKS all `packages/core` implementation commits** per Root Constitution Principle I.
- **Phase 3 (User Story 1 — Targets & Verdicts)** and **Phase 4 (User Story 2 — TFLM Catalog & Compatibility)**: Both depend on Phase 2 completion and are **mutually independent** (can execute in parallel).
- **Phase 5 (User Story 3 — Report, CLI, Facade & Contract Wiring)**: Depends on `T010` (US1 verdict engine) and `T017` (US2 compatibility engine).
- **Phase 6 (Polish & Static Gates)**: Depends on Phases 3, 4, and 5 completion.

### User Story Dependencies

- **User Story 1 (P1)**: Independent after Phase 2.
- **User Story 2 (P1)**: Independent after Phase 2.
- **User Story 3 (P1)**: Integrates US1 (`mcu_targets.py`, `verdict.py`) and US2 (`ops_compat.py`) into `profile_report.py`, `stages/profile.py`, `cli.py`, and `facade.py`.

### Parallel Execution Examples

#### Phase 2 (Foundational Contract Commit)

```text
T002 (mcu-target.schema.json) -> T005 (make contracts-check)
T003 [P] (CONTRACT.md)        -> T005
T004 [P] (v1.3 fixtures)      -> T005
```

#### Phase 3 (User Story 1 — Targets & Verdicts)

```text
# Parallel batch 1 (fixtures & YAML target profiles):
T006 [P] [US1] tests/fixtures/tflite_graphs.py (sized model builder)
T007 [P] [US1] zoo/mcu_targets/{cortex_m4_64k,cortex_m33_256k,cortex_m7_512k}.yaml
T008 [P] [US1] zoo/mcu_targets/at32f435zmt7.yaml
T009     [US1] src/edgeforge_core/mcu_targets.py

# Sequential core verdict engine:
T010     [US1] src/edgeforge_core/verdict.py

# Parallel batch 2 (unit tests):
T011 [P] [US1] tests/unit/test_mcu_targets.py
T012 [P] [US1] tests/unit/test_verdict.py
```

#### Phase 4 (User Story 2 — Generator & Compatibility)

```text
# Parallel batch 1 (C++ test tree, .tflite fixtures & generator script):
T013 [P] [US2] tests/fixtures/tflm_tree/*
T014 [P] [US2] tests/fixtures/tflite_graphs.py (9 compatibility fixtures)
T015     [US2] scripts/generate_tflm_ops.py

# Sequential catalog generation & runtime engine:
T016     [US2] src/edgeforge_core/data/tflm_ops_<version>.json
T017     [US2] src/edgeforge_core/ops_compat.py

# Parallel batch 2 (unit tests):
T018 [P] [US2] tests/unit/test_tflm_ops_generator.py
T019 [P] [US2] tests/unit/test_ops_compat.py
```

#### Phase 5 (User Story 3 — CLI, Facade & Contract Wiring)

```text
# Sequential report & stage wiring:
T020     [US3] src/edgeforge_core/profile_report.py
T021     [US3] src/edgeforge_core/stages/profile.py

# Parallel CLI, facade, zoo alignment & contract tests:
T022 [P] [US3] src/edgeforge_core/cli.py
T023 [P] [US3] src/edgeforge_core/facade.py
T024 [P] [US3] zoo/models/mobilenetv2_035_96.yaml
T025 [P] [US3] tests/contract/test_zoo_manifest_contract.py
T026 [P] [US3] tests/unit/test_profile_report.py + test_run_record_contract.py + test_core_facade_contract.py

# End-to-end CLI integration:
T027     [US3] tests/integration/test_profile_cli.py
```

---

## Implementation Strategy

### MVP First (User Story 1 + Prerequisite Contract)

1. Complete Phase 1 (`T001`) and Phase 2 (`T002`–`T005`, dedicated repo-root `contracts/` commit passing `make contracts-check`).
2. Complete Phase 3 (`T006`–`T012`) to land validated target YAMLs (including `AT32F435ZMT7`) and exact boundary verdict evaluation.
3. **STOP & VALIDATE**: Run `pytest tests/unit/test_mcu_targets.py tests/unit/test_verdict.py`.

### Incremental Full Delivery

4. Complete Phase 4 (`T013`–`T019`) to land the committed TFLM source-tree generator script, generated `tflm_ops_<version>.json`, and 4-class / 6-hazard compatibility engine.
5. Complete Phase 5 (`T020`–`T027`) to wire `profile.json`, `edgeforge profile --target`, and `core-facade` with two-sided contract and integration tests.
6. Complete Phase 6 (`T028`–`T029`) to lock in zero-TensorFlow boundaries, strict typing (`mypy --strict`), formatting (`ruff`), and end-to-end `quickstart.md` verification.

---

## Notes

- Commit Phase 2 (`../../contracts/zoo-manifest/`) as its own dedicated Conventional Commit (e.g., `feat(contracts): add optional MCU target metadata in zoo-manifest v1.3.0`) before committing `packages/core` changes (Root Constitution Principle I).
- Never commit binary `.tflite` files under `tests/` or `zoo/`; all classification and boundary fixtures are generated dynamically in memory via `tests/fixtures/tflite_graphs.py` (Root Constitution Principle VI).
- Never hand-type TFLM or CMSIS-NN op lists inside `src/edgeforge_core/`; all operator support data MUST originate from `scripts/generate_tflm_ops.py` -> `src/edgeforge_core/data/tflm_ops_<version>.json` (Component Constitution Principle VI).

---

## Phase 7: Convergence

- [X] T030 Fix reference-kernel dtype parsing in `scripts/generate_tflm_ops.py` (exclude shared `kernel_util.*`/`micro_utils.*` from per-op fallback companion extraction, ignore negated `!= kTfLite*` rejection guards, detect `GetTensorData<bool>` and input-agnostic ops like `SHAPE`/`BROADCAST_TO`/`SQUEEZE`/`RESHAPE` without hardcoded op allowlists, and ensure non-empty `reference_source` fallback), regenerate `src/edgeforge_core/data/tflm_ops_<version>.json` from the pinned upstream TFLM source tree, and add regression fixtures/tests in `tests/fixtures/tflm_tree/`, `tests/unit/test_tflm_ops_generator.py`, and `tests/unit/test_ops_compat.py` verifying `SQUEEZE(INT8)`, `LOGICAL_AND(BOOL)`, `LOGICAL_OR(BOOL)`, `RESHAPE(INT32)`, `BROADCAST_TO(FLOAT32)`, and `SHAPE(INT8->INT32)` classify as `REFERENCE` per FR-006, FR-007, FR-008, T015, T016 (partial)
- [X] T031 Add end-to-end report and CLI tests in `tests/unit/test_profile_report.py` and `tests/integration/test_profile_cli.py` for a zero-operator pass-through model with `--target` specified and model-level 64-bit/dynamic-shape tensor hazards verifying `target_verdicts`, `tflm_ops_list_version`, and `Model-level hazards:` disclosure in `profile.json` and formatted summary per spec: Edge Case #3, T026 (partial)

---

## Phase 8: Convergence

- [X] T032 Fix operand-slot dtype validation in `src/edgeforge_core/ops_compat.py` (and output-agnostic reference dtype detection in `scripts/generate_tflm_ops.py` if needed for `READ_VARIABLE`/`IF`, regenerating `src/edgeforge_core/data/tflm_ops_<version>.json` if changed) so `INT32` constant shape/perm/block parameter inputs on `TRANSPOSE`, `BATCH_TO_SPACE_ND`, `SPACE_TO_BATCH_ND`, and `TRANSPOSE_CONV` (slot 0 = `output_shape`, slot 1 = `weights`, slot 2 = `input`, slot 3 = `bias`) plus control-input ops `READ_VARIABLE`/`IF` are not falsely flagged `UNSUPPORTED`, and add regression tests in `tests/unit/test_ops_compat.py` verifying valid INT8 `TRANSPOSE` and `TRANSPOSE_CONV` classify as `OPTIMIZED` on CMSIS-NN targets and valid `BATCH_TO_SPACE_ND`/`SPACE_TO_BATCH_ND`/`READ_VARIABLE`/`IF` classify as `REFERENCE` per FR-007, FR-008, US2/AC1, T017 (partial)
- [X] T033 Extend `_check_dtype_compatibility` and `_check_cmsis_nn_constraints` in `src/edgeforge_core/ops_compat.py` to validate non-constant secondary data inputs, reject mixed quantized activation/output precisions (e.g., `INT8` + `INT16` on elementwise/conv ops outside explicit conversion ops), and reject float-activation with non-float-bias combinations, adding regression tests in `tests/unit/test_ops_compat.py` verifying `ADD(FLOAT32, FLOAT16) -> FLOAT32`, `ADD(INT8, FLOAT32) -> INT8`, `ADD(INT8, INT16) -> INT8`, `CONV_2D(INT8 -> INT16)`, and `CONV_2D(FLOAT32, FLOAT32, INT32 bias)` emit `unsupported_dtype_combo` and classify as `UNSUPPORTED` per FR-007, FR-008, US2/AC4, SC-003, T017 (partial)
- [X] T034 Update `STATIC_PROFILE_DISCLAIMER` and the `## MCU Target Fit Verdicts` section heading/caption in `src/edgeforge_core/profile_report.py` so MCU target fit verdicts are explicitly labeled as static-analysis-only `"estimate"` results alongside memory and compute figures, and add assertions in `tests/unit/test_profile_report.py` per FR-011, US1/AC4, SC-006, T020 (partial)
