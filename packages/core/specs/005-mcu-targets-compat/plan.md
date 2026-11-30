# Implementation Plan: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Branch**: `005-mcu-targets-compat` | **Date**: 2026-11-24 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/005-mcu-targets-compat/spec.md` and technical constraints: Pydantic models for target YAML (`zoo/mcu_targets/*.yaml`), a committed generator script (`scripts/generate_tflm_ops.py`) that parses the TFLite Micro source tree for op registrations and CMSIS-NN kernel files, a runtime-loaded JSON ops catalog (`src/edgeforge_core/data/tflm_ops_<version>.json`), and synthetic `.tflite` fixture models covering every classification case and boundary verdict.

## Summary

Extend `edgeforge_core`'s static, TensorFlow-free `.tflite` profiler with three data-driven components: (1) validated MCU target profiles stored under `packages/core/zoo/mcu_targets/*.yaml`—including three generic SRAM-class profiles (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`) plus the vendor-datasheet-sourced Artery `AT32F435ZMT7` profile (`at32f435zmt7.yaml`, 4032 KB Flash, 384 KB SRAM, Cortex-M4, 20% reserved SRAM, CMSIS-NN/DSP enabled, citing `DS_AT32F435_437_V2.12_EN.pdf` in YAML comments)—parsed by strict Pydantic v2 models (`src/edgeforge_core/mcu_targets.py`) conforming to a prerequisite strictly additive `contracts/zoo-manifest/` v1.3.0 update; (2) a committed TFLite Micro source-tree parser script (`scripts/generate_tflm_ops.py`) that extracts TFLM op registrations and CMSIS-NN kernel files into `src/edgeforge_core/data/tflm_ops_<version>.json` and a runtime compatibility engine (`src/edgeforge_core/ops_compat.py`) that classifies every operator as `OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, or `UNKNOWN`, flags unsupported builtins, custom ops, INT8 float quantization leaks, 64-bit tensor types, unsupported dtype combinations, and dynamic shapes, and attaches concrete remediation hints; and (3) a deterministic target fit evaluator (`src/edgeforge_core/verdict.py`) computing `FITS`, `FITS WITH MARGIN <X%`, or `DOES NOT FIT` per `(model variant x target)` naming `Flash` or `SRAM` as the limiting resource using exact `Decimal` floor arithmetic for reserved SRAM budgets. Results extend `profile.json` cleanly within the existing `run-record` v1.4.0 and `core-facade` v1.4.0 contracts via `edgeforge profile <target> --target <mcu>` and `facade.run_stage(..., "profile", targets=[...])`, verified with deterministic in-memory `.tflite` fixture models covering every classification and boundary case.

## Technical Context

**Language/Version**: Python 3.11 across all isolated environments (`core`, `torch-export`, `tf-convert`).

**Primary Dependencies**:
- Uses existing `core` environment dependencies (`packages/core/pyproject.toml` + `packages/core/toolchain.lock`): `pydantic>=2.7,<3`, `PyYAML>=6.0,<7`, `typer>=0.12,<1`, `flatbuffers>=24.3,<26`, `numpy>=1.26,<3`, `jsonschema[format-nongpl]>=4.23,<5`, `referencing>=0.35,<1`. Zero new third-party runtime dependencies required.
- Package data update in `packages/core/pyproject.toml`: include `data/*.json` under `[tool.setuptools.package-data]` so `edgeforge_core/data/tflm_ops_<version>.json` is always packaged and loadable offline.
- Zero `tensorflow`, `ai_edge_litert`, `tflite_runtime`, `torch`, or web/API imports anywhere in `mcu_targets.py`, `ops_compat.py`, `verdict.py`, `profile_report.py`, `stages/profile.py`, `cli.py`, `facade.py`, or `scripts/generate_tflm_ops.py`.

**Storage**:
- Declarative MCU target YAML files under `packages/core/zoo/mcu_targets/*.yaml`.
- Script-generated operator compatibility catalog at `packages/core/src/edgeforge_core/data/tflm_ops_<version>.json`.
- Existing atomic CAS `ArtifactStore` (`atomic_write_json`, `atomic_write_text`) for `profile.json`, `summary.md`, and stage `manifest.json` (extending `stage_input_hash` with catalog SHA-256 + target YAML digests + runtime overrides).

**Testing**: `pytest` default fast CI suite (`-m "not slow and not gpu and not hardware"`) covering unit tests for `mcu_targets.py`, `generate_tflm_ops.py` (against committed C++ TFLM-syntax fixtures), `ops_compat.py` (all 4 classifications + all 6 hazard categories), `verdict.py` (exact boundary matrix + multi-target divergence), contract tests (`zoo-manifest` v1.3.0, `run-record` v1.4.0, `core-facade` v1.4.0), CLI/facade integration tests, and static AST/typing gates (`mypy --strict`, `ruff`, `test_import_boundaries.py`, `test_profile_no_tensorflow.py`).

**Target Platform**: Linux host workstation and headless Linux CI runners (offline, no TensorFlow installed in `core`, no API/web server, no physical MCU board).

**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`), committed catalog generator script (`scripts/generate_tflm_ops.py`), declarative target YAML profiles (`zoo/mcu_targets/*.yaml`), and prerequisite additive repo-root `contracts/zoo-manifest/` update (`1.2.0 -> 1.3.0`).

**Performance Goals**: Loading target YAMLs, loading `tflm_ops_<version>.json`, classifying operators, and evaluating verdicts add `<10 ms` to static profiling; fast CI test suite stays `<30s`.

**Constraints**: Zero hand-typed operator tables in profiler code; zero guessed Artery AT32 datasheet values; zero `.tflite` binaries committed to git (all fixture models generated in memory); Flash strictly segregated from SRAM (`folded_into_arena: false`); exact `Decimal` floor arithmetic on reserved SRAM percentages; every memory/verdict value explicitly labeled static-analysis-only `"estimate"`; `shell=False` on any `subprocess` call; zero breaking changes to `zoo-manifest`, `run-record`, or `core-facade`.

**Scale/Scope**: 4 committed MCU target YAML profiles (64 KB, 256 KB, 512 KB classes + Artery `AT32F435ZMT7`), 1 committed TFLM source-tree parser script + 1 generated `tflm_ops_<version>.json` catalog, full per-op classification & 6-hazard remediation engine, per `(variant x target)` verdicts, CLI `--target` + facade `targets=[...]` wiring, and comprehensive synthetic fixtures. Explicitly excludes firmware export, `edgeforge_api`, `web`, physical MCU execution, and new model families.

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
| --- | --- | --- |
| **`zoo-manifest`** (`../../contracts/zoo-manifest/`) | **Consumed & Additive Update** (`1.2.0 -> 1.3.0`) | Adds strictly optional metadata fields (`display_name`, `description`, `part_number`, `datasheet_url`, `margin_threshold_pct`) to `schemas/mcu-target.schema.json` with zero changes to `required`, plus v1.3 valid/invalid fixtures. Validates all `zoo/mcu_targets/*.yaml` files. |
| **`run-record`** (`../../contracts/run-record/`) | **Consumed Only** (`1.4.0`, unchanged) | Populates existing `profile.schema.json` fields (`tflm_ops_list_version`, `operators[].classification`, `operators[].remediation_hint`, `target_verdicts[]`) and validates 100% of emitted `profile.json` artifacts. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Consumed Only** (`1.4.0`, unchanged) | Wires existing `targets: list[str] | None = None` on `facade.run_stage(..., "profile")` and validates `edgeforge profile --target ... --json` against `cli-profile.schema.json` and `structured-error.schema.json`. |

> **Contract-First Gate (Root Principle I)**: Land ONE dedicated repo-root `contracts/` commit bumping `zoo-manifest` from `1.2.0` to `1.3.0` (strictly additive) and verify `make contracts-check` passes before landing any `packages/core` implementation commits. See [contracts/contract-traceability.md](contracts/contract-traceability.md).

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
| --- | --- | --- |
| **I. Contract-First Interfaces** | PASS | Prerequisite dedicated repo-root `contracts/zoo-manifest/` commit (`1.2.0 -> 1.3.0`, strictly additive) lands before implementation and passes `make contracts-check`. `run-record` and `core-facade` consumed unchanged. |
| **II. Honesty & Claim Discipline** | PASS | All Flash, SRAM, arena, and verdict outputs stay explicitly labeled `"estimate"` and `"static_analysis_only"` (`scratch_and_interpreter_captured: false`, `folded_into_arena: false`). Target profiles (including `AT32F435ZMT7`) cite the official datasheet URL in YAML comments without claiming vendor affiliation, endorsement, or feature parity. |
| **III. Core Independence** | PASS | `edgeforge profile model.tflite --target cortex_m7_512k` and `facade.run_stage(..., "profile", targets=[...])` run end-to-end offline with zero API or web servers running. |
| **IV. Reproducibility & Provenance** | PASS | `profile.json` records `tflm_ops_list_version`; stage `manifest.json` records catalog version/SHA-256, target profile digests, parameters, seed, git SHA/dirty flag, UTC timestamp, duration, and `rerun_comparison`. Generator script records `tflm_commit` and `source_files_sha256`. |
| **V. File & Schema Boundaries Only** | PASS | Cross-component boundaries remain strictly `contracts/` schemas and emitted files (`zoo/mcu_targets/*.yaml`, `profile.json`, `summary.md`, `manifest.json`). New modules (`mcu_targets.py`, `ops_compat.py`, `verdict.py`) stay strictly private inside `edgeforge_core`. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | Zero `.tflite` binaries, weights, datasets, or secrets committed to git; all classification and boundary fixture models are built in memory via `tests/fixtures/tflite_graphs.py`. TFLM catalog records upstream Apache-2.0 TFLM provenance without committing heavy C++ submodules. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default CI executes unit tests, two-sided contract tests (`zoo-manifest`, `run-record`, `core-facade`), generator determinism tests, boundary tests, CLI/facade integration tests, `mypy --strict`, and `ruff`. |
| **VIII. Scope Discipline & Protected Core** | PASS | Delivers protected core static MCU profiler pass/fail verdicts and data-driven TFLM/CMSIS-NN compatibility; firmware export, API, web, and other model families stay strictly out of scope. |
| **IX. Security Baseline** | PASS | Target names validated against `SAFE_ID_PATTERN` (preventing path traversal); `yaml.safe_load` only; any `git` version lookup in `generate_tflm_ops.py` uses explicit arg lists with `shell=False`; zero hardcoded secrets. |

### Component Constitution (`packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
| --- | --- | --- |
| **I. No Web Dependencies & Standalone CLI** | PASS | Zero web dependencies added; AST test verifies no web/cross-component imports across all new modules. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | Zero ML framework imports in `mcu_targets.py`, `ops_compat.py`, `verdict.py`, or `generate_tflm_ops.py`; any subprocess call in `generate_tflm_ops.py` uses `shell=False`. |
| **III. Single Manifest-Driven Preprocessing** | N/A | Static target profiling and operator compatibility do not execute input image/audio preprocessing. |
| **IV. Direct FlatBuffers Static Profiling (No TensorFlow Import)** | PASS | Consumes `TfliteModelInspection` from existing `tflite_flatbuffer.py`; `REQUIRED_TF_FREE_PROFILE_MODULES` in `test_import_boundaries.py` and `test_profile_no_tensorflow.py` expand to cover `mcu_targets.py`, `ops_compat.py`, and `verdict.py`. |
| **V. Honest, Segregated Arena Estimates** | PASS | Verdicts compare `flash_estimate.bytes` against `total_flash_bytes` and `planned_estimate.bytes + persistent_buffers_bytes` against `sram_available_bytes` without ever merging Flash into SRAM; both `lower_bound` and `planned_estimate` remain reported separately and labeled `"estimate"`. |
| **VI. Data-Driven TFLM Operator Compatibility** | PASS | 100% data-driven from `src/edgeforge_core/data/tflm_ops_<version>.json` generated by committed `scripts/generate_tflm_ops.py` from TFLM source tree; zero hardcoded op allowlists; every `profile.json` records exact `tflm_ops_list_version`. |
| **VII. Content-Addressed Atomic Store** | PASS | All `profile.json`, `summary.md`, `manifest.json`, and `--output` writes remain atomic via `ArtifactStore` / `atomic_write_json`; invalid targets or corrupt catalogs leave zero partial files. |
| **VIII. Actionable Conversion Failures** | PASS | Unknown target names (listing available targets), invalid YAML, invalid reserved SRAM / margin overrides, and missing/corrupt catalogs raise `EdgeForgeConvertError` emitting `StructuredError(stage="profile", ...)` with zero raw tracebacks. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | All new modules, tests, and `scripts/generate_tflm_ops.py` use `from __future__ import annotations`, full annotations, pass `mypy --strict` and `ruff`, produce deterministic classifications/verdicts, and include target/catalog hashes in `stage_input_hash` so caching and `--force` remain sound. |
| **X. Strict Public Surface** | PASS | Public interaction stays strictly within `edgeforge_core.facade.{run_stage, get_profile}` and `edgeforge profile --json` conforming to `../../contracts/core-facade/`. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 design artifacts ([research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [quickstart.md](quickstart.md)) comply with every Root and Component Constitution principle with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
specs/005-mcu-targets-compat/
├── spec.md                                # Feature specification (completed & validated)
├── plan.md                                # This file (/speckit-plan output)
├── research.md                            # Phase 0 technical decisions
├── data-model.md                          # Phase 1 models, catalog schema, verdict matrix & fixtures
├── quickstart.md                          # Phase 1 end-to-end validation guide
├── checklists/
│   └── requirements.md                    # Specification quality checklist (16/16 pass)
├── contracts/
│   └── contract-traceability.md           # Consumed/produced contracts & zoo-manifest v1.3.0 delta
└── tasks.md                               # Phase 2 output (/speckit-tasks — NOT created here)
```

### Source Code (repo-root `contracts/` + `packages/core/`)

```text
../../contracts/                           # Prerequisite dedicated additive commit (zoo-manifest 1.2.0 -> 1.3.0)
└── zoo-manifest/
    ├── CONTRACT.md                        # Bump 1.2.0 -> 1.3.0 (document optional target metadata fields)
    ├── schemas/
    │   └── mcu-target.schema.json         # Add optional display_name, description, part_number, datasheet_url, margin_threshold_pct
    └── fixtures/
        ├── valid/
        │   └── mcu-target--at32f435zmt7-v1.3.yaml
        └── invalid/
            └── mcu-target--v1.3-bad-margin-threshold.yaml

packages/core/
├── pyproject.toml                         # Add [tool.setuptools.package-data] edgeforge_core = ["data/*.json"]
├── zoo/
│   ├── models/
│   │   └── mobilenetv2_035_96.yaml        # Align export.mcu_targets with committed target names
│   └── mcu_targets/                       # NEW: declarative MCU target YAML profiles
│       ├── cortex_m4_64k.yaml             # 64 KB SRAM class (M4, 256 KB Flash, 64 KB SRAM, 25% reserved)
│       ├── cortex_m33_256k.yaml           # 256 KB SRAM class (M33, 1024 KB Flash, 256 KB SRAM, 20% reserved)
│       ├── cortex_m7_512k.yaml            # 512 KB SRAM class (M7, 2048 KB Flash, 512 KB SRAM, 20% reserved)
│       └── at32f435zmt7.yaml              # Artery AT32F435ZMT7 (M4, 4032 KB Flash, 384 KB SRAM, 20% reserved, datasheet cited)
├── scripts/
│   └── generate_tflm_ops.py               # NEW: committed TFLM source-tree parser -> tflm_ops_<version>.json
├── src/
│   └── edgeforge_core/
│       ├── data/
│       │   └── tflm_ops_<version>.json    # NEW: script-generated TFLM + CMSIS-NN catalog (loaded at runtime)
│       ├── mcu_targets.py                 # NEW: Pydantic McuTargetProfile, YAML discovery & validation
│       ├── ops_compat.py                  # NEW: catalog loader, per-op classifier, 6-hazard detector & remediations
│       ├── verdict.py                     # NEW: per-(variant x target) Decimal-safe fit verdicts & limiting resource
│       ├── profile_report.py              # EXTEND: wire catalog version, op classifications/hints, target verdicts & tables
│       ├── stages/
│       │   └── profile.py                 # EXTEND: target/catalog resolution, cache key hashing, structured errors
│       ├── cli.py                         # EXTEND: --target, --targets-dir, --reserved-sram-pct, --margin-threshold-pct, --ops-catalog
│       └── facade.py                      # EXTEND: pass targets=[...] in run_stage(..., "profile")
└── tests/
    ├── fixtures/
    │   ├── tflite_graphs.py               # EXTEND: in-memory .tflite builders for all 4 classifications, 6 hazards & sized boundary models
    │   └── tflm_tree/                     # NEW: compact realistic C++ TFLM-layout fixture tree for deterministic generator tests
    │       ├── TFLM_VERSION
    │       └── tensorflow/lite/micro/
    │           ├── micro_mutable_op_resolver.h
    │           └── kernels/
    │               ├── *.cc               # Reference kernel fixture excerpts
    │               └── cmsis_nn/*.cc      # CMSIS-NN kernel fixture excerpts
    ├── unit/
    │   ├── test_mcu_targets.py            # NEW: Pydantic validation, committed target YAML checks, AT32 datasheet values & comments
    │   ├── test_tflm_ops_generator.py     # NEW: generator script parsing & byte-identical regeneration determinism
    │   ├── test_ops_compat.py             # NEW: OPTIMIZED/REFERENCE/UNSUPPORTED/UNKNOWN + all 6 hazards & remediations
    │   ├── test_verdict.py                # NEW: exact Flash/SRAM/margin boundary matrix & multi-target divergence
    │   ├── test_profile_report.py         # UPDATE: verify real catalog version, classifications, warnings & verdict rendering
    │   ├── test_import_boundaries.py      # EXTEND: assert zero TF/web imports & strict typing on new modules & tests
    │   └── test_profile_no_tensorflow.py  # EXTEND: verify full target + compatibility profiling works with TF blocked
    ├── contract/
    │   ├── test_zoo_manifest_contract.py  # EXTEND: validate mcu-target contract fixtures & all zoo/mcu_targets/*.yaml
    │   ├── test_run_record_contract.py    # UPDATE/EXTEND: validate extended profile.json with target_verdicts & op classifications
    │   └── test_core_facade_contract.py   # EXTEND: validate run_stage("profile", targets=...) & `edgeforge profile --target ... --json`
    └── integration/
        └── test_profile_cli.py            # EXTEND: multi-target CLI runs, cache invalidation on target change, unknown target errors
```

**Structure Decision**: Keep all new core modules strictly private inside `packages/core/src/edgeforge_core/` alongside existing `arena_estimator.py` and `profile_report.py`, place declarative target YAMLs under `packages/core/zoo/mcu_targets/` mirroring `packages/core/zoo/models/`, ship the committed generator script under `packages/core/scripts/generate_tflm_ops.py` writing runtime JSON data to `packages/core/src/edgeforge_core/data/`, and land the single strictly additive `contracts/zoo-manifest/` v1.3.0 update in a prerequisite repo-root commit.

## Complexity Tracking

No constitution violations or waivers exist; this table is intentionally empty.
