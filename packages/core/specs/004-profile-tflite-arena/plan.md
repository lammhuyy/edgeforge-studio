# Implementation Plan: Static TFLite Parser and Peak Tensor Arena Estimator

**Branch**: `004-profile-tflite-arena` | **Date**: 2026-11-23 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/004-profile-tflite-arena/spec.md` and technical constraints: Python 3.11, `flatbuffers` with generated TFLite schema bindings vendored with a version note, NumPy, pure-Python greedy-by-size planner with 16-byte alignment and documented per-tensor overhead, synthetic graphs built by a small `.tflite` fixture builder, and an automated test asserting TensorFlow is neither importable nor imported during profiling.

## Summary

Implement the standalone `edgeforge profile <target>` CLI command (supporting direct `.tflite` file paths such as `edgeforge profile model.tflite` as well as run-store model/variant profiling) and `edgeforge_core.facade.{run_stage(..., "profile"), get_profile}` public surface to statically parse `.tflite` FlatBuffer binaries and estimate peak SRAM tensor arena memory without TensorFlow or live TFLite interpreter execution. Rather than duplicating the minimal FlatBuffer reader introduced during quantization, `src/edgeforge_core/tflite_flatbuffer.py` is refactored in place to decode models and construct synthetic fixtures using the `flatbuffers` Python runtime over generated TFLite v3 schema bindings vendored privately in `src/edgeforge_core/_tflite_schema/` (accompanied by `SCHEMA_VERSION.md` recording the pinned upstream `tensorflow/lite/schema/schema.fbs` v3 `v2.18.0` provenance and Apache-2.0 attribution). Building on the extended inspection output, a pure-Python estimator (`src/edgeforge_core/arena_estimator.py`) separates Flash-resident constant parameter buffers from runtime tensors, tracks conservative non-in-place activation liveness intervals `[first_live_step, last_live_step]`, computes two explicitly `"estimate"`-labeled arena numbers—(1) `lower_bound` (`max_live_activation_sum`) and (2) `planned_estimate` (greedy-by-size non-overlapping planner with 16-byte alignment plus documented 16-byte-per-tensor metadata overhead, guaranteeing `lower_bound <= planned_estimate`)—segregates Flash (`folded_into_arena: false`) and determinable persistent/variable buffers, computes per-operator output sizes, live-set bytes, analytical MACs/FLOPs, and peak operator index, and emits schema-valid `profile.json`, human-readable tables, `--json` envelopes, and `docs/ARENA_ESTIMATOR.md`. Because MCU targets, verdicts, and TFLM operator compatibility catalogs are explicitly out of scope, a prerequisite strictly additive `contracts/` commit (`1.3.0 -> 1.4.0`) allows `target_verdicts: []`, zero-op/scalar tensors, and additive metrics fields while keeping 100% of existing fixtures valid.

## Technical Context

**Language/Version**: Python 3.11 across all isolated environments (`core`, `torch-export`, `tf-convert`).

**Primary Dependencies**:
- `core` environment (`packages/core/pyproject.toml` + `packages/core/toolchain.lock`): adds `flatbuffers>=24.3,<26` (pinned in `toolchain.lock`, e.g., `flatbuffers==24.3.25`) alongside existing `numpy>=1.26`, `pydantic>=2.7`, `typer>=0.12`, `jsonschema[format-nongpl]>=4.23`, `referencing>=0.35`, and `PyYAML>=6.0`.
- Vendored generated TFLite FlatBuffer Python schema bindings (`src/edgeforge_core/_tflite_schema/`) generated from upstream TensorFlow `tensorflow/lite/schema/schema.fbs` (`v2.18.0`, schema v3) and strictly typed for Python 3.11 (`from __future__ import annotations`, complete parameter/return annotations) to pass `mypy --strict`, `ruff`, and `tests/unit/test_import_boundaries.py` with zero exclusions.
- Zero `tensorflow`, `tf_lite`, `tflite_runtime`, `ai_edge_litert`, `torch`, or web/API imports anywhere in `tflite_flatbuffer.py`, `arena_estimator.py`, `profile_report.py`, `stages/profile.py`, `cli.py`, or `facade.py`.

**Storage**: File-based atomic persistence using existing `ArtifactStore` (`atomic_write_json`, `atomic_write_text`, CAS blobs, and input-hash stage cache under `artifacts/<model_id>/<run_id>/profile/{profile.json,summary.md,manifest.json}` or standalone sidecar/`--output` path via same-filesystem temp file + `os.fsync` + `os.replace`).

**Testing**: `pytest` (default fast CI suite `-m "not slow and not gpu and not hardware"` covering unit tests for FlatBuffer parsing, synthetic linear/residual/concat/fragmentation arena graphs, MACs/FLOPs, TensorFlow non-importability/non-import proof, CLI/facade contract tests, atomic error handling, and resumability; optional TFLite Micro validation script marked cuttable/lowest-priority and excluded from default CI), `mypy --strict`, and `ruff`.

**Target Platform**: Linux host workstation & headless Linux CI runners without TensorFlow installed (and with no API or web server running).

**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`), plus prerequisite additive repo-root `contracts/` updates (`1.3.0 -> 1.4.0`) and repo-root documentation (`docs/ARENA_ESTIMATOR.md`).

**Performance Goals**: Pure-Python FlatBuffer parsing and greedy-by-size arena planning complete in `<50 ms` for typical edge CNNs (`mobilenetv2_035_96` scale, `<100` operators, `<500` tensors); fast CI test suite (`-m "not slow and not gpu and not hardware"`) remains `<30s`.

**Constraints**: Zero TensorFlow or TFLite interpreter execution; single shared FlatBuffer parser (extend `tflite_flatbuffer.py`, do not duplicate); strict `lower_bound <= planned_estimate`; 16-byte alignment on all planned sizes and offsets; Flash never folded into arena (`folded_into_arena: false`); all memory values explicitly labeled `"estimate"` with CMSIS-NN scratch & interpreter overhead caveats (`scratch_and_interpreter_captured: false`); out-of-scope fields (`target_verdicts`, operator compatibility `classification`) never fabricated; strict `mypy --strict`, `ruff`, and AST boundary compliance.

**Scale/Scope**: Static profiling of `.tflite` graphs (single-file standalone or pipeline run variants), per-operator table + MACs/FLOPs + peak op, tensor table + quantization metadata, dual arena estimates + persistent/scratch disclosure, `docs/ARENA_ESTIMATOR.md`, and optional cuttable P3 TFLM empirical validation script. Explicitly excludes MCU target profiles, target fit verdicts, TFLM/CMSIS-NN compatibility catalogs, firmware C-header export, `edgeforge_api`, `web`, and Raspberry Pi benchmarking.

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
|----------|-----------|------------------|
| **`run-record`** (`../../contracts/run-record/`) | **Consumed & Additive Update** (`1.3.0 -> 1.4.0`) | Consumes and emits `profile.json` (`schemas/profile.schema.json`) and stage `manifest.json` (`schemas/manifest.schema.json`). Adds strictly backward-compatible `1.4.0` support for `target_verdicts: []` (`minItems: 0` when targets are out of scope), `operators` `minItems: 0` (zero-op models), scalar `shape: []` (`minItems: 0`), `int8_full_floatio` & `unknown` in `variant`, plus optional additive fields (`subgraph_inputs`, `subgraph_outputs`, `peak_operator_index`, `total_macs`, `total_flops`, persistent/scratch fields, overhead breakdown, `flops`, `is_peak`, `is_variable`, `is_constant`, `byte_size`). Preserves 100% of existing `required` arrays and `1.0.0`–`1.3.0` fixtures. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Consumed & Additive Update** (`1.3.0 -> 1.4.0`) | Consumes and implements `edgeforge_core.facade.run_stage(..., "profile", variant=..., model_path=...)`, `edgeforge_core.facade.get_profile(model_id, run_id, variant)`, `edgeforge profile <target> [--json]`, `schemas/cli-profile.schema.json` (adding strictly optional `manifest` under `data` while keeping `required: ["profile_path_rel", "profile"]` unchanged), and `schemas/structured-error.schema.json`. |

> **Contract-First Gate (Root Principle I)**: Before landing any `packages/core` implementation commits, land ONE dedicated repo-root `contracts/` commit bumping `run-record` and `core-facade` from `1.3.0` to `1.4.0` (strictly additive, backward-compatible with all `1.0.0`–`1.3.0` fixtures, with semantic validation enforcing `lower_bound.bytes <= planned_estimate.bytes` in `validate_contracts.py`) and verify `make contracts-check` passes. See [contracts/contract-traceability.md](contracts/contract-traceability.md) for the exact schema diff.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | Dedicated repo-root `contracts/` commit (`1.3.0 -> 1.4.0`) lands first for `run-record` and `core-facade` with valid/invalid fixtures, semantic `lower_bound <= planned_estimate` check, and `make contracts-check` green. |
| **II. Honesty & Claim Discipline** | PASS | Every arena and Flash field carries `"label": "estimate"`; `analysis_mode: "static_analysis_only"`; `scratch_and_interpreter_captured: false`; Flash carries `folded_into_arena: false`; out-of-scope operator compatibility defaults to `"UNKNOWN"` with `tflm_ops_list_version: "not_evaluated"` and `target_verdicts: []` (zero fabricated verdicts); optional P3 TFLM validation reports raw error citing script + JSON. |
| **III. Core Independence** | PASS | `edgeforge profile <model.tflite>` and `edgeforge_core.facade.{run_stage,get_profile}` run standalone offline with zero API or web servers running. |
| **IV. Reproducibility & Provenance** | PASS | `profile/manifest.json` records input `.tflite` SHA-256, output `profile.json` SHA-256, `flatbuffers` + schema + `core` versions, planner parameters, seed, git SHA + dirty flag, UTC ISO-8601 timestamp, wall-clock duration, and `rerun_comparison`. |
| **V. File & Schema Boundaries Only** | PASS | Only `contracts/` schemas and emitted files (`profile.json`, `summary.md`, `manifest.json`) cross component boundaries; `_tflite_schema` and `arena_estimator` stay strictly private inside `edgeforge_core`. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | Vendored `_tflite_schema/SCHEMA_VERSION.md` documents Apache-2.0 upstream license of `schema.fbs`; zero `.tflite` binary weights or datasets committed to git (synthetic fixtures are built in-memory/temp dirs during test execution). |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default CI (`-m "not slow and not gpu and not hardware"`) tests FlatBuffer parsing, synthetic graphs (linear, residual, concat, fragmentation), alignment, TF non-importability/non-import, contract schemas, CLI `--json`, and atomic errors; any real-TFLM validation script is excluded from default CI. |
| **VIII. Scope Discipline & Protected Core** | PASS | Strictly scoped to static `.tflite` parsing, dual arena estimation, MACs/FLOPs, `profile.json`, CLI/facade, and `docs/ARENA_ESTIMATOR.md`; User Story 4 (TFLM real-arena validation) is explicitly isolated as cuttable P3; MCU targets/verdicts/compatibility/export/API/web remain out of scope. |
| **IX. Security Baseline** | PASS | All file reads handle malformed/truncated FlatBuffers defensively without arbitrary code execution; `SAFE_ID_PATTERN` validates `model_id`/`run_id`/`variant`; no `shell=True`; no secrets or credentials. |

### Component Constitution (`packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | Zero web/ASGI packages in `pyproject.toml`; AST tests reject web/cross-component imports across all new modules. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | Static profiling executes completely in `core` using pure Python + `flatbuffers` + `numpy`, requiring zero `torch` or `tensorflow` processes or imports. |
| **III. Single Manifest-Driven Preprocessing** | N/A | Static FlatBuffer inspection and arena estimation require no image/audio input preprocessing. |
| **IV. Direct FlatBuffers Static Profiling (No TensorFlow Import)** | PASS | Parses `.tflite` directly via `flatbuffers` + vendored `_tflite_schema` in `tflite_flatbuffer.py`; `tests/unit/test_import_boundaries.py` and `tests/unit/test_profile_no_tensorflow.py` verify zero TensorFlow/LiteRT imports and zero interpreter execution even when TensorFlow is blocked/unimportable. |
| **V. Honest, Segregated Arena Estimates** | PASS | Dual arena estimates (`lower_bound` and `planned_estimate` with `alignment_bytes: 16`) carry `"label": "estimate"`, `folded_into_arena: false` on `flash_estimate`, separate `persistent_buffers_bytes`, and `scratch_and_interpreter_captured: false` with explicit CMSIS-NN/interpreter caveat. |
| **VI. Data-Driven TFLM Compatibility** | N/A | Operator compatibility classification (`tflm_ops_<version>.json`) is explicitly out of scope for this feature; profiler honestly records `classification: "UNKNOWN"`, `remediation_hint: null`, and `tflm_ops_list_version: "not_evaluated"`. |
| **VII. Content-Addressed Atomic Store** | PASS | `profile.json`, `summary.md`, `manifest.json`, and optional `--output` write atomically via `atomic_write_json` / `atomic_write_text` / `ArtifactStore`; failures clean temp files, record `error.json` (in run mode), and leave zero partial artifacts. |
| **VIII. Actionable Conversion Failures** | PASS | Missing, invalid, or truncated `.tflite` files and bad identifiers emit `StructuredError(stage="profile", ...)` with remediation guidance and zero raw tracebacks. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | Every module including `_tflite_schema/*.py` passes `mypy --strict`, `ruff`, and `test_strict_type_annotations_across_src_and_tests`; deterministic tie-breaking produces identical estimates across runs; run-mode profiling supports `stage_input_hash` caching with `--force`. |
| **X. Strict Public Surface** | PASS | Exposes only `edgeforge_core.facade.{run_stage, get_profile}` and `edgeforge profile --json` conforming to `../../contracts/core-facade/`. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 artifacts ([research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [quickstart.md](quickstart.md)) comply with every root and component principle with zero violations or waivers.

## Project Structure

### Documentation (this feature & repo docs)

```text
../../docs/
└── ARENA_ESTIMATOR.md                     # Authoritative documentation of planner rules, alignment, overhead, exclusions, MACs/FLOPs

specs/004-profile-tflite-arena/
├── plan.md                                # This file (/speckit-plan output)
├── research.md                            # Phase 0 technical decisions
├── data-model.md                          # Phase 1 schemas, state machine, and hand-computed synthetic graph math
├── quickstart.md                          # Phase 1 end-to-end validation guide
├── checklists/
│   └── requirements.md                    # Specification quality checklist
└── contracts/
    └── contract-traceability.md           # Consumed & produced contracts + 1.4.0 additive delta
```

### Source Code (repo-root `contracts/` + `packages/core/`)

```text
../../contracts/                           # Prerequisite dedicated additive 1.4.0 commit first
├── tools/
│   ├── validate_contracts.py              # Add semantic check: profile lower_bound.bytes <= planned_estimate.bytes
│   └── test_validator_self.py             # Unit self-test for profile arena monotonicity invariant
├── run-record/
│   ├── CONTRACT.md                        # Bump to 1.4.0 (document optional static-only profile fields & empty target_verdicts)
│   ├── schemas/profile.schema.json        # Additive 1.4.0 extensions & minItems relaxations (all required arrays unchanged)
│   └── fixtures/{valid,invalid}/          # Add profile--v1.4-static-no-verdicts.json & profile--v1.4-lower-exceeds-planned.json
└── core-facade/
    ├── CONTRACT.md                        # Bump to 1.4.0 (document variant/model_path kwargs on run_stage)
    ├── schemas/cli-profile.schema.json    # Add optional manifest under data (required keys unchanged)
    └── fixtures/{valid,invalid}/          # Add cli-profile--ok-v1.4-with-manifest.json & cli-profile--invalid-empty-profile-path.json

packages/core/
├── pyproject.toml                         # Add flatbuffers>=24.3,<26 + mypy override if needed
├── toolchain.lock                         # Pin flatbuffers exact version in core environment
├── scripts/
│   └── validate_arena_tflm.py             # CUTTABLE P3: optional TFLM empirical validation script writing raw JSON provenance
├── src/
│   └── edgeforge_core/
│       ├── _tflite_schema/                # NEW: strictly-typed vendored TFLite v3 FlatBuffer Python bindings + SCHEMA_VERSION.md
│       │   ├── SCHEMA_VERSION.md          # Upstream TF v2.18.0 schema.fbs provenance, Apache-2.0 note, flatc/typing notes
│       │   ├── __init__.py
│       │   ├── BuiltinOperator.py
│       │   ├── TensorType.py
│       │   ├── BuiltinOptions.py
│       │   ├── ActivationFunctionType.py
│       │   ├── Padding.py
│       │   ├── Model.py
│       │   ├── SubGraph.py
│       │   ├── OperatorCode.py
│       │   ├── Operator.py
│       │   ├── Tensor.py
│       │   ├── QuantizationParameters.py
│       │   ├── Buffer.py
│       │   ├── Conv2DOptions.py
│       │   ├── DepthwiseConv2DOptions.py
│       │   ├── Pool2DOptions.py
│       │   ├── FullyConnectedOptions.py
│       │   ├── TransposeConvOptions.py
│       │   ├── ConcatenationOptions.py
│       │   ├── ReshapeOptions.py
│       │   └── BatchMatMulOptions.py
│       ├── tflite_flatbuffer.py           # EXTENDED IN PLACE: migrate reader/writer onto flatbuffers + _tflite_schema; add version, custom_op_name, per_channel, is_variable, byte_size, options, parameter_count, subgraph I/O
│       ├── arena_estimator.py             # NEW: pure-Python liveness analysis, lower bound, greedy-by-size 16B planner + 16B/tensor overhead, persistent/scratch accounting, MACs/FLOPs
│       ├── profile_report.py              # NEW: ProfileReport builder (honest out-of-scope defaults) & human-readable table/summary formatter
│       ├── provenance.py                  # Add ProfileReport & sub-models matching run-record/profile.schema.json v1.4.0
│       ├── errors.py                      # Add ProfileCliData & ProfileCliEnvelope matching core-facade/cli-profile.schema.json v1.4.0
│       ├── stages/
│       │   └── profile.py                 # NEW: standalone .tflite & run-store profile stage orchestrator, input-hash cache, atomic CAS & --output persistence
│       ├── facade.py                      # Wire run_stage(..., "profile", variant=..., model_path=...) and implement get_profile(model_id, run_id, variant)
│       └── cli.py                         # Add `edgeforge profile <target>` (--run/--run-id, --variant, --output, --force, --json, workspace overrides)
└── tests/
    ├── fixtures/
    │   └── tflite_graphs.py               # NEW: small synthetic .tflite fixture builder helper (linear chain, residual branch, concat, fragmentation, custom op, extended opcode, scalar/dynamic, unaligned sizes)
    ├── contract/
    │   ├── test_run_record_contract.py    # Extend with profile.json v1.4.0 & profile manifest schema tests
    │   └── test_core_facade_contract.py   # Extend with run_stage("profile"), get_profile, & `edgeforge profile --json` ok/error tests
    ├── unit/
    │   ├── test_tflite_flatbuffer.py      # Extend with version, custom op, extended opcode >=127, per_channel, variable tensor, option decoding, parameter_count, & corruption tests
    │   ├── test_arena_estimator.py        # NEW: hand-computed linear, residual, concat, fragmentation, 16-byte alignment, lower<=planned, persistent/variable, MACs/FLOPs tests
    │   ├── test_profile_no_tensorflow.py  # NEW: assert TensorFlow/LiteRT is blocked/unimportable and never enters sys.modules during parsing, estimation, CLI, or facade profiling
    │   ├── test_profile_report.py         # NEW: verify "estimate" labels, Flash non-folding, scratch/interpreter disclaimer, out-of-scope honesty, human tables
    │   └── test_import_boundaries.py      # Extend REQUIRED_TF_FREE modules with arena_estimator.py, profile_report.py, stages/profile.py, _tflite_schema/*
    └── integration/
        ├── test_profile_cli.py            # NEW: standalone `edgeforge profile model.tflite` (human, --json, --output), pipeline run profile, resumability, malformed binary failure with zero partial artifacts
        └── test_profile_converted_model.py # NEW: profile tiny_cnn converted FP32 & INT8 .tflite artifacts (produced in test or converted fixture) verifying real converter output parity
```

**Structure Decision**: Keep the `src/`-layout Python 3.11 package architecture established in features `001`–`003`. Extend `tflite_flatbuffer.py` in place using the `flatbuffers` library and vendored strictly typed schema bindings under `src/edgeforge_core/_tflite_schema/`, keep all memory estimation and MACs/FLOPs logic in a pure-Python module (`arena_estimator.py`) completely free of TensorFlow/LiteRT, expose profiling cleanly via `stages/profile.py`, `facade.py`, and `cli.py`, and place estimator engineering documentation at repository-root `docs/ARENA_ESTIMATOR.md`.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
