# Implementation Plan: EdgeForge Studio Contracts Baseline

**Branch**: `001-contracts-baseline` | **Date**: 2026-11-20 | **Spec**: [spec.md](file:///home/fablabnnlh/edgeforge-studio/specs/001-contracts-baseline/spec.md)

**Input**: Feature specification from `/specs/001-contracts-baseline/spec.md` and technical constraints: JSON Schema Draft 2020-12, OpenAPI 3.1, Python 3.11 validation script run through pytest, contracts at `contracts/<name>/`, CI target `make contracts-check`, no component code.

## Summary

Establish the versioned (`1.0.0`) cross-component contracts baseline for EdgeForge Studio across eight contract packages under `contracts/<name>/` (`run-record`, `bench-report`, `golden-vectors`, `model-metadata`, `zoo-manifest`, `core-facade`, `api-openapi`, `pi-agent`). Each contract delivers machine-readable JSON Schema Draft 2020-12 schemas and/or OpenAPI 3.1.0 specifications, a governance-checked `CONTRACT.md`, and positive/negative fixtures. A lightweight, offline Python 3.11 validation engine under `contracts/tools/` executed through `pytest` and invoked via `make contracts-check` verifies every schema, OpenAPI document, `CONTRACT.md` header, valid fixture, and invalid fixture without introducing any component implementation code.

## Technical Context

**Language/Version**: Python 3.11+ (validation script and pytest runner only; no component implementation code); JSON Schema Draft 2020-12; OpenAPI 3.1.0; YAML 1.2 / JSON  
**Primary Dependencies**: `jsonschema>=4.23` (with `format-nongpl` / `rfc3339-validator`), `referencing>=0.35`, `openapi-spec-validator>=0.7`, `PyYAML>=6.0`, `pytest>=8.0`  
**Storage**: File-based static repository artifacts (`contracts/<name>/`)  
**Testing**: `pytest` driving `contracts/tools/validate_contracts.py` via `contracts/tools/test_contracts.py`, invoked by `make contracts-check`  
**Target Platform**: Linux developer workstations and Linux CI runners (offline-capable)  
**Project Type**: Cross-component interface contracts & schema validation suite  
**Performance Goals**: Complete full `make contracts-check` run (all 8 contracts, schemas, OpenAPI specs, valid/invalid fixtures, `CONTRACT.md` lint) in under 15 seconds (target <3 seconds)  
**Constraints**: Zero network access during validation; zero component implementation code (`core`, `api`, `web`, `edge`); zero real model weights, datasets, or secrets committed; strict single-owner governance per contract  
**Scale/Scope**: 8 contract packages, ~23 JSON Schema Draft 2020-12 files, 2 OpenAPI 3.1.0 specs, 8 `CONTRACT.md` docs, 50+ valid and invalid fixtures, 1 validation engine + pytest suite + root `Makefile` target

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | All 8 contracts live under `contracts/<name>/`, declare exactly one owner (`core`, `api`, `edge`, or `contracts`) and explicit `schema_version: "1.0.0"`, document additive-only minor/patch evolution, and land before any component code. |
| **II. Honesty & Claim Discipline** | PASS | `run-record/profile` and `model-metadata` schemas enforce `analysis_mode: "static_analysis_only"`, explicit `"estimate"` labels on both arena estimates and separate Flash, `folded_into_arena: false`, and scratch/interpreter caveats; `evaluation` enforces `execution_device: "cpu"` and fallback-dataset labeling; fixtures use vendor-neutral Cortex-M profiles. |
| **III. Core Independence** | PASS | `run-record`, `zoo-manifest`, `model-metadata`, and `core-facade` CLI `--json` schemas define a complete headless CLI workflow independent of `api` and `web`. |
| **IV. Reproducibility & Provenance** | PASS | `manifest.schema.json` and `bench-report.schema.json` require input/output SHA-256 hashes, tool versions, parameters, seed, git commit SHA + dirty flag, UTC ISO-8601 timestamp, wall-clock duration, and re-run hash-match indicator. |
| **V. File & Schema Boundaries Only** | PASS | `core-facade` restricts `api` to 5 documented Python functions + CLI `--json`; `golden-vectors` is owned by `contracts` so `edge` never imports `core`. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | `zoo-manifest` requires `license` and `committed_to_repo: false` for weights; YOLOv8 fixture cites `AGPL-3.0`; golden vectors use tiny synthetic numeric arrays; no binaries/weights/datasets/secrets committed. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | `make contracts-check` runs fast offline pytest checks across every schema, OpenAPI spec, valid/invalid fixture, and `CONTRACT.md` governance header. |
| **VIII. Scope Discipline & Protected Core** | PASS | `pi-agent/CONTRACT.md` explicitly preserves the protected manual CLI + `bench-report` JSON fallback workflow alongside optional agent mode. |
| **IX. Security Baseline** | PASS | `api-openapi` and `pi-agent` target LAN-only deployment, specify env-supplied HTTP bearer auth, enforce safe ID regexes forbidding filesystem paths, and define `413`/`415` upload size/type enforcement. |

**Post-Design Re-Check**: All Phase 1 artifacts (`research.md`, `data-model.md`, `contracts/validation-runner.md`, `quickstart.md`) satisfy all nine constitutional principles with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
specs/001-contracts-baseline/
├── plan.md                          # This file (/speckit-plan output)
├── research.md                      # Phase 0 technical decisions
├── data-model.md                    # Phase 1 entities, fields, invariants, state machine
├── quickstart.md                    # Phase 1 validation & smoke-test guide
├── checklists/
│   └── requirements.md              # Specification quality checklist
├── contracts/
│   └── validation-runner.md         # Phase 1 validation runner & CONTRACT.md rules
└── tasks.md                         # Phase 2 output (/speckit-tasks - not created here)
```

### Repository Deliverables (to be created during `/speckit-implement`)

```text
Makefile                             # Defines `make contracts-check` CI target
pyproject.toml                       # Python >=3.11 metadata, pytest config, contracts deps
contracts/
├── tools/
│   ├── requirements.txt             # Pinned minimal validation dependencies
│   ├── validate_contracts.py        # Python 3.11 offline validator (schemas, OpenAPI, fixtures, CONTRACT.md)
│   └── test_contracts.py            # Parametrized pytest suite invoked by `make contracts-check`
├── run-record/
│   ├── CONTRACT.md                  # Owner: core; Consumers: api, web
│   ├── schemas/
│   │   ├── manifest.schema.json
│   │   ├── evaluation.schema.json
│   │   └── profile.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── bench-report/
│   ├── CONTRACT.md                  # Owner: edge; Consumers: core, api, web
│   ├── schemas/
│   │   └── bench-report.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── golden-vectors/
│   ├── CONTRACT.md                  # Owner: contracts; Consumers: core, edge
│   ├── schemas/
│   │   ├── preprocess-vector.schema.json
│   │   ├── yolo-nms-vector.schema.json
│   │   └── quantize-vector.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── model-metadata/
│   ├── CONTRACT.md                  # Owner: core; Consumers: edge, firmware-users
│   ├── schemas/
│   │   └── model-metadata.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── zoo-manifest/
│   ├── CONTRACT.md                  # Owner: core; Consumers: api
│   ├── schemas/
│   │   ├── model-manifest.schema.json
│   │   └── mcu-target.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── core-facade/
│   ├── CONTRACT.md                  # Owner: core; Consumers: api
│   ├── schemas/
│   │   ├── structured-error.schema.json
│   │   ├── cli-zoo-list.schema.json
│   │   ├── cli-zoo-show.schema.json
│   │   ├── cli-convert.schema.json
│   │   ├── cli-quantize.schema.json
│   │   ├── cli-evaluate.schema.json
│   │   ├── cli-profile.schema.json
│   │   ├── cli-export.schema.json
│   │   ├── cli-pipeline.schema.json
│   │   ├── cli-bench-import.schema.json
│   │   ├── cli-report.schema.json
│   │   └── cli-doctor.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
├── api-openapi/
│   ├── CONTRACT.md                  # Owner: api; Consumers: web
│   ├── openapi.yaml                 # OpenAPI 3.1.0 specification (/api/v1)
│   ├── schemas/
│   │   └── ws-event.schema.json
│   └── fixtures/
│       ├── valid/
│       └── invalid/
└── pi-agent/
    ├── CONTRACT.md                  # Owner: edge; Consumers: api
    ├── openapi.yaml                 # OpenAPI 3.1.0 specification (LAN-only Pi agent)
    └── fixtures/
        ├── valid/
        └── invalid/
```

**Structure Decision**: Keep all contract specifications, fixtures, and contract-only validation tooling cleanly self-contained under `contracts/`, plus root `Makefile` and `pyproject.toml` so CI can invoke `make contracts-check` from the repo root. Leave `packages/` completely untouched so zero component implementation code is introduced.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
