# Phase 0 Research: EdgeForge Studio Contracts Baseline

**Feature**: `001-contracts-baseline` | **Date**: 2026-11-20

This document resolves all technical design choices for authoring, organizing, and validating the eight cross-component contracts under `contracts/<name>/` using JSON Schema Draft 2020-12, OpenAPI 3.1, Python 3.11, pytest, and `make contracts-check`.

---

## 1. JSON Schema Draft 2020-12 Validation & Offline `$ref` Resolution

- **Decision**: Use `jsonschema>=4.23` (`Draft202012Validator` with `FormatChecker`) paired with `referencing>=0.35` (`Registry` and `Resource`) to pre-register every schema under `contracts/` by canonical local `$id` URI (`https://edgeforge.local/contracts/<name>/<file>`).
- **Rationale**:
  - `jsonschema` 4.x provides complete Draft 2020-12 support (`$defs`, `if`/`then`/`else`, `contains`, `prefixItems`, `unevaluatedProperties`) and delegates `$ref` resolution to `referencing`.
  - Pre-loading every local JSON Schema and OpenAPI component schema into an in-memory `referencing.Registry` makes cross-contract references (e.g., `pi-agent` referencing `bench-report`, `core-facade` referencing `run-record` and `zoo-manifest`, `api-openapi` referencing `run-record` and `bench-report`) 100% deterministic and offline—zero network access in CI or local dev.
  - Enabling `FormatChecker` with `rfc3339-validator` enforces ISO-8601 `date-time`, `uri`, and other standard formats on timestamps and URLs.
- **Alternatives considered**:
  - `fastjsonschema`: Incomplete Draft 2020-12 support (notably `if`/`then` and modern `$ref` resolution).
  - Node-based `ajv`: Would introduce a Node.js dependency to `make contracts-check`, contradicting the Python 3.11 + pytest requirement.

## 2. OpenAPI 3.1 Validation & Payload Fixture Testing

- **Decision**: Validate `contracts/api-openapi/openapi.yaml` and `contracts/pi-agent/openapi.yaml` structurally using `openapi-spec-validator>=0.7` (`openapi_v31_spec_validator`), and validate HTTP request/response JSON fixtures directly against named schemas in `components.schemas` using `Draft202012Validator` backed by the shared `referencing.Registry`.
- **Rationale**:
  - OpenAPI 3.1.0 aligns natively with JSON Schema Draft 2020-12 (`jsonSchemaDialect: "https://json-schema.org/draft/2020-12/schema"`), allowing identical schema semantics across standalone JSON Schemas and HTTP service specs without `nullable: true` translation quirks.
  - `openapi-spec-validator` validates OpenAPI 3.1 documents offline against the official OpenAPI 3.1 schema.
  - Validating fixtures directly against `components.schemas.<Name>` produces pinpoint JSON-path error diagnostics for invalid fixtures and guarantees that the schemas consumed by TypeScript client generators match the tested wire payloads.
- **Alternatives considered**:
  - `prance`: Primarily targets OpenAPI 3.0 and pulls extra resolver dependencies.
  - `spectral` (CLI): Requires Node.js/npm in CI.
  - OpenAPI 3.0.3: Incompatible with Draft 2020-12 keywords (`type: ["string", "null"]`, `const`, `prefixItems`).

## 3. YAML Parsing for `zoo-manifest` and OpenAPI Specs

- **Decision**: Use `PyYAML>=6.0` with `yaml.safe_load()` for loading OpenAPI `.yaml` specifications and `zoo-manifest` `.yaml` fixtures.
- **Rationale**: `yaml.safe_load()` prevents arbitrary Python object deserialization (aligning with Constitution Principle IX), handles standard YAML 1.1/1.2 subsets cleanly, and produces plain Python mappings/lists ready for `Draft202012Validator`.
- **Alternatives considered**: `ruamel.yaml` (unnecessary overhead when round-trip comment preservation is not needed).

## 4. Fixture Discovery & Schema-Mapping Convention

- **Decision**: Use a uniform, zero-boilerplate directory and filename convention across all eight contracts:
  ```text
  contracts/<name>/
  ├── CONTRACT.md
  ├── openapi.yaml              # HTTP contracts only (api-openapi, pi-agent)
  ├── schemas/
  │   └── <schema>.schema.json  # JSON Schema Draft 2020-12 files
  └── fixtures/
      ├── valid/
      │   └── <target>--<case>.{json,yaml}
      └── invalid/
          └── <target>--<case>.{json,yaml}
  ```
  The `<target>` prefix before `--` maps deterministically:
  1. First, check `contracts/<name>/schemas/<target>.schema.json`.
  2. If not found and `contracts/<name>/openapi.yaml` exists, resolve `components.schemas.<target>` inside `openapi.yaml`.
  3. If neither exists, fail validation immediately with a clear error so orphaned fixtures can never be silently skipped.
- **Rationale**: Eliminates hand-maintained fixture-to-schema index files that drift out of sync, scales cleanly to 12+ schemas in `core-facade`, and lets pytest auto-discover every fixture as an individual parametrized test case.
- **Alternatives considered**: A separate `fixtures/manifest.json` mapping file (redundant maintenance burden); naming fixtures after contracts only (ambiguous when a contract owns multiple schemas like `run-record` or `core-facade`).

## 5. Schema-Level vs Validator-Level Invariant Enforcement

- **Decision**: Enforce every invariant expressible in JSON Schema Draft 2020-12 directly inside the schema files, and enforce cross-sibling equality invariants (which JSON Schema cannot express natively) in a small, explicit semantic-rules hook inside `contracts/tools/validate_contracts.py`.
- **Schema-level invariants**:
  - `schema_version` required on every document matching `^[0-9]+\.[0-9]+\.[0-9]+$`.
  - `bench-report`: `if` any throttle flag is `true` → `then` `validity` MUST be `"INVALID"`.
  - `model-metadata`: `if` `operators` `contains` `classification: "UNSUPPORTED"` → `then` `mcu_ready` MUST be `false` and `mcu_ready_reasons` MUST be non-empty.
  - `run-record/profile`: `analysis_mode: const "static_analysis_only"`, dual arena estimates (`lower_bound`, `planned_estimate` with `alignment_bytes: const 16`) both tagged `kind: const "estimate"`, separate `flash_estimate` with `folded_into_arena: const false`, mandatory non-empty `limitations_note`.
  - `api-openapi` & `pi-agent`: safe identifier pattern `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$` rejecting `/`, `\`, and `..` path traversal.
- **Validator-level semantic invariant (1 rule)**:
  - `zoo-manifest` (`model-manifest`): calibration and evaluation datasets MUST be disjoint—if `datasets.calibration.path == datasets.evaluation.path`, they MUST NOT share identical `split` (or both omit `split`) with overlapping sample sets/seeds; specifically, identical `(path, split)` is rejected as a disjointness violation unless distinct explicit non-overlapping splits are declared.
- **Rationale**: Maximizes portability of rules across Python, TypeScript, and edge consumers while still making the `zoo-manifest` disjointness invariant mechanically testable on invalid fixtures in `make contracts-check`.

## 6. `CONTRACT.md` Governance Header & Lint Rules

- **Decision**: Require every `contracts/<name>/CONTRACT.md` to start with a standardized metadata block (`Owner`, `Consumers`, `Schema Version`, `Status`) and contain the six mandatory `##` headings: `Purpose`, `Owner`, `Consumers`, `Versioning Rule`, `Invariants`, and `Error Semantics`.
- **Rationale**: Enables `validate_contracts.py` to mechanically verify Constitution Principle I:
  - Exactly one valid owner (`core`, `api`, `web`, `edge`, or `contracts`).
  - Non-empty consumers list.
  - Valid SemVer `Schema Version` matching `openapi.yaml` `info.version` (for HTTP contracts) and schema descriptions/versions.
  - Presence and non-empty body for all six governance sections.

## 7. Python 3.11 Validation Script, Pytest Integration & `make contracts-check`

- **Decision**:
  - Implement `contracts/tools/validate_contracts.py` (Python 3.11 compatible, zero component imports, runnable both as a CLI diagnostic script and as a library) and `contracts/tools/test_contracts.py` (pytest test suite parametrizing: contract directory completeness, `CONTRACT.md` governance metadata, JSON Schema meta-validation, OpenAPI 3.1 validation, every valid fixture, and every invalid fixture asserting rejection + non-empty diagnostic message).
  - Declare minimal validation-only dependencies in `contracts/tools/requirements.txt` and root `pyproject.toml` (`requires-python = ">=3.11"`, `[dependency-groups]` / `[project.optional-dependencies]`), keeping `packages/` untouched (no component implementation code).
  - Add a root `Makefile` with `.PHONY: contracts-check` running `$(PYTEST) -v contracts/tools/test_contracts.py` (with `PYTEST` defaulting to `.venv/bin/pytest` if present, else `pytest`, overrideable in CI).
- **Rationale**: Runs completely offline in <2 seconds, integrates cleanly with GitHub Actions or local `uv`/venv workflows, gives crisp per-fixture pytest output, and introduces zero component code.
- **Alternatives considered**: Standalone bash script without pytest (loses granular per-fixture test reporting and JUnit/CI integration requested by the user); putting tests inside `packages/core/tests` (violates component separation and "no component code").
