# Contract Validation Runner Interface

**Feature**: `001-contracts-baseline` | **Date**: 2026-11-20

This design artifact specifies the exact interface and rules enforced by `contracts/tools/validate_contracts.py`, `contracts/tools/test_contracts.py`, and `make contracts-check` across all eight contracts in `contracts/<name>/`.

---

## 1. Expected Repository Contract Inventory

The validator MUST verify that the exact baseline set of 8 contract directories exists under `contracts/`:

1. `contracts/run-record` (owner: `core`)
2. `contracts/bench-report` (owner: `edge`)
3. `contracts/golden-vectors` (owner: `contracts`)
4. `contracts/model-metadata` (owner: `core`)
5. `contracts/zoo-manifest` (owner: `core`)
6. `contracts/core-facade` (owner: `core`)
7. `contracts/api-openapi` (owner: `api`)
8. `contracts/pi-agent` (owner: `edge`)

---

## 2. `CONTRACT.md` Machine-Checked Header & Section Contract

Every `contracts/<name>/CONTRACT.md` MUST include:

1. A standardized metadata table or key-value header near the top:
   ```markdown
   - **Owner**: `<single-owner>`
   - **Consumers**: `<comma-separated consumers>`
   - **Schema Version**: `<MAJOR.MINOR.PATCH>`
   ```
   Rules:
   - `Owner` MUST match exactly one token from `{core, api, web, edge, contracts}` (no commas, slashes, or multiple owners).
   - `Consumers` MUST be non-empty.
   - `Schema Version` MUST match `^[0-9]+\.[0-9]+\.[0-9]+$`.
2. All six required level-2 (`##`) Markdown sections with non-empty bodies:
   - `## Purpose`
   - `## Owner`
   - `## Consumers`
   - `## Versioning Rule`
   - `## Invariants`
   - `## Error Semantics`

---

## 3. Schema & OpenAPI Validation Rules

1. **JSON Schema files** (`contracts/<name>/schemas/*.schema.json`):
   - MUST declare `"$schema": "https://json-schema.org/draft/2020-12/schema"`.
   - MUST declare a unique local `"$id": "https://edgeforge.local/contracts/<name>/<filename>"`.
   - MUST pass `jsonschema.Draft202012Validator.check_schema(schema)`.
2. **OpenAPI specifications** (`contracts/<name>/openapi.yaml`):
   - MUST declare `openapi: "3.1.0"`.
   - MUST declare `info.version` matching `CONTRACT.md` `Schema Version`.
   - MUST pass `openapi_spec_validator.validate(spec, cls=OpenAPIV31SpecValidator)`.
   - Every HTTP operation MUST declare a unique `operationId`.
   - All `components.schemas` entries MUST be registered into the shared local `referencing.Registry`.

---

## 4. Fixture Discovery & Validation Rules

1. Every contract directory MUST contain:
   - `fixtures/valid/` with at least one fixture per schema in `schemas/` (and at least one payload fixture for OpenAPI specs).
   - `fixtures/invalid/` with at least one fixture per schema (or OpenAPI payload group).
2. Fixture naming: `<target>--<case>.{json,yaml}`
   - `<target>` resolves to `contracts/<name>/schemas/<target>.schema.json`, OR `components.schemas.<target>` in `contracts/<name>/openapi.yaml`.
   - Unresolved `<target>` fails immediately.
3. **Valid fixtures** (`fixtures/valid/*`):
   - MUST pass both JSON Schema Draft 2020-12 validation (with `FormatChecker`) and any contract semantic checks (e.g., `zoo-manifest` calibration/evaluation disjointness).
   - Any failure prints contract name, fixture path, JSON path of failing field, and validation message.
4. **Invalid fixtures** (`fixtures/invalid/*`):
   - MUST fail schema validation or contract semantic checks.
   - If an invalid fixture passes, the test FAILS with `"Invalid fixture unexpectedly passed validation: <path>"`.
   - On expected rejection, the validator captures and exposes the clear diagnostic message (field path + violated constraint) and asserts the diagnostic message is non-empty and actionable.

---

## 5. CLI & Makefile Entry Points

- **CI / Developer Target**:
  ```bash
  make contracts-check
  ```
- **Standalone Diagnostic Script**:
  ```bash
  python3 contracts/tools/validate_contracts.py
  ```
  - Exit code `0`: All contracts, schemas, OpenAPI specs, `CONTRACT.md` headers, valid fixtures, and invalid fixtures passed checks.
  - Exit code `1`: One or more checks failed, printing structured diagnostics to stdout/stderr.
