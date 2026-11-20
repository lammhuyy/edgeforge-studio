# Quickstart: Validating EdgeForge Studio Contracts

**Feature**: `001-contracts-baseline` | **Date**: 2026-11-20

This guide explains how to set up the lightweight Python 3.11+ validation environment and run the contract baseline checks locally or in CI.

---

## Prerequisites

- Python `>=3.11` (or `uv` to manage a local `.venv` with Python 3.11)
- GNU `make`

---

## 1. Install Validation-Only Dependencies

Using `uv` (recommended, isolates Python 3.11 without touching system Python):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r contracts/tools/requirements.txt
```

Or using standard `python3.11 -m venv`:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r contracts/tools/requirements.txt
```

---

## 2. Run the Full Contract Gate (`make contracts-check`)

From the repository root:

```bash
make contracts-check
```

### Expected Outcomes

- All 8 contract directories under `contracts/` are discovered (`run-record`, `bench-report`, `golden-vectors`, `model-metadata`, `zoo-manifest`, `core-facade`, `api-openapi`, `pi-agent`).
- Every `CONTRACT.md` passes owner, consumer, SemVer version, and 6-section governance validation.
- Every JSON Schema Draft 2020-12 file passes meta-schema validation with offline `$ref` resolution.
- Both OpenAPI 3.1 specifications (`api-openapi/openapi.yaml`, `pi-agent/openapi.yaml`) pass OpenAPI 3.1 structural validation and unique `operationId` checks.
- Every fixture in `fixtures/valid/` passes validation.
- Every fixture in `fixtures/invalid/` is rejected with a clear diagnostic message citing the violated field or invariant.
- Command completes offline in under 15 seconds with exit code `0`.

---

## 3. Run Standalone Diagnostic Output

To inspect the exact rejection messages produced for every invalid fixture:

```bash
.venv/bin/python contracts/tools/validate_contracts.py --verbose
```

---

## 4. Verify Negative-Failure Behavior (Smoke Check)

1. Temporarily break a valid fixture (e.g., remove `schema_version` from a file in `contracts/run-record/fixtures/valid/`) and run `make contracts-check`:
   - Expected: pytest fails with the exact fixture path and `'schema_version' is a required property`.
2. Temporarily fix an invalid fixture so it becomes valid and run `make contracts-check`:
   - Expected: pytest fails with `Invalid fixture unexpectedly passed validation`.
3. Revert the temporary edits and re-run `make contracts-check`:
   - Expected: all tests pass cleanly.

---

## References

- Feature Specification: [spec.md](file:///home/fablabnnlh/edgeforge-studio/specs/001-contracts-baseline/spec.md)
- Data Model & Schema Summary: [data-model.md](file:///home/fablabnnlh/edgeforge-studio/specs/001-contracts-baseline/data-model.md)
- Validation Runner Interface: [validation-runner.md](file:///home/fablabnnlh/edgeforge-studio/specs/001-contracts-baseline/contracts/validation-runner.md)
