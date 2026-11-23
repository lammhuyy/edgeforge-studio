# Contract Traceability: `004-profile-tflite-arena`

**Feature**: `004-profile-tflite-arena` | **Date**: 2026-11-23 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used |
|----------|------|--------------------|-------------------------|
| **`run-record`** | **Consumed & Additive Update** (`1.3.0 -> 1.4.0`) | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/profile.schema.json`, `schemas/manifest.schema.json`, `fixtures/valid/profile--*.json`, `fixtures/invalid/profile--*.json` |
| **`core-facade`** | **Consumed & Additive Update** (`1.3.0 -> 1.4.0`) | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-profile.schema.json`, `schemas/structured-error.schema.json`, `fixtures/valid/cli-profile--*.json`, `fixtures/invalid/cli-profile--*.json`, Python `edgeforge_core.facade.{run_stage,get_profile}` |

---

## 2. Prerequisite Additive `contracts/` Commit (`1.3.0 -> 1.4.0`, Repo Root First)

Per Root Constitution Principle I (**Contract-First Interfaces**), `edgeforge_core` owns `run-record` and `core-facade`, and every schema addition MUST land in a dedicated `contracts/` commit at the repository root (`make contracts-check` green) before implementation code in `packages/core` lands.

Because `profile.schema.json` and `cli-profile.schema.json` enforce `"additionalProperties": false`, the following strictly additive, backward-compatible `1.4.0` updates are required so out-of-scope fields are never fabricated and all new static profiling fields serialize cleanly without rejecting existing `1.0.0`–`1.3.0` fixtures:

1. **`run-record` (`1.3.0 -> 1.4.0`)** in `../../contracts/run-record/schemas/profile.schema.json` and `../../contracts/run-record/CONTRACT.md`:
   - **Backward-compatible array/enum relaxations** (existing valid & invalid fixtures remain 100% compliant):
     - `properties.target_verdicts.minItems`: `1 -> 0` (permits `target_verdicts: []` when MCU target fit verdicts are out of scope rather than fabricating verdicts).
     - `properties.operators.minItems`: `1 -> 0` (supports valid zero-operator identity/pass-through `.tflite` models).
     - `$defs.tensor_entry.properties.shape.minItems`: `1 -> 0` (supports valid 0-D scalar tensors with `shape: []`).
     - `properties.variant.enum`: append `"int8_full_floatio"` and `"unknown"` alongside `["fp32", "fp16", "int8_dynamic", "int8_full"]`.
   - **Strictly optional additive properties** (all existing `required` arrays unchanged):
     - Top-level `properties`:
       - `subgraph_inputs`: `{"type": "array", "items": {"type": "integer", "minimum": 0}}`
       - `subgraph_outputs`: `{"type": "array", "items": {"type": "integer", "minimum": 0}}`
       - `peak_operator_index`: `{"type": ["integer", "null"], "minimum": 0}`
       - `total_macs`: `{"type": "integer", "minimum": 0}`
       - `total_flops`: `{"type": "integer", "minimum": 0}`
     - `properties.arena_estimates.properties`:
       - `persistent_buffers_bytes`: `{"type": "integer", "minimum": 0}`
       - `scratch_buffers_estimate_bytes`: `{"type": "integer", "minimum": 0}`
       - `persistent_and_scratch_note`: `{"type": "string", "minLength": 1}`
     - `properties.arena_estimates.properties.planned_estimate.properties`:
       - `packed_activation_bytes`: `{"type": "integer", "minimum": 0}`
       - `per_tensor_overhead_bytes`: `{"type": "integer", "minimum": 0}`
       - `overhead_bytes`: `{"type": "integer", "minimum": 0}`
     - `$defs.operator_entry.properties`:
       - `flops`: `{"type": "integer", "minimum": 0}`
       - `is_peak`: `{"type": "boolean"}`
     - `$defs.tensor_entry.properties`:
       - `is_variable`: `{"type": "boolean"}`
       - `is_constant`: `{"type": "boolean"}`
       - `byte_size`: `{"type": "integer", "minimum": 0}`
   - **Validator-level semantic invariant** in `../../contracts/tools/validate_contracts.py` (`check_semantic_invariants` + self-test in `test_validator_self.py`):
     - For `run-record` target `profile` (and `core-facade` target `cli-profile` when `data.profile` is present): verify `arena_estimates.lower_bound.bytes <= arena_estimates.planned_estimate.bytes`.
   - **New fixtures**:
     - Valid: `contracts/run-record/fixtures/valid/profile--v1.4-static-no-verdicts.json` (exercises empty `target_verdicts: []`, `"UNKNOWN"` classification, `subgraph_inputs`/`outputs`, `peak_operator_index`, `flops`, `is_peak`, scalar `shape: []`, persistent buffers, and per-tensor overhead fields).
     - Invalid: `contracts/run-record/fixtures/invalid/profile--v1.4-lower-exceeds-planned.json` (verifies `lower_bound.bytes > planned_estimate.bytes` is rejected).

2. **`core-facade` (`1.3.0 -> 1.4.0`)** in `../../contracts/core-facade/schemas/cli-profile.schema.json` and `../../contracts/core-facade/CONTRACT.md`:
   - Under `properties.data.oneOf[1].properties` (keeping `required: ["profile_path_rel", "profile"]` unchanged):
     - `manifest`: `{"$ref": "https://edgeforge.local/contracts/run-record/manifest.schema.json"}`
   - In `CONTRACT.md`: document optional `variant: str | None = None` and `model_path: Path | None = None` keyword arguments on `run_stage(...)` (backward-compatible defaults `None`).
   - Add valid fixture (`cli-profile--ok-v1.4-with-manifest.json`) and invalid fixture (`cli-profile--invalid-empty-profile-path.json`).

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| `FR-001` | Direct schema-bound FlatBuffer parsing via vendored bindings; zero TensorFlow / interpreter; extend `tflite_flatbuffer.py` | `_tflite_schema/*` + `SCHEMA_VERSION.md`, `tflite_flatbuffer.py` | `tests/unit/test_tflite_flatbuffer.py`, `tests/unit/test_import_boundaries.py`, `tests/unit/test_profile_no_tensorflow.py` |
| `FR-002` | Execution-order ops (`builtin_code`, `version`, `custom_op_name`), tensor metadata + `per_channel` quant, buffers, subgraph I/O, file size, parameter count | `run-record` (`profile.schema.json`), `tflite_flatbuffer.py` | `tests/unit/test_tflite_flatbuffer.py`, `tests/integration/test_profile_converted_model.py` |
| `FR-003` | Activation liveness analysis across linear, residual, concat, and `-1` absent inputs | `arena_estimator.py`, `tests/fixtures/tflite_graphs.py` | `tests/unit/test_arena_estimator.py` |
| `FR-004` | Dual `"estimate"` arena numbers (`lower_bound`, `planned_estimate` 16B greedy-by-size + documented overhead); `lower_bound <= planned_estimate` | `run-record` (`profile.schema.json`), `validate_contracts.py` | `tests/unit/test_arena_estimator.py`, `tests/contract/test_run_record_contract.py` |
| `FR-005` | Separate Flash (`folded_into_arena: false`), persistent/scratch separation, `scratch_and_interpreter_captured: false`, explicit `"estimate"` + CMSIS-NN caveats | `run-record` (`profile.schema.json`), `profile_report.py` | `tests/unit/test_profile_report.py`, `tests/integration/test_profile_cli.py` |
| `FR-006` | Per-operator output size, live-set size, estimated MACs/FLOPs, peak operator identification | `run-record` (`profile.schema.json`), `arena_estimator.py` | `tests/unit/test_arena_estimator.py`, `tests/unit/test_profile_report.py` |
| `FR-007` | Schema-valid `profile.json` + atomic persistence (zero partial artifacts on error) | `run-record` (`profile.schema.json`), `ArtifactStore` | `tests/contract/test_run_record_contract.py`, `tests/integration/test_profile_cli.py` |
| `FR-008` | `edgeforge profile model.tflite`, human tables, `--json` envelope purity | `core-facade` (`cli-profile.schema.json`), `cli.py` | `tests/contract/test_core_facade_contract.py`, `tests/integration/test_profile_cli.py` |
| `FR-009` | Standalone `core-facade` (`run_stage("profile")`, `get_profile`), structured errors without tracebacks | `core-facade` (`cli-profile.schema.json`, `structured-error.schema.json`), `facade.py` | `tests/contract/test_core_facade_contract.py`, `tests/integration/test_profile_cli.py` |
| `FR-010` | Estimator assumptions documented in `docs/ARENA_ESTIMATOR.md` | `../../docs/ARENA_ESTIMATOR.md` | Doc review + automated doc-presence/content assertions in `tests/unit/test_profile_report.py` |
| `FR-011` | Cuttable P3 TFLite Micro validation benchmark on >=2 small models reporting real error | `packages/core/scripts/validate_arena_tflm.py`, `docs/ARENA_ESTIMATOR.md` | Optional manual/non-CI execution |
| `FR-012` | Honest out-of-scope defaults (`target_verdicts: []`, `classification: "UNKNOWN"`) + prerequisite `contracts/` v1.4.0 commit | `../../contracts/` (`make contracts-check`) | `make contracts-check`, `tests/contract/*` |
| `FR-013` | Scope exclusions (no MCU targets/verdicts/compatibility catalog/export/API/web/Pi) | `spec.md`, `plan.md` | Code review + import boundary tests |
