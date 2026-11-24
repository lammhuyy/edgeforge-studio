# Contract Traceability: `005-mcu-targets-compat`

**Feature**: `005-mcu-targets-compat` | **Date**: 2026-11-24 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used |
| --- | --- | --- | --- |
| **`zoo-manifest`** | **Consumed & Additive Update** (`1.2.0 -> 1.3.0`) | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/mcu-target.schema.json`, `fixtures/valid/mcu-target--*.yaml`, `fixtures/invalid/mcu-target--*.yaml` |
| **`run-record`** | **Consumed Only** (`1.4.0`, unchanged) | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/profile.schema.json`, `schemas/manifest.schema.json` |
| **`core-facade`** | **Consumed Only** (`1.4.0`, unchanged) | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-profile.schema.json`, `schemas/structured-error.schema.json`, Python `edgeforge_core.facade.{run_stage, get_profile}` |

---

## 2. Prerequisite Additive `contracts/` Commit (`zoo-manifest` `1.2.0 -> 1.3.0`)

Per Root Constitution Principle I (**Contract-First Interfaces**), `edgeforge_core` owns `zoo-manifest`, and any additive schema extension MUST land in a dedicated repository-root `contracts/` commit (`make contracts-check` green) before implementation code in `packages/core` lands.

### Exact Additive Delta (`../../contracts/zoo-manifest/`)

1. **`../../contracts/zoo-manifest/CONTRACT.md`**:
   - Bump `Schema Version` from `1.2.0` to `1.3.0`.
   - Document the optional additive MCU target metadata fields (`display_name`, `description`, `part_number`, `datasheet_url`, `margin_threshold_pct`) while preserving all six existing invariants unchanged.
2. **`../../contracts/zoo-manifest/schemas/mcu-target.schema.json`**:
   - Keep `required` array **100% unchanged**: `["schema_version", "name", "core", "total_flash_bytes", "total_sram_bytes", "reserved_sram_pct", "cmsis_nn_available", "dsp_available"]`.
   - Keep `"additionalProperties": false`.
   - Add five **strictly optional** properties:
     - `display_name`: `{"type": "string", "minLength": 1}`
     - `description`: `{"type": "string", "minLength": 1}`
     - `part_number`: `{"type": "string", "minLength": 1}`
     - `datasheet_url`: `{"type": "string", "format": "uri", "minLength": 1}`
     - `margin_threshold_pct`: `{"type": "number", "exclusiveMinimum": 0, "maximum": 90}`
3. **New Fixtures (`../../contracts/zoo-manifest/fixtures/`)**:
   - Valid: `fixtures/valid/mcu-target--at32f435zmt7-v1.3.yaml` (exercises `schema_version: "1.3.0"`, exact Artery `AT32F435ZMT7` datasheet values, `part_number`, `datasheet_url`, `display_name`, `description`, `margin_threshold_pct: 15`).
   - Invalid: `fixtures/invalid/mcu-target--v1.3-bad-margin-threshold.yaml` (exercises out-of-range `margin_threshold_pct: 0` or `> 90` rejection).
4. **Zero changes to `run-record` (`1.4.0`) or `core-facade` (`1.4.0`)**:
   - `profile.schema.json` already defines `tflm_ops_list_version`, `operators[].classification`, `operators[].remediation_hint`, and `target_verdicts[]` (`target_name`, `verdict`, `verdict_label`, `margin_pct`, `margin_threshold_pct`, `limiting_resource`, `flash_used_bytes`, `flash_budget_bytes`, `sram_used_bytes`, `sram_available_bytes`).
   - `core-facade` `CONTRACT.md` already defines `run_stage(..., targets: list[str] | None = None, ...)` and `cli-profile.schema.json` already validates `data.profile` against `profile.schema.json`.

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
| --- | --- | --- | --- |
| `FR-001` | Target YAMLs in `zoo/mcu_targets/*.yaml` with core, Flash, SRAM, reserved SRAM %, CMSIS-NN/DSP | `zoo-manifest` (`mcu-target.schema.json`), `mcu_targets.py` | `tests/contract/test_zoo_manifest_contract.py`, `tests/unit/test_mcu_targets.py` |
| `FR-002` | >=3 SRAM-class profiles (64 KB, 256 KB, 512 KB incl. `cortex_m7_512k`) + datasheet-sourced `AT32F435ZMT7` with URL comment | `zoo/mcu_targets/*.yaml` | `tests/contract/test_zoo_manifest_contract.py`, `tests/unit/test_mcu_targets.py` |
| `FR-003` | Additive-only `zoo-manifest` (`1.2.0 -> 1.3.0`); no breaking contract changes | `../../contracts/zoo-manifest/` | `make contracts-check`, `tests/contract/test_zoo_manifest_contract.py` |
| `FR-004` | Per `(variant x target)` verdicts (`FITS`, `FITS WITH MARGIN <X%`, `DOES NOT FIT`), limiting resource (`Flash`/`SRAM`), boundary accuracy | `run-record` (`profile.schema.json`), `verdict.py` | `tests/unit/test_verdict.py` |
| `FR-005` | `edgeforge profile model.tflite --target cortex_m7_512k` human + `--json` output | `core-facade` (`cli-profile.schema.json`), `cli.py`, `profile_report.py` | `tests/integration/test_profile_cli.py`, `tests/contract/test_core_facade_contract.py` |
| `FR-006` | Committed generator script parses TFLM source tree -> deterministic `edgeforge_core/data/tflm_ops_<version>.json`, version recorded in report | `scripts/generate_tflm_ops.py`, `src/edgeforge_core/data/tflm_ops_*.json` | `tests/unit/test_tflm_ops_generator.py`, `tests/unit/test_ops_compat.py` |
| `FR-007` | Per-op classification (`OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN`) from catalog + target CMSIS-NN/DSP | `ops_compat.py`, `run-record` (`profile.schema.json`) | `tests/unit/test_ops_compat.py` |
| `FR-008` | Flag unsupported builtins, custom ops, INT8 float leaks, 64-bit tensors, unsupported dtype combos, dynamic shapes | `ops_compat.py`, `tests/fixtures/tflite_graphs.py` | `tests/unit/test_ops_compat.py` |
| `FR-009` | Actionable suggested remediation on every warning | `ops_compat.py`, `profile_report.py` | `tests/unit/test_ops_compat.py`, `tests/integration/test_profile_cli.py` |
| `FR-010` | Extended `profile.json` validates against `run-record` & `core-facade` (`run_stage(..., targets=...)`, `get_profile`) | `run-record`, `core-facade`, `stages/profile.py`, `facade.py` | `tests/contract/test_run_record_contract.py`, `tests/contract/test_core_facade_contract.py` |
| `FR-011` | Static-analysis-only `"estimate"` honesty, non-endorsement, zero TensorFlow, zero API/web server | `profile_report.py`, `tests/unit/test_import_boundaries.py`, `tests/unit/test_profile_no_tensorflow.py` | `tests/unit/test_import_boundaries.py`, `tests/unit/test_profile_no_tensorflow.py` |
| `FR-012` | Structured actionable errors on unknown target, bad YAML, bad catalog; zero partial files | `core-facade` (`structured-error.schema.json`), `mcu_targets.py`, `stages/profile.py` | `tests/unit/test_mcu_targets.py`, `tests/integration/test_profile_cli.py` |
| `FR-013` | Scope exclusions (no firmware export, API, web, other model families) | `plan.md`, `tests/unit/test_import_boundaries.py` | Code review + AST boundary tests |
