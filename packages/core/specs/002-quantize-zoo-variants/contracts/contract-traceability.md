# Contract Traceability: `002-quantize-zoo-variants`

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](../spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Touched |
|----------|------|--------------------|----------------------------|
| **`zoo-manifest`** | **Consumed** | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/model-manifest.schema.json` (`1.2.0` additive), `fixtures/valid/model-manifest--*.yaml`, `fixtures/invalid/*.yaml` |
| **`golden-vectors`** | **Consumed** | `../../contracts/golden-vectors/` | `CONTRACT.md`, `schemas/preprocess-vector.schema.json`, `schemas/quantize-vector.schema.json`, `fixtures/valid/preprocess-vector--*.json`, `fixtures/valid/quantize-vector--*.json` (unchanged `1.0.0`) |
| **`run-record`** | **Produced** | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/manifest.schema.json` (`1.2.0` additive), `schemas/evaluation.schema.json` (`1.2.0` additive), `schemas/profile.schema.json` (`1.2.0` additive), `fixtures/valid/manifest--quantize-*.json` |
| **`core-facade`** | **Produced** | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-quantize.schema.json` (`1.2.0` additive), `schemas/structured-error.schema.json` (`1.2.0` additive), `fixtures/valid/cli-quantize--*.json`, `fixtures/valid/structured-error--*.json`, Python `edgeforge_core.facade.run_stage` |

---

## 2. Prerequisite Additive `contracts/` Commit (`1.1.0 -> 1.2.0`)

Per Root Constitution Principle I (**Contract-First Interfaces**), all schema additions MUST land in `../../contracts/` in a single dedicated commit at the repository root and pass `make contracts-check` **before** any `packages/core` implementation commits land. `edgeforge_core` (`core`) owns `run-record`, `core-facade`, and `zoo-manifest`. Every change below is strictly additive and backward-compatible within major version `1`:

1. **`run-record` (`1.1.0 -> 1.2.0`)**
   - `contracts/run-record/schemas/manifest.schema.json`:
     - Add per-mode stage names to `properties.stage.enum`: `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, `"quantize_int8_full_floatio"`.
     - Add optional top-level property `variants` (array of `$defs/variant_quantization_record`) recording per-variant quantization metadata without changing `required`:
       - Required inside each item: `variant` (`fp32 | fp16 | int8_dynamic | int8_full | int8_full_floatio`), `tflite_path_rel`, `model_sha256`, `file_size_bytes` (`>= 1`), `compression_ratio` (`> 0`), `mcu_deployable` (`boolean`), `mcu_deployable_reason` (`minLength: 1`).
       - Optional inside each item: `io_type` (`int8 | uint8 | float32 | float16`), `cache_hit` (`boolean`), `quantization_checks` (`{passed, io_params_valid, float_ops_detected, per_channel_weights, sanity_correlation}`).
   - `contracts/run-record/schemas/evaluation.schema.json` & `profile.schema.json`:
     - Add `"int8_full_floatio"` to `variant` enum so downstream stages remain consistent with `1.2.0` variant names.
   - Update `contracts/run-record/CONTRACT.md` Schema Version to `1.2.0` and add valid/invalid fixtures (`manifest--quantize-int8-full.json`, `manifest--quantize-bad-compression.json`).

2. **`core-facade` (`1.1.0 -> 1.2.0`)**
   - `contracts/core-facade/schemas/cli-quantize.schema.json`:
     - Add `"int8_full_floatio"` to `data.variants[].variant` enum.
     - Add optional fields on `data.variants[]`: `compression_ratio` (`> 0`), `mcu_deployable` (`boolean`), `mcu_deployable_reason` (`minLength: 1`), `io_type` (`int8 | uint8 | float32 | float16`), `cache_hit` (`boolean`), `float_ops_detected` (`list[str]`), `sanity_correlation` (`number | null`).
     - Add optional `manifest` (`$ref: https://edgeforge.local/contracts/run-record/manifest.schema.json`) on `data`.
   - `contracts/core-facade/schemas/structured-error.schema.json`:
     - Add `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, `"quantize_int8_full_floatio"` to `properties.stage.enum`.
   - Update `contracts/core-facade/CONTRACT.md` Schema Version to `1.2.0` and add valid/invalid fixtures (`cli-quantize--multi-mode.json`, `cli-quantize--invalid-compression.json`, `structured-error--quantize-leak.json`).

3. **`zoo-manifest` (`1.1.0 -> 1.2.0`)**
   - `contracts/zoo-manifest/schemas/model-manifest.schema.json`:
     - Add `"int8_full_floatio"` to `quantization.default_modes` item enum.
     - Add optional `quantization.leak_policy`: `{"type": "string", "enum": ["fail", "flag"], "default": "fail"}`.
     - Add optional `quantization.sanity_correlation_min`: `{"type": "number", "minimum": -1.0, "maximum": 1.0, "default": 0.9}`.
   - Update `contracts/zoo-manifest/CONTRACT.md` Schema Version to `1.2.0` and add valid/invalid fixtures (`model-manifest--quantize-policy.yaml`, `model-manifest--invalid-leak-policy.yaml`).

4. **`golden-vectors` (`1.0.0`, Unchanged)**
   - Consumed read-only: `preprocess-vector` fixtures verify calibration preprocessing parity, and `quantize-vector` fixtures verify affine float-to-int8 quantization math parity in `edgeforge_core`.

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| FR-001 | Modes (`fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`), `fp32` baseline preserved | `run-record` (`manifest.schema.json`), `core-facade` (`cli-quantize.schema.json`) | `tests/integration/test_quantize_tiny_cnn.py` |
| FR-002 | Calibration count `[100, 300]` (default `200`), deterministic fixed seed | `zoo-manifest` (`datasets.calibration`), `CalibrationVerificationResult` | `tests/unit/test_calibration.py` |
| FR-003 | Disjointness verified by path, `sample_id`, and `content_sha256` before quantization | `core-facade` (`structured-error.schema.json`) | `tests/unit/test_calibration.py`, `tests/integration/test_quantize_failures.py` |
| FR-004 | Single manifest-driven preprocessing via `edgeforge_core.preprocess` | `golden-vectors` (`preprocess-vector`, `quantize-vector`) | `tests/contract/test_golden_vectors_contract.py` |
| FR-005 | Manifest `quantization.io_type` (`int8`/`uint8`/`float32`) enforced on `int8_full`; `float32` on `int8_full_floatio` | `zoo-manifest`, `tflite_inspector` | `tests/unit/test_tflite_inspector.py`, `tests/integration/test_quantize_tiny_cnn.py` |
| FR-006 | Output dtype, I/O quant params present, `scale > 0`, `zero_point` in dtype range | `TfliteInspectionReport`, `verification_report.json` | `tests/unit/test_tflite_inspector.py` |
| FR-007 | Direct FlatBuffer float-op leak detection in `core` (no TF import) + `fail`/`flag` manifest policy | `zoo-manifest` (`leak_policy`), `run-record`, `core-facade` | `tests/unit/test_tflite_inspector.py`, `tests/unit/test_import_boundaries.py`, `tests/integration/test_quantize_failures.py` |
| FR-008 | File size, compression ratio vs FP32, `mcu_deployable` + human-readable reason | `run-record` (`manifest.variants`), `core-facade` (`cli-quantize`) | `tests/contract/test_run_record_contract.py`, `tests/contract/test_core_facade_contract.py` |
| FR-009 | INT8 vs FP32 output correlation sanity check above threshold (explicitly labeled non-accuracy) | `SanityCorrelationReport`, `verification_report.json` | `tests/integration/test_quantize_tiny_cnn.py`, `tests/integration/test_quantize_failures.py` |
| FR-010 | Per-mode stage manifests written atomically; input-hash cache skip; `--force` override | `run-record` (`manifest.schema.json`) | `tests/integration/test_quantize_resumability.py` |
| FR-011 | `tf-convert` isolated subprocess stage (`shell=False`, files + JSON-lines) | `quantize-worker-protocol.md`, `toolchain.lock` | `tests/unit/test_subprocess_runner.py`, `tests/unit/test_import_boundaries.py` |
| FR-012 | Structured errors per failed mode without damaging sibling modes or leaving partial artifacts | `core-facade` (`structured-error.schema.json`) | `tests/integration/test_quantize_failures.py` |
| FR-013 | Standalone `edgeforge quantize` CLI (human & `--json`) + `facade.run_stage(..., "quantize")` | `core-facade` (`cli-quantize.schema.json`, `CONTRACT.md`) | `tests/contract/test_core_facade_contract.py`, `tests/integration/test_quantize_tiny_cnn.py` |
| FR-014 | Strictly additive `1.2.0` contracts committed at repo root first | `../../contracts/` (`make contracts-check`) | `make contracts-check` + `tests/contract/` |
| FR-015 | Scope boundaries honored (no real-dataset eval, profile, export, QAT, YOLO, API/web/Pi) | `packages/core` | Code & scope audit |
