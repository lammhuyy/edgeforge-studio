# Contract Traceability: `002-quantize-zoo-variants`

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used |
|----------|------|--------------------|-------------------------|
| **`zoo-manifest`** | **Consumed** (+ additive `1.2.0`) | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/model-manifest.schema.json`, `fixtures/valid/model-manifest--*.yaml`, `fixtures/invalid/*.yaml` |
| **`golden-vectors`** | **Consumed** (unchanged `1.0.0`) | `../../contracts/golden-vectors/` | `CONTRACT.md`, `schemas/preprocess-vector.schema.json`, `schemas/quantize-vector.schema.json`, `fixtures/valid/preprocess-vector--*.json`, `fixtures/valid/quantize-vector--*.json` |
| **`run-record`** | **Produced & Changed** (additive `1.2.0`) | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/manifest.schema.json`, `fixtures/valid/manifest--quantize-*.json` |
| **`core-facade`** | **Produced & Changed** (additive `1.2.0`) | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-quantize.schema.json`, `schemas/structured-error.schema.json`, `fixtures/valid/cli-quantize--*.json`, `fixtures/valid/structured-error--*.json`, Python `edgeforge_core.facade.run_stage` |

---

## 2. Prerequisite Additive `contracts/` Commit (`1.1.0 -> 1.2.0`, Repo Root First)

Per Root Constitution Principle I (**Contract-First Interfaces**), `edgeforge_core` owns `zoo-manifest`, `run-record`, and `core-facade`, and every schema addition MUST land in a dedicated `contracts/` commit at the repository root (`make contracts-check` green) before implementation code in `packages/core` lands.

Because `manifest.schema.json`, `cli-quantize.schema.json`, and `model-manifest.schema.json` enforce `"additionalProperties": false`, the following strictly additive, backward-compatible `1.2.0` updates are required:

1. **`run-record` (`1.1.0 -> 1.2.0`)** in `../../contracts/run-record/schemas/manifest.schema.json`:
   - Add per-mode sub-stage identifiers `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, and `"quantize_int8_full_floatio"` to `properties.stage.enum` (alongside existing `"quantize"`).
   - Add optional `properties.variants` (`array` of `$defs/quantized_variant_summary`) capturing per-variant `variant` (`fp32`, `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`), `tflite_path_rel`, `model_sha256`, `file_size_bytes`, `compression_ratio` (`number > 0`), `mcu_deployable` (`boolean`), `mcu_deployable_reason` (`string`, `minLength: 1`), and optional `io_type`, `float_ops_detected`, `correlation_sanity`.
   - Keep `required` unchanged so 100% of `1.0.0` and `1.1.0` manifest fixtures remain valid.
   - Add valid fixtures (`manifest--quantize-int8-full-substage.json`, `manifest--quantize-aggregate.json`) and invalid fixture (`manifest--quantize-nonpositive-compression.json`).

2. **`core-facade` (`1.1.0 -> 1.2.0`)** in `../../contracts/core-facade/schemas/cli-quantize.schema.json` and `structured-error.schema.json`:
   - In `cli-quantize.schema.json`:
     - Add `"int8_full_floatio"` to `data.properties.variants.items.properties.variant.enum`.
     - Add optional fields on `variants[]`: `compression_ratio` (`number > 0`), `mcu_deployable` (`boolean`), `mcu_deployable_reason` (`string`, `minLength: 1`), `io_type` (`enum: ["int8", "uint8", "float32"]`), `float_ops_detected` (`array` of strings), and `correlation_sanity` (`object | null`).
     - Add optional `manifest` (`$ref: https://edgeforge.local/contracts/run-record/manifest.schema.json`) on `data` (keeping `required: ["model_id", "run_id", "variants"]` unchanged so `cli-quantize--ok.json` v1.0.0 stays 100% valid).
   - In `structured-error.schema.json`:
     - Add `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, `"quantize_int8_full_floatio"` to `properties.stage.enum`.
   - Add valid fixtures (`cli-quantize--variants-with-deployability.json`, `structured-error--quantize-leak.json`) and invalid fixture (`cli-quantize--invalid-compression.json`).

3. **`zoo-manifest` (`1.1.0 -> 1.2.0`)** in `../../contracts/zoo-manifest/schemas/model-manifest.schema.json`:
   - Add `"int8_full_floatio"` to `properties.quantization.properties.default_modes.items.enum`.
   - Add optional `properties.quantization.properties.leak_policy`: `{"type": "string", "enum": ["flag", "fail"], "default": "flag"}`.
   - Add optional `properties.quantization.properties.correlation_min`: `{"type": "number", "minimum": -1.0, "maximum": 1.0, "default": 0.9}`.
   - Keep `required: ["default_modes", "io_type"]` unchanged so all `1.0.0` and `1.1.0` manifests remain 100% valid.
   - Add valid fixture exercising `leak_policy` + `correlation_min` and invalid fixture asserting out-of-range `correlation_min` / invalid `leak_policy` fails validation.

All updates are verified at repository root via `make contracts-check` before any `packages/core` implementation commits land.

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| `FR-001` | Modes `fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`; `fp32` baseline preserved | `core-facade` (`cli-quantize`), `run-record` (`manifest`) | `tests/integration/test_quantize_tiny_cnn.py` |
| `FR-002` | Resolve & verify prior `convert` baseline (`.onnx` + `_fp32.tflite`), fail fast if missing | `core-facade` (`structured-error`) | `tests/integration/test_quantize_failures.py` |
| `FR-003` | Calibration set from manifest, default 200, configurable `[100, 300]`, fixed seed | `zoo-manifest`, `CalibrationProvenance` | `tests/unit/test_calibration.py` + `test_quantize_failures.py` |
| `FR-004` | Calibration vs evaluation disjointness by content SHA-256 & sample ID; fail fast before quantization | `core-facade` (`structured-error`) | `tests/unit/test_calibration.py` + `test_quantize_failures.py` |
| `FR-005` | Single manifest-driven preprocessing + `golden-vectors` affine quantization parity | `golden-vectors` (`preprocess-vector`, `quantize-vector`) | `tests/contract/test_golden_vectors_contract.py` + `tests/unit/test_calibration.py` |
| `FR-006` | `io_type` (`int8`, `uint8`, `float32`) from manifest for `int8_full`; `float32` for `int8_full_floatio` | `zoo-manifest`, `QuantizationCheckReport` | `tests/integration/test_quantize_tiny_cnn.py` |
| `FR-007` | Verify output dtype, I/O quant params present, `scale > 0` finite, zero-point in dtype range | `QuantizationCheckReport` (`tflite_flatbuffer.py`) | `tests/unit/test_tflite_flatbuffer.py` + `test_quantize_tiny_cnn.py` |
| `FR-008` | TensorFlow-free float-op leak detection in `core`; apply manifest `leak_policy` (`flag` vs `fail`) | `QuantizationCheckReport`, `structured-error`, `zoo-manifest` | `tests/unit/test_tflite_flatbuffer.py` + `test_quantize_failures.py` + `test_import_boundaries.py` |
| `FR-009` | Per-variant `file_size_bytes`, `compression_ratio` vs FP32, `mcu_deployable` + reason | `run-record` (`manifest.schema.json` v1.2.0), `core-facade` (`cli-quantize` v1.2.0) | `tests/contract/test_run_record_contract.py` + `test_core_facade_contract.py` |
| `FR-010` | INT8 vs FP32 output correlation sanity check above configurable threshold (explicit sanity label) | `CorrelationSanityReport` | `tests/unit/test_quantize_math.py` + `test_quantize_tiny_cnn.py` + `test_quantize_failures.py` |
| `FR-011` | Independent per-mode stage manifests written atomically with full provenance | `run-record` (`manifest.schema.json` v1.2.0) | `tests/contract/test_run_record_contract.py` + `tests/unit/test_store.py` |
| `FR-012` | Canonical input-hash stage skipping on re-run; `--force` overrides; selective calibration invalidation | `manifest.json` (`parameters.cache_hit`, `rerun_comparison`) | `tests/integration/test_quantize_resumability.py` |
| `FR-013` | Structured error (`stage`, `op_name_if_known`, `log_excerpt`, `remediation`), zero raw tracebacks, sibling modes undamaged | `core-facade` (`structured-error.schema.json` v1.2.0) | `tests/integration/test_quantize_failures.py` |
| `FR-014` | Standalone `edgeforge quantize` (human & `--json`) + `edgeforge_core.facade.run_stage(..., "quantize")` | `core-facade` (`cli-quantize.schema.json` v1.2.0) | `tests/contract/test_core_facade_contract.py` + `test_import_boundaries.py` |
| `FR-015` | Contract-first additive updates & strict scope boundaries | `../../contracts/` (`make contracts-check`) | `tests/contract/*` + review gate |
