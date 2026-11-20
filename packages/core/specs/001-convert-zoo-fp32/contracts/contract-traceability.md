# Contract Traceability: `001-convert-zoo-fp32`

**Feature**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used |
|----------|------|--------------------|-------------------------|
| **`zoo-manifest`** | **Consumed** | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/model-manifest.schema.json`, `fixtures/valid/model-manifest--*.yaml`, `fixtures/invalid/*.yaml` |
| **`golden-vectors`** | **Consumed** | `../../contracts/golden-vectors/` | `CONTRACT.md`, `schemas/preprocess-vector.schema.json`, `fixtures/valid/preprocess-vector--*.json` |
| **`run-record`** | **Produced** | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/manifest.schema.json`, `fixtures/valid/manifest--convert-*.json` |
| **`core-facade`** | **Produced** | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-convert.schema.json`, `schemas/structured-error.schema.json`, `fixtures/valid/cli-convert--ok.json`, `fixtures/valid/structured-error--*.json`, Python `edgeforge_core.facade.run_stage` |

---

## 2. Prerequisite Additive `contracts/` Commit (`1.1.0`)

Per Root Constitution Principle I (**Contract-First Interfaces**), no implementation code may alter cross-component schemas before `contracts/` is updated in its own dedicated commit. `edgeforge_core` owns `zoo-manifest`, `run-record`, and `core-facade`. The following strictly additive, backward-compatible `1.1.0` schema updates are required before feature implementation lands:

1. **`zoo-manifest` (`1.0.0 -> 1.1.0`)** in `../../contracts/zoo-manifest/schemas/model-manifest.schema.json`:
   - Add optional `export.parity_atol`: `{"type": "number", "exclusiveMinimum": 0, "default": 0.0001}` inside `properties.export.properties` (keeping `required: ["opset", "mcu_targets"]` unchanged so all `1.0.0` manifests remain valid).
   - Add a valid fixture exercising `export.parity_atol` and an invalid fixture asserting `parity_atol <= 0` fails schema validation.
2. **`run-record` (`1.0.0 -> 1.1.0`)** in `../../contracts/run-record/schemas/manifest.schema.json`:
   - Add `"source_to_onnx"` and `"onnx_to_tflite_fp32"` to `properties.stage.enum` (alongside `"convert"`), enabling each conversion sub-stage manifest under `artifacts/<model_id>/<run_id>/<stage>/manifest.json` (`ARC-8`) as well as the aggregate `convert/manifest.json` to validate against `manifest.schema.json`.
   - Add valid sub-stage manifest fixtures covering `source_to_onnx` and `onnx_to_tflite_fp32`.
3. **`core-facade` (`1.0.0 -> 1.1.0`)** in `../../contracts/core-facade/schemas/structured-error.schema.json`:
   - Add `"source_to_onnx"` and `"onnx_to_tflite_fp32"` to `properties.stage.enum`, allowing `StructuredError.stage` to report the exact failing conversion stage (`ING-6`) directly in `--json` error envelopes and `run_stage` failures.
   - Add a valid `structured-error--onnx2tf-op.json` fixture demonstrating `"stage": "onnx_to_tflite_fp32"` with `op_name_if_known`.

All changes pass `make contracts-check` across all 8 contract packages before any `packages/core` code PR is merged.

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| `ZOO-4` | Typed YAML manifest validation, clear field errors on invalid manifests | `zoo-manifest` (`model-manifest.schema.json`) | `tests/contract/test_zoo_manifest_contract.py` + `tests/unit/test_manifest.py` |
| `ZOO-1` | Multi-framework schema (`pytorch`, `keras`), initial `mobilenetv2_035_96` PyTorch manifest (`NCHW -> NHWC`, alpha 0.35, 96x96) | `zoo-manifest`, `zoo/models/mobilenetv2_035_96.yaml` | `tests/contract/test_zoo_manifest_contract.py` + `tests/integration/test_mobilenetv2_gpu.py` (`@pytest.mark.gpu`) |
| `ZOO-5` | Single manifest-driven preprocessing tested against golden vectors | `golden-vectors` (`preprocess-vector.schema.json`) | `tests/contract/test_golden_vectors_contract.py` |
| `ING-1` | Separate subprocess stages (`source_to_onnx`, `onnx_to_tflite_fp32`) via files + JSON-lines, `shell=False`, `toolchain.lock` | `subprocess-stage-protocol.md`, `toolchain.lock` | `tests/unit/test_subprocess_runner.py` + static boundary/security checks |
| `ING-2` | ONNX validation (`onnx.checker`, shape inference, 16-sample PyTorch vs ONNX Runtime parity vs manifest threshold) | `ParityReport`, `source_to_onnx/manifest.json` | `tests/integration/test_convert_tiny_cnn.py` |
| `ING-3` | FP32 TFLite vs ONNX Runtime parity on same 16 samples with NCHW/NHWC transposition | `ParityReport`, `onnx_to_tflite_fp32/manifest.json` | `tests/integration/test_convert_tiny_cnn.py` + `@pytest.mark.gpu` |
| `ING-6` | Structured actionable errors (`stage`, `op_name_if_known`, `log_excerpt`, `remediation`), no raw traceback | `core-facade` (`structured-error.schema.json`) | `tests/integration/test_convert_failures.py` (broken-op model & parity failure) |
| `ARC-8` | Stage manifest under `artifacts/<model_id>/<run_id>/<stage>/manifest.json` with hashes, versions, params, seed, git, UTC timestamp, duration | `run-record` (`manifest.schema.json`) | `tests/contract/test_run_record_contract.py` |
| `NFR-5` | Content-addressed artifact store written to temp then atomically moved; no partial files on failure | `artifacts/.cas/sha256/`, `artifacts/<model_id>/<run_id>/` | `tests/unit/test_store.py` (fault-injection mid-write test) + `test_convert_failures.py` |
| `CLI-2` | Input-hash stage skipping on re-run; `--force` overrides | `manifest.json` (`parameters.cache_hit`), CLI `convert --force` | `tests/integration/test_convert_resumability.py` |
| `ARC-9` | Identical metrics for identical inputs + seed; rerun hash comparison tracked | `manifest.json` (`rerun_comparison`) | `tests/integration/test_convert_resumability.py` |
| Facade / CLI | Standalone `edgeforge convert` (human & `--json`) + `edgeforge_core.facade.run_stage` | `core-facade` (`cli-convert.schema.json`, `CONTRACT.md`) | `tests/contract/test_core_facade_contract.py` + `tests/integration/test_cli_convert.py` |
