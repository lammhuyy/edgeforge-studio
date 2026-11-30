# Contract Traceability: Firmware-Ready Bundle Export

**Feature**: `006-export-firmware-bundle` | **Date**: 2026-11-27

## Contract Governance Sequence (Root Principle I & Core Principle X)

Per the feature requirements and constitution governance, contract finalization MUST land in a dedicated root `contracts/` commit **before** `packages/core` implementation depends on finalized fields:

1. **Root `contracts/` Commit (First)**:
   - Finalize `../../contracts/model-metadata/schemas/model-metadata.schema.json` (and update valid/invalid fixtures under `../../contracts/model-metadata/fixtures/`).
   - Add/verify `../../contracts/core-facade/schemas/cli-export.schema.json` (if not already present) and fixtures for `edgeforge export --json` (both `MCU-READY` and `NOT MCU-READY` success envelopes, plus structured error envelope).
2. **`packages/core` Implementation Commit(s) (Second)**:
   - Implement `export_codegen.py`, `export_metadata.py`, `export_bundle.py`, `stages/export.py`, `facade.py` (`run_stage(..., "export", ...)`), and `cli.py` (`edgeforge export`).
   - Add producer contract tests in `tests/contract/test_model_metadata_contract.py` and extend `tests/contract/test_core_facade_contract.py` and `tests/contract/test_run_record_contract.py`.

---

## Consumed Contracts

### 1. `run-record` (`../../contracts/run-record/`)
- **Consumed**:
  - `schemas/manifest.schema.json`: Reads prior `convert`, `quantize`, and `profile` stage manifests to resolve verified `.tflite` artifact digests and deterministic run `timestamp_utc`; writes `export/manifest.json` (`stage: "export"`) conforming to `manifest.schema.json`.
  - `schemas/profile.schema.json` (v1.4.0): Consumes `ProfileReport` (`operators[]`, `tflm_ops_list_version`, `arena_estimates`, `flash_estimate`, `target_verdicts[]`, `analysis_mode`, `estimate_disclaimer`) without breaking changes.

### 2. `zoo-manifest` (`../../contracts/zoo-manifest/`)
- **Consumed**:
  - `schemas/model-manifest.schema.json`: Consumes `ZooModelManifest` (`preprocess`, `output.labels`, `input.layout_source`) as the single authoritative preprocessing and label source (Constitution Principle III).

### 3. `core-facade` (`../../contracts/core-facade/`)
- **Consumed & Extended (Additive)**:
  - Public Python facade: `run_stage(model_id, "export", run_id=..., mode=..., out_path=..., force=..., ...)` returning a JSON-serializable `ExportCliEnvelope` dict.
  - CLI `--json` contract: `edgeforge export <model_id> --run <run_id> --mode <mode> --out <path> --json` conforming to `cli-export.schema.json`.
  - Structured error contract: `StructuredError` with `stage="export"`, actionable `message`, `op_name_if_known`, `remediation`, and zero raw tracebacks.

---

## Produced / Finalized Contract

### `model-metadata` (`../../contracts/model-metadata/schemas/model-metadata.schema.json`)

Finalized schema requirements for `model_metadata.json` inside every exported firmware bundle:

| Required Property | JSON Type | Notes |
|-------------------|-----------|-------|
| `schema_version` | `string` (semver) | Explicit finalized schema version |
| `model_id` | `string` (`SAFE_ID_PATTERN`) | Zoo model identifier |
| `run_id` | `string` (`SAFE_ID_PATTERN`) | Source run identifier |
| `mode` | `string` (enum) | `fp32`, `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio` |
| `model_filename` | `string` | `model_<id>_<mode>.tflite` |
| `model_sha256` | `string` (64-hex) | Exact `.tflite` SHA-256 digest |
| `model_size_bytes` | `integer` (`>= 1`) | Exact `.tflite` file size |
| `c_symbol_name` | `string` | Sanitized C identifier for byte array |
| `c_length_symbol` | `string` | `<c_symbol_name>_len` |
| `tool_version` | `string` | `edgeforge_core` version |
| `tflm_ops_list_version` | `string` | Exact TFLM catalog version used |
| `generated_at_utc` | `string` (date-time) | Deterministic run provenance UTC timestamp |
| `analysis_mode` | `"static_analysis_only"` | Static-analysis honesty marker |
| `estimate_disclaimer` | `string` | Explicit estimate disclaimer |
| `inputs` | `array<TensorDescriptor>` (`minItems: 1`) | `index`, `name`, `shape`, `dtype`, `scales[]`, `zero_points[]`, `quantized_dimension` |
| `outputs` | `array<TensorDescriptor>` (`minItems: 1`) | Same descriptor schema as `inputs` |
| `preprocessing` | `object` | `resize_mode`, `keep_aspect`, `color_order`, `mean[]`, `std[]`, `scale`, `input_layout`, `description` |
| `labels` | `array<string>` | Class labels (empty array allowed) |
| `operators` | `array<OperatorEntry>` | `index`, `name`, `custom_op_name?`, `classification`, `resolver_method?`, `remediation_hint?` |
| `arena_estimates` | `object` | Segregated `lower_bound` and `planned_estimate`, both `label: "estimate"` |
| `flash_estimate` | `object` | `label: "estimate"`, `bytes`, `folded_into_arena: false` |
| `target_verdicts` | `array<TargetVerdictEntry>` | Per-target MCU fit verdicts |
| `op_resolver_snippet` | `string` | Exact `MicroMutableOpResolver<N>` C++ registration snippet |
| `mcu_ready` | `boolean` | Readiness verdict (`false` whenever any `UNSUPPORTED` op exists) |
| `mcu_ready_status` | `"MCU-READY" \| "NOT MCU-READY"` | Human-readable readiness badge |
| `mcu_ready_reasons` | `array<string>` | Explicit reasons (non-empty when `mcu_ready: false`) |

All objects specify `"additionalProperties": false` for strict contract enforcement.

---

## CLI Interface Contract (`edgeforge export`)

```text
edgeforge export <model_id>
  --run <run_id>           (required: source pipeline run ID)
  --mode <mode>            (required: fp32 | fp16 | int8_dynamic | int8_full | int8_full_floatio)
  --out <path>             (required: destination .zip file path, written atomically)
  --force                  (optional: recompute export ignoring stage cache)
  --json                   (optional: emit core-facade JSON envelope to stdout)
  --zoo-dir <path>         (optional: override zoo/models directory)
  --artifacts-dir <path>   (optional: override artifacts directory)
  --workspace-dir <path>   (optional: override workspace root)
```

### Exit Codes
- `0`: Bundle exported atomically (note: an `UNSUPPORTED`-op variant still exits `0` because export succeeded, while prominently printing `NOT MCU-READY` with reasons and setting `mcu_ready: false` in JSON/metadata).
- `1`: Structured failure (invalid run/mode, missing profile, corrupt `.tflite`, contract validation error, or I/O failure), leaving zero partial files.
