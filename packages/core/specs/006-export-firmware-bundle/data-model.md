# Data Model: Firmware-Ready Bundle Export

**Feature**: `006-export-firmware-bundle` | **Date**: 2026-11-27

All Pydantic models use `ConfigDict(extra="forbid")` (and `protected_namespaces=()` where `model_*` field names appear), strict Python 3.11 typing (`mypy --strict`), and deterministic JSON serialization.

---

## 1. `ModelMetadataTensor`

Represents a single input or output tensor in `model_metadata.json`, parsed directly from the `.tflite` FlatBuffer without TensorFlow.

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `index` | `int` | `>= 0` | Subgraph tensor index |
| `name` | `str` | `min_length=1` | Tensor name from FlatBuffer |
| `shape` | `list[int]` | `min_length=1` | Tensor dimensions (may include `<= 0` for dynamic-shape models) |
| `dtype` | `str` | `min_length=1` | Canonical TFLite dtype (e.g. `INT8`, `UINT8`, `FLOAT32`) |
| `scales` | `list[float]` | finite floats | Quantization scales (`[]` if unquantized float tensor) |
| `zero_points` | `list[int]` | ints | Quantization zero-points (`[]` if unquantized float tensor) |
| `quantized_dimension` | `int` | `>= 0`, default `0` | Per-channel quantization axis (0 for per-tensor) |

---

## 2. `ModelMetadataPreprocess`

Single-source-of-truth preprocessing descriptor copied directly from `ZooModelManifest.preprocess` (Constitution Principle III).

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `resize_mode` | `Literal["bilinear", "letterbox", "nearest", "none"]` | enum | Image/input resize strategy |
| `keep_aspect` | `bool` | bool | Whether aspect ratio is preserved |
| `color_order` | `Literal["RGB", "BGR", "GRAY", "NONE"]` | enum | Channel color order |
| `mean` | `list[float]` | `min_length=1`, finite | Per-channel normalization mean |
| `std` | `list[float]` | `min_length=1`, all `> 0` | Per-channel normalization std |
| `scale` | `float` | `> 0.0`, finite | Input scaling factor (e.g., `1/255.0`) |
| `input_layout` | `Literal["NHWC", "NCHW", "NCW"]` | enum | TFLite model expected input layout (`NHWC` for vision zoo models) |
| `description` | `str` | `min_length=1` | Concise human-readable preprocessing summary for MCU engineers |

---

## 3. `ModelMetadataOperator`

Per-operator entry in `model_metadata.json`, derived from `ProfileReport.operators` + `TflmOpsCatalog`.

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `index` | `int` | `>= 0` | Execution-order operator index |
| `name` | `str` | `min_length=1` | Canonical builtin op name (or `CUSTOM`) |
| `custom_op_name` | `str \| None` | optional | Custom operator identifier when `name == "CUSTOM"` |
| `classification` | `Literal["OPTIMIZED", "REFERENCE", "UNSUPPORTED", "UNKNOWN"]` | enum | Data-driven TFLM/CMSIS-NN compatibility classification |
| `resolver_method` | `str \| None` | optional | TFLM `MicroMutableOpResolver` method name (e.g. `AddConv2D`), `None` if unsupported |
| `remediation_hint` | `str \| None` | optional | Actionable remediation when hazards or incompatibilities exist |

---

## 4. `ModelMetadataReport` (`model_metadata.json`)

Top-level schema for `model_metadata.json`, validated against the finalized `contracts/model-metadata/schemas/model-metadata.schema.json`.

| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `schema_version` | `str` | semver (e.g. `"1.1.0"`) | Finalized `model-metadata` schema version |
| `model_id` | `str` | `SAFE_ID_PATTERN` | Curated zoo model identifier |
| `run_id` | `str` | `SAFE_ID_PATTERN` | Source pipeline run identifier |
| `mode` | `VariantName` | `fp32 \| fp16 \| int8_dynamic \| int8_full \| int8_full_floatio` | Exported model quantization mode |
| `model_filename` | `str` | `model_<id>_<mode>.tflite` | Exact `.tflite` filename inside the bundle |
| `model_sha256` | `str` | `SHA256_PATTERN` | SHA-256 digest of `.tflite` binary |
| `model_size_bytes` | `int` | `>= 1` | Exact byte size of `.tflite` binary |
| `c_symbol_name` | `str` | valid C identifier | C byte array symbol name (`<name>`) |
| `c_length_symbol` | `str` | `<name>_len` | C array length constant symbol name |
| `tool_version` | `str` | `min_length=1` | `edgeforge_core` version string |
| `tflm_ops_list_version` | `str` | `min_length=1` | Exact TFLM operator catalog version used |
| `generated_at_utc` | `str` | RFC 3339 / ISO-8601 UTC | Deterministic timestamp from source run provenance |
| `analysis_mode` | `Literal["static_analysis_only"]` | const | Reinforces static-only honesty |
| `estimate_disclaimer` | `str` | `min_length=1` | Explicit static-estimate disclaimer |
| `inputs` | `list[ModelMetadataTensor]` | `min_length=1` | Ordered subgraph input tensors |
| `outputs` | `list[ModelMetadataTensor]` | `min_length=1` | Ordered subgraph output tensors |
| `preprocessing` | `ModelMetadataPreprocess` | required | Authoritative manifest preprocessing specification |
| `labels` | `list[str]` | list of strings (may be empty) | Class labels from manifest |
| `operators` | `list[ModelMetadataOperator]` | list (may be empty) | Ordered operator list with compatibility |
| `arena_estimates` | `ArenaEstimatesSection` | reused from `provenance.py` | Segregated SRAM arena estimates (`label: "estimate"`, `lower_bound`, `planned_estimate`) |
| `flash_estimate` | `FlashEstimateSection` | reused from `provenance.py` | Segregated Flash estimate (`label: "estimate"`, `folded_into_arena: false`) |
| `target_verdicts` | `list[TargetVerdictEntry]` | reused from `provenance.py` | Per-target MCU fit verdicts |
| `op_resolver_snippet` | `str` | `min_length=1` | Exact `MicroMutableOpResolver<N>` C++ snippet matching `model_ops_resolver.h` |
| `mcu_ready` | `bool` | required | `True` iff deployable to TFLite Micro with zero blocking incompatibilities |
| `mcu_ready_status` | `Literal["MCU-READY", "NOT MCU-READY"]` | consistent with `mcu_ready` | Human-readable readiness badge |
| `mcu_ready_reasons` | `list[str]` | `min_length=1` when `mcu_ready=False` | Explicit list of blocking reasons (or confirmation when ready) |

### Validation Invariants on `ModelMetadataReport`
1. `mcu_ready == True` implies `mcu_ready_status == "MCU-READY"` and **zero** operators have `classification in {"UNSUPPORTED", "UNKNOWN"}`.
2. `mcu_ready == False` implies `mcu_ready_status == "NOT MCU-READY"` and `len(mcu_ready_reasons) >= 1`.
3. `flash_estimate.folded_into_arena` is strictly `False`, and both `arena_estimates.lower_bound.label`, `arena_estimates.planned_estimate.label`, and `flash_estimate.label` are strictly `"estimate"`.
4. `c_length_symbol == f"{c_symbol_name}_len"`.

---

## 5. `ExportBundleFiles` (Internal Value Object)

In-memory deterministic representation of the 6 physical files (5 logical deliverables) packed into the `.zip` archive:

| Attribute | Archive Entry Name | Content Type |
|-----------|--------------------|--------------|
| `tflite_filename` | `model_<id>_<mode>.tflite` | `bytes` (exact source binary) |
| `model_data_h` | `model_data.h` | `str` (UTF-8, LF) |
| `model_data_cc` | `model_data.cc` | `str` (UTF-8, LF) |
| `model_metadata_json` | `model_metadata.json` | `str` (pretty UTF-8 JSON, LF) |
| `model_ops_resolver_h` | `model_ops_resolver.h` | `str` (UTF-8, LF) |
| `readme_integration_md` | `README_integration.md` | `str` (UTF-8 Markdown, LF) |

---

## 6. `ExportCliData` & `ExportCliEnvelope` (`core-facade` / CLI `--json`)

Conforms to `contracts/core-facade/schemas/cli-export.schema.json`.

### `ExportCliData`
| Field | Type | Description |
|-------|------|-------------|
| `model_id` | `str` | Exported model ID |
| `run_id` | `str` | Source run ID |
| `mode` | `VariantName` | Exported quantization mode |
| `bundle_path_rel` | `str` | Stored bundle path relative to workspace |
| `out_path` | `str` | Final `--out` `.zip` path written atomically |
| `bundle_sha256` | `str` | SHA-256 digest of the `.zip` archive |
| `bundle_size_bytes` | `int` | Byte size of the `.zip` archive |
| `model_sha256` | `str` | SHA-256 digest of the `.tflite` payload |
| `mcu_ready` | `bool` | Mirror of `model_metadata.mcu_ready` |
| `mcu_ready_status` | `Literal["MCU-READY", "NOT MCU-READY"]` | Readiness badge |
| `mcu_ready_reasons` | `list[str]` | Explicit reasons |
| `files` | `list[str]` | Sorted list of archive entry names inside the `.zip` |
| `metadata_schema_version` | `str` | Schema version of `model_metadata.json` |
| `manifest` | `RunStageManifest \| None` | Stage provenance manifest (`stage="export"`) |

### `ExportCliEnvelope`
- `schema_version`: semver (e.g. `"1.5.0"`)
- `command`: `Literal["export"]`
- `ok`: `bool`
- `data`: `ExportCliData | None`
- `error`: `StructuredError | None`

---

## 7. State & Data Flow

```text
ZooModelManifest (preprocess, labels)
  + Run Variant .tflite (CAS-verified bytes, direct FlatBuffers I/O tensors & quant params)
  + ProfileReport (profile.json: ops, classifications, arena_estimates, flash_estimate, target_verdicts)
  + TflmOpsCatalog (tflm_ops_<version>.json: resolver_method per op)
        │
        ▼
  evaluate_mcu_readiness() ──► (mcu_ready, mcu_ready_status, mcu_ready_reasons)
        │
        ▼
  build_model_metadata()   ──► ModelMetadataReport (validated against model-metadata schema)
        │
        ▼
  render_model_data_h/cc() ──► model_data.h, model_data.cc (alignas(16), MODEL_DATA_SECTION)
  render_ops_resolver_h()  ──► model_ops_resolver.h (MicroMutableOpResolver<N>)
  render_readme_md()       ──► README_integration.md (arena, interpreter, real scale/zp)
        │
        ▼
  build_deterministic_zip()──► sorted entries, deterministic ZipInfo timestamps
        │
        ├──► atomic_write_bytes() -> ArtifactStore (artifacts/<id>/<run>/export/ + CAS + manifest.json)
        └──► atomic_write_bytes() -> --out <bundle.zip>
```
