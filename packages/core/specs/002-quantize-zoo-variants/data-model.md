# Data Model: Quantize Converted Zoo Model into Precision Variants

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## Overview

All domain models use strict Pydantic v2 models (`ConfigDict(extra="forbid")`) under `edgeforge_core` with `mypy --strict` coverage. Per-mode quantization stages reuse `ArtifactStore` (`artifacts/.cas/sha256/` + atomic temp-file writes) and `RunStageManifest` from `001-convert-zoo-fp32`.

---

## 1. Consumed Entities

### 1.1 `ZooModelManifest` (`zoo-manifest` v1.2.0 — additive over v1.1.0)

Existing fields from `001-convert-zoo-fp32` remain unchanged. `QuantizationSpec` gains strictly additive optional fields:

| Field | Type | Constraints / Default |
|-------|------|-----------------------|
| `quantization.default_modes` | `list[Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]]` | Non-empty, unique items (`"int8_full_floatio"` added in v1.2.0) |
| `quantization.io_type` | `Literal["int8", "uint8", "float32"]` | Required; governs `int8_full` input/output tensor dtype |
| `quantization.leak_policy` | `Literal["flag", "fail"]` | Optional; defaults to `"flag"` when omitted |
| `quantization.correlation_min` | `float` | Optional; `-1.0 <= v <= 1.0`, finite; defaults to `0.90` when omitted |

`datasets.calibration` and `datasets.evaluation` remain `DatasetSplit` (`path`, optional `split`, `count >= 1`, `seed >= 0`). Quantization runtime resolves `effective_calibration_count = calibration_count_override if calibration_count_override is not None else manifest.datasets.calibration.count` (curated manifests default to `200`), enforces `100 <= effective_calibration_count <= 300`, and verifies byte/ID-level disjointness prior to launching any quantization worker whenever `int8_full` or `int8_full_floatio` is requested.

### 1.2 `GoldenQuantizeVector` (`golden-vectors` v1.0.0)

Consumes `../../contracts/golden-vectors/schemas/quantize-vector.schema.json`:

| Field | Type | Constraints |
|-------|------|-------------|
| `schema_version` | `str` | SemVer |
| `vector_id` | `str` | Safe ID |
| `description` | `str` | Non-empty |
| `scale` | `float` | `> 0.0`, finite |
| `zero_point` | `int` | `-128 <= zp <= 127` |
| `input_float` | `list[float]` | Non-empty |
| `expected_int8` | `list[int]` | Same length as `input_float`; every element in `[-128, 127]` |
| `rounding_mode` | `Literal["round_half_to_even", "round_half_away_from_zero"]` | Exact rounding rule |

---

## 2. Internal Core & Subprocess Entities

### 2.1 `QuantizeMode` & Stage Name Mapping

| Mode (`QuantizeMode`) | Stage Name (`QuantizeStageName`) | Output Filename | Expected I/O Dtype | Default MCU Deployability |
|-----------------------|----------------------------------|-----------------|--------------------|---------------------------|
| `"fp16"` | `"quantize_fp16"` | `<model_id>_fp16.tflite` | `float32` | `False` (`"FP16 weights dequantized to float at runtime; contains float ops"`) |
| `"int8_dynamic"` | `"quantize_int8_dynamic"` | `<model_id>_int8_dynamic.tflite` | `float32` | `False` (`"hybrid dynamic-range quantization with float activations requires float kernels"`) |
| `"int8_full"` | `"quantize_int8_full"` | `<model_id>_int8_full.tflite` | `manifest.quantization.io_type` | `True` iff 0 float ops AND integer I/O (`"all ops INT8"` / `"all ops INT8 (uint8 I/O)"`); else `False` naming offending float ops or partial float-I/O |
| `"int8_full_floatio"` | `"quantize_int8_full_floatio"` | `<model_id>_int8_full_floatio.tflite` | `float32` | `False` (`"partial MCU suitability: integer internals with float32 I/O"`, or citing leaked internal float ops if present) |

Aggregate run stage name: `"quantize"` (`artifacts/<model_id>/<run_id>/quantize/manifest.json`).

### 2.2 `CalibrationSampleRecord` & `CalibrationProvenance`

| Entity / Field | Type | Constraints |
|----------------|------|-------------|
| `CalibrationSampleRecord.sample_id` | `str` | Canonical sample identifier (explicit `sample_id` if indexed, else relative POSIX path within split) |
| `CalibrationSampleRecord.path` | `str` | Resolved path on disk |
| `CalibrationSampleRecord.content_sha256` | `str` | 64-hex SHA-256 of raw sample bytes |
| `CalibrationProvenance.calibration_path` | `str` | Declared calibration root/split path |
| `CalibrationProvenance.evaluation_path` | `str` | Declared evaluation root/split path |
| `CalibrationProvenance.requested_count` | `int` | `100 <= count <= 300` (default `200`) |
| `CalibrationProvenance.available_calibration_count` | `int` | `>= requested_count` |
| `CalibrationProvenance.evaluation_checked_count` | `int` | `>= 0` |
| `CalibrationProvenance.seed` | `int` | `>= 0` |
| `CalibrationProvenance.disjoint_verified` | `Literal[True]` | Must be `True` to proceed (overlap fails fast before any stage runs) |
| `CalibrationProvenance.verification_method` | `Literal["content_sha256_and_sample_id"]` | Explicit verification method |
| `CalibrationProvenance.calibration_set_sha256` | `str` | Canonical SHA-256 over sorted selected `(sample_id, content_sha256)` pairs |

### 2.3 Direct FlatBuffer Inspection Entities (`edgeforge_core.tflite_flatbuffer`, zero TF import)

| Entity | Fields |
|--------|--------|
| `FlatBufferQuantParams` | `scales: list[float]`, `zero_points: list[int]`, `quantized_dimension: int` |
| `FlatBufferTensorInfo` | `index: int`, `name: str`, `shape: list[int]`, `dtype: str` (`FLOAT32`, `FLOAT16`, `INT8`, `UINT8`, `INT32`, ...), `buffer_index: int`, `buffer_size_bytes: int`, `quantization: FlatBufferQuantParams \| None` |
| `FlatBufferOperatorInfo` | `index: int`, `opcode_name: str`, `is_custom: bool`, `input_indices: list[int]`, `output_indices: list[int]`, `input_dtypes: list[str]`, `output_dtypes: list[str]`, `has_float_tensor: bool` |
| `TfliteModelInspection` | `schema_version: int`, `subgraph_count: int`, `inputs: list[FlatBufferTensorInfo]`, `outputs: list[FlatBufferTensorInfo]`, `tensors: list[FlatBufferTensorInfo]`, `operators: list[FlatBufferOperatorInfo]`, `float_operator_names: list[str]`, `internal_float_operator_names: list[str]`, `has_fp16_weights: bool`, `has_quantized_weights: bool` |

### 2.4 `QuantizationCheckReport` (`quantization_check.json` per mode)

| Field | Type | Constraints |
|-------|------|-------------|
| `schema_version` | `str` | `"1.0.0"` |
| `mode` | `QuantizeMode` | Variant mode |
| `expected_io_dtype` | `Literal["int8", "uint8", "float32"]` | Expected I/O dtype |
| `actual_input_dtypes` | `list[str]` | Extracted from FlatBuffer subgraph inputs |
| `actual_output_dtypes` | `list[str]` | Extracted from FlatBuffer subgraph outputs |
| `io_dtype_valid` | `bool` | All inputs/outputs match `expected_io_dtype` |
| `quant_params_valid` | `bool` | Required I/O & weight quant params present, finite `scale > 0`, `zero_point` within dtype bounds |
| `quant_param_violations` | `list[str]` | Empty when `quant_params_valid` is `True`; pinpoints tensor name and violation otherwise |
| `float_ops_detected` | `list[str]` | Sorted unique offending float operator names (all float ops for `int8_full`, internal non-boundary float ops for `int8_full_floatio`) |
| `leak_policy` | `Literal["flag", "fail"]` | Policy applied from manifest |
| `status` | `Literal["passed", "flagged", "failed"]` | `"flagged"` when `int8_full` leaks under `flag` policy; `"failed"` on param violation or `fail` policy leak |
| `mcu_deployable` | `bool` | Final quantization-level MCU deployability verdict |
| `mcu_deployable_reason` | `str` | Non-empty human-readable verdict reason |

### 2.5 `CorrelationSanityReport` (`correlation_sanity.json` per INT8 mode)

| Field | Type | Constraints |
|-------|------|-------------|
| `schema_version` | `str` | `"1.0.0"` |
| `mode` | `QuantizeMode` | Variant mode |
| `disclaimer` | `Literal["sanity_check_only_not_accuracy_claim"]` | Explicit honesty label (`Root Principle II`) |
| `seed` | `int` | `>= 0` |
| `sample_count` | `int` | Fixed deterministic sanity sample count (`16`) |
| `metric` | `Literal["pearson_r"]` | Linear correlation metric |
| `correlation` | `float` | Finite value in `[-1.0, 1.0]` (or `0.0` with `passed=False` if undefined) |
| `threshold_min` | `float` | Configurable minimum threshold (default `0.90`) |
| `all_finite` | `bool` | Both FP32 and dequantized variant outputs contain zero `NaN`/`Inf` |
| `non_degenerate` | `bool` | Both flattened output vectors have strictly positive standard deviation |
| `passed` | `bool` | `all_finite and non_degenerate and correlation >= threshold_min` |

### 2.6 `QuantizeWorkerRequest` (`<stage>.request.json`)

Passed via `--request <path>` to `edgeforge_core.workers.tf_quantize_worker`:
- `schema_version`: `"1.0.0"`
- `stage`: `QuantizeStageName`
- `mode`: `QuantizeMode`
- `model_id`, `run_id`, `seed`
- `entrypoint`: manifest `source.entrypoint` (for fixture detection/reproducibility metadata)
- `input_shape_nhwc`: `[1, H, W, C]`
- `io_type`: `"int8" | "uint8" | "float32"`
- `leak_policy`: `"flag" | "fail"`
- `input_onnx_path`: validated `.onnx` path from `convert`
- `fp32_tflite_path`: validated `_fp32.tflite` baseline path from `convert`
- `calibration_samples_npy_path`: `str | None` (required for `int8_full` and `int8_full_floatio`)
- `sanity_samples_npy_path`: path to 16 canonical preprocessed `NHWC` `float32` samples
- `output_artifact_path`: temp `.tflite` destination
- `fp32_outputs_npy_path`: `str | None` (temp `.npy` for FP32 baseline outputs on sanity batch; `None` / skipped for `mode == "fp16"`, required for INT8 modes)
- `variant_outputs_npy_path`: `str | None` (temp `.npy` for dequantized variant outputs on sanity batch; `None` / skipped for `mode == "fp16"`, required for INT8 modes)
- `log_file_path`: path to stage log file

---

## 3. Produced Contract Entities

### 3.1 `QuantizedVariantRecord` (Shared across `run-record` v1.2.0 & `core-facade` v1.2.0)

| Field | Type | Constraints |
|-------|------|-------------|
| `variant` | `Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]` | Precision mode |
| `tflite_path_rel` | `str` | Non-empty workspace-relative POSIX path |
| `model_sha256` | `str` | 64-hex SHA-256 |
| `file_size_bytes` | `int` | `>= 1` |
| `compression_ratio` | `float` | `> 0.0`, computed as `round(fp32_size_bytes / file_size_bytes, 4)` |
| `mcu_deployable` | `bool` | Honest quantization-stage MCU deployability verdict |
| `mcu_deployable_reason` | `str` | Non-empty human-readable reason (e.g., `"all ops INT8"`, `"contains float ops: SOFTMAX"`) |
| `io_type` | `Literal["int8", "uint8", "float32"]` | Effective I/O tensor dtype |
| `float_ops_detected` | `list[str]` | Sorted offending float operator names (`[]` when pure integer) |
| `correlation_sanity` | `dict[str, Any] \| None` | Summary `{metric, correlation, threshold_min, passed, disclaimer}` (`None` for `fp16`, populated for all INT8 modes) |

### 3.2 `RunStageManifest` (`run-record` v1.2.0)

Emitted atomically at:
- `artifacts/<model_id>/<run_id>/quantize_<mode>/manifest.json` (one per completed mode; `stage = "quantize_<mode>"`, `variants = [single_variant]`)
- `artifacts/<model_id>/<run_id>/quantize/manifest.json` (aggregate run record when all requested modes succeed; `stage = "quantize"`, `variants = [all_requested_variants]`)

Includes all required `manifest.schema.json` provenance fields (`schema_version: "1.2.0"`, `model_id`, `run_id`, `stage`, `inputs`, `outputs`, `tool_versions`, `parameters`, `seed`, `git`, `timestamp_utc`, `duration_sec`, `rerun_comparison`) plus additive `variants`.

### 3.3 `QuantizeCliEnvelope` (`core-facade` v1.2.0)

Conforms to `contracts/core-facade/schemas/cli-quantize.schema.json` v1.2.0:
- **Success (`ok=True`, `error=None`)**:
  - `schema_version`: `"1.2.0"`, `command`: `"quantize"`, `ok`: `True`
  - `data`: `{model_id, run_id, variants: list[QuantizedVariantRecord], manifest: RunStageManifest}`
- **Failure (`ok=False`, `data=None`)**:
  - `schema_version`: `"1.2.0"`, `command`: `"quantize"`, `ok`: `False`
  - `error`: `StructuredError` (`stage` in `zoo`, `quantize`, `quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`).

---

## 4. Stage Execution, Isolation & Atomicity State Machine

```text
INIT (`edgeforge quantize <model_id> --modes ...`)
  │
  ▼
PREFLIGHT_1: VALIDATE_MANIFEST & MODES & SEED
  └──(invalid manifest / unknown mode / fp32 requested / invalid seed)──► StructuredError(stage="zoo"|"quantize") ──► FAILED
  │
  ▼
PREFLIGHT_2: RESOLVE_CONVERT_BASELINE (--run-id or latest convert run)
  └──(missing convert run / corrupted onnx or fp32.tflite)──────────────► StructuredError(stage="quantize") ──► FAILED
  │
  ▼
PREFLIGHT_3: CALIBRATION_SETUP (runs before ANY quantization mode starts whenever `int8_full` or `int8_full_floatio` is requested; manifest metadata disjointness already verified at PREFLIGHT_1)
  ├── Check 100 <= calibration_count <= 300
  ├── Verify calibration & evaluation datasets exist
  ├── Verify ZERO overlap by content SHA-256, canonical path & sample ID
  │     └──(any overlap / out-of-range / insufficient samples)──────────► StructuredError(stage="quantize") ──► FAILED (zero quantization work started)
  └── Preprocess selected calibration samples via single `preprocess` path -> scratch .npy + calibration_set_sha256
  │
  ▼
PREPARE_SANITY_BATCH (16 deterministic preprocessed samples via single `preprocess` path)
  │
  ▼
FOR EACH mode IN requested_modes (INDEPENDENT ISOLATED STAGES):
  stage_name = f"quantize_{mode}"
  compute canonical `stage_input_hash` (excludes calibration hash for fp16/int8_dynamic; includes it for int8_full/int8_full_floatio)
  │
  ├──[cache hit & not --force & CAS blobs verified]──► RESTORE_FROM_CAS + WRITE(stage/manifest.json, cache_hit=true) ──► MODE_OK
  │
  └──[cache miss or --force]──►
        1. RUN_WORKER(tf-convert, shell=False, temp output paths)
        2. CORE FLATBUFFER INSPECT (`tflite_flatbuffer.py`, NO TensorFlow):
             - Verify output/input dtypes & quant params (scale > 0, finite, zp in bounds)
             - Detect float operators & apply `leak_policy` ("flag" vs "fail")
             - Compute `compression_ratio` vs FP32 & `mcu_deployable` + `mcu_deployable_reason`
        3. CORE SANITY CORRELATION CHECK (for INT8 modes):
             - Load temp FP32 & dequantized variant output `.npy`, verify finiteness + non-degenerate + `pearson_r >= correlation_min`
        ├──[ANY step fails]──► CLEANUP_MODE_TEMPS + ATOMIC_WRITE(stage/error.json + stage/stage.log)
        │                      record mode_error; DO NOT touch other modes' dirs/CAS blobs ──► CONTINUE remaining modes
        └──[PASS / FLAGGED]──► ATOMIC_CAS_STORE(.tflite + check/sanity reports) + ATOMIC_WRITE(stage/manifest.json) ──► MODE_OK
  │
  ▼
FINALIZE:
  ├──[ALL modes succeeded]──► ATOMIC_WRITE(quantize/manifest.json + rerun_comparison) ──► Return QuantizeCliEnvelope(ok=True)
  └──[>=1 mode failed]──────► Preserve all succeeded mode stages & CAS blobs intact;
                              ATOMIC_WRITE(quantize/error.json) summarizing failed mode(s);
                              Return QuantizeCliEnvelope(ok=False, error=primary_failed_mode_error)
```
