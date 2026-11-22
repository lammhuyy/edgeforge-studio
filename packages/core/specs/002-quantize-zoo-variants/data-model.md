# Data Model: Quantize Converted Zoo Model into TFLite Variants

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

All runtime data models live in `edgeforge_core` as strict Pydantic v2 models (`ConfigDict(extra="forbid")`, `mypy --strict`), aligned 1-to-1 with `../../contracts/` (`1.2.0` schemas).

---

## 1. Core Domain Entities

### 1.1 `QuantizationMode` & `QuantizeStageName`
- `QuantizationMode`: `Literal["fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]`
- `VariantName`: `Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]`
- `QuantizeStageName`: `Literal["quantize_fp16", "quantize_int8_dynamic", "quantize_int8_full", "quantize_int8_full_floatio"]`
- Mapping: `mode -> f"quantize_{mode}"` (e.g., `"int8_full" -> "quantize_int8_full"`).
- `LeakPolicy`: `Literal["fail", "flag"]` (default `"fail"`).

### 1.2 `QuantizationSpec` (Extension to `ZooModelManifest` in `manifest.py`)
Aligned with `contracts/zoo-manifest/schemas/model-manifest.schema.json` (`1.2.0`):
| Field | Type | Constraints / Default |
|-------|------|-----------------------|
| `default_modes` | `list[VariantName]` | Unique, `min_length=1` |
| `io_type` | `Literal["int8", "uint8", "float32"]` | Required; drives `int8_full` I/O tensor type |
| `leak_policy` | `Literal["fail", "flag"]` | Optional, default `"fail"` |
| `sanity_correlation_min` | `float` | Optional, `[-1.0, 1.0]`, default `0.90` |

### 1.3 `CalibrationSampleRef` & `CalibrationVerificationResult` (`calibration.py`)
| Entity / Field | Type | Validation Rules |
|----------------|------|------------------|
| `CalibrationSampleRef.sample_id` | `str` | Non-empty normalized relative POSIX path within split root |
| `CalibrationSampleRef.abs_path` | `Path` | Resolved readable file path |
| `CalibrationSampleRef.content_sha256` | `str` | Lowercase 64-char hex SHA-256 of raw file bytes |
| `CalibrationVerificationResult.calibration_count` | `int` | Strictly `100 <= count <= 300` (default `200` if omitted) |
| `CalibrationVerificationResult.seed` | `int` | `>= 0` |
| `CalibrationVerificationResult.selected_samples` | `list[CalibrationSampleRef]` | Exact length `== calibration_count`, deterministic order |
| `CalibrationVerificationResult.evaluation_sample_count` | `int` | `>= 1` |
| `CalibrationVerificationResult.disjoint_verified` | `bool` | Must be `True`; any overlap raises `EdgeForgeConvertError` before quantization starts |
| `CalibrationVerificationResult.selection_sha256` | `str` | SHA-256 over canonical JSON of `[(sample_id, content_sha256), ...]` |
| `CalibrationVerificationResult.preprocessed_batch_sha256` | `str` | SHA-256 of preprocessed `[N, H, W, C]` float32 `.npy` batch |

### 1.4 Direct FlatBuffer Inspection Models (`tflite_inspector.py`)
Pure-Python binary FlatBuffer parse output (zero TensorFlow imports):
| Entity / Field | Type | Description |
|----------------|------|-------------|
| `TensorQuantParams.scales` | `list[float]` | Parsed float32 scales (empty if unquantized) |
| `TensorQuantParams.zero_points` | `list[int]` | Parsed int64 zero-points (empty if unquantized) |
| `TensorQuantParams.quantized_dimension` | `int` | Axis index for per-channel quantization |
| `TensorInfo.index` | `int` | Subgraph tensor index (`>= 0`) |
| `TensorInfo.name` | `str` | Tensor name from FlatBuffer |
| `TensorInfo.shape` | `list[int]` | Tensor shape dimensions |
| `TensorInfo.dtype` | `str` | Canonical TFLite `TensorType` name (`FLOAT32`, `FLOAT16`, `INT8`, `UINT8`, `INT32`, etc.) |
| `TensorInfo.quantization` | `TensorQuantParams` | Parsed quantization parameters |
| `OperatorInfo.index` | `int` | Execution order index (`>= 0`) |
| `OperatorInfo.op_name` | `str` | Resolved builtin operator name (e.g., `CONV_2D`, `SOFTMAX`) or `CUSTOM:<custom_code>` |
| `OperatorInfo.input_indices` | `list[int]` | Active input tensor indices (`>= 0`, filtering optional `-1`) |
| `OperatorInfo.output_indices` | `list[int]` | Active output tensor indices (`>= 0`) |
| `OperatorInfo.touches_float_tensor` | `bool` | `True` if any active input/output tensor dtype is in `{FLOAT32, FLOAT16, FLOAT64, BFLOAT16}` |
| `TfliteInspectionReport.schema_version` | `str` | SemVer `"1.0.0"` |
| `TfliteInspectionReport.tflite_version` | `int` | FlatBuffer `Model.version` (normally `3`) |
| `TfliteInspectionReport.input_tensors` | `list[TensorInfo]` | Primary subgraph input tensors |
| `TfliteInspectionReport.output_tensors` | `list[TensorInfo]` | Primary subgraph output tensors |
| `TfliteInspectionReport.operators` | `list[OperatorInfo]` | Execution-ordered operators |
| `TfliteInspectionReport.float_ops` | `list[str]` | Offending float operator names (excluding expected boundary `QUANTIZE`/`DEQUANTIZE` I/O adapters when mode has float I/O) |
| `TfliteInspectionReport.per_channel_weights` | `bool` | `True` if conv/depthwise-conv filter tensors use per-channel scales (or no multi-channel conv exists) |
| `TfliteInspectionReport.io_params_valid` | `bool` | `True` iff expected I/O dtypes match, quantized I/O scales are finite `> 0`, and zero-points fall within dtype bounds (`[-128, 127]` for `INT8`, `[0, 255]` for `UINT8`) |
| `TfliteInspectionReport.violations` | `list[str]` | Explicit human-readable integrity/parameter violation diagnostics |

### 1.5 `SanityCorrelationReport`
| Field | Type | Constraints |
|-------|------|-------------|
| `metric` | `Literal["pearson", "cosine"]` | Correlation metric computed |
| `value` | `float` | Finite float in `[-1.0, 1.0]` |
| `threshold` | `float` | Configured minimum correlation threshold |
| `sample_count` | `int` | `>= 1` (default `16`) |
| `all_finite` | `bool` | Must be `True` |
| `passed` | `bool` | `all_finite and value >= threshold` |
| `label` | `Literal["quantization_sanity_check_not_accuracy_claim"]` | Mandatory honesty label (Root Principle II) |

### 1.6 `VariantQuantizationRecord` (`run-record` `1.2.0` & `core-facade` `1.2.0`)
| Field | Type | Rules |
|-------|------|-------|
| `variant` | `VariantName` | `"fp16" | "int8_dynamic" | "int8_full" | "int8_full_floatio"` |
| `tflite_path_rel` | `str` | Relative path to `.tflite` artifact under workspace |
| `model_sha256` | `str` | 64-char lowercase SHA-256 |
| `file_size_bytes` | `int` | `>= 1` |
| `compression_ratio` | `float` | `round(fp32_size_bytes / file_size_bytes, 4)`, strictly `> 0` |
| `mcu_deployable` | `bool` | Determined strictly by mode + FlatBuffer inspection rules (§2) |
| `mcu_deployable_reason` | `str` | Non-empty human-readable justification (§2) |
| `io_type` | `Literal["int8", "uint8", "float32", "float16"]` | Observed model I/O dtype |
| `cache_hit` | `bool` | `True` if stage was skipped via canonical `stage_input_hash` match |
| `quantization_checks` | `QuantizationChecksSummary` | `{passed, io_params_valid, float_ops_detected, per_channel_weights, sanity_correlation}` |

### 1.7 `QuantizeCliData` & `QuantizeCliEnvelope` (`errors.py`)
Conforms to `contracts/core-facade/schemas/cli-quantize.schema.json` (`1.2.0`):
- `schema_version`: `"1.2.0"`
- `command`: `"quantize"`
- `ok`: `bool`
- `data`: `QuantizeCliData | None` (`model_id`, `run_id`, `variants: list[QuantizeCliVariant]`, `manifest: RunStageManifest`)
- `error`: `StructuredError | None` (with `stage` in `quantize | quantize_fp16 | quantize_int8_dynamic | quantize_int8_full | quantize_int8_full_floatio | zoo`)

---

## 2. MCU Deployability Decision Matrix

| Mode | Condition | `mcu_deployable` | `mcu_deployable_reason` |
|------|-----------|------------------|-------------------------|
| `fp16` | Always | `False` | `"FP16 weights dequantize to float32 at runtime; not MCU-deployable"` |
| `int8_dynamic` | Always | `False` | `"INT8 weights with float activations require float kernels; not MCU-deployable"` |
| `int8_full` | `io_type in {"int8", "uint8"}` AND `float_ops == []` | `True` | `"all ops INT8"` (or `"all ops integer (uint8 I/O)"` when `io_type == "uint8"`) |
| `int8_full` | `io_type in {"int8", "uint8"}` AND `float_ops != []` AND `leak_policy == "flag"` | `False` | `"contains float ops: <comma-separated op names>"` |
| `int8_full` | `io_type in {"int8", "uint8"}` AND `float_ops != []` AND `leak_policy == "fail"` | *(Stage Fails)* | Emits `StructuredError` (`stage="quantize_int8_full"`, `op_name_if_known=float_ops[0]`, message listing all offending float ops) |
| `int8_full` | `io_type == "float32"` AND `float_ops == []` | `False` | `"integer internals with float32 I/O (manifest io_type=float32); not directly MCU-deployable"` |
| `int8_full_floatio` | `float_ops == []` | `False` | `"integer internals with float32 I/O (partial MCU suitability; Raspberry Pi convenience variant)"` |
| `int8_full_floatio` | `float_ops != []` | Follows `leak_policy` (`fail` -> `StructuredError`; `flag` -> `False` with `"contains float ops: <ops>"`) | Same policy handling as `int8_full` |

---

## 3. Artifact Directory Layout & Stage State Transitions

```text
artifacts/<model_id>/<run_id>/
├── convert/
│   ├── <model_id>.onnx
│   ├── <model_id>_fp32.tflite               # Immutable baseline input
│   └── manifest.json
├── quantize_fp16/
│   ├── <model_id>_fp16.tflite
│   ├── verification_report.json
│   ├── manifest.json                         # RunStageManifest (stage="quantize_fp16")
│   └── stage.log                             # Present on fresh run; error.json on failure
├── quantize_int8_dynamic/
│   ├── <model_id>_int8_dynamic.tflite
│   ├── verification_report.json
│   └── manifest.json
├── quantize_int8_full/
│   ├── <model_id>_int8_full.tflite
│   ├── verification_report.json
│   └── manifest.json
├── quantize_int8_full_floatio/               # Optional mode
│   ├── <model_id>_int8_full_floatio.tflite
│   ├── verification_report.json
│   └── manifest.json
└── quantize/                                 # Aggregate stage manifest (written when >=1 mode succeeds)
    └── manifest.json                         # RunStageManifest (stage="quantize", variants=[...])
```

### Stage Lifecycle Transitions
1. **Pre-Flight Validation** (before any mode starts):
   - Validate `model_id`, `run_id` (or resolve latest valid `convert` run), `seed >= 0`, requested `modes` (non-empty, recognized, deduplicated preserving order), and `calibration_count` (`100 <= count <= 300`, default `200`).
   - Load & validate `ZooModelManifest`, `toolchain.lock`, FP32 baseline `.tflite` + `.onnx` digests.
   - If any requested mode requires calibration (`int8_full` or `int8_full_floatio`): verify calibration/evaluation disjointness by path, `sample_id`, and `content_sha256`, then preprocess selected calibration samples via `edgeforge_core.preprocess` into `.tmp/calibration_nhwc.npy`.
   - Any pre-flight failure exits immediately with `StructuredError` and creates zero quantization artifacts.
2. **Per-Mode Isolated Execution** (iterated independently across requested modes):
   - Compute canonical `stage_input_hash` (stage name, `model_id`, input digests [ONNX + FP32 `.tflite` + manifest], mode-relevant manifest subset [`input`, `preprocess`, `quantization`, plus `calibration_selection_sha256` & `calibration_batch_sha256` for calibrated modes], pinned `core` + `tf-convert` lock versions, and `seed`).
   - **Cache Hit** (`not force` and valid cache entry + verified CAS blobs): restore `.tflite` and `verification_report.json` atomically from CAS, re-verify FlatBuffer integrity in `core`, write atomic `manifest.json` (`cache_hit: true`).
   - **Cache Miss / `--force`**: launch `tf_quantize_worker` in `tf-convert` writing strictly to `.tmp/`, run `tflite_inspector` in `core`, enforce quantization parameter checks + leak policy + sanity correlation threshold, promote outputs atomically to CAS + stage dir, save cache entry, and write atomic `manifest.json` (`cache_hit: false`, `rerun_comparison`).
   - **Per-Mode Failure**: delete `.tmp` outputs for that mode, write `error.json` + `stage.log` inside `artifacts/<model_id>/<run_id>/<mode_stage>/`, record the failure, and **continue executing remaining requested modes** without touching sibling artifacts.
3. **Finalization**:
   - Write aggregate `artifacts/<model_id>/<run_id>/quantize/manifest.json` for all succeeded variants (if `>= 1` mode succeeded).
   - Clean `.tmp/` scratch directory unconditionally in `finally`.
   - If all requested modes succeeded: return `QuantizeCliEnvelope(ok=True, data=..., error=None)` (exit `0`).
   - If one or more modes failed: return `QuantizeCliEnvelope(ok=False, data=None, error=primary_failed_mode_error)` (exit `1`), while preserving all succeeded sibling mode artifacts and manifests on disk for instant cache-hit recovery on re-run.
