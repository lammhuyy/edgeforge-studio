# Phase 1 Data Model: Evaluate Classification Precision Variants

**Feature**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## 1. Domain Entities & Relationships

```text
ZooModelManifest (zoo-manifest v1.2.0)
 ├── datasets.calibration ──┐
 ├── datasets.evaluation  ──┼─► EvaluationDatasetBundle (disjointness verified pre-flight)
 ├── preprocess           ──┘        │  samples_nhwc (.npy, float32, single path)
 └── source (pytorch)                │  labels (int64[N]), dataset_provenance
                                     ▼
RunDir (artifacts/<model_id>/<run_id>/)
 ├── convert/manifest.json  ──► source weights + fp32_tflite
 ├── quantize/manifest.json ──► fp16, int8_dynamic, int8_full [, int8_full_floatio]
 └── evaluate/
      ├── evaluation.json   ◄── EvaluationReport (run-record v1.3.0)
      │    ├── dataset_provenance: DatasetProvenance
      │    ├── conversion_loss: ConversionLossRecord  (source FP32 vs TFLite FP32)
      │    └── variants[]: VariantEvaluationRecord    (TFLite FP32 vs quantized variants)
      │         └── quantization_loss: QuantizationLossRecord
      ├── summary.md        ◄── Human-readable quantitative comparison table
      ├── manifest.json     ◄── RunStageManifest (stage="evaluate", run-record v1.3.0)
      ├── stage.log         ◄── Worker & evaluation diagnostics
      └── error.json        ◄── StructuredError (ONLY on failure; never alongside partial report)
```

---

## 2. Core Pydantic Models (`src/edgeforge_core/provenance.py`, `eval_dataset.py`, `errors.py`)

### 2.1 `LabeledEvalSample` (internal, `eval_dataset.py`)

| Field | Type | Validation / Rules |
|-------|------|--------------------|
| `sample_id` | `str` | Non-empty canonical sample ID (`samples.json` ID or split-relative POSIX path) |
| `path` | `str` | Resolved absolute file path strictly within dataset split root (no traversal) |
| `content_sha256` | `str` | 64-char lowercase hex SHA-256 of raw file bytes |
| `label` | `int` | Ground-truth class index in `0 .. manifest.output.num_classes - 1` |

### 2.2 `DatasetProvenance` (`evaluation.json` — `run-record` v1.3.0)

| Field | Type | Required (v1.0+) | Additive (v1.3) | Validation / Rules |
|-------|------|------------------|-----------------|--------------------|
| `name` | `str` | Yes | — | Non-empty dataset identifier (e.g., `imagenet1k_val`, `imagenette2`, `imagenetv2`, `tiny_synth`) |
| `split` | `str` | Yes | — | Non-empty split name from manifest (`val`, `test`, etc.) |
| `sample_count` | `int` | Yes | — | Integer `>= 1` matching manifest `datasets.evaluation.count` |
| `is_fallback_dataset` | `bool` | Yes | — | `false` ONLY for verified ImageNet-1k validation subsets; `true` for Imagenette, ImageNetV2, synthetic/custom datasets |
| `fallback_label` | `str \| None` | Yes | — | MUST be non-empty string when `is_fallback_dataset == true`; `null` otherwise |
| `seed` | `int \| None` | No | Yes | Manifest evaluation sampling RNG seed (`>= 0`) |
| `dataset_sha256` | `str \| None` | No | Yes | 64-char lowercase hex SHA-256 over canonical sorted `(sample_id, content_sha256, label)` list |

### 2.3 `ClassificationMetrics` (`variants[].metrics` & optional `conversion_loss.source_metrics`)

| Field | Type | Validation / Rules |
|-------|------|--------------------|
| `top1` | `float` | Finite percentage in `[0.0, 100.0]`, rounded to 4 decimal places |
| `top5` | `float` | Finite percentage in `[0.0, 100.0]`, rounded to 4 decimal places (`k = min(5, num_classes)`) |

### 2.4 `ConversionLossRecord` (`evaluation.json` — `run-record` v1.3.0)

| Field | Type | Required (v1.0+) | Additive (v1.3) | Validation / Rules |
|-------|------|------------------|-----------------|--------------------|
| `source_framework` | `Literal["pytorch", "keras", "onnx"]` | Yes | — | Matches `manifest.source.framework` |
| `metric_name` | `Literal["top1", "top5", ...]` | Yes | — | `"top1"` for classification |
| `source_fp32_value` | `float` | Yes | — | Primary metric (`top1`) of source-framework FP32 model |
| `tflite_fp32_value` | `float` | Yes | — | Primary metric (`top1`) of CPU FP32 TFLite model |
| `absolute_drop_pp` | `float` | Yes | — | `round(source_fp32_value - tflite_fp32_value, 4)` (signed; positive = drop, negative = gain) |
| `relative_drop_pct` | `float` | Yes | — | `round((absolute_drop_pp / source_fp32_value) * 100.0, 4)` if `source_fp32_value > 0`, else `0.0` if `tflite_fp32_value == 0` else `-100.0` |
| `source_execution_device` | `Literal["cuda", "cpu"] \| None` | No | Yes | Actual device used by `torch_eval_worker` for source FP32 baseline |
| `source_eval_wall_time_sec` | `float \| None` | No | Yes | Wall-clock evaluation duration (`>= 0.0`) of source FP32 baseline |
| `source_metrics` | `ClassificationMetrics \| None` | No | Yes | Full `{top1, top5}` metrics of source FP32 baseline |

### 2.5 `QuantizationLossRecord` (`variants[].quantization_loss`)

| Field | Type | Validation / Rules |
|-------|------|--------------------|
| `baseline_variant` | `Literal["fp32"]` | Always `"fp32"` (CPU TFLite FP32 baseline) |
| `absolute_drop_pp` | `float` | `round(tflite_fp32_top1 - variant_top1, 4)` (`0.0` for `fp32` itself; signed) |
| `relative_drop_pct` | `float` | `round((absolute_drop_pp / tflite_fp32_top1) * 100.0, 4)` if `tflite_fp32_top1 > 0`, else `0.0` if `variant_top1 == 0` else `-100.0` (`0.0` for `fp32` itself) |

### 2.6 `VariantEvaluationRecord` (`evaluation.json` — `run-record` v1.3.0)

| Field | Type | Validation / Rules |
|-------|------|--------------------|
| `variant` | `Literal["fp32", "fp16", "int8_dynamic", "int8_full", "int8_full_floatio"]` | Canonical order: `fp32`, `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio` (`int8_full_floatio` additive in v1.3.0) |
| `model_sha256` | `str` | Verified 64-char SHA-256 of the evaluated `.tflite` artifact |
| `metrics` | `ClassificationMetrics` | Contains both `top1` and `top5` (`[0.0, 100.0]`) |
| `primary_metric_name` | `Literal["top1"]` | Always `"top1"` for classification |
| `quantization_loss` | `QuantizationLossRecord` | Drop versus CPU FP32 TFLite baseline |
| `file_size_bytes` | `int` | Exact byte size (`>= 1`) of `.tflite` file |
| `compression_ratio` | `float` | `round(fp32_file_size_bytes / file_size_bytes, 4)` (`> 0.0`, `1.0` for `fp32`) |
| `eval_wall_time_sec` | `float` | Measured CPU process-pool wall time in seconds (`>= 0.0`) |
| `mcu_deployable` | `bool` | Carried from quantization manifest / verified via FlatBuffer inspection (`false` for `fp32`, `fp16`, `int8_dynamic`, `int8_full_floatio`; `true` only for clean `int8_full`) |
| `mcu_deployable_reason` | `str` | Non-empty human-readable reason |

### 2.7 `EvaluationReport` (`evaluation.json` — `run-record` v1.3.0)

| Field | Type | Validation / Rules |
|-------|------|--------------------|
| `schema_version` | `str` | `"1.3.0"` (SemVer pattern) |
| `model_id` | `str` | `SAFE_ID_PATTERN` |
| `run_id` | `str` | `SAFE_ID_PATTERN` |
| `task` | `Literal["classification"]` | Must be `"classification"` in this feature (non-classification fails fast pre-flight) |
| `execution_device` | `Literal["cpu"]` | Hard-coded constant `"cpu"` for TFLite evaluation (never GPU) |
| `dataset_provenance` | `DatasetProvenance` | Complete dataset provenance including fallback flag & label |
| `conversion_loss` | `ConversionLossRecord` | Source FP32 vs. CPU TFLite FP32 conversion loss |
| `variants` | `list[VariantEvaluationRecord]` | `min_length=1`, always begins with `fp32` followed by all available quantized variants in canonical order |

### 2.8 `EvaluateCliData` & `EvaluateCliEnvelope` (`errors.py` — `core-facade` v1.3.0)

| Model | Fields | Rules |
|-------|--------|-------|
| `EvaluateCliData` | `evaluation_path_rel: str`, `evaluation: EvaluationReport`, `summary_path_rel: str \| None` (v1.3 additive), `manifest: RunStageManifest \| None` (v1.3 additive) | Omits `None` optional fields on serialization (`additionalProperties: false` safe) |
| `EvaluateCliEnvelope` | `schema_version: "1.3.0"`, `command: "evaluate"`, `ok: bool`, `data: EvaluateCliData \| None`, `error: StructuredError \| None` | Enforces `ok == True => data != None and error == None`, and `ok == False => data == None and error != None` |

---

## 3. Stage State Machine & Cache Key Invariants

```text
[PRE-FLIGHT]
  1. Validate model_id, run_id, workers (>= 1), task == "classification".
  2. Resolve prior convert/manifest.json (source weights + fp32_tflite) and quantize/manifest.json (variants).
     Verify SHA-256 of every resolved model file.
  3. Enumerate BOTH datasets.calibration and datasets.evaluation splits.
  4. Verify strict disjointness (file paths, content SHA-256 hashes, explicit sample IDs).
     ──► ANY overlap or missing/insufficient dataset: FAIL FAST (stage="evaluate", zero partial files).
  5. Deterministically sample datasets.evaluation.count labeled samples using datasets.evaluation.seed.
     Compute canonical dataset_sha256.
  6. Compute canonical stage_input_hash over:
     - input artifact digests (zoo_manifest, source weights, all evaluated .tflite digests, dataset_sha256)
     - manifest subset (task, source.entrypoint, input, preprocess, output.num_classes, datasets.evaluation, metrics, variant names)
     - locked tool_versions (core + ai-edge-litert + torch-export)
     - seed (datasets.evaluation.seed)
     (Note: CPU worker count is excluded from stage_input_hash because outputs are worker-count invariant.)

[CACHE CHECK]
  If not force and store.lookup_stage_cache(stage_input_hash) hits:
    ──► Restore evaluation.json & summary.md from verified CAS blobs atomically.
    ──► If cached evaluation.json has run_id != active_run_id, rewrite run_id = active_run_id
        and re-render summary.md before atomic commit so evaluation.json.run_id == active_run_id always holds.
    ──► Write manifest.json atomically (schema_version="1.3.0", cache_hit=True, rerun_comparison).
    ──► Return EvaluateCliEnvelope(ok=True).

[EXECUTION]
  1. Preprocess selected samples once through edgeforge_core.preprocess.preprocess_image_array -> .tmp_evaluate/eval_samples_nhwc.npy.
  2. Run source-framework FP32 baseline via torch_eval_worker subprocess (shell=False, torch-export venv).
     ──► Receives source_logits.npy, source_execution_device ("cuda"|"cpu"), source_eval_wall_time_sec, tool_versions.
  3. For each available TFLite variant in canonical order (fp32, fp16, int8_dynamic, int8_full[, int8_full_floatio]):
     ──► Dispatch indexed sample chunks to ProcessPoolExecutor(mp_context="spawn") running litert_eval_worker.
     ──► Emit progress updates to sys.stderr (suppressed when --json).
     ──► Reassemble index-ordered logits, compute deterministic Top-1 & Top-5, record eval_wall_time_sec.
  4. Compute conversion_loss (source FP32 vs TFLite FP32), per-variant quantization_loss (TFLite FP32 vs variant), and compression_ratio.
  5. Validate EvaluationReport + render summary.md.

[ATOMIC COMMIT]
  1. Promote evaluation.json & summary.md to CAS and artifacts/<model_id>/<run_id>/evaluate/ via temp + fsync + os.replace.
  2. Save stage cache entry keyed by stage_input_hash.
  3. Compute rerun_comparison against prior evaluate/manifest.json (if any).
  4. Write artifacts/<model_id>/<run_id>/evaluate/manifest.json atomically.
  5. Delete stale error.json and transient .tmp_evaluate/ scratch dir.

[FAILURE ISOLATION]
  On any EdgeForgeConvertError or unexpected exception:
    ──► Delete all temp files and transient scratch dir; NEVER commit partial evaluation.json or manifest.json.
    ──► Atomically write error.json & append stage.log (when run directory is resolved).
    ──► Return EvaluateCliEnvelope(ok=False, data=None, error=StructuredError).
```
