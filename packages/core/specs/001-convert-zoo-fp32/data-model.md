# Data Model: Convert Zoo Model to Validated FP32 TFLite

**Feature**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Spec**: [spec.md](spec.md)

## Overview

All domain objects are implemented as strict Pydantic v2 models (`extra="forbid"`, `strict=False` with explicit field validators where coercion from YAML/JSON is controlled) in `edgeforge_core` with `mypy --strict` type coverage.

---

## 1. Consumed Entities

### 1.1 `ZooModelManifest` (Consumes `contracts/zoo-manifest/schemas/model-manifest.schema.json` v1.1.0)

| Field | Type | Constraints / Validation Rules |
|-------|------|-------------------------------|
| `schema_version` | `str` | SemVer `^[0-9]+\.[0-9]+\.[0-9]+$` |
| `id` | `str` | Safe ID `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$` |
| `display_name` | `str` | Non-empty string |
| `task` | `Literal["classification", "detection", "audio_classification"]` | Enum from `zoo-manifest` |
| `source` | `SourceSpec` | `framework` (`pytorch`, `keras`, `onnx`), `entrypoint` (non-empty callable/module ref), `weights` (`location`, `location_type`: `local_path` \| `url`, `sha256`: 64-hex \| `None`, `committed_to_repo: Literal[False]`), `license` (non-empty) |
| `input` | `InputSpec` | `shape`: `[int, int, int, int]` canonical `NHWC` (each `>= 1`), `dtype` (`float32`, `uint8`, `int8`), `layout_source` (`NHWC`, `NCHW`, `NCW`) |
| `preprocess` | `PreprocessSpec` | `resize_mode` (`bilinear`, `letterbox`, `nearest`, `none`), `keep_aspect` (`bool`), `color_order` (`RGB`, `BGR`, `GRAY`, `NONE`), `mean` (`list[float]`, len `>= 1`), `std` (`list[float]`, each `> 0`), `scale` (`float > 0`) |
| `output` | `OutputSpec` | `kind` (`logits`, `probabilities`, `yolo_raw`), `num_classes` (`int >= 1`), `labels` (`list[str]`, len `>= 1`) |
| `datasets` | `DatasetsSpec` | `calibration` & `evaluation` (`DatasetSplit`: `path`, optional `split`, `count >= 1`, `seed >= 0`). **Cross-field rule**: `calibration` and `evaluation` MUST NOT have identical `(path, (split or "").strip())` |
| `metrics` | `list[Literal["top1", "top5", "mAP@50", "audio_top1"]]` | Non-empty, unique items |
| `quantization` | `QuantizationSpec` | `default_modes` (`fp32`, `fp16`, `int8_dynamic`, `int8_full`), `io_type` (`int8`, `uint8`, `float32`) |
| `export` | `ExportSpec` | `opset` (`int >= 11`), `mcu_targets` (`list[safe_id]`), optional `parity_atol` (`float > 0`, defaults to `1e-4` when omitted; added via `zoo-manifest` v1.1.0) |

**Additional Semantic Validations**:
- `preprocess.mean` and `preprocess.std` lengths MUST match `input.shape[3]` (channels) when channel-wise vectors are provided (or length 1 for broadcast).
- `source.weights.committed_to_repo` MUST strictly equal `False` (`ZOO-4` / Root Principle VI).

### 1.2 `GoldenPreprocessVector` (Consumes `contracts/golden-vectors/schemas/preprocess-vector.schema.json` v1.0.0)

| Field | Type | Notes |
|-------|------|-------|
| `schema_version` | `str` | SemVer |
| `vector_id` | `str` | Safe identifier |
| `input_image` | `GoldenInputImage` | `width`, `height`, `channels`, `color_order` (`RGB`/`BGR`/`GRAY`), `dtype: Literal["uint8"]`, `data` (`H x W x C`) |
| `preprocess` | `GoldenPreprocessConfig` | `resize_mode`, `target_height`, `target_width`, `keep_aspect`, `color_order`, `mean`, `std`, `scale` |
| `expected_tensor` | `GoldenExpectedTensor` | `shape` (`[1, H, W, C]`), `dtype: Literal["float32"]`, `data` |
| `tolerance` | `ToleranceSpec` | `atol >= 0`, `rtol >= 0` |

**Binding**: `edgeforge_core.preprocess.preprocess_image(image_uint8, preprocess_spec, target_hw)` serves both `GoldenPreprocessVector` tests and `ZooModelManifest` execution.

---

## 2. Internal Toolchain & Subprocess Entities

### 2.1 `ToolchainLock` (`packages/core/toolchain.lock`)

| Field | Type | Notes |
|-------|------|-------|
| `schema_version` | `str` | `"1.0.0"` |
| `environments` | `dict[Literal["core", "torch-export", "tf-convert"], EnvironmentLockSpec]` | Exact pinned runtime configuration |
| `EnvironmentLockSpec.python_version` | `str` | e.g., `"3.11"` |
| `EnvironmentLockSpec.packages` | `dict[str, str]` | Exact `package -> version` pins (e.g., `torch`, `torchvision`, `onnx`, `onnxruntime`, `tensorflow`, `onnx2tf`, `numpy`, `pydantic`, `typer`) |

### 2.2 `StageWorkerRequest` & `WorkerJsonLineEvent`

- `StageWorkerRequest`: Serialized JSON file passed via `--request <path>`, containing:
  - `schema_version`: `"1.0.0"`
  - `stage`: `"source_to_onnx"` | `"onnx_to_tflite_fp32"`
  - `model_id`, `run_id`, `seed`
  - `source` / `input` / `export` metadata (`entrypoint`, `weights_path`, `input_shape_nhwc`, `layout_source`, `opset`, `parity_atol`)
  - `input_artifact_path` (for `onnx_to_tflite_fp32`: validated `.onnx` path)
  - `parity_samples_npy_path` (path to 16 canonical preprocessed `NHWC` `float32` samples)
  - `reference_outputs_npy_path` (written by `source_to_onnx` and read/re-evaluated by `onnx_to_tflite_fp32`)
  - `output_artifact_path` (temp destination path inside stage workdir)
  - `parity_report_path` (temp JSON output path)
  - `log_file_path` (full converter diagnostic log file)
- `WorkerJsonLineEvent`: Structured `stdout` line emitted by workers:
  - `event`: `"log"` | `"progress"` | `"result"` | `"error"`
  - `stage`: `"source_to_onnx"` | `"onnx_to_tflite_fp32"`
  - `timestamp_utc`: ISO-8601 UTC string
  - `payload`: stage-specific structured fields (e.g. `tool_versions`, `parity_report`, or `op_name_if_known`, `message`, `log_excerpt`, `remediation`)

---

## 3. Produced Entities & Provenance Artifacts

### 3.1 `ParityReport` (`parity_report.json` per sub-stage)

| Field | Type | Constraints |
|-------|------|-------------|
| `schema_version` | `str` | `"1.0.0"` |
| `boundary` | `Literal["source_vs_onnx", "onnx_vs_tflite_fp32"]` | Identifies comparison boundary |
| `seed` | `int` | `>= 0` |
| `sample_count` | `int` | Constant `16` (`ING-2`, `ING-3`) |
| `layout_compared` | `Literal["NHWC", "NCHW", "LOGITS"]` | Canonical comparison shape/layout |
| `max_abs_diff` | `float` | `>= 0.0`, finite |
| `mean_abs_diff` | `float` | `>= 0.0`, finite |
| `threshold_atol` | `float` | `> 0.0` (from `manifest.export.parity_atol`) |
| `all_finite` | `bool` | Must be `True` to pass (`NaN`/`Inf` forces `passed=False`) |
| `passed` | `bool` | `all_finite and max_abs_diff <= threshold_atol` |
| `failing_sample_indices` | `list[int]` | Indices in `0..15` exceeding `threshold_atol` or non-finite |

### 3.2 `RunStageManifest` (Produces `contracts/run-record/schemas/manifest.schema.json` v1.1.0)

Emitted atomically at:
- `artifacts/<model_id>/<run_id>/source_to_onnx/manifest.json` (`stage: "source_to_onnx"`)
- `artifacts/<model_id>/<run_id>/onnx_to_tflite_fp32/manifest.json` (`stage: "onnx_to_tflite_fp32"`)
- `artifacts/<model_id>/<run_id>/convert/manifest.json` (`stage: "convert"`, aggregate run record returned in `cli-convert`)

| Field | Type | Constraints |
|-------|------|-------------|
| `schema_version` | `str` | `"1.1.0"` (or `"1.0.0"` compatible; SemVer `^[0-9]+\.[0-9]+\.[0-9]+$`) |
| `model_id` | `str` | Safe ID |
| `run_id` | `str` | Safe ID (`run_YYYYMMDDTHHMMSSZ_<short>`) |
| `stage` | `Literal["source_to_onnx", "onnx_to_tflite_fp32", "convert", ...]` | Sub-stage or `"convert"` |
| `inputs` | `list[ArtifactDigest]` | Non-empty (`name`, `path_rel`, `sha256`, `size_bytes`) |
| `outputs` | `list[ArtifactDigest]` | `onnx`, `fp32_tflite`, `parity_report` entries |
| `tool_versions` | `dict[str, str]` | Non-empty map including `edgeforge_core`, Python, and pinned worker package versions |
| `parameters` | `dict[str, Any]` | Stage input hash (`stage_input_hash`), `cache_hit` (`bool`), `opset`, `input_shape`, `parity_atol`, `parity_summary`, `sub_stages` timings (`source_to_onnx`, `onnx_to_tflite_fp32`) |
| `seed` | `int` | `>= 0` (default `42`) |
| `git` | `GitProvenance` | `commit_sha` (`^[a-f0-9]{7,40}$`), `dirty` (`bool`) |
| `timestamp_utc` | `datetime` | UTC ISO-8601 |
| `duration_sec` | `float` | `>= 0.0` (wall-clock stage duration) |
| `rerun_comparison` | `RerunComparison \| None` | `None` on first run; `{reference_run_id, output_hashes_matched, mismatched_files}` when a prior completed run exists |

### 3.3 `ConvertCliEnvelope` & `StructuredError` (Produces `contracts/core-facade/schemas/cli-convert.schema.json` & `structured-error.schema.json` v1.1.0)

- **Success (`ok=True`, `error=None`)**:
  - `schema_version`: `"1.1.0"`
  - `command`: `"convert"`
  - `ok`: `True`
  - `data`: `{model_id, run_id, onnx_path_rel, tflite_fp32_path_rel, model_sha256, manifest}`
  - `error`: `None`
- **Failure (`ok=False`, `data=None`)**:
  - `schema_version`: `"1.1.0"`
  - `command`: `"convert"`
  - `ok`: `False`
  - `data`: `None`
  - `error`: `StructuredError`:
    - `schema_version`: `"1.1.0"`
    - `stage`: `"zoo"` | `"source_to_onnx"` | `"onnx_to_tflite_fp32"` | `"convert"`
    - `op_name_if_known`: `str | None`
    - `message`: non-empty human summary
    - `log_excerpt`: bounded converter diagnostic lines (<= 40 lines / 4 KB; empty string `""` if pre-subprocess error)
    - `remediation`: non-empty actionable fix guidance

---

## 4. Stage Execution & Atomicity State Machine

```text
INIT
  │
  ▼
VALIDATE_MANIFEST ──(schema / disjoint / hygiene error)──► EMIT_STRUCTURED_ERROR(stage="zoo") ──► FAILED
  │
  ▼
RESOLVE_WEIGHTS ────(missing / sha256 mismatch)──────────► EMIT_STRUCTURED_ERROR(stage="zoo") ──► FAILED
  │
  ▼
PREPARE_PARITY_SAMPLES (16 seeded samples via single preprocess path)
  │
  ▼
SUBSTAGE_1: source_to_onnx
  ├──[cache hit & not --force & CAS blobs verified]──► REUSE_ONNX_AND_PARITY (duration_sec=recorded/0.0, cache_hit=true)
  └──[cache miss or --force]──► RUN_WORKER(torch-export, shell=False)
        ├──[onnx.checker / shape_inference / export / parity fail]──► CLEANUP_TEMP + WRITE_ERROR_RECORD ──► EMIT_STRUCTURED_ERROR(stage="source_to_onnx") ──► FAILED
        └──[pass]──► ATOMIC_CAS_STORE(onnx) + ATOMIC_WRITE(source_to_onnx/manifest.json + parity_report.json)
  │
  ▼
SUBSTAGE_2: onnx_to_tflite_fp32
  ├──[cache hit & not --force & CAS blobs verified]──► REUSE_TFLITE_AND_PARITY (cache_hit=true)
  └──[cache miss or --force]──► RUN_WORKER(tf-convert, shell=False)
        ├──[onnx2tf / TFLiteConverter / TFLite parity fail]─────────► CLEANUP_TEMP + WRITE_ERROR_RECORD ──► EMIT_STRUCTURED_ERROR(stage="onnx_to_tflite_fp32") ──► FAILED
        └──[pass]──► ATOMIC_CAS_STORE(fp32.tflite) + ATOMIC_WRITE(onnx_to_tflite_fp32/manifest.json + parity_report.json)
  │
  ▼
ATOMIC_WRITE(convert/manifest.json + rerun_comparison) ──► SUCCEEDED
```
