# Data Model: EdgeForge Studio Contracts Baseline

**Feature**: `001-contracts-baseline` | **Date**: 2026-11-20

This document defines the entities, schemas, required fields, cross-contract relationships, invariants, and state transitions across all eight contracts in `contracts/<name>/`. Every JSON/YAML document carries a required top-level `schema_version` (`"1.0.0"` baseline, SemVer `MAJOR.MINOR.PATCH`).

---

## Common Primitives (Reused Patterns)

| Primitive | Format / Pattern | Notes |
|-----------|------------------|-------|
| `schema_version` | `^[0-9]+\.[0-9]+\.[0-9]+$` | Required on every document; additive within major version |
| `sha256` | `^[a-f0-9]{64}$` | Lowercase hex SHA-256 digest |
| `safe_id` | `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$` | Safe identifier; rejects `/`, `\`, `..`, spaces |
| `utc_timestamp` | JSON Schema `format: "date-time"` | UTC ISO-8601 timestamp |
| `variant` | Enum: `fp32`, `fp16`, `int8_dynamic`, `int8_full` | Canonical quantization/export variant names |
| `op_classification` | Enum: `OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN` | TFLM / CMSIS-NN static compatibility tier |
| `target_verdict` | Enum: `FITS`, `FITS_WITH_MARGIN`, `DOES_NOT_FIT` | Paired with `margin_pct`, `margin_threshold_pct`, `limiting_resource` (`Flash` \| `SRAM` \| `none`) and formatted `label` (e.g., `"FITS WITH MARGIN <20%"`) |

---

## 1. `run-record` (Owner: `core`; Consumers: `api`, `web`)

Canonical artifact path layout: `artifacts/<model_id>/<run_id>/<stage>/...`

### 1.1 Stage Manifest (`manifest.schema.json`)

- **Fields**:
  - `schema_version` (string, SemVer)
  - `model_id` (`safe_id`), `run_id` (`safe_id`), `stage` (enum: `convert`, `quantize`, `evaluate`, `profile`, `export`, `pipeline`, `bench_import`, `report`)
  - `inputs` (array of `{name, path_rel, sha256, size_bytes}`, `minItems: 1`)
  - `outputs` (array of `{name, path_rel, sha256, size_bytes}`)
  - `tool_versions` (object mapping tool name → version string, `minProperties: 1`)
  - `parameters` (object capturing stage invocation arguments/settings)
  - `seed` (integer >= 0)
  - `git` (`{commit_sha: "^[a-f0-9]{7,40}$", dirty: boolean}`)
  - `timestamp_utc` (`date-time`)
  - `duration_sec` (number >= 0)
  - `rerun_comparison` (`null` on initial run, or `{reference_run_id: safe_id, output_hashes_matched: boolean, mismatched_files: string[]}`)

### 1.2 Evaluation Report (`evaluation.schema.json`)

- **Fields**:
  - `schema_version`, `model_id`, `run_id`, `task` (`classification` | `detection` | `audio_classification`)
  - `execution_device`: `const "cpu"` (Constitution II: TFLite evaluation runs on CPU; never claims GPU acceleration)
  - `dataset_provenance`: `{name: string, split: string, sample_count: integer >= 1, is_fallback_dataset: boolean, fallback_label: string | null}` (if `is_fallback_dataset == true`, `fallback_label` MUST be a non-empty string)
  - `conversion_loss` (separate from quantization loss):
    - `source_framework` (`pytorch` | `keras` | `onnx`)
    - `metric_name` (`top1` | `top5` | `mAP@50` | `audio_top1`)
    - `source_fp32_value` (number)
    - `tflite_fp32_value` (number)
    - `absolute_drop_pp` (number — percentage points)
    - `relative_drop_pct` (number)
  - `variants` (array of variant evaluation records, `minItems: 1`):
    - `variant` (`fp32` | `fp16` | `int8_dynamic` | `int8_full`)
    - `model_sha256` (`sha256`)
    - `metrics`: object with primary + optional secondary metrics (`top1`, `top5`, `mAP@50`, `audio_top1`)
    - `primary_metric_name` (`top1` | `top5` | `mAP@50` | `audio_top1`)
    - `quantization_loss`: `{baseline_variant: const "fp32", absolute_drop_pp: number, relative_drop_pct: number}`
    - `file_size_bytes` (integer > 0)
    - `compression_ratio` (number > 0, relative to TFLite FP32)
    - `eval_wall_time_sec` (number >= 0)
    - `mcu_deployable` (boolean)
    - `mcu_deployable_reason` (non-empty string, e.g. `"contains float ops"` or `"all ops quantized int8 and supported"`)

### 1.3 Static Profile Report (`profile.schema.json`)

- **Fields**:
  - `schema_version`, `model_id`, `run_id`, `variant`, `model_sha256`
  - `analysis_mode`: `const "static_analysis_only"` (Constitution II)
  - `estimate_disclaimer`: non-empty string explicitly noting static analysis only and that kernel scratch buffers and interpreter overhead are not fully captured
  - `tflm_ops_list_version`: non-empty string (e.g., `"tflm-2024.11"`)
  - `model_file_size_bytes` (integer > 0), `parameter_count` (integer >= 0), `total_buffer_bytes` (integer >= 0)
  - `operators` (execution-ordered array):
    - `index` (integer >= 0), `builtin_code` (string), `version` (integer >= 1), `custom_op_name` (string | null)
    - `classification` (`OPTIMIZED` | `REFERENCE` | `UNSUPPORTED` | `UNKNOWN`)
    - `remediation_hint` (string | null)
    - `output_size_bytes` (integer >= 0), `live_set_bytes` (integer >= 0), `macs` (integer >= 0)
  - `tensors` (array):
    - `index` (integer >= 0), `name` (string), `shape` (array of integers), `dtype` (string)
    - `quantization`: `{scale: number[], zero_point: integer[], per_channel: boolean}` (or `null` for non-quantized)
    - `buffer_size_bytes` (integer >= 0)
  - `arena_estimates` (object requiring BOTH labeled estimates):
    - `lower_bound`: `{label: const "estimate", method: const "max_live_activation_sum", bytes: integer >= 0}`
    - `planned_estimate`: `{label: const "estimate", method: const "greedy_by_size", alignment_bytes: const 16, bytes: integer >= 0}`
    - `scratch_and_interpreter_captured`: `const false`
  - `flash_estimate` (strictly separate from arena):
    - `label`: `const "estimate"`
    - `bytes` (integer > 0)
    - `folded_into_arena`: `const false`
  - `target_verdicts` (array, `minItems: 1`):
    - `target_name` (`safe_id`)
    - `verdict` (`FITS` | `FITS_WITH_MARGIN` | `DOES_NOT_FIT`)
    - `verdict_label` (string, e.g. `"FITS"`, `"FITS WITH MARGIN <20%"`, `"DOES NOT FIT"`)
    - `margin_pct` (number — headroom percentage of limiting resource; may be negative if `DOES_NOT_FIT`)
    - `margin_threshold_pct` (number > 0, default `20`)
    - `limiting_resource` (`Flash` | `SRAM`)
    - `flash_used_bytes` (integer >= 0), `flash_budget_bytes` (integer > 0)
    - `sram_used_bytes` (integer >= 0), `sram_available_bytes` (integer > 0)

---

## 2. `bench-report` (Owner: `edge`; Consumers: `core`, `api`, `web`)

### 2.1 Benchmark Report (`bench-report.schema.json`)

- **Fields**:
  - `schema_version`, `timestamp_utc`
  - `device`: `{hostname: string, model: string, cpu_arch: string, cpu_cores: integer >= 1, total_ram_mb: integer > 0}`
  - `os`: `{name: string, kernel: string}`
  - `runtime_versions` (object mapping runtime/library → version string, `minProperties: 1`)
  - `model`: `{model_id: safe_id, model_sha256: sha256, variant: variant, file_size_bytes: integer > 0}`
  - `config`: `{threads: integer >= 1, delegate: string, delegate_enabled: boolean, cpu_governor: string, warmup_runs: integer >= 0, measured_runs: integer >= 1, seed: integer >= 0}`
  - `latency_ms` (pure `invoke()` only): `{mean, median, p95, p99, min, max, std}` (all numbers >= 0)
  - `preprocess_ms` (number >= 0), `postprocess_ms` (number >= 0)
  - `fps`: `{inference_only: number > 0, end_to_end: number > 0}`
  - `memory_mb`: `{peak_rss_mb: number > 0, model_load_rss_delta_mb: number >= 0}`
  - `thermals`: `{soc_temp_before_c: number, soc_temp_after_c: number}`
  - `throttle_flags`: `{raw_hex: "^0x[0-9a-fA-F]+$", under_voltage_now: boolean, freq_capped_now: boolean, throttled_now: boolean, soft_temp_limit_now: boolean, under_voltage_occurred: boolean, freq_capped_occurred: boolean, throttled_occurred: boolean, soft_temp_limit_occurred: boolean}`
  - `provenance`: `{git_commit_sha: string, git_dirty: boolean, input_hashes: array, wall_clock_duration_sec: number >= 0}`
  - `validity`: enum `VALID` | `INVALID`
  - `invalid_reasons`: array of strings (required non-empty when `validity == "INVALID"`)
- **Schema-Enforced Invariant**:
  - If ANY boolean inside `throttle_flags` is `true`, `validity` MUST equal `"INVALID"` and `invalid_reasons` MUST have `minItems: 1`.
- **Import Invariant (documented in `CONTRACT.md`)**:
  - Import matches strictly on `model.model_sha256`; mismatch is rejected. `INVALID`/throttled reports are retained and visibly flagged, never hidden.

---

## 3. `golden-vectors` (Owner: `contracts`; Consumers: `core`, `edge`)

### 3.1 Preprocess Vector (`preprocess-vector.schema.json`)

- `schema_version`, `vector_id`, `description`
- `input_image`: `{width, height, channels, color_order, dtype: "uint8", data: number[][][]}`
- `preprocess`: `{resize_mode, target_height, target_width, keep_aspect, color_order, mean, std, scale}`
- `expected_tensor`: `{shape, dtype: "float32", data}`
- `tolerance`: `{atol: number >= 0, rtol: number >= 0}`

### 3.2 YOLO NMS Vector (`yolo-nms-vector.schema.json`)

- `schema_version`, `vector_id`, `description`
- `raw_output`: `{shape, layout: "cxcywh_scores", data}`
- `params`: `{conf_threshold: 0..1, iou_threshold: 0..1, max_detections: integer >= 1, input_width, input_height}`
- `expected_boxes`: array of `{xyxy: [x1, y1, x2, y2], class_id: integer >= 0, score: 0..1}` (enforcing `x2 >= x1`, `y2 >= y1` via semantic check / schema constraints)
- `tolerance`: `{coord_atol: number >= 0, score_atol: number >= 0}`

### 3.3 Quantize Vector (`quantize-vector.schema.json`)

- `schema_version`, `vector_id`, `description`
- `scale` (number > 0), `zero_point` (integer in `[-128, 127]`)
- `input_float`: array of numbers (`minItems: 1`)
- `expected_int8`: array of integers in `[-128, 127]` (`minItems: 1`)
- `rounding_mode`: enum `"round_half_to_even"` | `"round_half_away_from_zero"`

---

## 4. `model-metadata` (Owner: `core`; Consumers: `edge`, firmware users)

### 4.1 Firmware Bundle Metadata (`model-metadata.schema.json`)

- `schema_version`, `model_id`, `run_id`, `variant`, `model_sha256`
- `analysis_mode`: `const "static_analysis_only"`
- `inputs` / `outputs`: arrays of `{name, shape, dtype, scale, zero_point, per_channel}`
- `preprocess`: single-source-of-truth preprocessing descriptor matching `zoo-manifest`
- `labels`: array of class label strings
- `operators`: array of `{builtin_code, version, custom_op_name, classification}`
- `arena_estimates`: `{lower_bound_bytes, planned_estimate_bytes, label: const "estimate", alignment_bytes: const 16}`
- `flash_estimate`: `{bytes, label: const "estimate", folded_into_arena: const false}`
- `target_verdicts`: array of per-target verdicts (`target_name`, `verdict`, `verdict_label`, `margin_pct`, `limiting_resource`)
- `operator_resolver_snippet`: non-empty string
- `mcu_ready`: boolean
- `mcu_ready_reasons`: array of strings
- **Schema-Enforced Invariant**:
  - If `operators` contains any entry with `classification == "UNSUPPORTED"`, then `mcu_ready` MUST be `false` and `mcu_ready_reasons` MUST have `minItems: 1`. Export of the firmware bundle remains allowed even when `mcu_ready` is `false`.

---

## 5. `zoo-manifest` (Owner: `core`; Consumers: `api`)

### 5.1 Model Manifest (`model-manifest.schema.json`, validates YAML)

- `schema_version`, `id` (`safe_id`), `display_name`, `task` (`classification` | `detection` | `audio_classification`)
- `source`: `{framework: pytorch|keras|onnx, entrypoint: string, weights: {location: string, location_type: "local_path"|"url", sha256: sha256|null, committed_to_repo: const false}, license: string}`
- `input`: `{shape: [N, H, W, C] (NHWC canonical), dtype, layout_source: "NHWC"|"NCHW"|"NCW"}`
- `preprocess`: `{resize_mode: "bilinear"|"letterbox"|"nearest"|"none", keep_aspect: boolean, color_order: "RGB"|"BGR"|"GRAY"|"NONE", mean: number[], std: number[], scale: number}`
- `output`: `{kind: "logits"|"probabilities"|"yolo_raw", num_classes: integer >= 1, labels: string[]}`
- `datasets`: `{calibration: {path: string, split?: string, count: integer >= 1, seed: integer >= 0}, evaluation: {path: string, split?: string, count: integer >= 1, seed: integer >= 0}}`
- `metrics`: array of metric names (`minItems: 1`)
- `quantization`: `{default_modes: variant[], io_type: "int8"|"uint8"|"float32"}`
- `export`: `{opset: integer >= 11, mcu_targets: safe_id[]}`
- **Semantic Invariant**: Calibration and evaluation datasets MUST be disjoint (identical `path` + identical/missing `split` is rejected by validator).

### 5.2 MCU Target Profile (`mcu-target.schema.json`, validates YAML)

- `schema_version`, `name` (`safe_id`), `core` (`M4` | `M7` | `M33`)
- `total_flash_bytes` (integer > 0), `total_sram_bytes` (integer > 0)
- `reserved_sram_pct` (number in `[0, 90]`)
- `cmsis_nn_available` (boolean), `dsp_available` (boolean)

---

## 6. `core-facade` (Owner: `core`; Consumer: `api`)

- **Stable Python Surface** (documented in `CONTRACT.md`, never reaching into core internals):
  1. `run_stage(model_id, stage, *, run_id=None, modes=None, targets=None, seed=42) -> StageResult`
  2. `get_evaluation(model_id, run_id) -> dict` (conforms to `run-record/evaluation.schema.json`)
  3. `get_profile(model_id, run_id, variant) -> dict` (conforms to `run-record/profile.schema.json`)
  4. `list_models() -> list[dict]` (conforms to `zoo-manifest/model-manifest.schema.json` summary)
  5. `doctor() -> dict` (conforms to `core-facade/cli-doctor.schema.json`)
- **Structured Error Schema (`structured-error.schema.json`)**:
  - `schema_version`, `stage`, `op_name_if_known` (string | null), `message`, `log_excerpt`, `remediation`
- **CLI `--json` Output Schemas** (11 commands, all carrying `schema_version`, `command`, `ok`, `data` or `error` referencing `structured-error.schema.json`):
  - `cli-zoo-list`, `cli-zoo-show`, `cli-convert`, `cli-quantize`, `cli-evaluate`, `cli-profile`, `cli-export`, `cli-pipeline`, `cli-bench-import`, `cli-report`, `cli-doctor`

---

## 7. `api-openapi` (Owner: `api`; Consumer: `web`)

- **Base Path**: `/api/v1` | **Auth**: HTTP Bearer token (env-supplied, LAN-only) | **Identifiers**: `safe_id` only (no filesystem paths).
- **Endpoints**:
  - Models: `GET /api/v1/models`, `GET /api/v1/models/{id}`
  - Jobs: `POST /api/v1/jobs` (`{model_id, modes[], targets[], stages[]}`), `GET /api/v1/jobs`, `GET /api/v1/jobs/{id}`, `POST /api/v1/jobs/{id}/cancel`, `GET /api/v1/jobs/{id}/logs`, `WS /api/v1/jobs/{id}/stream`
  - Runs: `GET /api/v1/runs/{id}/report`, `GET /api/v1/runs/{id}/profile`, `GET /api/v1/runs/{id}/export?mode=&target=`
  - Devices & Benchmarks: `GET /api/v1/devices`, `POST /api/v1/devices`, `POST /api/v1/devices/{id}/benchmark`, `POST /api/v1/benchmarks/import`
  - System: `GET /api/v1/health`, `GET /api/v1/doctor`
- **Job State Machine**:
  ```text
  queued ──▶ running ──▶ succeeded
     │          ├──▶ failed
     │          ├──▶ cancelled
     │          └──▶ interrupted   (forced on API restart; never left running)
     └──▶ cancelled
  ```
- **Concurrency**: Default 1 active conversion job; additional submissions enter `queued`.
- **WebSocket Event (`schemas/ws-event.schema.json`)**:
  - `{schema_version, ts, level: "debug"|"info"|"warning"|"error", stage, message, progress: 0..100 | null}`

---

## 8. `pi-agent` (Owner: `edge`; Consumer: `api`)

- **Deployment**: Optional LAN-only service, HTTP Bearer token auth (env-supplied). Manual CLI + `bench-report` JSON copy-back remains first-class.
- **Endpoints**:
  - `GET /info` → device/OS/runtime info & busy status
  - `POST /models` → `.tflite` binary upload + `X-Model-SHA256` / multipart hash verification (max 256 MB, `.tflite` magic/type check; `413`/`415` on violation)
  - `POST /bench` → start single exclusive benchmark (`409 Conflict` if another benchmark is running)
  - `GET /bench/{id}` → benchmark session status + `bench-report` payload on completion
  - `POST /demo/start`, `POST /demo/stop` → live demo lifecycle control
- **Cross-Contract Relationship**: Completed `GET /bench/{id}` embeds a payload conforming directly to `contracts/bench-report/schemas/bench-report.schema.json`.
