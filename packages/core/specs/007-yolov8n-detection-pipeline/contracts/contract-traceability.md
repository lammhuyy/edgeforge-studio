# Contract Traceability: `007-yolov8n-detection-pipeline`

**Feature**: `007-yolov8n-detection-pipeline` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used / Changed |
|----------|------|--------------------|-----------------------------------|
| **`golden-vectors`** | **Consumed & Changed** (additive `1.0.0 -> 1.1.0`) | `../../contracts/golden-vectors/` | Existing `preprocess-vector.schema.json`, `quantize-vector.schema.json`; **New** `schemas/yolo-postprocess-vector.schema.json`, `fixtures/valid/yolo-postprocess-vector--*.json`, `fixtures/invalid/yolo-postprocess-vector--*.json` |
| **`zoo-manifest`** | **Produced & Changed** (additive `1.3.0 -> 1.4.0`) | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/model-manifest.schema.json`, `fixtures/valid/model-manifest--yolov8n-split.json`, `fixtures/invalid/model-manifest--yolov8n-invalid-split.json` |
| **`run-record`** | **Produced & Changed** (additive `1.4.0 -> 1.5.0`) | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/manifest.schema.json`, `schemas/evaluation.schema.json`, `schemas/profile.schema.json` (unchanged), `fixtures/{valid,invalid}/manifest--*.json`, `fixtures/{valid,invalid}/evaluation--*.json` |
| **`core-facade`** | **Consumed** (unchanged `1.5.0`) | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-convert.schema.json`, `schemas/cli-quantize.schema.json`, `schemas/cli-evaluate.schema.json` (inherits `evaluation.schema.json` via `$ref`), `schemas/cli-profile.schema.json`, `schemas/structured-error.schema.json` |

---

## 2. Prerequisite Root `contracts/` Commit (`Repo Root First`)

Per Root Constitution Principle I (**Contract-First Interfaces**) and Feature Requirement `FR-014`, all contract changes MUST land in a dedicated `contracts/` commit at the repository root (`make contracts-check` passing) **before** `packages/core` implementation commits land. Every modification is strictly additive and backward-compatible within major version `1.x`.

### 2.1 `golden-vectors` (`1.0.0 -> 1.1.0`)
- **`../../contracts/golden-vectors/schemas/yolo-postprocess-vector.schema.json`**:
  - Validates split-head detection postprocess fixtures with `boxes_norm` (`shape: [1, 4, N]`, `layout: "cxcywh_norm"`), `class_scores` (`shape: [1, C, N]`, `layout: "class_probs"`), `params` (`conf_threshold`, `iou_threshold`, `max_detections`, `input_width`, `input_height`, `orig_width`, `orig_height`, `resize_mode` in `["letterbox", "bilinear", "none"]`), `expected_boxes[]` (`xyxy`, `class_id`, `score`), and `tolerance` (`coord_atol`, `score_atol`).
  - Preserves existing `yolo-nms-vector.schema.json` untouched for backward compatibility.
- **Fixtures**:
  - `fixtures/valid/yolo-postprocess-vector--letterbox-nms.json`: multi-box split-head vector testing letterbox padding removal, confidence filtering, class-aware NMS suppression, and coordinate rescaling.
  - `fixtures/valid/yolo-postprocess-vector--empty-threshold.json`: vector where all class scores fall below `conf_threshold` yielding `expected_boxes: []`.
  - `fixtures/invalid/yolo-postprocess-vector--inverted-box.json`: invalid expected box (`x2 < x1`) or negative tolerance rejected by schema/invariant checks.

### 2.2 `zoo-manifest` (`1.3.0 -> 1.4.0`)
- **`../../contracts/zoo-manifest/schemas/model-manifest.schema.json`**:
  - `properties.output.properties.kind.enum`: add `"yolo_split_norm"` alongside `["logits", "probabilities", "yolo_raw"]`.
  - `properties.output.properties.tensors` (optional): array of `{name, role, shape, value_range?}` objects (`role` enum: `["boxes_norm", "class_scores", "logits", "probabilities"]`).
  - `properties.output.properties.postprocess` (optional): `{box_format, conf_threshold, eval_conf_threshold, iou_threshold, eval_iou_threshold, max_detections}`.
  - `properties.quantization.properties.min_unique_bins` (optional): `{"type": "integer", "minimum": 2, "default": 2}`.
  - All existing `required` arrays remain unchanged so all `1.0.0`–`1.3.0` classification manifests continue passing.
- **Fixtures**:
  - `fixtures/valid/model-manifest--yolov8n-split.json` (with `committed_to_repo: false`, `license: "AGPL-3.0"`, `input.shape: [1, 320, 320, 3]`, `output.kind: "yolo_split_norm"`).
  - `fixtures/invalid/model-manifest--yolov8n-committed-weights.json` (rejected for `committed_to_repo: true`).

### 2.3 `run-record` (`1.4.0 -> 1.5.0`)
- **`../../contracts/run-record/schemas/manifest.schema.json`**:
  - Add reusable `$defs.output_tensor_quantization_report` (`tensor_name`, `role?`, `shape`, `dtype`, `scale?`, `zero_point?`, `quant_params_valid`, `unique_quantized_values?`, `min_unique_bins_required?`, `collapsed`, `collapse_reason?`, `max_abs_diff?`, `mean_abs_diff?`, `rmse?`, `pearson_r?`, `all_finite`).
  - Add optional top-level properties `output_tensors` (`array` of `$defs.output_tensor_quantization_report`, `minItems: 1`) and `collapse_detected` (`boolean`) to `manifest.schema.json` — keeping `quantized_variant_summary` untouched so `core-facade/cli-quantize.schema.json` remains 100% compatible with zero edits.
- **`../../contracts/run-record/schemas/evaluation.schema.json`**:
  - `properties.dataset_provenance.properties`: add optional `is_subset` (`boolean`) and `subset_label` (`string | null`), with conditional rule requiring non-empty `subset_label` whenever `is_subset: true`.
  - Top-level `properties`: add optional `recommended_variant` (`fp32 | fp16 | int8_dynamic | int8_full | int8_full_floatio`) and `recommended_variant_reason` (`string`, `minLength: 1`).
  - `$defs.variant_evaluation.properties`: add optional `output_tensors` (`array` of `manifest.schema.json#/$defs/output_tensor_quantization_report`) and `collapse_detected` (`boolean`), and allow `primary_metric_name` to reference `$defs.metric_name` (`top1 | top5 | mAP@50 | audio_top1`).
- **Fixtures**:
  - `fixtures/valid/manifest--quantize-int8-split-head.json`
  - `fixtures/invalid/manifest--collapsed-missing-reason.json`
  - `fixtures/valid/evaluation--detection-yolov8n-subset500.json`
  - `fixtures/invalid/evaluation--subset-missing-label.json`

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| `FR-001` | Curated `yolov8n_320` manifest (`320x320`, `AGPL-3.0`, `committed_to_repo: false`, opset recorded) | `zoo-manifest` (`1.4.0`), `zoo/models/yolov8n_320.yaml` | `tests/contract/test_zoo_manifest_contract.py`, `tests/unit/test_data_hygiene.py` |
| `FR-002` | Quantization-safe split head (`[1, 4, N]` normalized boxes + `[1, 80, N]` class scores, no in-graph NMS) | `zoo-manifest`, `Yolov8SplitHeadWrapper` | `tests/unit/test_yolov8n_wrapper.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-003` | Offline `onnx2tf` Python API (GitHub download stubbed to local data, SavedModel only) + direct `tf.lite.TFLiteConverter` + recorded opset | `run-record` (`manifest.schema.json`), `tf_convert_worker.py`, `tf_quantize_worker.py` | `tests/unit/test_tf_workers_offline.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-004` | Shared pure-NumPy postprocess module (decode, conf threshold, NMS, rescale; zero ML framework deps) | `detect_postprocess.py` | `tests/unit/test_detect_postprocess.py`, `tests/unit/test_import_boundaries.py` |
| `FR-005` | Golden detection postprocess contract vectors covering decode/NMS/rescale | `golden-vectors` (`yolo-postprocess-vector.schema.json` v1.1.0) | `tests/contract/test_golden_vectors_contract.py` |
| `FR-006` | 200-image `COCO train2017` calibration + 500-image `COCO val2017` evaluation, strict disjointness, fetch script & `data/README.md`, uncommitted datasets | `../../data/README.md`, `../../data/scripts/fetch_coco2017_subsets.py`, `detect_dataset.py` | `tests/unit/test_detect_dataset.py`, `tests/unit/test_data_hygiene.py` |
| `FR-007` | Per-output collapse detector inspecting quant params & unique quantized value counts; fails deliberately collapsed fixture naming offending tensor | `quantize_collapse.py`, `run-record` (`output_tensors[]`, `collapse_detected`) | `tests/unit/test_quantize_collapse.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-008` | Per-output comparison replacing global cosine similarity across mixed outputs | `quantize_collapse.py`, `run-record` | `tests/unit/test_quantize_collapse.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-009` | `mAP@50` evaluation via `pycocotools` for `fp32`, `fp16`, `int8_full` on seeded 500-image `COCO val2017` subset with explicit subset labeling | `run-record` (`evaluation.schema.json` v1.5.0), `detect_metrics.py` | `tests/unit/test_detect_metrics.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-010` | Honest reporting of poor `int8_full` outcome (quant params + per-output stats) + `fp16` `recommended_variant` (no QAT) | `run-record` (`evaluation.schema.json` v1.5.0), `evaluate.py` | `tests/unit/test_detect_metrics.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-011` | Structured actionable converter errors with `stage`, `op_name_if_known`, bounded `log_excerpt`, `remediation`, zero raw tracebacks | `core-facade` (`structured-error.schema.json`) | `tests/unit/test_tf_workers_offline.py`, `tests/integration/test_yolov8n_fixture_pipeline.py` |
| `FR-012` | Static MCU profiling across all 4 existing MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`) recording rejection verdicts | `run-record` (`profile.schema.json`), `stages/profile.py` | `tests/integration/test_yolov8n_fixture_pipeline.py`, `tests/unit/test_import_boundaries.py` |
| `FR-013` | Standalone offline CLI & `core-facade` execution, atomic CAS artifacts, full provenance & resumability | `core-facade`, `run-record`, `ArtifactStore` | `tests/contract/test_core_facade_contract.py`, `tests/contract/test_run_record_contract.py` |
| `FR-014` | Root `contracts/` commit FIRST (`golden-vectors`, `zoo-manifest`, `run-record`); `core-facade` unchanged | `../../contracts/` (`make contracts-check`) | `make contracts-check`, `tests/contract/*` |
| `FR-015` | Scope exclusions enforced (no QAT, no 640 eval, no `mAP@50-95`, no API/web/Pi) | `spec.md`, `plan.md` | Code review + CI checks |
