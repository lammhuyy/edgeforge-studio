---

description: "Actionable, dependency-ordered task list for YOLOv8n Pipeline with Quantization-Safe Detection Head"
---

# Tasks: YOLOv8n Pipeline with Quantization-Safe Detection Head

**Input**: Design documents from `/specs/007-yolov8n-detection-pipeline/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [quickstart.md](quickstart.md)

**Tests**: Included — the feature specification explicitly mandates golden detection postprocess contract tests, pure-NumPy import-boundary tests, deliberately collapsed output fixture tests, offline `onnx2tf` stubbing + structured error tests, COCO disjointness/`mAP@50` tests, data/license hygiene tests, and end-to-end synthetic + slow real YOLOv8n pipeline integration tests.

**Organization**: Tasks are grouped by user story (`US1`–`US5`) in priority order so each story can be implemented and tested independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (`[US1]`, `[US2]`, `[US3]`, `[US4]`, `[US5]`) — used only in User Story phases
- Exact file paths are relative to `packages/core/` unless prefixed with `../../contracts/` or `../../data/` (repository root)

---

## Phase 1: Setup (Root Contracts Commit & Toolchain Dependencies)

**Purpose**: Land additive root contract updates first (Root Constitution Principle I / `FR-014`) and declare pinned detection/COCO dependencies.

- [X] T001 Update `golden-vectors` (`1.0.0 -> 1.1.0`) with `schemas/yolo-postprocess-vector.schema.json`, `CONTRACT.md`, and valid/invalid split-head postprocess fixtures in `../../contracts/golden-vectors/` per `contracts/contract-traceability.md` (dedicated root `contracts/` commit first)
- [X] T002 [P] Update `zoo-manifest` (`1.3.0 -> 1.4.0`) with additive `yolo_split_norm`, `output.tensors`, `output.postprocess`, `quantization.min_unique_bins`, `CONTRACT.md`, and valid/invalid YOLOv8n fixtures in `../../contracts/zoo-manifest/` (same root `contracts/` commit)
- [X] T003 [P] Update `run-record` (`1.4.0 -> 1.5.0`) with additive `output_tensors[]` and `collapse_detected` on `schemas/manifest.schema.json` (leaving `quantized_variant_summary` untouched so `core-facade` requires zero edits), additive `is_subset`/`subset_label`, `recommended_variant`/`recommended_variant_reason`, and per-variant `output_tensors[]`/`collapse_detected` on `schemas/evaluation.schema.json`, `CONTRACT.md`, and valid/invalid fixtures in `../../contracts/run-record/` (same root `contracts/` commit)
- [X] T004 Verify prerequisite root `contracts/` commit passes `make contracts-check` from repository root (`../../Makefile`) before starting `packages/core` implementation
- [X] T005 [P] Add `pycocotools>=2.0.7,<3` runtime dependency and `pycocotools.*` mypy override in `pyproject.toml`
- [X] T006 [P] Pin `pycocotools` under `core` and `ultralytics` under `torch-export` (isolated from `core`) in `toolchain.lock`
- [X] T007 [P] Update `verify_env_imports` in `scripts/setup_venvs.sh` to verify `ultralytics` importability inside the isolated `torch-export` venv

---

## Phase 2: Foundational (Blocking Prerequisites — Shared Schemas, Multi-Output Worker Contracts & Curated Manifest)

**Purpose**: Core manifest models, provenance schemas, multi-output worker request schemas, and the curated `yolov8n_320` manifest required by all user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T008 Extend `src/edgeforge_core/manifest.py` with `OutputTensorSpec` (`data-model.md`: `OutputTensorSpec.name`, `OutputTensorSpec.role`, `OutputTensorSpec.shape`, `OutputTensorSpec.value_range`), `DetectionPostprocessSpec` (`data-model.md`: `DetectionPostprocessSpec.box_format`, `DetectionPostprocessSpec.conf_threshold`, `DetectionPostprocessSpec.eval_conf_threshold`, `DetectionPostprocessSpec.iou_threshold`, `DetectionPostprocessSpec.eval_iou_threshold`, `DetectionPostprocessSpec.max_detections`), `"yolo_split_norm"` kind, and `QuantizationSpec.min_unique_bins` (`data-model.md`: `QuantizationSpec.min_unique_bins`)
- [X] T009 [P] Extend `src/edgeforge_core/provenance.py` with `OutputTensorQuantizationReport` (`data-model.md`: `OutputTensorQuantizationReport.tensor_name`, `OutputTensorQuantizationReport.role`, `OutputTensorQuantizationReport.shape`, `OutputTensorQuantizationReport.dtype`, `OutputTensorQuantizationReport.scale`, `OutputTensorQuantizationReport.zero_point`, `OutputTensorQuantizationReport.quant_params_valid`, `OutputTensorQuantizationReport.unique_quantized_values`, `OutputTensorQuantizationReport.min_unique_bins_required`, `OutputTensorQuantizationReport.collapsed`, `OutputTensorQuantizationReport.collapse_reason`, `OutputTensorQuantizationReport.max_abs_diff`, `OutputTensorQuantizationReport.mean_abs_diff`, `OutputTensorQuantizationReport.rmse`, `OutputTensorQuantizationReport.pearson_r`, `OutputTensorQuantizationReport.all_finite`), additive `RunStageManifest` `output_tensors`/`collapse_detected`, `DatasetProvenance` (`data-model.md`: `DatasetProvenance.is_subset`, `DatasetProvenance.subset_label`), generalized `MetricsMap` (`mAP@50`), `ConversionLossRecord.source_metrics` (`data-model.md`: `ConversionLossRecord.source_metrics`), `VariantEvaluationRecord` (`data-model.md`: `VariantEvaluationRecord.primary_metric_name`, `VariantEvaluationRecord.output_tensors`, `VariantEvaluationRecord.collapse_detected`), and `EvaluationReport` (`data-model.md`: `EvaluationReport.task`, `EvaluationReport.recommended_variant`, `EvaluationReport.recommended_variant_reason`)
- [X] T010 [P] Extend `StageWorkerRequest`, `QuantizeWorkerRequest`, and `TorchEvalWorkerRequest` in `src/edgeforge_core/stages/runner.py` with optional multi-output tensor specs and `.npz` output paths while preserving single-output `.npy` backward compatibility
- [X] T011 [P] Create curated YOLOv8n `320x320` manifest in `zoo/models/yolov8n_320.yaml` declaring `task: detection`, `license: AGPL-3.0`, `committed_to_repo: false`, `input.shape: [1, 320, 320, 3]`, `preprocess.resize_mode: letterbox`, `output.kind: yolo_split_norm` (`boxes` `[1, 4, 2100]` + `scores` `[1, 80, 2100]`), `datasets` (`200` COCO `train2017` calibration, `500` COCO `val2017` evaluation, `seed: 42`), `default_modes: [fp32, fp16, int8_full]`, `opset: 12`, and all 4 existing `mcu_targets`
- [X] T012 [P] Extend `tests/contract/test_zoo_manifest_contract.py` and `tests/contract/test_run_record_contract.py` to validate `zoo/models/yolov8n_320.yaml` and all `zoo-manifest` v1.4.0 + `run-record` v1.5.0 fixtures

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 - Convert and Quantize YOLOv8n (320x320) with a Split Quantization-Safe Detection Head (Priority: P1) 🎯 MVP

**Goal**: Convert and quantize YOLOv8n (`320x320`, no in-graph NMS) into `fp32`, `fp16`, and `int8_full` variants emitting two separate output tensors (`[1, 4, N]` normalized boxes and `[1, 80, N]` class scores) via offline-stubbed `onnx2tf` → SavedModel translation and direct `tf.lite.TFLiteConverter`, recording the converting opset and enforcing `AGPL-3.0` + uncommitted weight hygiene.

**Independent Test**: Run `edgeforge convert` and `edgeforge quantize --modes fp16,int8_full` offline (against local YOLOv8n weights + disjoint 200-image COCO `train2017` calibration, or `tiny_det_split_test` fixture in CI); verify two distinct output tensors (`[1, 4, N]` and `[1, 80, N]`) with independent INT8 scales, recorded converting opset, zero external network calls, zero partial artifacts on simulated converter failures, and structured `core-facade` errors.

### Tests for User Story 1

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T013 [P] [US1] Write unit tests for `Yolov8SplitHeadWrapper` normalized two-output shapes (`[1, 4, N]` and `[1, 80, N]`) and deterministic synthetic split-head detection fixtures in `tests/unit/test_yolov8n_wrapper.py`
- [X] T014 [P] [US1] Write unit tests verifying `onnx2tf` `download_test_image_data` monkeypatch offline stubbing (zero network calls), SavedModel-only translation + direct `TFLiteConverter`, multi-output tensor matching/layout normalization, and structured converter errors (`op_name_if_known`, bounded log excerpt, remediation) in `tests/unit/test_tf_workers_offline.py`

### Implementation for User Story 1

- [X] T015 [US1] Implement `Yolov8SplitHeadWrapper`, curated `yolov8n_320` PyTorch entrypoint (`CURATED_PYTORCH_ENTRYPOINTS`), and synthetic multi-output detection fixtures (`tiny_det_split_test`, `collapsed_det_test`) in `src/edgeforge_core/zoo/entrypoints.py`
- [X] T016 [US1] Update `src/edgeforge_core/workers/torch_export_worker.py` to support named multi-output ONNX export (`output_names=["boxes", "scores"]`, static batch=1 for split detection), per-output ORT parity saving `.npz` references, and synthetic split-detection fixture export
- [X] T017 [US1] Update `src/edgeforge_core/workers/tf_convert_worker.py` to stub `onnx2tf.utils.common_functions.download_test_image_data` (and `onnx2tf.onnx2tf` binding) to local seeded data, run `onnx2tf.convert` strictly for ONNX → SavedModel (`output_signaturedefs=True`, `copy_onnx_input_output_names_to_tflite=True`), produce FP32 `.tflite` directly via `tf.lite.TFLiteConverter.from_saved_model`, and run multi-output tensor matching + per-output parity
- [X] T018 [US1] Update `src/edgeforge_core/workers/tf_quantize_worker.py` to run offline-stubbed `onnx2tf` → SavedModel + direct `tf.lite.TFLiteConverter` for `fp16` and `int8_full`, collect raw quantized integer and dequantized float32 probe outputs per output tensor into `.npz`, and support synthetic split-detection and collapsed fixtures
- [X] T019 [US1] Update `src/edgeforge_core/stages/convert.py` to pass multi-output specs to workers, record the actual converting `opset` in `source_to_onnx`/`convert` manifests, and emit structured converter errors with zero partial artifacts
- [X] T020 [US1] Update `src/edgeforge_core/stages/quantize.py` to pass multi-output specs and `.npz` probe paths for detection models while preserving single-output classification flows unchanged
- [X] T021 [US1] Update `src/edgeforge_core/cli.py` `convert` and `quantize` renderers to display recorded converting `opset` and multi-output conversion/quantization status clearly

**Checkpoint**: User Story 1 is independently functional and testable (MVP deliverable).

---

## Phase 4: User Story 2 - Per-Output Quantization Verification and Collapse Detection (Priority: P1)

**Goal**: Inspect every output tensor's quantization parameters (`dtype`, `scale`, `zero_point`), unique quantized integer bin count, and per-output FP32 comparison stats—replacing global cosine similarity across mixed outputs—and fail/flag any deliberately collapsed output fixture naming the exact offending tensor.

**Independent Test**: Run `quantize_collapse.py` and `edgeforge quantize` against a clean split-head fixture and the deliberately collapsed `collapsed_det_test` fixture; verify clean outputs record independent per-output stats with `collapse_detected=False` and `correlation_sanity=None`, while the collapsed fixture flags `collapse_detected=True` naming the exact collapsed tensor (`scores`) and `int8_full` reports zero float and zero Flex ops.

### Tests for User Story 2

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T022 [P] [US2] Write unit tests for per-output quantization parameter checks, unique quantized value counting, per-output FP32 comparison stats, deliberately collapsed single-bin & large-scale class-score fixtures failing with exact `tensor_name`, and confirming global cosine similarity is never computed for detection heads in `tests/unit/test_quantize_collapse.py`

### Implementation for User Story 2

- [X] T023 [US2] Implement TensorFlow-free per-output collapse detector and per-output FP32 comparison engine (`evaluate_output_tensor_collapse`, `inspect_multi_output_quantization`) populating `OutputTensorQuantizationReport` (`data-model.md`: `OutputTensorQuantizationReport.tensor_name`, `OutputTensorQuantizationReport.role`, `OutputTensorQuantizationReport.shape`, `OutputTensorQuantizationReport.dtype`, `OutputTensorQuantizationReport.scale`, `OutputTensorQuantizationReport.zero_point`, `OutputTensorQuantizationReport.quant_params_valid`, `OutputTensorQuantizationReport.unique_quantized_values`, `OutputTensorQuantizationReport.min_unique_bins_required`, `OutputTensorQuantizationReport.collapsed`, `OutputTensorQuantizationReport.collapse_reason`, `OutputTensorQuantizationReport.max_abs_diff`, `OutputTensorQuantizationReport.mean_abs_diff`, `OutputTensorQuantizationReport.rmse`, `OutputTensorQuantizationReport.pearson_r`, `OutputTensorQuantizationReport.all_finite`) in `src/edgeforge_core/quantize_collapse.py`
- [X] T024 [US2] Integrate `quantize_collapse.py` into `src/edgeforge_core/stages/quantize.py` so multi-output/detection variants bypass global correlation (`correlation_sanity=None`), persist `per_output_check.json`, record `output_tensors` and `collapse_detected` in per-mode `manifest.json`, and fail/flag collapsed tensors by exact tensor name
- [X] T025 [US2] Extend `verify_quantized_tflite` in `src/edgeforge_core/tflite_flatbuffer.py` to detect Flex custom ops (`Flex*`) alongside floating-point operators so `int8_full` explicitly verifies zero float ops and zero Flex ops without TensorFlow
- [X] T026 [US2] Update `edgeforge quantize` human summary in `src/edgeforge_core/cli.py` to print per-output quantization parameters (`dtype`, `scale`, `zero_point`, `unique_quantized_values`) and highlight any collapsed tensor by name

**Checkpoint**: User Stories 1 and 2 pass independently with per-output collapse protection replacing global cosine.

---

## Phase 5: User Story 3 - Shared Framework-Free Detection Postprocessing Verified by Golden Vectors (Priority: P1)

**Goal**: Provide a shared, deterministic, pure-NumPy (`numpy`-only, zero ML/vision framework imports) detection postprocess module decoding `[1, 4, N]` normalized boxes and `[1, 80, N]` class scores, filtering by confidence, applying NMS, and rescaling to original image coordinates, verified by `golden-vectors`.

**Independent Test**: Run `pytest tests/unit/test_detect_postprocess.py tests/contract/test_golden_vectors_contract.py tests/unit/test_import_boundaries.py`; verify 100% of `yolo-postprocess-vector--*.json` fixtures pass within `coord_atol` and `score_atol` and `edgeforge_core.detect_postprocess` imports strictly stdlib + `numpy`.

### Tests for User Story 3

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T027 [P] [US3] Write unit tests covering split `[1, 4, N]` + `[1, C, N]` box decoding, confidence thresholding, class-aware NMS, letterbox/bilinear/none coordinate rescaling + clamping (`x2 >= x1`, `y2 >= y1`), and zero-detection handling in `tests/unit/test_detect_postprocess.py`
- [X] T028 [P] [US3] Extend `tests/contract/test_golden_vectors_contract.py` to validate and execute all `yolo-postprocess-vector--*.json` fixtures from `../../contracts/golden-vectors/` against `detect_postprocess.py` within `coord_atol` and `score_atol`
- [X] T029 [P] [US3] Extend `tests/unit/test_import_boundaries.py` to assert `edgeforge_core.detect_postprocess` imports strictly Python stdlib + `numpy` (zero `torch`, `ultralytics`, `tensorflow`, `cv2`, `PIL`, or `pydantic` imports) and that `edgeforge_core` orchestrator modules never import `ultralytics`

### Implementation for User Story 3

- [X] T030 [US3] Implement pure-NumPy `DecodedDetection` (`data-model.md`: `DecodedDetection.xyxy`, `DecodedDetection.class_id`, `DecodedDetection.score`), `decode_split_outputs`, `nms_class_aware`, and `rescale_boxes_to_image` (matching `preprocess._resize_letterbox_np` geometry exactly) in `src/edgeforge_core/detect_postprocess.py`
- [X] T031 [US3] Implement `GoldenYoloPostprocessVector` loader (`data-model.md`: `GoldenYoloPostprocessVector.schema_version`, `GoldenYoloPostprocessVector.vector_id`, `GoldenYoloPostprocessVector.description`, `GoldenYoloPostprocessVector.boxes_norm`, `GoldenYoloPostprocessVector.class_scores`, `GoldenYoloPostprocessVector.params`, `GoldenYoloPostprocessVector.expected_boxes`, `GoldenYoloPostprocessVector.tolerance`) in `src/edgeforge_core/quantize_math.py` (keeping `detect_postprocess.py` completely free of `pydantic`)

**Checkpoint**: User Stories 1, 2, and 3 pass independently and establish Pi-ready golden postprocess parity.

---

## Phase 6: User Story 4 - Evaluate YOLOv8n Variants on Seeded 500-Image COCO `val2017` Subset with Honest Variant Recommendation (Priority: P1)

**Goal**: Provide COCO 2017 subset fetch tooling (`200` `train2017` calibration, seeded `500`-image `val2017` evaluation) + `data/README.md`, evaluate `fp32`, `fp16`, and `int8_full` `mAP@50` via `pycocotools` with explicit subset labeling in every output, and honestly report poor `int8_full` outcomes with quant params + per-output stats while recommending `fp16` (no QAT).

**Independent Test**: Run `edgeforge evaluate <model_id> --run <run_id>` (human and `--json`) against a seeded COCO-format detection fixture (or real 500-image `COCO val2017` subset); verify `mAP@50` exists for `fp32`, `fp16`, and `int8_full`, dataset subset labels (`is_subset: true`, `sample_count: 500`, `subset_label`) appear in every output, overlapping calibration/eval sets fail fast, and poor/collapsed `int8_full` sets `recommended_variant: "fp16"` while preserving all measured stats.

### Tests for User Story 4

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T032 [P] [US4] Write unit tests for COCO subset loading, `orig_width`/`orig_height`/`image_id` extraction, strict calibration-vs-evaluation disjointness failure, and explicit `is_subset`/`subset_label` provenance in `tests/unit/test_detect_dataset.py`
- [X] T033 [P] [US4] Write unit tests for `COCO80_TO_COCO91_CATEGORY_ID`, `pycocotools` `mAP@50` computation (including zero-detection handling), and `recommended_variant: "fp16"` selection when `int8_full` collapses or degrades in `tests/unit/test_detect_metrics.py`

### Implementation for User Story 4

- [X] T034 [P] [US4] Implement reproducible COCO 2017 subset fetcher (`200` `train2017` calibration + seeded `500`-image `val2017` evaluation + filtered `instances_val2017_subset500.json` + `dataset_meta.json`, gitignored destination) in `../../data/scripts/fetch_coco2017_subsets.py`
- [X] T035 [P] [US4] Document COCO 2017 calibration/evaluation subsets, `fetch_coco2017_subsets.py` usage, disjointness verification, and uncommitted dataset policy in `../../data/README.md`
- [X] T036 [US4] Implement `CocoEvalSample` (`data-model.md`: `CocoEvalSample.sample_id`, `CocoEvalSample.image_id`, `CocoEvalSample.path`, `CocoEvalSample.content_sha256`, `CocoEvalSample.orig_width`, `CocoEvalSample.orig_height`), `select_detection_evaluation_dataset`, and `preprocess_detection_evaluation_dataset` (enforcing disjointness and setting `DatasetProvenance.is_subset` and `DatasetProvenance.subset_label` per `data-model.md`) in `src/edgeforge_core/detect_dataset.py`
- [X] T037 [US4] Implement `COCO80_TO_COCO91_CATEGORY_ID`, `compute_coco_map50` (via `pycocotools.coco.COCO` + `COCOeval`), and `select_recommended_detection_variant` (honestly recommending `fp16` when `int8_full` collapses or suffers severe `mAP@50` loss, without QAT) in `src/edgeforge_core/detect_metrics.py`
- [X] T038 [US4] Extend `src/edgeforge_core/workers/torch_eval_worker.py` to run multi-output source FP32 detection inference and write `.npz` outputs (`boxes`, `scores`)
- [X] T039 [US4] Extend `src/edgeforge_core/workers/litert_eval_worker.py` with `evaluate_tflite_multi_output_in_pool` returning ordered dequantized float32 outputs and per-output unique quantized value counts on CPU (`execution_device: "cpu"`)
- [X] T040 [US4] Update `src/edgeforge_core/stages/evaluate.py` to dispatch `task == "detection"` (`data-model.md`: `EvaluationReport.task`) through `detect_dataset.py`, `torch_eval_worker`, `litert_eval_worker`, `detect_postprocess.py`, and `detect_metrics.py`, populating `ConversionLossRecord.source_metrics`, `VariantEvaluationRecord.primary_metric_name`, `VariantEvaluationRecord.output_tensors`, `VariantEvaluationRecord.collapse_detected`, `EvaluationReport.recommended_variant`, and `EvaluationReport.recommended_variant_reason` (`data-model.md`)
- [X] T041 [US4] Update `format_evaluation_summary` in `src/edgeforge_core/eval_metrics.py` and `edgeforge evaluate` rendering in `src/edgeforge_core/cli.py` to display `mAP@50`, explicit `COCO val2017` 500-image subset banners, per-output quant/collapse diagnostics, and `recommended_variant` rationale
- [X] T042 [US4] Extend `tests/unit/test_data_hygiene.py` to assert `../../data/README.md` documents COCO 2017 subsets, `../../data/scripts/fetch_coco2017_subsets.py` exists, `zoo/models/yolov8n_320.yaml` declares `AGPL-3.0` + `committed_to_repo: false`, and zero weights/datasets are committed to git

**Checkpoint**: User Stories 1–4 pass independently with full detection `mAP@50` evaluation and honest outcome reporting.

---

## Phase 7: User Story 5 - Static MCU Target Profiling and Recorded Fit Verdicts for YOLOv8n (Priority: P2)

**Goal**: Statically profile YOLOv8n variants against all four existing MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`) via direct FlatBuffers parsing without TensorFlow, recording `"estimate"`-labeled Flash/arena figures and explicit `DOES_NOT_FIT` rejection verdicts for constrained Cortex-M targets.

**Independent Test**: Run `edgeforge profile` across the synthetic detection fixture (and `@pytest.mark.slow` real `yolov8n_320` variants) in the TensorFlow-free `core` environment; verify `profile.json` records `"estimate"`/`"static_analysis_only"` tags and `DOES_NOT_FIT` rejection verdicts on Cortex-M targets exceeded by Flash or SRAM.

### Tests for User Story 5

> **NOTE: Write these tests FIRST and verify they fail before implementation.**

- [X] T043 [P] [US5] Write end-to-end integration tests in `tests/integration/test_yolov8n_fixture_pipeline.py` covering synthetic multi-output `convert -> quantize -> evaluate -> profile` (verifying `mAP@50` subset labeling, deliberately collapsed fixture failure naming the collapsed tensor, and oversized detection variant `DOES_NOT_FIT` verdicts across `cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, and `at32f435zmt7` with `"estimate"` labels) plus a `@pytest.mark.slow` real `yolov8n_320` + COCO 500-image test

### Implementation for User Story 5

- [X] T044 [US5] Verify and update `src/edgeforge_core/stages/profile.py` and `src/edgeforge_core/profile_report.py` as needed so multi-output YOLOv8n variants profile cleanly via direct FlatBuffers parsing (zero TensorFlow imports) across all 4 `export.mcu_targets` and record `DOES_NOT_FIT` rejections with clear resource-overflow reasons
- [X] T045 [US5] Verify `edgeforge profile` human and `--json` outputs in `src/edgeforge_core/cli.py` clearly render `"estimate"` / `"static_analysis_only"` labels and all-target rejection verdicts for detection models

**Checkpoint**: All five user stories (`US1`–`US5`) pass independently end-to-end.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Final typing, lint, contract, regression, and quickstart validation across the entire feature.

- [X] T046 [P] Run static typing and lint checks (`mypy --strict src tests`, `ruff check src tests`, `ruff format --check src tests`) and resolve any issues across `src/edgeforge_core/` and `tests/`
- [X] T047 [P] Run full contract and fast test suites (`make contracts-check` at repository root and `pytest -m "not slow and not gpu and not hardware"` in `packages/core`) confirming 100% pass rate with zero regressions on `mobilenetv2_035_96`
- [X] T048 Execute end-to-end validation steps in `specs/007-yolov8n-detection-pipeline/quickstart.md` (confirming golden postprocess pass, collapse fixture failure, recorded MCU verdicts, and `git status` free of weights/datasets)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — starts immediately; `T001`–`T004` (`contracts/` commit + `make contracts-check`) MUST complete before Phase 2/implementation changes.
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories (`US1`–`US5`).
- **User Story 1 (Phase 3 - P1)**: Depends on Phase 2 — delivers split-head export, offline `onnx2tf` → SavedModel, and direct TFLite `fp32`/`fp16`/`int8_full` artifacts.
- **User Story 2 (Phase 4 - P1)**: Depends on Phase 2 and integrates with US1's multi-output `stages/quantize.py` (`T020`).
- **User Story 3 (Phase 5 - P1)**: Depends on Phase 1 (`T001` golden vectors) and Phase 2 — completely independent of US1/US2 and can run in parallel with US1/US2!
- **User Story 4 (Phase 6 - P1)**: Depends on Phase 2, US1 (converted/quantized multi-output models), US2 (`OutputTensorQuantizationReport`), and US3 (`detect_postprocess.py`); dataset scripts/docs (`T034`, `T035`) and unit test scaffolding (`T032`, `T033`) can run in parallel with earlier phases.
- **User Story 5 (Phase 7 - P2)**: Depends on Phase 2 + US1 (TFLite variant artifacts) + US4 (for combined pipeline integration test `T043`).
- **Polish (Phase 8)**: Depends on all desired user stories (`US1`–`US5`) being complete.

### Within Each User Story

- Write tests FIRST and verify they fail before writing implementation code.
- Pure-Python / schema / dataset helpers before stage orchestrators (`convert.py`, `quantize.py`, `evaluate.py`, `profile.py`).
- Stage orchestrators before CLI summary formatting (`cli.py`).

### Parallel Opportunities

- **Phase 1**: `T002` and `T003` run in parallel with `T001` (all part of the same root `contracts/` commit); `T005`, `T006`, `T007` run in parallel.
- **Phase 2**: `T009`, `T010`, `T011`, `T012` run in parallel after or alongside `T008`.
- **Across Stories**: Phase 5 (`US3` pure-NumPy postprocess + golden vectors) and `T034`/`T035` (COCO fetch script & `data/README.md`) have zero runtime dependency on `US1`/`US2` and can be developed in parallel right after Phase 1/2.
- **Within Stories**: Test tasks marked `[P]` in every phase run in parallel before implementation.

---

## Parallel Example: User Story 1 & User Story 3

```bash
# Launch US1 & US3 test tasks in parallel after Phase 2:
Task: "T013 [P] [US1] Write unit tests for Yolov8SplitHeadWrapper in tests/unit/test_yolov8n_wrapper.py"
Task: "T014 [P] [US1] Write offline onnx2tf stubbing & structured error tests in tests/unit/test_tf_workers_offline.py"
Task: "T027 [P] [US3] Write pure-NumPy postprocess unit tests in tests/unit/test_detect_postprocess.py"
Task: "T028 [P] [US3] Extend golden-vectors contract tests in tests/contract/test_golden_vectors_contract.py"
Task: "T029 [P] [US3] Extend import-boundary tests in tests/unit/test_import_boundaries.py"

# Launch US4 dataset tooling in parallel:
Task: "T034 [P] [US4] Implement COCO 2017 subset fetcher in ../../data/scripts/fetch_coco2017_subsets.py"
Task: "T035 [P] [US4] Document COCO 2017 subsets in ../../data/README.md"
```

---

## Implementation Strategy

### MVP First (User Story 1 + Immediate Safety/Parity Gates US2 & US3)

1. Complete **Phase 1: Setup** (dedicated root `contracts/` commit passing `make contracts-check`, plus `pyproject.toml`/`toolchain.lock`).
2. Complete **Phase 2: Foundational** (manifest/provenance/runner schemas + `yolov8n_320.yaml`).
3. Complete **Phase 3 (`US1`)** → split-head YOLOv8n `320x320` converts offline and quantizes into `fp32`, `fp16`, and `int8_full` (MVP artifact pipeline).
4. Complete **Phase 4 (`US2`)** and **Phase 5 (`US3`)** → per-output collapse protection and Pi-aligned pure-NumPy golden postprocessing are locked in.
5. Complete **Phase 6 (`US4`)** and **Phase 7 (`US5`)** → COCO `mAP@50` subset evaluation, honest `fp16` recommendation, and MCU rejection verdicts complete the full feature.
6. Finish with **Phase 8 (Polish)** (`mypy --strict`, `ruff`, `make contracts-check`, `pytest`, and `quickstart.md` validation).

---

## Notes

- `[P]` tasks touch distinct files with no unmet dependencies and can execute concurrently.
- `[Story]` labels trace every story task back to `spec.md` (`US1`–`US5`).
- Every constrained entity field from `data-model.md` is cited explicitly in its implementing task (`T008`, `T009`, `T023`, `T030`, `T031`, `T036`, `T040`).
- Remember Root Constitution Principle I: commit `../../contracts/` (`T001`–`T004`) in its own dedicated root commit **before** committing `packages/core` implementation changes.

---

## Phase 9: Convergence

- [X] T049 CRITICAL: Add prominent Ultralytics YOLOv8 AGPL-3.0 license notice to ../../README.md, create ../../LIMITATIONS.md documenting YOLOv8 AGPL-3.0 licensing implications, and assert both in tests/unit/test_data_hygiene.py per Constitution VI (missing)
- [X] T050 Update src/edgeforge_core/stages/profile.py in pipeline run-store mode to default to manifest.export.mcu_targets when --target is omitted (aligning test fixture target defaults in tests/conftest.py if needed) and add CLI/integration test coverage without --target per US5/AC1, FR-012, SC-006 (partial)
- [X] T051 Enforce filename/image-ID disjointness between calibration and evaluation splits even when samples.json is absent in src/edgeforge_core/calibration.py and src/edgeforge_core/detect_dataset.py, with unit tests for shared image IDs having distinct content hashes per FR-006 (partial)
- [X] T052 Route all detection models (including legacy single-output yolo_raw heads) through per-output collapse detection instead of compute_output_correlation in src/edgeforge_core/stages/quantize.py and add negative test coverage per FR-008, SC-004 (partial)
- [X] T053 Update missing local weights and missing COCO dataset/annotation error remediation messages in src/edgeforge_core/stages/convert.py, src/edgeforge_core/stages/evaluate.py, src/edgeforge_core/calibration.py, and src/edgeforge_core/detect_dataset.py to point explicitly to data/README.md and data/scripts/fetch_coco2017_subsets.py (and scripts/setup_venvs.sh for weights) per spec.md Edge Cases (partial)
- [X] T054 Set schema_version="1.5.0" on RunStageManifest in src/edgeforge_core/stages/quantize.py whenever v1.5.0 output_tensors or collapse_detected fields are emitted per FR-014, run-record v1.5.0 (partial)
