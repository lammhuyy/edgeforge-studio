# Feature Specification: YOLOv8n Pipeline with Quantization-Safe Detection Head

**Feature Branch**: `007-yolov8n-detection-pipeline`

**Created**: 2026-11-28

**Status**: Draft

**Input**: User description: "Feature: YOLOv8n through the pipeline with a quantization-safe detection head. Why: YOLOv8n is the headline Raspberry Pi demo model, and it shows the MCU profiler correctly rejecting a model too large for Cortex-M. A spike proved that naive INT8 destroys it, so the pipeline must handle that deliberately."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Convert and Quantize YOLOv8n (320x320) with a Split Quantization-Safe Detection Head (Priority: P1)

As a developer, I run YOLOv8n (`320x320` primary input, no in-graph NMS) through `edgeforge convert` and `edgeforge quantize` across `fp32`, `fp16`, and `int8_full` modes using an export wrapper that emits two separate output tensors—normalized box coordinates (`[1, 4, N]`) and class scores (`[1, 80, N]`)—so each output receives its own independent INT8 quantization scale and zero-point instead of collapsing class scores into zero as occurs when `[1, 84, N]` pixel-space boxes and `[0, 1]` probabilities share a single tensor scale.

**Why this priority**: Naive single-output INT8 quantization destroys YOLOv8n class scores completely because pixel-range box coordinates dominate the shared tensor scale. Splitting and normalizing the detection head outputs, running graph translation completely offline, and recording the exact converting opset are prerequisites for every downstream evaluation and profiling stage.

**Independent Test**: Can be fully tested by executing `edgeforge convert yolov8n_320` and `edgeforge quantize yolov8n_320 --modes fp16,int8_full` offline (with no network access and no API/web server running) against local YOLOv8n weights and a disjoint 200-image COCO `train2017` calibration set (or a compact multi-output detection fixture in CI), verifying two distinct output tensors (`[1, 4, N]` and `[1, 80, N]`) with independent INT8 scales, zero float or Flex ops on `int8_full`, recorded converting opset, `AGPL-3.0` manifest licensing with `committed_to_repo: false`, and structured actionable error handling on simulated converter failures.

**Acceptance Scenarios**:

1. **Given** a curated YOLOv8n manifest configured for `320x320` input, `AGPL-3.0` license, `committed_to_repo: false`, and no in-graph NMS, **When** `edgeforge convert yolov8n_320` exports and converts the model, **Then** the export wrapper produces two separate output tensors—normalized boxes (`[1, 4, N]`) and sigmoid class scores (`[1, 80, N]`)—so that subsequent `int8_full` quantization assigns an independent quantization scale and zero-point to each output tensor.
2. **Given** an offline environment (no internet access to GitHub or external hosts), **When** ONNX-to-SavedModel translation and direct TFLite conversion/quantization execute, **Then** conversion succeeds without attempting any external test-data download (using local stubbed test data strictly for graph translation), produces `fp32`, `fp16`, and `int8_full` variants cleanly, and records the actual converting ONNX opset (baseline opset `12` from spike, or whichever opset converts cleanly) in run provenance.
3. **Given** a disjoint 200-image calibration split from COCO `train2017`, **When** `edgeforge quantize yolov8n_320 --modes fp16,int8_full` completes, **Then** `fp32`, `fp16`, and `int8_full` artifacts are persisted atomically in the content-addressed store, `int8_full` is verified to contain zero floating-point ops and zero Flex ops, and zero model weights or dataset files are committed to git.
4. **Given** a conversion or quantization failure (such as an unsupported ONNX/TFLite operator or subprocess crash), **When** the failure occurs, **Then** the pipeline emits a structured actionable error conforming to `core-facade` containing stage name, offending operator name (when known), bounded log excerpt, and remediation guidance, with zero raw tracebacks and zero partial artifacts left in the store.

---

### User Story 2 - Per-Output Quantization Verification and Collapse Detection (Priority: P1)

As a developer, I rely on per-output quantization checks and an automated collapse detector that inspects every output tensor's quantization parameters (`dtype`, `scale`, `zero_point`) and counts the unique quantized values produced on deterministic inputs—completely replacing global cosine similarity across mixed outputs—so that silent quantization failures (such as all class scores collapsing to a single bin while box coordinates keep global cosine at `0.9991`) are caught immediately and flagged with the exact offending tensor name.

**Why this priority**: Spike evidence proved that global cosine similarity gives a misleading `0.9991` score even when INT8 YOLOv8n produces zero detections. Without per-output inspection and bin-collapse detection, catastrophic detection-head degradation passes sanity checks undetected.

**Independent Test**: Can be fully tested by running the quantization verifier and collapse detector against (a) a clean two-output quantized detection model with healthy bin utilization across both output tensors, and (b) a deliberately collapsed fixture (e.g., an output tensor whose quantized outputs fall into a single bin or whose class-score scale rounds all scores in `[0, 1]` to zero), confirming that clean outputs pass, the collapsed fixture fails/flags with the exact offending tensor name, and no global cosine similarity metric is computed across mixed detection outputs.

**Acceptance Scenarios**:

1. **Given** a quantized multi-output detection variant (`[1, 4, N]` boxes and `[1, 80, N]` class scores), **When** post-quantization verification runs, **Then** each output tensor independently records its `dtype`, `scale`, `zero_point`, unique quantized value count on deterministic inputs, and per-output FP32-vs-quantized comparison statistics—never a single global cosine similarity aggregated across mixed-scale output tensors.
2. **Given** a deliberately collapsed quantized output fixture (for example, all quantized values falling into a single bin `unique_count <= 1`, or a class-score tensor whose quantization scale rounds all `[0, 1]` scores to zero), **When** the collapse detector runs, **Then** it flags the collapsed output tensor, names the exact offending tensor, and fails the collapse check deterministically.
3. **Given** a quantized variant whose output tensors each utilize multiple quantized bins and satisfy quantization-parameter validity, **When** the collapse detector runs, **Then** all output tensors pass collapse detection and record their per-output quantization and distribution statistics in the stage manifest.

---

### User Story 3 - Shared Framework-Free Detection Postprocessing Verified by Golden Vectors (Priority: P1)

As a developer, I want a shared, deterministic, pure array-math (`numpy`-only, zero ML or vision framework dependencies) detection postprocess module that decodes split normalized boxes and class scores, applies confidence thresholding, runs non-maximum suppression (NMS), and rescales boxes back to original image coordinates—and is verified against `golden-vectors` contract fixtures—so that host evaluation and the future standalone Raspberry Pi package produce identical bounding boxes.

**Why this priority**: Replicating detection decoding identically between host evaluation and the Raspberry Pi runtime requires a single framework-free mathematical specification anchored by cross-component golden vectors.

**Independent Test**: Can be fully tested by executing the postprocess unit and `golden-vectors` contract test suite in an environment without PyTorch, Ultralytics, TensorFlow, or OpenCV imported by the postprocess module, confirming exact match against all golden detection postprocess fixtures within declared coordinate and score tolerances.

**Acceptance Scenarios**:

1. **Given** split detection outputs (`[1, 4, N]` normalized boxes and `[1, 80, N]` class scores), input/original image dimensions, confidence threshold, IoU threshold, and `max_detections`, **When** the shared postprocess module executes, **Then** it decodes candidate boxes, filters by confidence threshold, performs NMS, and rescales detections to original image pixel coordinates satisfying `x2 >= x1`, `y2 >= y1`, and `score` in `[0, 1]`.
2. **Given** the postprocess module's source and runtime imports, **When** inspected or executed in an isolated `core` environment, **Then** it uses pure array math (`numpy` only) and imports zero ML or computer-vision frameworks (no PyTorch, Ultralytics, TensorFlow, or OpenCV).
3. **Given** the detection postprocess fixtures in `contracts/golden-vectors/`, **When** contract tests run, **Then** 100% of golden detection postprocess vectors validate against the schema and pass within declared `coord_atol` and `score_atol` tolerances.

---

### User Story 4 - Evaluate YOLOv8n Variants on Seeded 500-Image COCO `val2017` Subset with Honest Variant Recommendation (Priority: P1)

As a developer, I run `edgeforge evaluate yolov8n_320 --run <run_id>` to measure `mAP@50` (COCO protocol) for `fp32`, `fp16`, and `int8_full` (alongside the source FP32 baseline for conversion-loss vs. quantization-loss separation) on a seeded 500-image subset of COCO `val2017`—clearly labeled as a subset in every output and backed by `data/README.md` and a COCO fetch script—and if `int8_full` accuracy remains poor despite the split head, the pipeline honestly reports it with quantization parameters and per-output statistics and marks `fp16` as the recommended detection variant without introducing QAT.

**Why this priority**: Credible, reproducible `mAP@50` evaluation on a documented disjoint COCO subset—paired with honest reporting if INT8 accuracy still degrades—establishes the true precision-vs-accuracy trade-off for YOLOv8n without masking failures or adding out-of-scope QAT.

**Independent Test**: Can be fully tested by (a) running `edgeforge evaluate yolov8n_320 --run <run_id>` (in human-readable and `--json` modes) against a COCO `val2017` 500-image seeded subset (or a tiny synthetic COCO-format fixture for fast CI), verifying `mAP@50` is recorded for `fp32`, `fp16`, and `int8_full` with explicit `"COCO val2017"` subset and sample-count labeling in every output, (b) verifying calibration (`train2017`, 200 images) and evaluation (`val2017`, 500 images) disjointness enforcement, (c) testing the poor-`int8_full` outcome path to confirm `int8_full` metrics + quant params + per-output stats are reported alongside `recommended_variant: "fp16"`, and (d) verifying `data/README.md` and the COCO fetch script work without committing datasets to git.

**Acceptance Scenarios**:

1. **Given** completed `fp32`, `fp16`, and `int8_full` YOLOv8n variants and a disjoint seeded 500-image COCO `val2017` evaluation dataset, **When** `edgeforge evaluate yolov8n_320 --run <run_id>` executes, **Then** `evaluation.json`, the persisted summary, and CLI output report `mAP@50` for `fp32`, `fp16`, and `int8_full` (plus source FP32 conversion loss and per-variant quantization loss), with every output visibly labeling the dataset (`COCO val2017`), subset status, sample count (`500`), and seed (`42`).
2. **Given** an evaluation run where `int8_full` `mAP@50` remains poor or an output tensor fails collapse verification, **When** the evaluation report and summary are produced, **Then** the system honestly preserves the measured `int8_full` `mAP@50`, per-output quantization parameters (`dtype`, `scale`, `zero_point`), unique quantized value counts, and per-output comparison statistics, and marks `fp16` as the recommended detection variant with a clear explanation (without using or suggesting QAT).
3. **Given** a developer preparing COCO datasets locally, **When** they follow `data/README.md` and run the COCO fetch script, **Then** 200 calibration images from `train2017` and a seeded 500-image subset from `val2017` are prepared locally in gitignored paths with disjointness verified prior to calibration and evaluation.

---

### User Story 5 - Static MCU Target Profiling and Recorded Fit Verdicts for YOLOv8n (Priority: P2)

As a developer, I run static MCU profiling (`edgeforge profile yolov8n_320 --run <run_id>`) against the existing MCU target profiles (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`) so that YOLOv8n's static Flash, segregated tensor arena estimates, operator compatibility, and per-target fit verdicts are recorded accurately—confirming that small Cortex-M targets correctly reject a model too large for MCU execution.

**Why this priority**: Demonstrating that the static MCU profiler honestly rejects oversized detection models on constrained Cortex-M targets validates the profiler's protective value alongside its Raspberry Pi demo role.

**Independent Test**: Can be fully tested by running `edgeforge profile yolov8n_320 --run <run_id>` (in the `core` environment without TensorFlow installed) across all four existing MCU targets, verifying schema-valid `profile.json` outputs with `"estimate"`-labeled segregated Flash/arena fields and explicit `DOES_NOT_FIT` rejection verdicts with resource-overflow reasons on small Cortex-M targets.

**Acceptance Scenarios**:

1. **Given** converted and quantized YOLOv8n variants (`fp32`, `fp16`, `int8_full`), **When** `edgeforge profile yolov8n_320 --run <run_id>` runs in the TensorFlow-free `core` environment, **Then** `profile.json` records `"estimate"`-labeled Flash footprint and segregated tensor arena estimates (theoretical lower bound and planned estimate), TFLM operator compatibility, and per-target verdicts for all existing MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`).
2. **Given** YOLOv8n's memory footprint exceeding constrained Cortex-M SRAM/Flash limits, **When** target fit verdicts are evaluated, **Then** small MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, and any target whose usable SRAM or Flash is exceeded) record explicit rejection verdicts (`DOES_NOT_FIT`) detailing the exceeded resource constraints, and all reports state that verdicts are static-analysis-only estimates.

---

### Edge Cases

- **Legacy single-output `[1, 84, N]` head or collapsed quantized output tensor**: If a model or fixture outputs mixed scales in one tensor or quantizes all values of an output tensor into a single bin (e.g., all class scores rounded to zero), the collapse detector MUST flag collapse naming the exact offending output tensor rather than passing on a misleading global cosine score.
- **Offline conversion without GitHub connectivity**: Running ONNX-to-SavedModel conversion in an air-gapped or sandboxed environment MUST NOT attempt any external download from GitHub; any required translation test input MUST be provided locally.
- **Poor `int8_full` `mAP@50` despite split detection head**: If `int8_full` still degrades substantially on `mAP@50` even with separate `[1, 4, N]` and `[1, 80, N]` outputs, the pipeline MUST report the actual measured `mAP@50`, per-output quantization parameters, and per-output distribution/collapse statistics as the outcome and recommend `fp16`, without introducing QAT.
- **Calibration and evaluation dataset overlap**: Even if COCO `train2017` and `val2017` directories are customized or aliased, any shared image content hash or image identifier between calibration (200 images) and evaluation (500 images) MUST trigger fail-fast rejection prior to calibration or evaluation with zero partial artifacts.
- **Zero detections surviving confidence threshold**: When an image or test fixture yields zero detections above `conf_threshold`, the shared postprocess module MUST return an empty detection list cleanly and `mAP@50` evaluation MUST complete without division-by-zero or empty-array crashes.
- **Aspect-ratio / letterbox coordinate rescaling & clamping**: Rescaling decoded boxes back to original image coordinates (including non-square images and letterbox padding) MUST undo scaling/padding accurately and clamp boxes within `[0, orig_width]` by `[0, orig_height]` with `x2 >= x1` and `y2 >= y1`.
- **Converter operator failure or subprocess crash**: If ONNX export, ONNX-to-SavedModel translation, or TFLite conversion fails on an unsupported op or invalid shape, the failing stage MUST return a structured `core-facade` error naming the stage, offending op (when extractable), bounded log excerpt, and remediation steps, leaving zero partial artifacts.
- **Missing local weights or COCO dataset**: If YOLOv8n weights or COCO `train2017`/`val2017` files are missing locally, the command MUST fail fast with an actionable error pointing to `data/README.md` and the fetch script, never fabricating synthetic images or committing weights/datasets.
- **All MCU targets rejecting YOLOv8n (`DOES_NOT_FIT`)**: Rejection across small or all MCU targets MUST be recorded cleanly as valid `DOES_NOT_FIT` verdicts in `profile.json` and summaries rather than treated as a profiler crash.
- **Additive contract backward compatibility**: Extending `golden-vectors`, `zoo-manifest`, and `run-record` for multi-output detection models MUST remain strictly additive so all existing single-output classification manifests (`mobilenetv2_035_96`), run records, and golden vectors continue validating without changes.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (YOLOv8n Zoo Manifest & Licensing Hygiene)**: System MUST define a curated YOLOv8n zoo manifest (`yolov8n_320`) targeting `320x320` primary input (`task: detection`, `metrics: ["mAP@50"]`, `default_modes: ["fp32", "fp16", "int8_full"]`), recording Ultralytics `AGPL-3.0` as the source license, setting `committed_to_repo: false` so weights are never committed to git, and recording the converting ONNX opset (baseline opset `12` from spike, updated if a different opset is required for clean conversion).
- **FR-002 (Quantization-Safe Split Detection Head)**: The YOLOv8n export wrapper MUST exclude in-graph NMS and emit two distinct output tensors—normalized bounding boxes `[1, 4, N]` (normalized by input width/height to `[0, 1]`) and sigmoid class probabilities/scores `[1, 80, N]` (in `[0, 1]`)—so that full-integer quantization assigns independent quantization scales and zero-points to box coordinates and class scores.
- **FR-003 (Offline-Safe Graph Translation & Direct TFLite Quantization)**: ONNX-to-SavedModel translation MUST execute programmatically offline with any external GitHub test-data download stubbed to local data, strictly scoped to ONNX-to-SavedModel conversion. TFLite generation and quantization (`fp32`, `fp16`, `int8_full`) MUST run directly via the TFLite converter, with the converting opset recorded in run provenance.
- **FR-004 (Shared Pure-NumPy Detection Postprocess Module)**: System MUST provide a shared, framework-independent (`numpy`-only, zero PyTorch, Ultralytics, TensorFlow, or OpenCV dependencies) detection postprocess module that decodes split `[1, 4, N]` normalized boxes and `[1, 80, N]` class scores, applies confidence thresholding, runs non-maximum suppression (NMS), and rescales surviving boxes back to original image coordinates, structured so the standalone Raspberry Pi package can reimplement it identically.
- **FR-005 (Golden Detection Postprocess Contract Vectors)**: The detection postprocess module MUST be covered by deterministic fixtures under `contracts/golden-vectors/` validating box decoding, confidence thresholding, NMS, and original-image coordinate rescaling within explicit `coord_atol` and `score_atol` tolerances.
- **FR-006 (Disjoint COCO Calibration & Evaluation Datasets + Fetch Tooling)**: System MUST support `200` calibration images from COCO `train2017` and a seeded `500`-image evaluation subset from COCO `val2017`, enforcing strict sample disjointness (by content hash and sample/image ID) prior to quantization and evaluation. System MUST provide a reproducible COCO dataset fetch/preparation script and document setup in `data/README.md`; datasets MUST NEVER be committed to git.
- **FR-007 (Per-Output Quantization Collapse Detector)**: For every output tensor of a quantized model variant, the verifier MUST inspect its quantization parameters (`dtype`, `scale`, `zero_point`) and count the unique quantized integer values observed on deterministic inputs, flagging any collapsed output tensor (such as all values falling into a single bin or all class scores rounding to zero) with the exact offending tensor name. A negative test using a deliberately collapsed fixture MUST detect and fail/flag the collapsed tensor by name.
- **FR-008 (Per-Output Comparison Replacing Global Cosine)**: System MUST compute and record per-output comparison statistics independently for each output tensor between FP32 and quantized variants, and MUST NEVER rely on a single global cosine similarity score aggregated across mixed detection output tensors.
- **FR-009 (Seeded 500-Image COCO `val2017` `mAP@50` Evaluation & Subset Labeling)**: System MUST evaluate `fp32`, `fp16`, and `int8_full` variants (plus source FP32 baseline for conversion-loss vs. quantization-loss separation) on CPU for TFLite using COCO `mAP@50` (`pycocotools`) over the seeded 500-image `COCO val2017` subset, and MUST explicitly label the dataset name (`COCO val2017`), subset nature, sample count (`500`), and RNG seed in every JSON output, persisted summary, and CLI display.
- **FR-010 (Honest Poor-INT8 Outcome Reporting & Recommended Variant)**: If `int8_full` `mAP@50` remains poor or an output tensor fails collapse detection, system MUST report the measured `int8_full` accuracy as an explicit outcome alongside per-output quantization parameters, unique quantized bin counts, and per-output comparison statistics, and MUST mark `fp16` as the recommended detection variant. QAT MUST NOT be implemented or triggered.
- **FR-011 (Structured Actionable Converter Errors)**: Conversion and quantization failures MUST emit structured errors conforming to `core-facade` (`stage`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`) without exposing raw tracebacks and leaving zero partial artifacts in the artifact store.
- **FR-012 (Static MCU Target Profiling & Recorded Verdicts)**: System MUST statically profile YOLOv8n variants (via direct FlatBuffers parsing without importing TensorFlow) against all existing MCU target profiles (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`), recording `"estimate"`-labeled segregated Flash and tensor arena estimates, operator compatibility, and per-target fit verdicts (recording explicit `DOES_NOT_FIT` rejections for targets whose Flash or SRAM budget is exceeded).
- **FR-013 (Reproducibility, Provenance & Standalone CLI Execution)**: All YOLOv8n convert, quantize, evaluate, and profile operations MUST execute end-to-end through the standalone `edgeforge` CLI and `core-facade` with no running API or web server, writing atomic content-addressed artifacts and schema-valid provenance records (capturing input/output SHA-256 digests, recorded opset, tool versions, seed, git commit metadata, and per-stage timings).
- **FR-014 (Contract-First Additive Governance)**: System MUST consume `zoo-manifest`, `run-record`, `golden-vectors`, and `core-facade`, and MUST commit required contract updates at the repository root FIRST before core implementation: updating `golden-vectors` for split-head detection postprocess vectors, and extending `zoo-manifest` and `run-record` strictly additively and backward-compatibly for multi-output tensor descriptors, per-output quantization/collapse diagnostics, and recommended detection variant metadata.
- **FR-015 (Explicit Scope Boundaries)**: Quantization-Aware Training (QAT), `640x640` evaluation, `mAP@50-95`, `edgeforge_api` endpoints, `web` UI integration, and the `edgeforge_edge` Raspberry Pi package implementation are explicitly out of scope.

### Key Entities

- **Split Detection Model Artifact**: A converted/quantized YOLOv8n `320x320` model artifact without in-graph NMS that exposes two distinct output tensors (`[1, 4, N]` normalized boxes and `[1, 80, N]` class scores) alongside recorded converting opset and license metadata (`AGPL-3.0`).
- **Per-Output Quantization & Collapse Report**: Per-tensor inspection record capturing output tensor name, shape, dtype, quantization `scale` and `zero_point`, unique quantized bin count on deterministic inputs, per-output FP32 comparison metrics, and `collapsed` boolean with diagnostic reason.
- **Detection Postprocess Vector**: Deterministic `golden-vectors` contract fixture defining split raw output arrays (`[1, 4, N]` boxes and `[1, 80, N]` scores), image geometry, thresholds, and expected post-NMS rescaled bounding boxes (`xyxy`, `class_id`, `score`) with tolerances.
- **Detection Evaluation Report (`evaluation.json`)**: Schema-validated evaluation artifact recording `mAP@50` across `fp32`, `fp16`, and `int8_full`, separated conversion vs. quantization loss, explicit `COCO val2017` 500-image subset provenance, per-output quantization and collapse statistics, and `recommended_variant` (`fp16` when `int8_full` accuracy remains poor).
- **MCU Target Fit Verdict Record**: Static-analysis-only profile record per existing MCU target (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`) recording `"estimate"`-labeled Flash/arena bounds, TFLM op compatibility, and pass/reject (`DOES_NOT_FIT`) verdicts.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of golden detection postprocess test vectors pass within their declared coordinate and confidence score tolerances using the framework-independent postprocess module.
- **SC-002**: End-to-end conversion and quantization for the `320x320` split-head detection model completes offline (zero external network calls during conversion) and produces validated `fp32`, `fp16`, and `int8_full` variants with two independent output tensors (`[1, 4, N]` normalized boxes and `[1, 80, N]` class scores), zero float or Flex operators on `int8_full`, and the converting opset recorded in run provenance.
- **SC-003**: Validated `mAP@50` evaluation metrics exist for all three variants (`fp32`, `fp16`, and `int8_full`), and 100% of JSON reports, persisted summaries, and CLI outputs explicitly label the dataset name (`COCO val2017`), subset status, evaluated sample count (`500`), and deterministic seed.
- **SC-004**: On a deliberately collapsed quantized output fixture (e.g., all quantized values falling into a single bin), the collapse detector flags collapse on 100% of test executions and names the exact offending output tensor; 0% of detection head verifications rely on a single global cosine similarity metric across mixed outputs.
- **SC-005**: When `int8_full` detection accuracy remains poor or triggers collapse detection, 100% of evaluation reports honestly retain the measured `int8_full` `mAP@50`, per-output quantization parameters, and per-output bin/comparison statistics while marking `fp16` as the recommended detection variant.
- **SC-006**: Static MCU profiling records `"estimate"`-labeled Flash, tensor arena, and fit verdicts for 100% of existing MCU target profiles, with undersized Cortex-M targets recording explicit `DOES_NOT_FIT` rejection verdicts.
- **SC-007**: 100% of contract schema validations (producer and consumer tests for updated `golden-vectors`, `zoo-manifest`, `run-record`, and `core-facade`) pass with zero breaking regressions on existing classification models, 0 model weights or dataset files are committed to git, and the `AGPL-3.0` license is explicitly recorded in the model manifest.

## Assumptions

- **Model Identifier & Anchor Count**: The curated YOLOv8n manifest uses model ID `yolov8n_320` (consistent with `mobilenetv2_035_96` `<arch>_<resolution>` naming) with `320x320` input (`[1, 320, 320, 3]` NHWC / `[1, 3, 320, 320]` NCHW), producing `N = 2100` anchor predictions (`40x40 + 20x20 + 10x10` strides `8/16/32`) across `[1, 4, 2100]` normalized boxes and `[1, 80, 2100]` class scores.
- **Converting Opset**: The manifest starts with opset `12` established in the spike; if verification discovers a different opset is required for clean conversion, the manifest and run provenance record the exact opset that succeeds.
- **Disjoint COCO Splits**: Calibration uses `200` deterministically sampled images (`seed: 42`) from COCO `train2017`, and evaluation uses a deterministically sampled `500`-image subset (`seed: 42`) from COCO `val2017`. In addition to using separate official splits, sample disjointness is explicitly verified by image ID and content SHA-256 hash before calibration or evaluation runs.
- **Collapse Detection Thresholds**: An output tensor is flagged as collapsed if deterministic probe inputs produce `<= 1` unique quantized integer bin (`unique_count <= 1`), if quantization parameters are invalid (`scale <= 0` or non-finite, or `zero_point` outside dtype bounds), or if a `[0, 1]` class-score tensor has a scale large enough to round positive scores below detection range to zero (for example `scale >= 0.5` on a `[0, 1]` probability/score tensor).
- **Recommended Variant Policy**: If `int8_full` triggers a collapse flag OR experiences severe `mAP@50` loss relative to `fp32` (default threshold: relative drop `> 10%` or absolute drop `> 5.0` percentage points, documented explicitly in the evaluation report), `recommended_variant` is set to `"fp16"` with an explicit rationale, while still reporting the measured `int8_full` `mAP@50` and diagnostics honestly without QAT.
- **Postprocess Threshold Defaults**: COCO `mAP@50` evaluation runs the pure-NumPy postprocessor with standard COCO AP evaluation thresholds (e.g., low confidence threshold `0.001`, NMS IoU threshold `0.65`–`0.70`, `max_detections: 300`), while golden/interactive inference vectors parameterize explicit thresholds (such as `conf_threshold: 0.25`, `iou_threshold: 0.45`) through the exact same function.
- **Existing MCU Targets**: Profiling evaluates all four targets currently defined under `zoo/mcu_targets/` (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`).
- **Contract-First Additive Updates**: Updates to `contracts/golden-vectors/`, `contracts/zoo-manifest/`, and `contracts/run-record/` land in a dedicated root commit prior to `packages/core` implementation, remaining strictly additive and backward-compatible within major schema version `1.x`.
