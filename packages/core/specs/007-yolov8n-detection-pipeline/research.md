# Research & Technical Decisions: `007-yolov8n-detection-pipeline`

**Feature**: `007-yolov8n-detection-pipeline` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

This document resolves every architectural, conversion, quantization, evaluation, and contract question for bringing YOLOv8n (`320x320`) through the `edgeforge_core` pipeline with a quantization-safe detection head.

---

## 1. Quantization-Safe Split Detection Head Wrapper (`Yolov8SplitHeadWrapper`)

- **Decision**: Wrap Ultralytics YOLOv8n's `DetectionModel` in a thin PyTorch `nn.Module` (`edgeforge_core.zoo.entrypoints:yolov8n_320`) accepting `[1, 3, 320, 320]` NCHW `float32` input (`[0, 1]` scaled), executing the no-NMS detection backbone/head (`Detect` producing `[1, 84, 2100]`), slicing `boxes_px = preds[:, :4, :]` and multiplying by a registered constant buffer `[1/320, 1/320, 1/320, 1/320]` to produce `boxes` (`[1, 4, 2100]`, normalized `cx, cy, w, h` in `~[0, 1]`), and slicing `scores = preds[:, 4:, :]` (`[1, 80, 2100]`, sigmoid class probabilities in `[0, 1]`), returning `(boxes, scores)`. Export to ONNX with static `[1, 3, 320, 320]` input and `output_names=["boxes", "scores"]`.
- **Rationale**: The spike established that standard no-NMS YOLOv8n export produces a single `[1, 84, N]` tensor mixing pixel-space coordinates (`0..656` at 640 / `0..320` at 320) with `[0, 1]` sigmoid class scores. Under per-tensor INT8 quantization, the combined tensor gets `scale ~ 2.57`, rounding every `[0, 1]` class probability to zero and producing zero detections. Splitting into normalized `[1, 4, N]` and `[1, 80, N]` outputs gives each tensor its own independent quantization scale and zero-point while using only standard `Slice` and `Mul` operators (zero custom/Flex ops, zero float leaks).
- **Alternatives considered**:
  - *Single `[1, 84, N]` output*: Rejected because spike proved per-tensor INT8 collapses all class scores to zero.
  - *Per-channel output activation quantization*: Rejected because TFLite INT8 only supports per-channel quantization on weights/biases, not activation output tensors.
  - *Quantization-Aware Training (QAT)*: Explicitly out of scope per feature requirements and Constitution Principle VIII.

---

## 2. ONNX Opset Selection & Provenance Recording

- **Decision**: Configure `export.opset: 12` in `zoo/models/yolov8n_320.yaml` (matching the spike baseline) and record the exact converting opset in `source_to_onnx/manifest.json`, `convert/manifest.json`, and `zoo/models/yolov8n_320.yaml`.
- **Rationale**: The spike verified that opset 12 converts YOLOv8n cleanly through `onnx2tf` and TFLite INT8 with zero floating-point ops and zero Flex ops. Recording the actual converting opset in run provenance ensures full auditability if a toolchain upgrade ever necessitates an opset adjustment.
- **Alternatives considered**:
  - *Opset 17 (used by MobileNetV2)*: Deferred unless opset 12 fails in the pinned toolchain; opset 12 is the spike-verified baseline.

---

## 3. Offline-Safe `onnx2tf` Python API Usage & Direct `tf.lite.TFLiteConverter`

- **Decision**: Inspection of `onnx2tf==1.26.3` in `.venvs/tf-convert` confirmed `onnx2tf.utils.common_functions.download_test_image_data()` attempts an HTTP GET from GitHub (`github.com/PINTO0309/onnx2tf/releases/...`) or Wasabi S3 whenever `calibration_image_sample_data_20x128x128x3_float32.npy` is absent from `os.getcwd()`. In both `tf_convert_worker.py` and `tf_quantize_worker.py`:
  1. Monkeypatch `onnx2tf.utils.common_functions.download_test_image_data` (and its imported reference on `onnx2tf.onnx2tf` if present) to return a deterministic local `(20, 128, 128, 3)` `float32` NumPy array seeded by `req.seed`, AND write the same array to `work_dir / "calibration_image_sample_data_20x128x128x3_float32.npy"` as defense-in-depth.
  2. Invoke `onnx2tf.convert(..., output_signaturedefs=True, copy_onnx_input_output_names_to_tflite=True, output_h5=False, output_keras_v3=False, output_integer_quantized_tflite=False, output_dynamic_range_quantized_tflite=False, non_verbose=True)` strictly for **ONNX → SavedModel** translation.
  3. Generate `fp32`, `fp16`, and `int8_full` `.tflite` models directly via `tf.lite.TFLiteConverter.from_saved_model(str(work_dir))` (setting `converter.optimizations`, `target_spec`, `representative_dataset`, `inference_input_type`, and `inference_output_type`).
- **Rationale**: Guarantees 100% offline execution without network crashes, prevents `onnx2tf`'s built-in quantizer from overriding EdgeForge's representative calibration dataset or I/O types, and preserves exact control over `TFLITE_BUILTINS_INT8` quantization.
- **Alternatives considered**:
  - *`onnx2tf` CLI subprocess*: Rejected because CLI unconditionally triggers GitHub downloads and mixes graph translation with quantization.
  - *Relying solely on `.npy` in `cwd`*: Kept as defense-in-depth, paired with explicit Python-level stubbing so `download_test_image_data()` can never execute a network request even if `onnx2tf` changes its working directory internally.

---

## 4. Multi-Output Tensor Matching & Layout Normalization Across ONNX / TFLite

- **Decision**: Extend `StageWorkerRequest`, `QuantizeWorkerRequest`, `TorchEvalWorkerRequest`, and `litert_eval_worker.py` to handle multiple named output tensors (`boxes`, `scores`), persisting multi-output arrays in `.npz` archives (while retaining `.npy` backward compatibility for single-output classification models). Match TFLite output tensors to manifest `output.tensors` deterministically by tensor name first, then by non-batch feature dimension (`4` for `boxes_norm` vs. `num_classes` for `class_scores`), normalizing `[B, N, C] -> [B, C, N]` if `onnx2tf` transposes 3D output dimensions.
- **Rationale**: SavedModel/TFLite conversion can reorder output tensor indices or transpose 3D axes (`[1, 4, 2100]` vs `[1, 2100, 4]`). Explicit name/shape matching and layout normalization prevent silent box/score swapping during parity checks, collapse detection, and COCO evaluation.
- **Alternatives considered**:
  - *Positional indexing `[0], [1]` only*: Rejected because TensorFlow SavedModel signatures can sort outputs lexicographically or alter order across opsets.

---

## 5. Per-Output Collapse Detector & Per-Output Comparison (Replacing Global Cosine)

- **Decision**: Implement `edgeforge_core/quantize_collapse.py` in the TensorFlow-free `core` environment. For every output tensor of a quantized variant:
  1. Inspect quantization parameters (`dtype`, `scale`, `zero_point`) from FlatBuffer/interpreter metadata.
  2. Count unique quantized integer values (`len(np.unique(raw_q_output))`) observed across deterministic probe inputs.
  3. Compute per-output FP32-vs-dequantized comparison statistics (`max_abs_diff`, `mean_abs_diff`, `rmse`, per-tensor `pearson_r`, `all_finite`).
  4. Flag collapse naming the exact offending `tensor_name` when any of the following holds:
     - `unique_quantized_values < min_unique_bins` (default `min_unique_bins = 2`, catching all-zeros / single-bin collapse where `unique_count <= 1`), OR
     - quantization parameters are invalid (`scale <= 0`, non-finite scale, or `zero_point` outside dtype bounds), OR
     - a `[0, 1]` `class_scores` tensor has `scale >= 0.5` (insufficient resolution to distinguish confidence scores in `[0, 1]`).
  5. For multi-output detection models, omit global mixed-tensor cosine (`correlation_sanity: null` on the variant summary) and record `output_tensors[]` + `collapse_detected` instead.
- **Rationale**: Spike testing showed global cosine similarity was `0.9991` on a broken INT8 YOLOv8n because box coordinates dominated the vector norm. Per-output bin counting and parameter inspection catch collapsed tensors directly and identify the failing tensor by name.
- **Alternatives considered**:
  - *Global cosine or global Pearson correlation across flattened concatenated outputs*: Explicitly forbidden by spec and spike facts.

---

## 6. Shared Pure-NumPy Detection Postprocess & Letterbox Inversion

- **Decision**: Create `edgeforge_core/detect_postprocess.py` importing **only** Python stdlib (`math`, `dataclasses`, `typing`) and `numpy` (zero `torch`, `ultralytics`, `tensorflow`, `cv2`, `PIL`, or `pydantic` runtime imports, enforced by import-boundary unit tests). Implement:
  - `decode_split_outputs(boxes_norm, class_scores, ...)`: validates `[B, 4, N]` and `[B, C, N]` shapes, converts normalized `(cx, cy, w, h)` to normalized `(x1, y1, x2, y2)` in input space, filters candidate detections above `conf_threshold` (supporting both best-class-per-anchor for inference and multi-label class candidates above `conf_threshold` for COCO AP evaluation).
  - Class-aware greedy NMS using vectorized NumPy IoU and deterministic descending-score (tie-broken by anchor/class index) selection up to `max_detections`.
  - Coordinate rescaling inverting the exact `preprocess._resize_letterbox_np` geometry (`ratio = min(in_w / orig_w, in_h / orig_h)`, `new_w = max(1, int(round(orig_w * ratio)))`, `new_h = max(1, int(round(orig_h * ratio)))`, `pad_left = (in_w - new_w) // 2`, `pad_top = (in_h - new_h) // 2`), plus `bilinear` and `none` resize modes, clamping coordinates to `[0, orig_w]` × `[0, orig_h]` with `x2 >= x1`, `y2 >= y1`.
- **Rationale**: Keeping postprocessing pure NumPy with zero framework dependencies lets `edgeforge_edge` (Raspberry Pi 5) reimplement the exact algorithm line-for-line and verify parity against shared `contracts/golden-vectors/`.
- **Alternatives considered**:
  - *Using `torchvision.ops.nms` or `ultralytics` postprocess*: Rejected because `torchvision`/`ultralytics` are forbidden in `core` (Core Principle II) and unavailable on lightweight Raspberry Pi `edgeforge_edge`.

---

## 7. COCO 2017 Dataset Layout, Fetch Script, Disjointness & `pycocotools` `mAP@50` Evaluation

- **Decision**:
  - Create `data/scripts/fetch_coco2017_subsets.py` to download COCO 2017 annotations (`annotations_trainval2017.zip`) and fetch deterministically seeded subsets (`200` images from `train2017` for calibration + `500` images from `val2017` for evaluation, `seed=42`) into a local gitignored directory (`data/local/coco2017_subset` or `/var/lib/edgeforge/datasets/coco2017_subset`), emitting `dataset_meta.json`, `train/samples.json`, `val/samples.json`, and `val/instances_val2017_subset500.json` (filtered strictly to the 500 sampled `image_id`s). Document usage and licensing/hygiene rules in `data/README.md`.
  - Create `edgeforge_core/detect_dataset.py` to enumerate COCO subsets (plus synthetic COCO-format fixtures for CI), enforce strict calibration-vs-evaluation disjointness (reusing `calibration._verify_disjoint_sets` over content SHA-256 hashes, paths, and sample/image IDs), preserve per-image `orig_width`, `orig_height`, and `image_id`, and emit `DatasetProvenance` with `is_subset: true` and `subset_label: "Seeded 500-image subset of COCO val2017 (seed=42)"`.
  - Create `edgeforge_core/detect_metrics.py` using `pycocotools.coco.COCO` and `pycocotools.cocoeval.COCOeval` to compute `mAP@50` (`coco_eval.stats[1] * 100.0`, reported in `[0.0, 100.0]`), mapping YOLO 0..79 class indices through the canonical 80-entry `COCO80_TO_COCO91_CATEGORY_ID` table and returning `0.0` cleanly when zero detections survive.
- **Rationale**: `pycocotools` is the canonical COCO evaluation reference (`mAP@50` = IoU=0.50 AP across all areas/maxDets=100). Filtering `instances_val2017_subset500.json` to the 500 sampled images ensures `COCOeval` evaluates strictly on the 500-image subset rather than penalizing unevaluated images.
- **Alternatives considered**:
  - *Custom AP implementation*: Rejected because requirements specify `mAP@50` via `pycocotools`.
  - *Downloading full 18 GB `train2017.zip` + `val2017.zip` unconditionally*: Fetching individual selected `coco_url` images from the official COCO annotation JSON (with optional `--local-coco-dir` override when full archives are already local) reduces bandwidth from ~19 GB to ~100 MB while keeping exact official COCO images and deterministic seeding.

---

## 8. Toolchain Lock & Package Dependencies (`ultralytics`, `pycocotools`)

- **Decision**:
  - Pin `ultralytics` (`8.3.50` or compatible 8.3.x verified with `torch==2.4.1`, `numpy==1.26.4`) in `packages/core/toolchain.lock` under `torch-export` ONLY, keeping `ultralytics` completely isolated from `core` (Core Principle II).
  - Add `pycocotools>=2.0.7,<3` to `packages/core/pyproject.toml` dependencies (and `[tool.mypy.overrides]` for `pycocotools.*`) and pin its exact version in `packages/core/toolchain.lock` under `core`.
  - Update `packages/core/scripts/setup_venvs.sh` `verify_env_imports` for `torch-export` to verify `ultralytics` importability.
- **Rationale**: Maintains strict environment isolation between heavy frameworks (`torch-export`, `tf-convert`) and the lightweight `core` CLI/evaluation runtime.
- **Alternatives considered**:
  - *Installing `ultralytics` in `core`*: Explicitly forbidden by Core Principle II.

---

## 9. Honest Poor-INT8 Outcome & Recommended Variant Policy

- **Decision**: In `stages/evaluate.py` for `task == "detection"`, record `mAP@50` for `fp32`, `fp16`, and `int8_full` (alongside source FP32 baseline for conversion-vs-quantization loss separation) plus per-output quantization parameters, unique quantized bin counts, and per-output comparison statistics. Set `recommended_variant` automatically:
  - If `int8_full` exhibits any collapsed output tensor (`collapse_detected == True`) OR its `mAP@50` relative drop vs. TFLite `fp32` exceeds `10.0%` OR absolute drop exceeds `5.0` percentage points (when `fp32` baseline > `0`), set `recommended_variant = "fp16"` with an explicit `recommended_variant_reason` citing the measured `int8_full` `mAP@50`, drop, and per-output collapse/quantization diagnostics.
  - Otherwise, set `recommended_variant = "int8_full"` with a reason citing acceptable `mAP@50` retention and full-integer quantization.
  - Never implement or trigger QAT.
- **Rationale**: Satisfies both honest outcome reporting and the requirement to mark `fp16` as the recommended detection variant whenever `int8_full` accuracy remains poor.
- **Alternatives considered**:
  - *Hardcoding `recommended_variant = "fp16"` unconditionally*: Rejected because a data-driven threshold transparently explains *why* `fp16` is recommended based on measured `int8_full` outcomes while staying accurate if a fixture or model retains INT8 accuracy.

---

## 10. Contract-First Additive Governance

- **Decision**: Land a dedicated repository-root `contracts/` commit FIRST before `packages/core` code changes:
  1. `contracts/golden-vectors/` (`1.0.0 -> 1.1.0`): add `schemas/yolo-postprocess-vector.schema.json` plus valid/invalid fixtures for `[1, 4, N]` + `[1, 80, N]` split-head decoding, NMS, and coordinate rescaling.
  2. `contracts/zoo-manifest/` (`1.3.0 -> 1.4.0`): add `"yolo_split_norm"` to `output.kind`, optional `output.tensors[]`, optional `output.postprocess`, and optional `quantization.min_unique_bins` (all optional; `required` arrays unchanged).
  3. `contracts/run-record/` (`1.4.0 -> 1.5.0`): add optional `output_tensors[]` and `collapse_detected` to `manifest.schema.json` (at top level so `core-facade/cli-quantize.schema.json`'s inline `quantized_variant_summary` remains 100% untouched); add optional `dataset_provenance.{is_subset,subset_label}`, top-level `recommended_variant`/`recommended_variant_reason`, and per-variant `output_tensors[]`/`collapse_detected` to `evaluation.schema.json` (automatically inherited via `$ref` by `core-facade/cli-evaluate.schema.json`).
  4. `contracts/core-facade/` (`1.5.0`): consumed unchanged.
- **Rationale**: Complies strictly with Root Constitution Principle I and keeps 100% backward compatibility with all existing classification fixtures and contracts.
- **Alternatives considered**:
  - *Bumping major schema versions to `2.0.0`*: Rejected because every addition is optional/additive and existing classification consumers remain unchanged.

---

## 11. Static MCU Profiling & Expected Rejections

- **Decision**: Configure `export.mcu_targets: [cortex_m4_64k, cortex_m33_256k, cortex_m7_512k, at32f435zmt7]` in `zoo/models/yolov8n_320.yaml` and execute the existing TensorFlow-free `edgeforge profile` stage (`stages/profile.py`, `arena_estimator.py`, `ops_compat.py`, `verdict.py`) on `yolov8n_320` variants (`fp32`, `fp16`, `int8_full`).
- **Rationale**: Reuses the existing FlatBuffers static profiler without TensorFlow, emitting `"estimate"`-labeled segregated Flash/arena footprints, operator compatibility, and explicit `DOES_NOT_FIT` rejection verdicts on Cortex-M targets exceeded by YOLOv8n (~3 MB INT8 Flash / peak arena).
- **Alternatives considered**:
  - *Adding custom MCU targets for YOLOv8n*: Out of scope; requirement explicitly specifies profiling against existing MCU targets.
