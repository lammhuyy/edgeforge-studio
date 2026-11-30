# Data Model: `007-yolov8n-detection-pipeline`

**Feature**: `007-yolov8n-detection-pipeline` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

---

## 1. Zoo Manifest Detection Extensions (`manifest.py` / `zoo-manifest` v1.4.0)

### `OutputTensorSpec` (additive optional list item in `OutputSpec.tensors`)
| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `name` | `str` | `min_length=1` | Logical output name (e.g., `"boxes"`, `"scores"`). |
| `role` | `Literal["boxes_norm", "class_scores", "logits", "probabilities"]` | required | Semantic role used for multi-output matching and collapse rules. |
| `shape` | `list[int]` | `min_length=2`, items `>= 1` | Canonical tensor shape (e.g., `[1, 4, 2100]`, `[1, 80, 2100]`). |
| `value_range` | `list[float] \| None` | optional length `2` (`min <= max`) | Expected numeric range (e.g., `[0.0, 1.0]`). |

### `DetectionPostprocessSpec` (additive optional field `OutputSpec.postprocess`)
| Field | Type | Default / Constraints | Description |
|-------|------|-----------------------|-------------|
| `box_format` | `Literal["cxcywh_norm", "xyxy_norm"]` | `"cxcywh_norm"` | Box coordinate encoding emitted by the `boxes_norm` tensor. |
| `conf_threshold` | `float` | `0.25` (`0.0 <= x <= 1.0`) | Default interactive confidence threshold. |
| `eval_conf_threshold` | `float` | `0.001` (`0.0 <= x <= 1.0`) | Confidence threshold used during COCO `mAP@50` evaluation. |
| `iou_threshold` | `float` | `0.45` (`0.0 <= x <= 1.0`) | NMS IoU suppression threshold. |
| `eval_iou_threshold` | `float` | `0.65` (`0.0 <= x <= 1.0`) | NMS IoU threshold used during COCO `mAP@50` evaluation. |
| `max_detections` | `int` | `300` (`>= 1`) | Maximum surviving detections per image. |

### `QuantizationSpec` Additive Field
| Field | Type | Default / Constraints | Description |
|-------|------|-----------------------|-------------|
| `min_unique_bins` | `int` | `2` (`>= 2`) | Minimum distinct quantized values required on probe inputs to pass collapse detection. |

**Validation Rules**:
- Existing classification manifests omit `tensors`, `postprocess`, and `min_unique_bins`, remaining 100% valid.
- When `output.kind == "yolo_split_norm"`, `output.tensors` must define both `"boxes_norm"` and `"class_scores"` roles, and `metrics` must include `"mAP@50"`.

---

## 2. Per-Output Quantization & Collapse Report (`quantize_collapse.py` / `provenance.py` / `run-record` v1.5.0)

### `OutputTensorQuantizationReport`
| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `tensor_name` | `str` | `min_length=1` | TFLite output tensor name (or role-matched identifier). |
| `role` | `str \| None` | optional (`"boxes_norm"`, `"class_scores"`, etc.) | Logical output role from manifest when known. |
| `shape` | `list[int]` | items `>= 1` | Tensor shape observed in TFLite model. |
| `dtype` | `Literal["float32", "float16", "int8", "uint8"]` | required | Output tensor data type. |
| `scale` | `float \| None` | finite `> 0` when quantized | Affine scale factor (`null` for float outputs). |
| `zero_point` | `int \| None` | within `[-128, 127]` (`int8`) or `[0, 255]` (`uint8`) | Affine zero-point (`null` for float outputs). |
| `quant_params_valid` | `bool` | required | True iff non-float outputs have valid finite `scale > 0` and in-bounds `zero_point`. |
| `unique_quantized_values` | `int \| None` | `>= 0` (non-null for integer outputs) | Count of distinct integer bin values observed on deterministic probe inputs. |
| `min_unique_bins_required` | `int` | `>= 1` (default `2`) | Collapse threshold applied to integer tensors. |
| `collapsed` | `bool` | required | `True` if tensor collapsed (single bin, invalid quant params, or `[0, 1]` score scale `>= 0.5`). |
| `collapse_reason` | `str \| None` | non-empty when `collapsed == True` | Actionable diagnostic naming tensor and cause of collapse. |
| `max_abs_diff` | `float \| None` | `>= 0`, finite | Per-output max `|fp32 - variant|` across probe samples. |
| `mean_abs_diff` | `float \| None` | `>= 0`, finite | Per-output mean `|fp32 - variant|` across probe samples. |
| `rmse` | `float \| None` | `>= 0`, finite | Per-output root-mean-square error vs. FP32. |
| `pearson_r` | `float \| None` | `[-1.0, 1.0]` when non-degenerate | Per-output Pearson correlation (`null` if constant/degenerate). |
| `all_finite` | `bool` | required | `True` iff all dequantized probe values are finite. |

**Validation Invariants**:
- Whenever `collapsed is True`, `collapse_reason` MUST be a non-empty string mentioning `tensor_name`.
- Global cosine similarity across mixed outputs MUST NEVER be emitted; multi-output variants set `correlation_sanity = null` and populate `output_tensors[]` + `collapse_detected`.

---

## 3. Shared Pure-NumPy Postprocess Entities (`detect_postprocess.py` & `golden-vectors` v1.1.0)

### `DecodedDetection` (frozen dataclass, pure stdlib + NumPy module)
| Field | Type | Constraints | Description |
|-------|------|-------------|-------------|
| `xyxy` | `tuple[float, float, float, float]` | `0 <= x1 <= x2 <= orig_w`, `0 <= y1 <= y2 <= orig_h` | Rescaled bounding box in original image pixels. |
| `class_id` | `int` | `>= 0` | Zero-based class index (`0..79` for COCO). |
| `score` | `float` | `0.0 <= score <= 1.0` | Confidence probability score. |

### `GoldenYoloPostprocessVector` (`yolo-postprocess-vector.schema.json`)
| Field | Type | Description |
|-------|------|-------------|
| `schema_version` | `str` | Semver (`"1.1.0"`). |
| `vector_id` | `str` | Safe identifier (`yolo-postprocess-vector--*`). |
| `description` | `str` | Scenario description (e.g., letterbox + NMS suppression). |
| `boxes_norm` | `dict` | `{shape: [1, 4, N], layout: "cxcywh_norm", data: ...}`. |
| `class_scores` | `dict` | `{shape: [1, C, N], layout: "class_probs", data: ...}`. |
| `params` | `dict` | `{conf_threshold, iou_threshold, max_detections, input_width, input_height, orig_width, orig_height, resize_mode}`. |
| `expected_boxes` | `list[dict]` | Ordered list of `{xyxy: [x1, y1, x2, y2], class_id, score}` with `x2 >= x1`, `y2 >= y1`. |
| `tolerance` | `dict` | `{coord_atol >= 0, score_atol >= 0}`. |

---

## 4. COCO 2017 Detection Dataset & Evaluation Entities (`detect_dataset.py`, `detect_metrics.py`, `evaluation.schema.json` v1.5.0)

### `CocoEvalSample`
| Field | Type | Description |
|-------|------|-------------|
| `sample_id` | `str` | Canonical image identifier (e.g., `"000000000139"`). |
| `image_id` | `int` | Official COCO integer `image_id`. |
| `path` | `str` | Contained local path inside split directory. |
| `content_sha256` | `str` | SHA-256 digest of the image file (used for disjointness). |
| `orig_width` | `int` | Original image width in pixels (`>= 1`). |
| `orig_height` | `int` | Original image height in pixels (`>= 1`). |

### `DatasetProvenance` (Additive `run-record` v1.5.0 Fields)
| Field | Type | Description |
|-------|------|-------------|
| `is_subset` | `bool` (optional) | `True` when evaluated on a sampled subset (e.g., 500 of 5,000 `val2017`). |
| `subset_label` | `str \| None` (optional) | Required non-empty label when `is_subset == True` (e.g., `"Seeded 500-image subset of COCO val2017 (seed=42)"`). |

### `EvaluationReport` & `VariantEvaluationRecord` (Additive `run-record` v1.5.0 Fields)
- `EvaluationReport.task`: supports `"classification"` and `"detection"`.
- `EvaluationReport.recommended_variant`: optional `VariantName` (`"fp32" | "fp16" | "int8_full" | ...`) set to `"fp16"` when `int8_full` collapses or suffers severe `mAP@50` degradation.
- `EvaluationReport.recommended_variant_reason`: optional non-empty explanation citing measured `int8_full` `mAP@50`, drop, and per-output collapse/quantization params.
- `ConversionLossRecord.source_metrics` & `VariantEvaluationRecord.metrics`: use `metrics_map` supporting `{"mAP@50": float}` (in `[0.0, 100.0]`) alongside existing classification keys.
- `VariantEvaluationRecord.primary_metric_name`: `"top1"` or `"mAP@50"`.
- `VariantEvaluationRecord.output_tensors`: optional `list[OutputTensorQuantizationReport]`.
- `VariantEvaluationRecord.collapse_detected`: optional `bool`.

---

## 5. Pipeline State Transitions (`yolov8n_320`)

1. **`convert` (`source_to_onnx` → `onnx_to_tflite_fp32`)**:
   - Inputs: `zoo/models/yolov8n_320.yaml` (`AGPL-3.0`, `committed_to_repo: false`), local weights `yolov8n.pt`.
   - Stage 1 (`torch-export`): exports split-head ONNX opset 12 (`output_names=["boxes", "scores"]`), runs `onnx.checker` + shape inference + 16-sample per-output parity (`source_vs_onnx`).
   - Stage 2 (`tf-convert`): stubs `onnx2tf` GitHub test-data download to local seeded array, runs `onnx2tf.convert` for SavedModel only, builds `fp32` `.tflite` via `tf.lite.TFLiteConverter`, runs 16-sample per-output parity (`onnx_vs_tflite_fp32`). Records converting opset in `manifest.json`.
2. **`quantize` (`quantize_fp16`, `quantize_int8_full`)**:
   - Inputs: verified `convert` ONNX + FP32 `.tflite` + disjoint 200-image COCO `train2017` calibration set.
   - `tf-convert` worker runs `onnx2tf` (offline-stubbed) → SavedModel, then `tf.lite.TFLiteConverter` for `fp16` and `int8_full`, collecting raw quantized + dequantized probe outputs per output tensor (`.npz`).
   - Core runs TF-free FlatBuffer verification (dtype, zero float ops, zero Flex ops) + `quantize_collapse.py` per-output collapse detector + per-output comparison stats. Records `output_tensors[]` and `collapse_detected` in `manifest.json` and `per_output_check.json`.
3. **`evaluate`**:
   - Pre-flight: enforces disjointness between 200 calibration (`train2017`) and 500 evaluation (`val2017`) images by content SHA-256 and image/sample ID.
   - Runs source FP32 (`torch-export`) + CPU LiteRT `ProcessPoolExecutor` (`fp32`, `fp16`, `int8_full`) returning multi-output `[1, 4, N]` & `[1, 80, N]` arrays.
   - Decodes predictions via pure-NumPy `detect_postprocess.py`, evaluates `mAP@50` via `pycocotools`, attaches per-output quant/collapse stats, sets `recommended_variant` (`"fp16"` if `int8_full` is poor or collapsed), and emits `evaluation.json` + `summary.md` explicitly labeled with `"COCO val2017"` subset & `500` count.
4. **`profile`**:
   - Runs TensorFlow-free static FlatBuffers profiling across `fp32`, `fp16`, and `int8_full` against `cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, and `at32f435zmt7`, emitting `"estimate"`-labeled Flash/arena metrics and `DOES_NOT_FIT` verdicts for targets exceeded by YOLOv8n.
