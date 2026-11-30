# Quickstart & Validation Guide: `007-yolov8n-detection-pipeline`

**Feature**: `007-yolov8n-detection-pipeline` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

This guide defines the runnable validation steps proving the YOLOv8n split-head detection pipeline, offline conversion, collapse detector, pure-NumPy golden postprocessor, COCO `mAP@50` evaluation, and MCU target rejection verdicts work end-to-end.

---

## 1. Prerequisite: Contract Verification (Repository Root)

Run from repository root after the prerequisite `contracts/` commit lands:

```bash
make contracts-check
```

Expected: `100%` of valid/invalid schema and fixture checks pass for `golden-vectors` (`1.1.0`), `zoo-manifest` (`1.4.0`), `run-record` (`1.5.0`), and `core-facade` (`1.5.0`).

---

## 2. Fast Offline CI Suite (No Weights or Real COCO Required)

Run from `packages/core`:

```bash
# 1. Golden detection postprocess vectors & contract tests
pytest tests/contract/test_golden_vectors_contract.py tests/contract/test_zoo_manifest_contract.py tests/contract/test_run_record_contract.py tests/contract/test_core_facade_contract.py

# 2. Pure-NumPy postprocess, collapse detector (including deliberately collapsed fixture), offline worker & import-boundary tests
pytest tests/unit/test_detect_postprocess.py tests/unit/test_quantize_collapse.py tests/unit/test_detect_dataset.py tests/unit/test_detect_metrics.py tests/unit/test_tf_workers_offline.py tests/unit/test_import_boundaries.py

# 3. End-to-end synthetic multi-output detection pipeline (convert -> quantize -> evaluate -> profile)
pytest tests/integration/test_yolov8n_fixture_pipeline.py

# 4. Static typing & lint gates
mypy --strict src tests
ruff check src tests
```

Expected outcomes:
- Golden postprocess vectors pass within `coord_atol` and `score_atol`, and `detect_postprocess` imports strictly `numpy` + stdlib.
- Collapse detector fails/flags the deliberately collapsed fixture naming the offending output tensor (`scores`).
- Synthetic detection fixture completes offline (`convert` -> `quantize` -> `evaluate` -> `profile`), producing `mAP@50` for `fp32`, `fp16`, `int8_full` and `DOES_NOT_FIT` MCU verdicts on small targets.

---

## 3. Full YOLOv8n (`320x320`) + COCO 2017 Subset Pipeline (Local / Slow)

### 3.1 Environment & Dependency Setup
Provision isolated worker environments and install `core` with `pycocotools` and `torch-export` with pinned `ultralytics`:

```bash
bash packages/core/scripts/setup_venvs.sh --skip-datasets
pip install -e packages/core
```

### 3.2 Fetch Disjoint COCO 2017 Calibration & Evaluation Subsets (Gitignored)
From repository root:

```bash
python3 data/scripts/fetch_coco2017_subsets.py \
  --dest data/local/coco2017_subset \
  --cal-count 200 \
  --eval-count 500 \
  --seed 42
```

If `zoo/models/yolov8n_320.yaml` points to `/var/lib/edgeforge/datasets/coco2017_subset`, symlink `data/local/coco2017_subset` there (matching the Imagenette2 pattern in `data/README.md`).

### 3.3 Provide Local YOLOv8n Weights (Gitignored, `AGPL-3.0`)
Place local `yolov8n.pt` at `packages/core/cache/weights/yolov8n.pt` (never committed to git).

### 3.4 Run Full Standalone CLI Pipeline

```bash
cd packages/core

# Stage 1: Offline-safe split-head export & FP32 TFLite conversion (records converting opset)
edgeforge convert yolov8n_320 --run-id yolo320_run1

# Stage 2: Quantize FP16 and INT8 full-integer (200 disjoint COCO train2017 images) + per-output collapse detector
edgeforge quantize yolov8n_320 --run-id yolo320_run1 --modes fp16,int8_full

# Stage 3: Evaluate mAP@50 (500-image seeded COCO val2017 subset via pycocotools) + honest recommendation
edgeforge evaluate yolov8n_320 --run yolo320_run1

# Stage 4: Static MCU profiling across all 4 existing targets (expect rejections on Cortex-M targets)
edgeforge profile yolov8n_320 --run yolo320_run1 --variant int8_full
edgeforge profile yolov8n_320 --run yolo320_run1 --variant fp16
edgeforge profile yolov8n_320 --run yolo320_run1 --variant fp32
```

### 3.5 Expected Verification Checks on Artifacts
- `artifacts/yolov8n_320/yolo320_run1/convert/manifest.json`: records `opset` (12 or actual converting opset) and two-output parity (`[1, 4, 2100]` and `[1, 80, 2100]`).
- `artifacts/yolov8n_320/yolo320_run1/quantize_int8_full/manifest.json`: records zero float/Flex ops, per-output `output_tensors[]` (`dtype`, `scale`, `zero_point`, `unique_quantized_values`, `collapsed`), and `correlation_sanity: null`.
- `artifacts/yolov8n_320/yolo320_run1/evaluate/evaluation.json` & `summary.md`:
  - Reports `mAP@50` for `fp32`, `fp16`, and `int8_full` (plus source FP32 conversion loss).
  - Labels dataset as `"coco2017"` (`split="val2017"`, `sample_count=500`, `is_subset=true`, explicit 500-image subset banner).
  - If `int8_full` `mAP@50` remains poor or collapsed, preserves measured `int8_full` `mAP@50` + quant params + per-output stats and sets `recommended_variant: "fp16"` (no QAT).
- `artifacts/yolov8n_320/yolo320_run1/profile/*/profile.json`: records `"estimate"`-labeled Flash & arena estimates and `DOES_NOT_FIT` rejection verdicts on small MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, etc.).
- `git status`: confirms zero weights (`.pt`, `.onnx`, `.tflite`) and zero COCO dataset files are tracked.
