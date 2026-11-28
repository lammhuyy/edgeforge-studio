# Implementation Plan: YOLOv8n Pipeline with Quantization-Safe Detection Head

**Branch**: `007-yolov8n-detection-pipeline` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/007-yolov8n-detection-pipeline/spec.md`

## Summary

Bring Ultralytics YOLOv8n (`320x320` primary input, `AGPL-3.0`, weights never committed) end-to-end through `edgeforge convert`, `edgeforge quantize`, `edgeforge evaluate`, and `edgeforge profile` using a quantization-safe two-output detection head:
1. **Split Detection Head (`Yolov8SplitHeadWrapper`)**: Excludes in-graph NMS and outputs two separate tensors—normalized boxes (`[1, 4, 2100]` in `[0, 1]`) and class scores (`[1, 80, 2100]` in `[0, 1]`)—so `int8_full` assigns independent quantization scales and zero-points instead of letting pixel-space coordinates collapse class scores to zero.
2. **Offline Graph Translation & Direct TFLite Quantization**: Programmatically stubs `onnx2tf`'s unconditional GitHub test-data download to a deterministic local tensor (used strictly for ONNX → SavedModel translation) and runs `tf.lite.TFLiteConverter` directly for `fp32`, `fp16`, and `int8_full`, recording the converting opset (baseline `12`).
3. **Per-Output Collapse Detector Replacing Global Cosine**: Inspects each output tensor's `dtype`, `scale`, `zero_point`, unique quantized value count on deterministic probe inputs, and per-output FP32-vs-quantized comparison metrics, flagging any collapsed tensor by name and failing deliberately collapsed fixtures.
4. **Shared Pure-NumPy Postprocess + Golden Vectors**: Implements framework-free (`numpy`-only) split-head decoding, confidence thresholding, NMS, and original-image coordinate rescaling under `edgeforge_core/detect_postprocess.py`, anchored by new `golden-vectors` fixtures.
5. **Seeded 500-Image COCO `val2017` Evaluation & Honest Recommendation**: Calibrates `int8_full` on 200 disjoint COCO `train2017` images, evaluates `fp32`, `fp16`, and `int8_full` `mAP@50` via `pycocotools` on a seeded 500-image COCO `val2017` subset (visibly labeled as a subset in every output, backed by `data/README.md` and `data/scripts/fetch_coco2017_subsets.py`), honestly reports poor `int8_full` outcomes with quant params + per-output stats, and marks `fp16` as `recommended_variant` when needed (no QAT).
6. **Static MCU Profiling**: Profiles variants against all four existing MCU targets (`cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`), recording `"estimate"`-labeled Flash/arena bounds and `DOES_NOT_FIT` rejections on undersized Cortex-M targets.

## Technical Context

**Language/Version**: Python 3.11 (`mypy --strict`, `ruff` lint/format)

**Primary Dependencies**:
- `core` environment: `numpy`, `pycocotools` (new dependency for COCO `mAP@50`), `ai-edge-litert`, `flatbuffers`, `Pillow`, `pydantic`, `typer`, `PyYAML`, `jsonschema`, `referencing`
- `torch-export` isolated subprocess venv: `torch`, `torchvision`, `onnx`, `onnxruntime`, `ultralytics` (new pinned venv dependency)
- `tf-convert` isolated subprocess venv: `tensorflow`, `onnx2tf`, `tf-keras`, `onnx`, `onnxruntime`, `onnx-graphsurgeon`, `sng4onnx`

**Storage**: Content-addressed atomic filesystem artifact store (`artifacts/.cas/sha256/`, `artifacts/<model_id>/<run_id>/`) plus gitignored local paths for `yolov8n.pt` weights (`cache/weights/`) and COCO 2017 subsets (`data/local/coco2017_subset/` or `/var/lib/edgeforge/datasets/coco2017_subset/`).

**Testing**: `pytest` (unit, contract, integration; `@pytest.mark.slow` for full real YOLOv8n + 500-image COCO runs), `make contracts-check` at repository root.

**Target Platform**: Linux host workstation (`edgeforge_core` CLI); shared pure-NumPy postprocessor aligned for Raspberry Pi 5 `edgeforge_edge` parity; static MCU profiling targeting Cortex-M4/M7/M33 profiles.

**Project Type**: Standalone Python library + Typer CLI (`packages/core`), cross-component `contracts/`, and `data/` setup tooling.

**Performance Goals**: Fast CI unit/contract/fixture-integration suite executes in seconds without network/weights/COCO; real 500-image COCO `320x320` evaluation parallelizes CPU LiteRT inference across worker processes (`ProcessPoolExecutor`).

**Constraints**: Zero web/API dependencies (Core Principle I); `torch`/`ultralytics`/`tensorflow`/`onnx2tf` strictly subprocess-isolated (Core Principle II); offline-safe `onnx2tf` without GitHub downloads; zero TensorFlow imports in static MCU profiler or `detect_postprocess.py` (Core Principle IV); no QAT, 640 eval, `mAP@50-95`, API, web, or Pi implementation; root `contracts/` commit MUST precede `packages/core` implementation (Root Principle I).

**Scale/Scope**: Single curated detection model (`yolov8n_320`, `320x320`, `fp32`/`fp16`/`int8_full`), `200` COCO `train2017` calibration images, `500` seeded COCO `val2017` evaluation images (`mAP@50`), and 4 existing MCU targets.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-verified after Phase 1 design.*

| Principle | Compliance | Verification |
|-----------|------------|--------------|
| **Root I & Core X. Contract-First & Public Surface** | PASS | Additive updates to `../../contracts/{golden-vectors,zoo-manifest,run-record}/` land in a dedicated root commit verified by `make contracts-check` first; `core-facade` (`1.5.0`) remains backward-compatible and unchanged. |
| **Root II & Core V. Honesty & Claim Discipline** | PASS | COCO `val2017` 500-image subset is explicitly labeled (`is_subset: true`, `subset_label`) in JSON, `summary.md`, and CLI; TFLite runs on CPU only; poor `int8_full` outcomes are reported honestly; MCU profiles carry `"estimate"` and `"static_analysis_only"` tags. |
| **Root III & Core I. Core Independence & No Web Deps** | PASS | Entire YOLOv8n pipeline runs standalone via `edgeforge` CLI and `core-facade` with zero FastAPI/web imports. |
| **Root IV & Core IX. Reproducibility, Typing & Resumability** | PASS | Full provenance (`opset`, tool versions, SHA-256 hashes, seed, git SHA, timings), deterministic seeded sampling/evaluation, `mypy --strict`, `ruff`, and hash-keyed resumable stages (`--force` supported). |
| **Root V. File & Schema Boundaries** | PASS | `detect_postprocess.py` is pure `numpy` + stdlib (zero ML/internal coupling) and validated via `golden-vectors` so `edgeforge_edge` can reimplement identically without importing `core`. |
| **Root VI. Deliberate Licensing & Repo Hygiene** | PASS | `zoo/models/yolov8n_320.yaml` declares `license: AGPL-3.0` and `committed_to_repo: false`; weights and COCO datasets remain strictly gitignored. |
| **Root VII. Mandatory Testing & Conventional Commits** | PASS | Fast unit, two-sided contract, collapse-fixture, and synthetic-pipeline tests run in default CI; full YOLOv8n/COCO tests carry `@pytest.mark.slow`. |
| **Root VIII. Scope Discipline** | PASS | QAT, 640 eval, `mAP@50-95`, API, web, and Pi are explicitly excluded. |
| **Core II & VIII. Subprocess Isolation & Actionable Errors** | PASS | `ultralytics`/`torch` stay in `torch-export`, `tensorflow`/`onnx2tf` stay in `tf-convert`, `shell=False` subprocesses only; failures emit `StructuredError` with `stage`, `op_name_if_known`, bounded `log_excerpt`, and `remediation`. |
| **Core III & IV & VII. Single Preprocess, TF-Free Profiler & Atomic Store** | PASS | Single manifest preprocessing path (`letterbox`, `320x320`), FlatBuffers-only static profiler (zero TF imports), and `ArtifactStore` atomic writes (`os.replace`). |

**Gate Result**: ALL GATES PASS (0 violations, 0 unjustified complexities).

## Project Structure

### Documentation (this feature)

```text
specs/007-yolov8n-detection-pipeline/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 technical decisions
├── data-model.md                        # Phase 1 entities & state transitions
├── quickstart.md                        # Phase 1 validation guide
├── contracts/
│   └── contract-traceability.md         # Consumed & updated contract mapping
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root & `packages/core`)

```text
# 1. Prerequisite Root Contracts Commit (lands FIRST per Root Principle I)
../../contracts/
├── golden-vectors/
│   ├── CONTRACT.md                                       # Bump to 1.1.0
│   ├── schemas/yolo-postprocess-vector.schema.json       # New split-head postprocess vector schema
│   └── fixtures/{valid,invalid}/yolo-postprocess-vector--*.json
├── zoo-manifest/
│   ├── CONTRACT.md                                       # Bump to 1.4.0
│   ├── schemas/model-manifest.schema.json                # Additive yolo_split_norm, tensors, postprocess, min_unique_bins
│   └── fixtures/{valid,invalid}/model-manifest--yolov8n-*.json
└── run-record/
    ├── CONTRACT.md                                       # Bump to 1.5.0
    ├── schemas/manifest.schema.json                      # Additive output_tensors[], collapse_detected
    ├── schemas/evaluation.schema.json                    # Additive is_subset/subset_label, recommended_variant, output_tensors[]
    └── fixtures/{valid,invalid}/{manifest,evaluation}--*.json

# 2. Dataset Documentation & Fetch Tooling (repo root)
../../data/
├── README.md                                             # Document COCO 2017 200-cal / 500-eval subset workflow
└── scripts/
    └── fetch_coco2017_subsets.py                         # Deterministic COCO train2017/val2017 subset fetcher

# 3. packages/core Implementation
packages/core/
├── pyproject.toml                                        # Add pycocotools dependency & mypy override
├── toolchain.lock                                        # Pin pycocotools (core) & ultralytics (torch-export)
├── scripts/setup_venvs.sh                                # Verify ultralytics import in torch-export
├── zoo/models/yolov8n_320.yaml                           # Curated YOLOv8n 320x320 manifest (AGPL-3.0, opset 12)
├── src/edgeforge_core/
│   ├── detect_postprocess.py                             # Pure-NumPy (zero ML deps) split-head decode, NMS, rescale
│   ├── quantize_collapse.py                              # Per-output quant-param & unique-bin collapse detector
│   ├── detect_dataset.py                                 # COCO subset loader, disjointness check, provenance
│   ├── detect_metrics.py                                 # pycocotools mAP@50 & variant recommendation logic
│   ├── manifest.py                                       # Support OutputTensorSpec, DetectionPostprocessSpec, min_unique_bins
│   ├── provenance.py                                     # Support OutputTensorQuantizationReport, detection EvaluationReport
│   ├── eval_metrics.py                                   # Extend summary formatting for detection mAP@50 & subset banners
│   ├── cli.py                                            # Render detection mAP@50, collapse status, & recommended_variant
│   ├── zoo/entrypoints.py                                # Yolov8SplitHeadWrapper + deterministic detection fixture builders
│   ├── stages/
│   │   ├── runner.py                                     # Multi-output .npz paths & output_specs in worker requests
│   │   ├── convert.py                                    # Multi-output parity & actual opset recording
│   │   ├── quantize.py                                   # Per-output collapse check replacing global cosine on multi-output
│   │   └── evaluate.py                                   # Dispatch task=="detection" evaluation + per-output stats + recommendation
│   └── workers/
│       ├── torch_export_worker.py                        # Multi-output ONNX export & ORT parity
│       ├── tf_convert_worker.py                          # Monkeypatched offline onnx2tf -> SavedModel -> direct TFLite FP32
│       ├── tf_quantize_worker.py                         # Monkeypatched offline onnx2tf -> SavedModel -> direct TFLiteConverter + per-output probes
│       ├── torch_eval_worker.py                          # Multi-output source FP32 evaluation
│       └── litert_eval_worker.py                         # Multi-output CPU LiteRT ProcessPoolExecutor evaluation
└── tests/
    ├── unit/
    │   ├── test_detect_postprocess.py                    # Decode, NMS, letterbox rescale, zero-detection & zero-ML-import tests
    │   ├── test_quantize_collapse.py                     # Deliberately collapsed fixture failure + per-output stats tests
    │   ├── test_detect_dataset.py                        # COCO subset loading, disjointness failure, subset provenance tests
    │   ├── test_detect_metrics.py                        # pycocotools mAP@50 & fp16 recommendation policy tests
    │   ├── test_yolov8n_wrapper.py                       # Split-head shape/normalization tests (when torch available)
    │   ├── test_tf_workers_offline.py                    # Verify download_test_image_data stubbing & structured errors
    │   └── test_import_boundaries.py                     # Assert pure-NumPy postprocess & core isolation invariants
    ├── contract/
    │   ├── test_golden_vectors_contract.py               # Add yolo-postprocess-vector validation & execution tests
    │   ├── test_zoo_manifest_contract.py                 # Validate yolov8n_320.yaml & v1.4.0 fixtures
    │   └── test_run_record_contract.py                   # Validate v1.5.0 manifest/evaluation fixtures
    └── integration/
        └── test_yolov8n_fixture_pipeline.py              # End-to-end multi-output convert -> quantize -> evaluate -> profile + @slow real test
```

**Structure Decision**: Extends the existing flat `src/edgeforge_core/` + `stages/` + `workers/` layout established in features `001`–`006`, cleanly isolating pure-NumPy postprocessing (`detect_postprocess.py`), collapse detection (`quantize_collapse.py`), COCO dataset handling (`detect_dataset.py`), and `pycocotools` scoring (`detect_metrics.py`) into cohesive, independently testable modules.

## Complexity Tracking

No constitution violations; no complexity exceptions required.
