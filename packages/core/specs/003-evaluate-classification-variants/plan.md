# Implementation Plan: Evaluate Classification Precision Variants

**Branch**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/003-evaluate-classification-variants/spec.md` and technical constraints: use a `concurrent.futures` process pool over a lightweight CPU TFLite runtime (`ai-edge-litert` / LiteRT) so the `core` environment does not need full TensorFlow; execute the source-framework FP32 baseline as an isolated subprocess stage in the `torch-export` environment; run fixture-based tests in default CI with real `mobilenetv2_035_96` evaluation marked `slow`; explicitly state contracts consumed and produced.

## Summary

Implement the standalone `edgeforge evaluate <model_id> --run <run_id>` CLI command and `edgeforge_core.facade.{run_stage(..., "evaluate"), get_evaluation}` public surface to evaluate every precision variant of a classification model (`fp32`, `fp16`, `int8_dynamic`, `int8_full`, plus optional `int8_full_floatio` when present) and emit a schema-valid `evaluation.json`, a human-readable comparison table (`summary.md` + CLI output), and a `run-record` stage `manifest.json`. Before any inference executes, the `core` orchestrator verifies task scope (`classification` only), checks SHA-256 integrity of prior `convert`/`quantize` artifacts, enforces strict content-hash and sample-ID disjointness between `datasets.calibration` and `datasets.evaluation`, deterministically samples the manifest evaluation split using the manifest seed, records honest dataset provenance (explicitly flagging Imagenette, ImageNetV2, and synthetic datasets as fallback-derived), and preprocesses all samples through the single `golden-vectors`-verified manifest preprocessing path. The **source-framework FP32 baseline** executes in the isolated `torch-export` environment via a `shell=False` subprocess worker (`edgeforge_core.workers.torch_eval_worker`, using GPU when available and CPU otherwise), while **all TFLite variants** execute strictly on CPU (`execution_device: "cpu"`, never described as GPU-accelerated) across CPU cores via a `spawn`-started `concurrent.futures.ProcessPoolExecutor` running `edgeforge_core.workers.litert_eval_worker` over `ai-edge-litert`—keeping full TensorFlow out of `core` and keeping `ai-edge-litert` isolated from static profiler and orchestrator modules. Conversion loss (source FP32 vs. TFLite FP32) is reported distinctly from per-variant quantization loss (TFLite FP32 vs. each quantized variant), alongside Top-1, Top-5, file size (bytes / KB / MB), compression ratio, evaluation wall time, and MCU deployability. All outputs are written atomically via the content-addressed store, cached by canonical `stage_input_hash` (`--force` overrides), and paired with repo-root `data/README.md` plus reproducible dataset fetch scripts without committing any datasets to git.

## Technical Context

**Language/Version**: Python 3.11 across all isolated environments (`core`, `torch-export`, `tf-convert`).

**Primary Dependencies**:
- `core` environment (`pyproject.toml` + `toolchain.lock`): `typer`, `pydantic>=2.7`, `PyYAML`, `numpy>=1.26`, `Pillow`, `jsonschema[format-nongpl]`, `referencing`, and **`ai-edge-litert`** (lightweight CPU-only LiteRT runtime; zero full `tensorflow`, zero `torch`, zero web frameworks). `ai_edge_litert` is imported exclusively inside spawned `workers/litert_eval_worker.py` worker processes so the main orchestrator and FlatBuffer static profiler remain completely LiteRT/TF-free.
- `torch-export` subprocess venv (existing, pinned in `toolchain.lock`): `torch==2.4.1`, `torchvision==0.19.1`, `onnx==1.17.0`, `onnxruntime==1.19.2`, `numpy==1.26.4`, `pydantic==2.9.2`, `PyYAML==6.0.2`.

**Storage**: File-based content-addressed artifact store (`artifacts/.cas/sha256/`), input-hash stage cache (`artifacts/.cache/`), and atomic stage directories (`artifacts/<model_id>/<run_id>/evaluate/{evaluation.json,summary.md,manifest.json,stage.log}`) committed via same-filesystem temp files + `os.fsync` + `os.replace`. Local evaluation datasets live outside git (e.g., `/var/lib/edgeforge/datasets/...` or gitignored `data/local/...`).

**Testing**: `pytest` (default fast CI suite `-m "not slow and not gpu and not hardware"` runs unit, contract, real `ai-edge-litert` multi-process CPU worker tests, tiny-CNN fixture `convert -> quantize -> evaluate`, drop arithmetic, overlap fail-fast, fallback-label, and resumability tests; real `mobilenetv2_035_96` evaluation is marked `@pytest.mark.slow` and optionally `@pytest.mark.gpu`), `mypy --strict`, `ruff`.

**Target Platform**: Linux host workstation & headless Linux CI runners (CPU-only TFLite evaluation; optional CUDA GPU solely for the source-framework PyTorch FP32 baseline inside `torch-export`).

**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`), plus repo-root `contracts/` (additive `1.3.0` commit) and repo-root `data/` documentation & fetch scripts.

**Performance Goals**: Fast CI suite completes in `<30s`; input-hash cache-hit re-run skips inference in `<1s`; multi-core CPU `ProcessPoolExecutor` scales TFLite evaluation across host cores on 500-image validation splits with single-threaded workers (`num_threads=1`) avoiding thread contention.

**Constraints**: Zero FastAPI/web imports or dependencies in `edgeforge_core`; zero full `tensorflow` in `core`; zero `torch`/`tensorflow`/`ai_edge_litert` imports in `core` orchestrator or FlatBuffer modules (enforced by AST tests); TFLite evaluation strictly CPU-only (`execution_device: "cpu"`, never claimed GPU-accelerated); explicit `shell=False` on all `subprocess` calls; zero datasets or model weights committed to git; strict `mypy --strict` and `ruff` compliance.

**Scale/Scope**: Classification task only (`top1` and `top5`); 2 FP32 baselines (source framework FP32 + CPU TFLite FP32) + all quantized variants (`fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`); 4 cross-component contracts (2 consumed unchanged, 2 produced/extended via a prerequisite additive `1.3.0` repo-root commit). Explicitly excludes detection/audio metrics, calibration-size sweeps, per-layer sensitivity, static MCU profiling, firmware export, API, web, and Raspberry Pi.

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
|----------|-----------|------------------|
| **`zoo-manifest`** (`../../contracts/zoo-manifest/`) | **Consumed** (`1.2.0`, unchanged) | Consumes `id`, `task` (`classification`), `source`, `input`, `preprocess`, `output` (`num_classes`, `labels`), `datasets.calibration`, `datasets.evaluation` (`path`, `split`, `count`, `seed`), and `metrics` (`top1`, `top5`). |
| **`golden-vectors`** (`../../contracts/golden-vectors/`) | **Consumed** (`1.0.0`, unchanged) | Consumes `preprocess-vector.schema.json` (single manifest preprocessing path shared by source FP32 & TFLite) and `quantize-vector.schema.json` (affine INT8/UINT8 input quantization & output dequantization math in `litert_eval_worker`). |
| **`run-record`** (`../../contracts/run-record/`) | **Produced & Changed** (additive `1.2.0 -> 1.3.0`) | Produces `artifacts/<model_id>/<run_id>/evaluate/evaluation.json` and `manifest.json`. Adds strictly optional `1.3.0` properties to `evaluation.schema.json`: `dataset_provenance.seed`, `dataset_provenance.dataset_sha256`, `conversion_loss.source_execution_device` (`"cuda" \| "cpu"`), `conversion_loss.source_eval_wall_time_sec`, `conversion_loss.source_metrics`, and `"int8_full_floatio"` in `variants[].variant.enum`. Keeps `execution_device: "cpu"` and all `required` arrays unchanged. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Produced & Changed** (additive `1.2.0 -> 1.3.0`) | Exposes `edgeforge_core.facade.run_stage(..., "evaluate", workers=...)`, `edgeforge_core.facade.get_evaluation(model_id, run_id)`, and `edgeforge evaluate <model_id> --run <run_id> [--json]`. Adds strictly optional `1.3.0` fields `summary_path_rel` and `manifest` to `cli-evaluate.schema.json` `data` (keeping `required: ["evaluation_path_rel", "evaluation"]` unchanged) and documents optional `workers` kwarg in `CONTRACT.md`. |

> **Contract-First Gate (Root Principle I)**: Before landing any `packages/core` implementation commits, land ONE dedicated repo-root `contracts/` commit bumping `run-record` and `core-facade` from `1.2.0` to `1.3.0` (strictly additive, backward-compatible with all `1.0.0`–`1.2.0` fixtures) and verify `make contracts-check` passes. See [contracts/contract-traceability.md](contracts/contract-traceability.md) for the exact schema diff.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | Dedicated repo-root `contracts/` commit (`1.2.0 -> 1.3.0`) lands first for `run-record` and `core-facade` with producer + consumer fixtures and `make contracts-check` green. |
| **II. Honesty & Claim Discipline** | PASS | `evaluation.json` enforces `execution_device: "cpu"` and summary explicitly states TFLite runs on CPU (never GPU-accelerated); source FP32 device (`cuda` vs `cpu`) is reported honestly; Imagenette, ImageNetV2, and synthetic datasets always set `is_fallback_dataset: true` with explicit `fallback_label` rendered prominently in `summary.md` and CLI output. |
| **III. Core Independence** | PASS | `edgeforge evaluate` and `edgeforge_core.facade.{run_stage,get_evaluation}` run completely standalone with zero API or web server dependencies. |
| **IV. Reproducibility & Provenance** | PASS | `evaluate/manifest.json` records input/output SHA-256 digests, `dataset_sha256`, pinned `toolchain.lock` versions (including `ai-edge-litert`), parameters, manifest seed, git SHA + dirty flag, UTC ISO-8601 timestamp, wall-clock duration, and `rerun_comparison`; metrics are deterministic across repeated runs and worker counts. |
| **V. File & Schema Boundaries Only** | PASS | Only `contracts/` schemas and file artifacts (`evaluation.json`, `summary.md`, `manifest.json`) cross component boundaries; internal dataset loader, worker protocols, and process-pool helpers stay private. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | `data/README.md` documents ImageNet-1k (user access) and Imagenette/ImageNetV2 fetch scripts; root `.gitignore` blocks datasets/archives/images under `data/`; zero weights or datasets committed to git. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default CI (`-m "not slow and not gpu and not hardware"`) runs unit, contract, real LiteRT CPU pool, tiny-fixture e2e, overlap fail-fast, and resumability tests; real `mobilenetv2_035_96` evaluation carries `@pytest.mark.slow` (and `@pytest.mark.gpu`). |
| **VIII. Scope Discipline & Protected Core** | PASS | Strictly scoped to classification evaluation (`top1`, `top5`) and dataset documentation/fetch scripts; excludes detection/audio metrics, sweeps, sensitivity, profiling, export, API, web, and Pi. |
| **IX. Security Baseline** | PASS | `torch_eval_worker` runs with explicit argument list (`shell=False`); `SAFE_ID_PATTERN` validates `model_id`/`run_id`; dataset and `samples.json` loaders block path traversal; fetch scripts validate SHA-256 checksums and safe archive extraction (no tar path traversal). |

### Component Constitution (`packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | Zero web/ASGI packages in `pyproject.toml`; AST tests reject web/cross-component imports. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | PyTorch source-FP32 evaluation runs strictly inside `torch-export` via `workers/torch_eval_worker.py` (`shell=False`, temp files + JSON-lines `stdout`); `core` adds only lightweight CPU `ai-edge-litert` isolated inside spawned `workers/litert_eval_worker.py` processes, never full TensorFlow. |
| **III. Single Manifest-Driven Preprocessing** | PASS | Both source FP32 and all TFLite variants evaluate the exact same preprocessed `float32` NHWC tensor generated by `edgeforge_core.preprocess.preprocess_image_array` (`golden-vectors`); INT8 I/O uses `edgeforge_core.quantize_math`. |
| **IV. Direct FlatBuffers Static Profiling** | PASS | Static FlatBuffer parser (`tflite_flatbuffer.py`) and all orchestrator modules remain 100% free of `tensorflow`, `tf_lite`, and `ai_edge_litert` (verified by `tests/unit/test_import_boundaries.py`). |
| **V. Honest, Segregated Arena Estimates** | N/A | Static SRAM/Flash profiling is out of scope for `003-evaluate-classification-variants`. |
| **VI. Data-Driven TFLM Compatibility** | N/A | TFLM operator compatibility catalog is out of scope for `003-evaluate-classification-variants`. |
| **VII. Content-Addressed Atomic Store** | PASS | `evaluation.json`, `summary.md`, and `manifest.json` write via temp file + `os.fsync` + `os.replace` into CAS and stage dir; failures clean temp files, write `error.json`, and leave zero partial artifacts. |
| **VIII. Actionable Conversion Failures** | PASS | All pre-flight and worker failures emit `StructuredError` (`stage`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`) without raw tracebacks. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | Full `from __future__ import annotations`, `mypy --strict`, `ruff`; progress strictly on `stderr` (clean `--json` on `stdout`); deterministic stable top-k sorting across worker counts; canonical `stage_input_hash` caching with `--force` override. |
| **X. Strict Public Surface** | PASS | Public surface remains strictly `edgeforge_core.facade` (`run_stage`, `get_evaluation`) and `edgeforge evaluate --json` conforming to `../../contracts/core-facade/`. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 artifacts ([research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [contracts/eval-worker-protocol.md](contracts/eval-worker-protocol.md), [quickstart.md](quickstart.md)) comply with every root and component principle with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
specs/003-evaluate-classification-variants/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 technical decisions
├── data-model.md                            # Phase 1 entities, schemas, cache & failure state machine
├── quickstart.md                            # Phase 1 end-to-end validation guide
├── checklists/
│   └── requirements.md                      # Specification quality checklist
└── contracts/
    ├── contract-traceability.md             # Consumed & produced contracts + 1.3.0 additive delta
    └── eval-worker-protocol.md              # Private torch_eval_worker IPC & litert_eval_worker pool protocol
```

### Source Code (`packages/core` + prerequisite root `contracts/` + root `data/`)

```text
../../contracts/                             # Prerequisite dedicated additive 1.3.0 commit first
├── run-record/
│   ├── CONTRACT.md                          # Bump to 1.3.0 (document additive evaluation fields)
│   ├── schemas/evaluation.schema.json       # + optional seed, dataset_sha256, source_execution_device, source_eval_wall_time_sec, source_metrics, int8_full_floatio
│   └── fixtures/{valid,invalid}/            # New v1.3.0 evaluation fixtures
└── core-facade/
    ├── CONTRACT.md                          # Bump to 1.3.0 (document optional workers kwarg on run_stage)
    ├── schemas/cli-evaluate.schema.json     # + optional summary_path_rel, manifest
    └── fixtures/{valid,invalid}/            # New v1.3.0 cli-evaluate fixtures

../../.gitignore                             # Ensure data/local/, data/raw/, data/downloads/, dataset images/archives are ignored
../../data/
├── README.md                                # Dataset setup, ImageNet-1k access, Imagenette/ImageNetV2 fallback, no-commit policy
└── scripts/
    ├── fetch_imagenette.py                  # Reproducible SHA-256-verified Imagenette2 fetcher (safe tar extraction + dataset_meta.json)
    ├── fetch_imagenetv2.py                  # Reproducible SHA-256-verified ImageNetV2 fetcher (+ dataset_meta.json)
    └── prepare_imagenet1k_subset.py         # Local deterministic ImageNet-1k val subset builder for user-supplied data

packages/core/
├── pyproject.toml                           # Add ai-edge-litert to core deps + mypy override for ai_edge_litert
├── toolchain.lock                           # Pin ai-edge-litert in core environment
├── scripts/setup_venvs.sh                   # Optionally verify core ai-edge-litert import alongside torch-export & tf-convert
├── src/
│   └── edgeforge_core/
│       ├── provenance.py                    # Add EvaluationReport, DatasetProvenance, ConversionLossRecord, QuantizationLossRecord, VariantEvaluationRecord
│       ├── errors.py                        # Add EvaluateCliData, EvaluateCliEnvelope
│       ├── eval_metrics.py                  # NEW: deterministic Top-1/Top-5, conversion/quantization loss arithmetic, zero-baseline safeguard, summary.md renderer
│       ├── eval_dataset.py                  # NEW: labeled ImageFolder & samples.json loader, calibration/eval SHA-256 & ID disjointness check, fallback provenance, single-path prep
│       ├── stages/
│       │   ├── runner.py                    # Extend with TorchEvalWorkerRequest & run_torch_eval_worker (shell=False, torch-export venv)
│       │   └── evaluate.py                  # NEW: classification evaluate orchestrator, ProcessPoolExecutor(spawn), stderr progress, atomic CAS persistence, input-hash cache
│       ├── workers/
│       │   ├── torch_eval_worker.py         # NEW: isolated torch-export subprocess worker for source FP32 baseline (GPU if available, else CPU)
│       │   └── litert_eval_worker.py        # NEW: CPU-only ai-edge-litert ProcessPoolExecutor worker (num_threads=1, golden-vectors affine I/O)
│       ├── facade.py                        # Wire run_stage(..., "evaluate", workers=...) and implement get_evaluation(model_id, run_id)
│       └── cli.py                           # Add `edgeforge evaluate <model_id> --run <run_id>` (alias --run-id, --workers, --force, --json)
└── tests/
    ├── conftest.py                          # Extend with labeled synthetic disjoint classification dataset & overlapping dataset helpers
    ├── contract/
    │   ├── test_run_record_contract.py      # Extend with evaluation.json v1.3.0 & evaluate manifest schema tests
    │   └── test_core_facade_contract.py     # Extend with run_stage("evaluate"), get_evaluation, & `edgeforge evaluate --json` ok/error tests
    ├── unit/
    │   ├── test_eval_metrics.py             # NEW: Top-1/Top-5, tie determinism, <5 classes, conversion vs quantization drop math, negative drops, zero baseline, summary formatting
    │   ├── test_eval_dataset.py             # NEW: ImageFolder & samples.json loading, overlap fail-fast (hash & ID), fallback vs ImageNet-1k provenance, path traversal rejection
    │   ├── test_litert_eval_worker.py       # NEW: real ai-edge-litert CPU ProcessPoolExecutor execution, INT8 affine I/O, 1-worker vs multi-worker determinism
    │   ├── test_data_hygiene.py             # NEW: verify data/README.md, fetch scripts present/syntax-valid, .gitignore blocks datasets, zero dataset files tracked
    │   └── test_import_boundaries.py        # Extend required TF/LiteRT-free module list with eval_metrics.py, eval_dataset.py, stages/evaluate.py
    └── integration/
        ├── test_evaluate_tiny_cnn.py        # NEW: fast CI e2e convert -> quantize -> evaluate on tiny fixture + synthetic dataset (valid JSON, drop math, fallback label, CPU-only)
        ├── test_evaluate_failures.py        # NEW: calibration/eval overlap fail-fast, missing dataset/run, non-classification task rejection, zero partial artifacts
        ├── test_evaluate_resumability.py    # NEW: input-hash cache skip, deterministic rerun metrics, --force override, rerun_comparison, dataset-change invalidation
        └── test_mobilenetv2_evaluate_slow.py # NEW: @pytest.mark.slow (and optional @pytest.mark.gpu) real mobilenetv2_035_96 Imagenette2 evaluation
```

**Structure Decision**: Continue the `src/`-layout Python 3.11 package architecture established in `001-convert-zoo-fp32` and `002-quantize-zoo-variants`. Place pure-NumPy metrics (`eval_metrics.py`), dataset/disjointness/provenance handling (`eval_dataset.py`), and stage orchestration (`stages/evaluate.py`) in `core` with zero ML framework imports; isolate PyTorch source-FP32 evaluation inside `workers/torch_eval_worker.py` (`torch-export` subprocess); and isolate lightweight CPU `ai-edge-litert` interpreter execution inside `workers/litert_eval_worker.py` (`spawn`-started `ProcessPoolExecutor` workers in `core`). Place shared dataset documentation and reproducible fetch scripts at repository-root `data/`.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
