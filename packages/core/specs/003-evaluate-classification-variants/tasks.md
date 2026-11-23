---

description: "Dependency-ordered task list for evaluating every precision variant of a classification model and reporting accuracy, size, and conversion-versus-quantization loss"
---

# Tasks: Evaluate Classification Precision Variants

**Input**: Design documents from `/specs/003-evaluate-classification-variants/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md)

**Tests**: Automated test tasks (contract, unit, real `ai-edge-litert` CPU `ProcessPoolExecutor` tests, fast tiny-CNN fixture integration with synthetic disjoint labeled dataset, overlap/failure isolation, resumability, dataset hygiene, and `@pytest.mark.slow` real `mobilenetv2_035_96` evaluation) are explicitly included per [spec.md](spec.md) and [plan.md](plan.md).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., `US1`, `US2`, `US3`, `US4`)
- Exact file paths are included in every task description; `packages/core/` paths are relative to the repository root, `../../contracts/` and `../../data/` are relative to `packages/core/` (i.e., repository root `contracts/` and `data/`), and `specs/003-evaluate-classification-variants/` links refer to this feature's design documents.

## Path Conventions

- **Package root**: `packages/core/`
- **Source code**: `packages/core/src/edgeforge_core/`
- **Tests**: `packages/core/tests/` (`contract/`, `unit/`, `integration/`)
- **Cross-component contracts**: `../../contracts/` (repo root `contracts/`)
- **Dataset documentation & fetch scripts**: `../../data/` (repo root `data/`)

---

## Phase 1: Setup (Prerequisite `1.3.0` Contracts Commit, Core Dependencies & Dataset Hygiene)

**Purpose**: Land the prerequisite strictly additive `1.3.0` schema updates in `../../contracts/` at the repository root per Root Constitution Principle I (`make contracts-check` gate), pin lightweight CPU `ai-edge-litert` in `packages/core` (zero full TensorFlow in `core`), and lock down root `.gitignore` dataset hygiene rules before implementation begins.

- [X] T001 Update `run-record` from `1.2.0` to `1.3.0` adding strictly optional `dataset_provenance.seed`, `dataset_provenance.dataset_sha256`, `conversion_loss.source_execution_device` (`"cuda"` | `"cpu"`), `conversion_loss.source_eval_wall_time_sec`, `conversion_loss.source_metrics`, and `"int8_full_floatio"` in `variants[].variant.enum` (keeping `execution_device: "cpu"` and all `required` arrays unchanged) in `../../contracts/run-record/schemas/evaluation.schema.json`, `../../contracts/run-record/CONTRACT.md`, `../../contracts/run-record/fixtures/valid/evaluation--classification-v1.3-fallback.json`, `../../contracts/run-record/fixtures/invalid/evaluation--v1.3-invalid-source-device.json`, and `../../contracts/run-record/fixtures/invalid/evaluation--v1.3-gpu-claim-rejected.json` (checking existing `fixtures/invalid/` filenames for collisions first) per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T002 [P] Update `core-facade` from `1.2.0` to `1.3.0` adding strictly optional `summary_path_rel` and `manifest` to `data` in `../../contracts/core-facade/schemas/cli-evaluate.schema.json` (keeping `required: ["evaluation_path_rel", "evaluation"]` unchanged), documenting optional `workers: int | None = None` on `run_stage(...)` in `../../contracts/core-facade/CONTRACT.md`, and adding fixtures `../../contracts/core-facade/fixtures/valid/cli-evaluate--ok-v1.3-with-summary-manifest.json` and `../../contracts/core-facade/fixtures/invalid/cli-evaluate--invalid-empty-summary-path.json`, then verify all contracts via `make contracts-check` from repository root per [contracts/contract-traceability.md](contracts/contract-traceability.md)
- [X] T003 [P] Add lightweight CPU `ai-edge-litert` runtime dependency and `ai_edge_litert` mypy ignore-missing-imports override to `packages/core/pyproject.toml`, pin `ai-edge-litert` in the `core` environment inside `packages/core/toolchain.lock` (keeping zero full `tensorflow` or web dependencies in `core`), and update `packages/core/scripts/setup_venvs.sh` to verify core LiteRT availability alongside `torch-export` and `tf-convert`
- [X] T004 [P] Update `../../.gitignore` to strictly ignore local dataset directories and downloaded archives/images under `data/` (`data/local/`, `data/raw/`, `data/downloads/`, and image/archive dumps under `data/`) while keeping `data/README.md` and `data/scripts/*.py` trackable

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Implement shared typed evaluation models (`provenance.py`, `errors.py`), extend the `shell=False` subprocess runner for `torch_eval_worker` (`stages/runner.py`), and add shared labeled synthetic classification dataset fixtures (`tests/conftest.py`) required by all evaluation user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T005 [P] Implement `DatasetProvenance` (`DatasetProvenance.name`, `DatasetProvenance.split`, `DatasetProvenance.sample_count`, `DatasetProvenance.is_fallback_dataset`, `DatasetProvenance.fallback_label`, `DatasetProvenance.seed`, `DatasetProvenance.dataset_sha256`), `ClassificationMetrics` (`ClassificationMetrics.top1`, `ClassificationMetrics.top5`), `ConversionLossRecord` (`ConversionLossRecord.source_framework`, `ConversionLossRecord.metric_name`, `ConversionLossRecord.source_fp32_value`, `ConversionLossRecord.tflite_fp32_value`, `ConversionLossRecord.absolute_drop_pp`, `ConversionLossRecord.relative_drop_pct`, `ConversionLossRecord.source_execution_device`, `ConversionLossRecord.source_eval_wall_time_sec`, `ConversionLossRecord.source_metrics`), `QuantizationLossRecord` (`QuantizationLossRecord.baseline_variant`, `QuantizationLossRecord.absolute_drop_pp`, `QuantizationLossRecord.relative_drop_pct`), `VariantEvaluationRecord` (`VariantEvaluationRecord.variant`, `VariantEvaluationRecord.model_sha256`, `VariantEvaluationRecord.metrics`, `VariantEvaluationRecord.primary_metric_name`, `VariantEvaluationRecord.quantization_loss`, `VariantEvaluationRecord.file_size_bytes`, `VariantEvaluationRecord.compression_ratio`, `VariantEvaluationRecord.eval_wall_time_sec`, `VariantEvaluationRecord.mcu_deployable`, `VariantEvaluationRecord.mcu_deployable_reason`), and `EvaluationReport` (`EvaluationReport.schema_version`, `EvaluationReport.model_id`, `EvaluationReport.run_id`, `EvaluationReport.task`, `EvaluationReport.execution_device`, `EvaluationReport.dataset_provenance`, `EvaluationReport.conversion_loss`, `EvaluationReport.variants`) per [data-model.md](data-model.md) (omitting `None` optional v1.3.0 fields on serialization for `additionalProperties: false` compatibility, while keeping `RunStageManifest.schema_version` default `"1.2.0"` backward-compatible for prior stages and allowing explicit `"1.3.0"` on `evaluate` manifests) in `packages/core/src/edgeforge_core/provenance.py`
- [X] T006 [P] Implement `EvaluateCliData` (`EvaluateCliData.evaluation_path_rel`, `EvaluateCliData.evaluation`, `EvaluateCliData.summary_path_rel`, `EvaluateCliData.manifest`) and `EvaluateCliEnvelope` (`EvaluateCliEnvelope.schema_version`, `EvaluateCliEnvelope.command`, `EvaluateCliEnvelope.ok`, `EvaluateCliEnvelope.data`, `EvaluateCliEnvelope.error`) per [data-model.md](data-model.md) (omitting `None` optional fields on serialization) in `packages/core/src/edgeforge_core/errors.py`
- [X] T007 Extend `WorkerStageName` with `"evaluate_source_fp32"`, map it to `edgeforge_core.workers.torch_eval_worker` inside the `torch-export` venv, and implement `TorchEvalWorkerRequest` plus `run_torch_eval_worker` (`shell=False`, JSON-lines `stdout` parsing, atomic `stage.log` persistence, temp cleanup on failure, and explicit mapping of internal stage `"evaluate_source_fp32"` to public `StructuredError.stage = "evaluate"` so all emitted errors validate against `structured-error.schema.json`) per [contracts/eval-worker-protocol.md](contracts/eval-worker-protocol.md) in `packages/core/src/edgeforge_core/stages/runner.py`
- [X] T008 [P] Extend shared pytest fixtures with deterministic labeled synthetic disjoint classification dataset builders (`samples.json` with ground-truth labels and `dataset_meta.json`, ImageFolder split helpers, overlapping calibration/evaluation labeled dataset helpers) and a `tiny_cnn_evaluate_env` fixture workspace configured with `metrics: ["top1", "top5"]` in `packages/core/tests/conftest.py`

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 - Evaluate Classification Variants and Separate Conversion Loss from Quantization Loss (Priority: P1) 🎯 MVP

**Goal**: Deliver end-to-end `edgeforge evaluate <model_id> --run <run_id>` (human summary table + `--json`) and `edgeforge_core.facade.{run_stage(..., "evaluate"), get_evaluation}` separating source-framework FP32 vs. CPU TFLite FP32 conversion loss from per-variant quantization loss across `fp32`, `fp16`, `int8_dynamic`, and `int8_full` (plus optional `int8_full_floatio`), reporting Top-1, Top-5, absolute drop (pp), relative drop (%), file size (bytes / KB / MB), compression ratio, wall time, and MCU deployability in `evaluation.json` and `summary.md`.

**Independent Test**: Run `pytest tests/contract/test_run_record_contract.py tests/contract/test_core_facade_contract.py tests/unit/test_eval_metrics.py tests/integration/test_evaluate_tiny_cnn.py` on the tiny classification fixture with a synthetic disjoint dataset (and `pytest -m "slow" tests/integration/test_mobilenetv2_evaluate_slow.py` on demand for real `mobilenetv2_035_96`), confirming `evaluation.json` validates against `run-record` v1.3.0, conversion vs. quantization drop arithmetic is exact, and both human summary and `--json` outputs conform to `core-facade` v1.3.0.

### Tests for User Story 1

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T009 [P] [US1] Extend produced `run-record` contract tests to validate emitted `evaluate/evaluation.json` and `evaluate/manifest.json` against `../../contracts/run-record/schemas/evaluation.schema.json` and `manifest.schema.json` (v1.3.0) in `packages/core/tests/contract/test_run_record_contract.py`
- [X] T010 [P] [US1] Extend produced `core-facade` contract tests to validate `run_stage(..., "evaluate")`, `get_evaluation(model_id, run_id)`, and `edgeforge evaluate <model_id> --run <run_id> --json` (both `ok=True` and `ok=False` structured errors) against `../../contracts/core-facade/schemas/cli-evaluate.schema.json` (v1.3.0) and `structured-error.schema.json` in `packages/core/tests/contract/test_core_facade_contract.py`
- [X] T011 [P] [US1] Write unit tests for deterministic Top-1 and Top-5 computation (stable lowest-index tie-breaking, non-trivial `num_classes >= 6` Top-5 ranking where Top-5 < 100%, `<5` classes `min(5, num_classes)` edge case, `NaN`/`Inf` rejection), conversion vs. quantization drop arithmetic (`absolute_drop_pp`, `relative_drop_pct`, signed negative drops for accuracy gains, zero-baseline safeguard), KB/MB human size formatting, and `summary.md` table rendering in `packages/core/tests/unit/test_eval_metrics.py`
- [X] T012 [P] [US1] Write fast fixture integration test running `convert -> quantize -> evaluate` on the tiny classification fixture + synthetic disjoint dataset, verifying `evaluation.json` validation, separated conversion vs. quantization drop arithmetic, per-variant Top-1/Top-5/size/compression/wall-time/MCU-deployability, persisted `summary.md`, and human + `--json` CLI outputs in `packages/core/tests/integration/test_evaluate_tiny_cnn.py`
- [X] T013 [P] [US1] Write `@pytest.mark.slow` (and `@pytest.mark.gpu` where CUDA source evaluation is exercised) real `mobilenetv2_035_96` evaluation integration test on Imagenette2 verifying `fp32`, `fp16`, `int8_dynamic`, and `int8_full` evaluation and fallback dataset labeling in `packages/core/tests/integration/test_mobilenetv2_evaluate_slow.py`

### Implementation for User Story 1

- [X] T014 [P] [US1] Implement deterministic classification metrics (`compute_classification_metrics`), conversion/quantization loss arithmetic (`compute_accuracy_loss`), byte-to-KB/MB human size formatter, and human-readable comparison summary renderer (`format_evaluation_summary` including dataset/fallback banner, CPU-only TFLite notice, conversion-loss block, and per-variant table) in `packages/core/src/edgeforge_core/eval_metrics.py`
- [X] T015 [P] [US1] Implement isolated `torch-export` subprocess worker executing source-framework PyTorch FP32 inference (selecting `cuda` when available with deterministic flags else `cpu`, deterministic fixture fallback for `tiny_cnn_nhwc_test`, `redirect_framework_io`, atomic logits `.npy` output, and JSON-lines `stdout` returning `source_execution_device`, `eval_wall_time_sec`, and `tool_versions`) per [contracts/eval-worker-protocol.md](contracts/eval-worker-protocol.md) in `packages/core/src/edgeforge_core/workers/torch_eval_worker.py`
- [X] T016 [US1] Implement classification evaluation stage orchestrator (`run_evaluate_stage`: upfront `SAFE_ID_PATTERN` `run_id`, `workers >= 1`, and `task == "classification"` checks; prior `convert` + `quantize` run resolution and SHA-256 verification of source weights and all available `.tflite` variants; `torch_eval_worker` source FP32 invocation; variant evaluation aggregation; conversion-loss vs. quantization-loss computation; `EvaluationReport` validation; and `evaluation.json`, `summary.md`, and `manifest.json` with explicit `schema_version="1.3.0"` generation) in `packages/core/src/edgeforge_core/stages/evaluate.py`
- [X] T017 [US1] Wire `stage == "evaluate"` in `run_stage` (adding backward-compatible `workers: int | None = None` keyword argument) and implement `get_evaluation(model_id, run_id, *, artifacts_root=...)` (loading and validating persisted `evaluation.json`, raising structured `stage="evaluate"` not-found/validation errors when missing or corrupted) in `packages/core/src/edgeforge_core/facade.py`
- [X] T018 [US1] Add standalone Typer CLI command `edgeforge evaluate <model_id>` with `--run <run_id>` (plus `--run-id` compatible alias), `--workers`, `--force`, `--json`, `--zoo-dir`, `--artifacts-dir`, and `--workspace-dir`, printing the human-readable comparison summary by default and emitting a single `cli-evaluate` JSON envelope on `stdout` under `--json` in `packages/core/src/edgeforge_core/cli.py`

**Checkpoint**: User Story 1 is functional and independently testable (MVP ready).

---

## Phase 4: User Story 2 - Disjoint Dataset Governance, Single-Path Preprocessing, and Honest Dataset Provenance (Priority: P1)

**Goal**: Enforce pre-flight calibration–evaluation disjointness (by content SHA-256, canonical file path, and sample ID), preprocess all evaluation samples exclusively through the single manifest-driven `golden-vectors`-verified preprocessing path, record honest dataset provenance with prominent fallback labeling in `evaluation.json` and `summary.md`, and provide `data/README.md` plus reproducible dataset fetch scripts without committing any datasets to git.

**Independent Test**: Run `pytest tests/unit/test_eval_dataset.py tests/unit/test_data_hygiene.py tests/contract/test_golden_vectors_contract.py` plus overlap and fallback-label integration checks, confirming overlapping calibration/eval sets fail fast before any inference, fallback/synthetic datasets carry explicit fallback labels everywhere, and `data/README.md` + fetch scripts are complete with zero committed datasets.

### Tests for User Story 2

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T019 [P] [US2] Write unit tests for `eval_dataset.py` covering labeled `samples.json` and ImageFolder loading, Imagenette WordNet ID and manifest label resolution, path-traversal rejection, calibration–evaluation disjointness fail-fast (shared content SHA-256, shared sample ID, shared path), single `preprocess_image_array` delegation, deterministic seeded sampling, and explicit primary (`imagenet1k`) vs. fallback (`imagenette2`, `imagenetv2`, synthetic) `DatasetProvenance` labeling in `packages/core/tests/unit/test_eval_dataset.py`
- [X] T020 [P] [US2] Write dataset-hygiene tests verifying `../../data/README.md`, `../../data/scripts/fetch_imagenette.py`, `../../data/scripts/fetch_imagenetv2.py`, and `../../data/scripts/prepare_imagenet1k_subset.py` exist, compile cleanly with safe archive extraction patterns, `../../.gitignore` ignores local dataset paths/archives, and zero dataset files are committed under `../../data/` in `packages/core/tests/unit/test_data_hygiene.py`

### Implementation for User Story 2

- [X] T021 [P] [US2] Implement `LabeledEvalSample` (`LabeledEvalSample.sample_id`, `LabeledEvalSample.path`, `LabeledEvalSample.content_sha256`, `LabeledEvalSample.label`) per [data-model.md](data-model.md), labeled `samples.json` and ImageFolder split loaders with `is_relative_to` path-traversal guards, calibration–evaluation disjointness enforcement (content SHA-256, canonical path, and sample ID reusing shared helpers from `calibration.py` with `stage="evaluate"` errors), `dataset_meta.json` and fallback-vs-ImageNet-1k `DatasetProvenance` resolution, canonical `dataset_sha256`, deterministic seeded sampling, and single-path preprocessing via `preprocess_image_array` in `packages/core/src/edgeforge_core/eval_dataset.py`
- [X] T022 [P] [US2] Write dataset setup documentation covering user-supplied ImageNet-1k validation subsets, fallback Imagenette/ImageNetV2 datasets, expected directory/`dataset_meta.json` layouts, manifest path alignment (passing `--dest /var/lib/edgeforge/datasets/imagenette2` or symlinking `data/local/imagenette2` to match `packages/core/zoo/models/mobilenetv2_035_96.yaml`), and strict no-commit rules in `../../data/README.md`
- [X] T023 [P] [US2] Implement reproducible Imagenette2 download and extraction script with SHA-256 verification, path-traversal-safe tar extraction, local gitignored destination default (`data/local/imagenette2`), and `dataset_meta.json` generation (`is_fallback_dataset: true`) in `../../data/scripts/fetch_imagenette.py`
- [X] T024 [P] [US2] Implement reproducible ImageNetV2 download and extraction script with SHA-256 verification, safe archive extraction, local gitignored destination default (`data/local/imagenetv2`), and `dataset_meta.json` generation (`is_fallback_dataset: true`) in `../../data/scripts/fetch_imagenetv2.py`
- [X] T025 [P] [US2] Implement deterministic local ImageNet-1k validation subset builder script (reading user-supplied local ImageNet-1k validation directory/archive, verifying disjoint calibration and evaluation subsets, and writing `dataset_meta.json` with `is_fallback_dataset: false`) in `../../data/scripts/prepare_imagenet1k_subset.py`
- [X] T026 [US2] Integrate pre-flight `prepare_evaluation_dataset(...)` (disjointness verification prior to any worker launch, shared preprocessed `eval_samples_nhwc.npy` tensor for source FP32 and all TFLite variants, and dataset/fallback provenance propagation into `evaluation.json` and `summary.md`) into `packages/core/src/edgeforge_core/stages/evaluate.py`

**Checkpoint**: User Stories 1 AND 2 both pass contract, unit, dataset-disjointness, fallback-labeling, and dataset-hygiene checks independently.

---

## Phase 5: User Story 3 - Deterministic, CPU-Only Parallel TFLite Evaluation with Progress Visibility (Priority: P1)

**Goal**: Execute all TFLite variants strictly on CPU (`execution_device: "cpu"`, never described as GPU-accelerated) via a `spawn`-started `concurrent.futures.ProcessPoolExecutor` over lightweight `ai-edge-litert` (`workers/litert_eval_worker.py`) with `num_threads=1` per worker, deterministic index-ordered logit reassembly across worker counts, and non-corrupting `sys.stderr` progress updates.

**Independent Test**: Run `pytest tests/unit/test_litert_eval_worker.py tests/integration/test_evaluate_tiny_cnn.py` to confirm genuine `ai-edge-litert` CPU execution in `ProcessPoolExecutor`, bit-identical logits and accuracy metrics across `--workers 1` vs. `--workers 2`, `stderr` progress visibility in human mode, clean `stdout` in `--json` mode, and zero GPU-acceleration claims.

### Tests for User Story 3

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T027 [P] [US3] Write unit tests for `litert_eval_worker.py` verifying real `ai-edge-litert` CPU `Interpreter` execution inside a `spawn`-started `ProcessPoolExecutor`, single-threaded CPU-only enforcement (`num_threads=1`, zero GPU delegates), `golden-vectors`-verified affine INT8/UINT8 input quantization and output dequantization, and bit-identical logits across `workers=1` vs. `workers=2` in `packages/core/tests/unit/test_litert_eval_worker.py`
- [X] T028 [P] [US3] Extend `packages/core/tests/integration/test_evaluate_tiny_cnn.py` to verify identical Top-1/Top-5/loss metrics across `--workers 1` and `--workers 2`, `execution_device == "cpu"` with zero GPU-acceleration claims in `evaluation.json` and `summary.md`, progress emission on `stderr` in human mode, and pure JSON `stdout` (zero stray text) in `--json` mode

### Implementation for User Story 3

- [X] T029 [P] [US3] Implement CPU-only LiteRT process-pool worker (`init_litert_worker` enforcing `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `num_threads=1`, and lazy `ai_edge_litert.interpreter.Interpreter` import strictly inside spawned worker processes; `eval_litert_chunk` applying `edgeforge_core.quantize_math` affine INT8/UINT8 I/O quantization/dequantization; and explicit fixture context mode for synthetic CI artifacts) per [contracts/eval-worker-protocol.md](contracts/eval-worker-protocol.md) in `packages/core/src/edgeforge_core/workers/litert_eval_worker.py`
- [X] T030 [US3] Wire `concurrent.futures.ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"))` over `litert_eval_worker` with deterministic indexed chunk partitioning, order-independent logit reassembly, bounded default worker calculation (`--workers` override), per-variant wall-clock timing, and `sys.stderr` progress reporting (suppressed under `--json`) into `packages/core/src/edgeforge_core/stages/evaluate.py`

**Checkpoint**: All three P1 user stories pass independently; TFLite evaluation runs strictly on CPU via `ai-edge-litert` process pools with deterministic metrics and clean progress reporting.

---

## Phase 6: User Story 4 - Atomic Outputs, Stage Provenance, Input-Hash Resumability, and Actionable Errors (Priority: P2)

**Goal**: Persist `evaluation.json`, `summary.md`, and `manifest.json` atomically through the content-addressed store, skip completed evaluations on re-run when canonical `stage_input_hash` is unchanged (with `--force` recomputation and chronological `rerun_comparison`), and leave zero partial artifacts alongside readable structured `core-facade` errors on any failure.

**Independent Test**: Run `pytest tests/integration/test_evaluate_resumability.py tests/integration/test_evaluate_failures.py` to verify 100% cache reuse on unchanged re-runs, worker-count invariance of cache keys, invalidation on dataset/model changes, `--force` recomputation with identical metrics and `rerun_comparison`, and zero partial artifacts + structured errors on overlap, missing dataset, missing run, and non-classification tasks.

### Tests for User Story 4

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T031 [P] [US4] Write integration tests for canonical `stage_input_hash` cache skipping (`cache_hit=True`), worker-count-invariant cache hit (`--workers 1` then `--workers 2`), cross-run cache restore aligning `evaluation.json.run_id == active_run_id` and `summary.md`, cache invalidation when evaluation dataset, seed, or model artifact changes, `--force` recomputation producing identical metrics, and chronological `rerun_comparison` in `packages/core/tests/integration/test_evaluate_resumability.py`
- [X] T032 [P] [US4] Write failure and atomicity integration tests covering calibration–evaluation overlap fail-fast (by content SHA-256 and by sample ID), unknown `--run`, missing `convert`/`quantize` artifacts or SHA-256 corruption, missing/insufficient evaluation dataset, non-classification task (`detection` / `audio_classification`) rejection, zero partial `evaluation.json`/`manifest.json` files on failure, persisted `error.json`, and zero raw tracebacks in `packages/core/tests/integration/test_evaluate_failures.py`

### Implementation for User Story 4

- [X] T033 [US4] Implement canonical `stage_input_hash` computation (covering `zoo_manifest`, source weights, all evaluated `.tflite` digests, `dataset_sha256`, `core` + `ai-edge-litert` + `torch-export` locked versions, and manifest evaluation seed — excluding CPU worker count), verified CAS cache lookup/restore for `evaluation.json` and `summary.md` (rewriting `run_id = active_run_id` and re-rendering `summary.md` when restoring across distinct run IDs so `evaluation.json.run_id == active_run_id` always holds), `--force` bypass, and chronological `rerun_comparison` (by `timestamp_utc`) in `packages/core/src/edgeforge_core/stages/evaluate.py`
- [X] T034 [US4] Implement atomic CAS promotion (`evaluation.json`, `summary.md`), atomic `manifest.json` commit, failure-scoped temp/scratch cleanup (`ArtifactStore.cleanup_scratch_dir`), and atomic `error.json` + `stage.log` persistence emitting actionable `StructuredError` payloads without raw tracebacks in `packages/core/src/edgeforge_core/stages/evaluate.py`

**Checkpoint**: All four user stories work independently and pass all acceptance scenarios.

---

## Phase 7: Polish & Cross-Cutting Concerns

**Purpose**: Strengthen static import-boundary and security tests and execute all repository and package validation gates.

- [X] T035 [P] Extend static AST import-boundary tests in `packages/core/tests/unit/test_import_boundaries.py` to assert `eval_metrics.py`, `eval_dataset.py`, and `stages/evaluate.py` are scanned and strictly free of `tensorflow`, `ai_edge_litert`, `tflite_runtime`, `torch`, and web imports, and verify `shell=False` plus complete strict type annotations across all new `src/` and `tests/` files
- [X] T036 Run full validation gates (`make contracts-check` at repository root, `ruff check src tests`, `mypy --strict src tests`, and `pytest -m "not slow and not gpu and not hardware"`) per [quickstart.md](quickstart.md)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: Starts immediately. `T001`–`T002` land the prerequisite additive `1.3.0` commit in `../../contracts/` (`make contracts-check` MUST pass before `packages/core` implementation commits). `T003`–`T004` configure `ai-edge-litert` in `core` and root `.gitignore` dataset hygiene.
- **Foundational (Phase 2)**: Depends on Phase 1 completion — BLOCKS all user stories (`T005`–`T008`).
- **User Stories (Phases 3–6)**: All depend on Foundational (Phase 2).
  - **US1 (Phase 3, P1)**, **US2 (Phase 4, P1)**, and **US3 (Phase 5, P1)** are co-equal P1 pillars: their leaf modules (`eval_metrics.py` in `T014`, `torch_eval_worker.py` in `T015`, `eval_dataset.py` in `T021`, `data/README.md` + fetch scripts in `T022`–`T025`, `litert_eval_worker.py` in `T029`) and unit/contract test suites can be built in parallel, then wired into `stages/evaluate.py` (`T016` -> `T026` -> `T030`) and exposed via `facade.py` / `cli.py` (`T017`–`T018`).
  - **US4 (Phase 6, P2)**: Builds on `stages/evaluate.py` (`T016`/`T026`/`T030`) to add canonical `stage_input_hash` caching, `--force`, chronological `rerun_comparison`, and atomic failure isolation (`T031`–`T034`).
- **Polish (Phase 7)**: Depends on Phases 3–6 completion (`T035`–`T036`).

### User Story Dependencies

- **User Story 1 (P1)**: Depends on Phase 2; delivers core classification evaluation metrics, `torch_eval_worker`, stage orchestrator, `facade.py`, and `edgeforge evaluate` CLI.
- **User Story 2 (P1)**: Depends strictly on Phase 2 for `eval_dataset.py`, `data/README.md`, and `data/scripts/*.py` (`T019`–`T025`), then integrates pre-flight disjointness and fallback provenance into `stages/evaluate.py` (`T026`).
- **User Story 3 (P1)**: Depends strictly on Phase 2 for `litert_eval_worker.py` (`T027`, `T029`), then integrates `ProcessPoolExecutor(spawn)` and `stderr` progress into `stages/evaluate.py` (`T030`).
- **User Story 4 (P2)**: Depends on Phase 2 + `stages/evaluate.py` (`US1`–`US3`); independently tested via `test_evaluate_resumability.py` and `test_evaluate_failures.py`.

### Within Each User Story

- Contract, unit, and integration tests MUST be written and observed failing before implementing production modules.
- Leaf pure-Python / worker modules (`eval_metrics.py`, `eval_dataset.py`, `torch_eval_worker.py`, `litert_eval_worker.py`) precede orchestrator wiring (`stages/evaluate.py`).
- Orchestrator precedes public facade (`facade.py`) and CLI (`cli.py`).

---

## Parallel Examples

### Parallel Example: Phase 1 Prerequisite Contracts & Setup

```bash
# Author both additive 1.3.0 contract updates, core dependency pins, and .gitignore rules in parallel:
Task: "T001 Update run-record 1.2.0 -> 1.3.0 in ../../contracts/run-record/"
Task: "T002 [P] Update core-facade 1.2.0 -> 1.3.0 in ../../contracts/core-facade/"
Task: "T003 [P] Pin ai-edge-litert in packages/core/pyproject.toml, toolchain.lock, and setup_venvs.sh"
Task: "T004 [P] Update ../../.gitignore to exclude datasets under data/"
```

### Parallel Example: Phase 2 Foundational Models & Fixtures

```bash
# Implement evaluation schemas and shared fixtures in parallel before runner wiring:
Task: "T005 [P] Add EvaluationReport & provenance models in packages/core/src/edgeforge_core/provenance.py"
Task: "T006 [P] Add EvaluateCliData & EvaluateCliEnvelope in packages/core/src/edgeforge_core/errors.py"
Task: "T008 [P] Add labeled synthetic classification dataset fixtures in packages/core/tests/conftest.py"
```

### Parallel Example: P1 Leaf Modules Across US1, US2 & US3

```bash
# Build all independent leaf modules and dataset fetch scripts in parallel once Phase 2 completes:
Task: "T014 [P] [US1] Implement classification metrics & summary renderer in packages/core/src/edgeforge_core/eval_metrics.py"
Task: "T015 [P] [US1] Implement torch-export source FP32 worker in packages/core/src/edgeforge_core/workers/torch_eval_worker.py"
Task: "T021 [P] [US2] Implement labeled dataset loader & disjointness checker in packages/core/src/edgeforge_core/eval_dataset.py"
Task: "T022 [P] [US2] Author ../../data/README.md"
Task: "T023 [P] [US2] Implement ../../data/scripts/fetch_imagenette.py"
Task: "T024 [P] [US2] Implement ../../data/scripts/fetch_imagenetv2.py"
Task: "T025 [P] [US2] Implement ../../data/scripts/prepare_imagenet1k_subset.py"
Task: "T029 [P] [US3] Implement CPU LiteRT process-pool worker in packages/core/src/edgeforge_core/workers/litert_eval_worker.py"
```

---

## Implementation Strategy

### MVP First (P1 Core Evaluation Pipeline — US1 + US2 + US3)

1. Complete Phase 1 (`T001`–`T004`): land the dedicated repo-root additive `1.3.0` `contracts/` commit (`make contracts-check` passing), pin `ai-edge-litert` in `core`, and harden `.gitignore`.
2. Complete Phase 2 (`T005`–`T008`): typed evaluation schemas, `TorchEvalWorkerRequest` subprocess runner, and shared labeled synthetic dataset fixtures.
3. Build P1 leaf modules in parallel (`eval_metrics.py`, `torch_eval_worker.py`, `eval_dataset.py`, `data/` docs & fetch scripts, `litert_eval_worker.py`), then wire `stages/evaluate.py`, `facade.py`, and `cli.py` (`T009`–`T030`).
4. **STOP and VALIDATE**: Run `pytest -m "not slow and not gpu and not hardware"` across all P1 contract, unit, real LiteRT CPU pool, dataset hygiene, and tiny-CNN integration tests to confirm `evaluation.json`, conversion vs. quantization drop math, disjointness fail-fast, fallback dataset labels, and deterministic CPU-only evaluation pass end-to-end.

### Incremental Delivery

1. Add Phase 6 (`US4`: `T031`–`T034`) for canonical `stage_input_hash` caching, worker-count-invariant cache reuse, `--force`, chronological `rerun_comparison`, and atomic failure isolation.
2. Complete Phase 7 (`T035`–`T036`): strengthen static AST import-boundary checks (confirming zero `tensorflow`/`ai_edge_litert`/`torch` imports in orchestrator/FlatBuffer modules) and run `make contracts-check`, `ruff`, `mypy --strict`, and fast `pytest` (plus `@pytest.mark.slow` `mobilenetv2_035_96` evaluation on demand).

---

## Notes

- All `[P]` tasks operate on disjoint files with zero unfulfilled dependencies.
- Every constrained entity field in [data-model.md](data-model.md) is explicitly cited in its implementing task (`T005`, `T006`, `T021`).
- Default fast CI runs `pytest -m "not slow and not gpu and not hardware"` using fixture-based tests and real `ai-edge-litert` CPU process-pool unit tests; real `mobilenetv2_035_96` evaluation is isolated behind `@pytest.mark.slow` (and `@pytest.mark.gpu` for CUDA source baseline runs).


---

## Phase 8: Convergence

- [X] T037 CRITICAL: Format all `edgeforge_core` source, test, and dataset script files with `ruff format` and verify `ruff format --check src tests ../../data/scripts` exits 0 per Core Constitution IX (contradicts)
- [X] T038 Fix `../../data/scripts/prepare_imagenet1k_subset.py` so materialized ImageNet-1k subset files reside strictly inside `dest/train/` and `dest/val/` (compatible with the `is_relative_to` path-traversal guard in `eval_dataset.py` and `calibration.py`), align `../../data/README.md` with the default materialization behavior, and add an end-to-end test in `packages/core/tests/unit/test_eval_dataset.py` verifying a subset generated by `prepare_imagenet1k_subset.py` loads with `is_fallback_dataset == False` per FR-007 / US2/AC4 (contradicts)
- [X] T039 Allowlist `EDGEFORGE_FORCE_SOURCE_CPU` in `_ALLOWED_AMBIENT_ENV_KEYS` inside `packages/core/src/edgeforge_core/stages/runner.py` so `torch_eval_worker` honors CPU override in tests, and add unit test coverage in `packages/core/tests/unit/test_subprocess_runner.py` for `run_torch_eval_worker` env forwarding and `"evaluate_source_fp32" -> "evaluate"` error-stage mapping per plan: contracts/eval-worker-protocol.md §1.3 / FR-002 (partial)
- [X] T040 Enable deterministic CUDA seeding and CuDNN flags (`torch.cuda.manual_seed_all(seed)`, `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`) when CUDA is available/selected in `packages/core/src/edgeforge_core/workers/__init__.py` (or `workers/torch_eval_worker.py`) and add a unit test verifying deterministic CUDA configuration per plan: contracts/eval-worker-protocol.md §1.3 / US3/AC3 (partial)
- [X] T041 Support per-mode `quantize_<mode>/manifest.json` discovery fallback in `_resolve_run_variants` inside `packages/core/src/edgeforge_core/stages/evaluate.py` when aggregate `quantize/manifest.json` is absent, and add an integration test in `packages/core/tests/integration/test_evaluate_tiny_cnn.py` verifying evaluation of partial quantized variant subsets (e.g. `fp32` + `fp16` + `int8_full` without `int8_dynamic`, and `fp32`-only) without fabricating missing variants per spec: Edge Cases (Subset of quantized variants) / FR-003 (partial)
