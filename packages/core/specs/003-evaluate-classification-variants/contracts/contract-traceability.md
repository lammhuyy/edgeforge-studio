# Contract Traceability: `003-evaluate-classification-variants`

**Feature**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## 1. Consumed vs. Produced Cross-Component Contracts

| Contract | Role | Authoritative Path | Schemas & Fixtures Used |
|----------|------|--------------------|-------------------------|
| **`zoo-manifest`** | **Consumed** (unchanged `1.2.0`) | `../../contracts/zoo-manifest/` | `CONTRACT.md`, `schemas/model-manifest.schema.json` (`task`, `source`, `input`, `preprocess`, `output`, `datasets.calibration`, `datasets.evaluation`, `metrics`) |
| **`golden-vectors`** | **Consumed** (unchanged `1.0.0`) | `../../contracts/golden-vectors/` | `CONTRACT.md`, `schemas/preprocess-vector.schema.json`, `schemas/quantize-vector.schema.json` (single manifest preprocessing & affine INT8 I/O quantization/dequantization math) |
| **`run-record`** | **Produced & Changed** (additive `1.2.0 -> 1.3.0`) | `../../contracts/run-record/` | `CONTRACT.md`, `schemas/evaluation.schema.json`, `schemas/manifest.schema.json`, `fixtures/valid/evaluation--*.json`, `fixtures/invalid/evaluation--*.json` |
| **`core-facade`** | **Produced & Changed** (additive `1.2.0 -> 1.3.0`) | `../../contracts/core-facade/` | `CONTRACT.md`, `schemas/cli-evaluate.schema.json`, `schemas/structured-error.schema.json`, `fixtures/valid/cli-evaluate--*.json`, `fixtures/invalid/cli-evaluate--*.json`, Python `edgeforge_core.facade.{run_stage,get_evaluation}` |

---

## 2. Prerequisite Additive `contracts/` Commit (`1.2.0 -> 1.3.0`, Repo Root First)

Per Root Constitution Principle I (**Contract-First Interfaces**), `edgeforge_core` owns `run-record` and `core-facade`, and every schema addition MUST land in a dedicated `contracts/` commit at the repository root (`make contracts-check` green) before implementation code in `packages/core` lands.

Because `evaluation.schema.json` and `cli-evaluate.schema.json` enforce `"additionalProperties": false`, the following strictly additive, backward-compatible `1.3.0` updates are required:

1. **`run-record` (`1.2.0 -> 1.3.0`)** in `../../contracts/run-record/schemas/evaluation.schema.json` and `../../contracts/run-record/CONTRACT.md`:
   - Under `properties.dataset_provenance.properties` (all optional; `required` unchanged):
     - `seed`: `{"type": "integer", "minimum": 0}`
     - `dataset_sha256`: `{"$ref": "#/$defs/sha256"}`
   - Under `properties.conversion_loss.properties` (all optional; `required` unchanged):
     - `source_execution_device`: `{"type": "string", "enum": ["cuda", "cpu"]}`
     - `source_eval_wall_time_sec`: `{"type": "number", "minimum": 0}`
     - `source_metrics`: `{"$ref": "#/$defs/metrics_map"}` (reusing the existing `metrics` object schema with `top1`, `top5`, `mAP@50`, `audio_top1`)
   - Under `$defs.variant_evaluation.properties.variant.enum`:
     - Add `"int8_full_floatio"` alongside `["fp32", "fp16", "int8_dynamic", "int8_full"]`.
   - Keep `execution_device: {"const": "cpu"}` strictly unchanged and keep every existing `required` array unchanged so 100% of `1.0.0`, `1.1.0`, and `1.2.0` fixtures remain valid.
   - Add valid fixture (`evaluation--classification-v1.3-fallback.json`) exercising the additive fields and invalid fixtures (`evaluation--v1.3-invalid-source-device.json` and `evaluation--v1.3-gpu-claim-rejected.json`, after checking existing filenames under `fixtures/invalid/`).

2. **`core-facade` (`1.2.0 -> 1.3.0`)** in `../../contracts/core-facade/schemas/cli-evaluate.schema.json` and `../../contracts/core-facade/CONTRACT.md`:
   - Under `properties.data.oneOf[1].properties` (all optional; `required: ["evaluation_path_rel", "evaluation"]` unchanged):
     - `summary_path_rel`: `{"type": "string", "minLength": 1}`
     - `manifest`: `{"$ref": "https://edgeforge.local/contracts/run-record/manifest.schema.json"}`
   - In `CONTRACT.md`: document optional `workers: int | None = None` keyword parameter on `run_stage(...)` (default `None`, backward-compatible).
   - Add valid fixture (`cli-evaluate--ok-v1.3-with-summary-manifest.json`) and invalid fixture (`cli-evaluate--invalid-empty-summary-path.json`).

All contract updates are verified at repository root via `make contracts-check` before any `packages/core` implementation commits land.

---

## 3. Requirement-to-Contract & Verification Mapping

| Req ID | Feature Requirement | Contract / Artifact | Verification Test |
|--------|---------------------|---------------------|-------------------|
| `FR-001` | Classification Top-1 & Top-5 on manifest evaluation split (count & seed from manifest) | `zoo-manifest`, `run-record` (`evaluation.schema.json`) | `tests/unit/test_eval_metrics.py` + `tests/integration/test_evaluate_tiny_cnn.py` |
| `FR-002` | Separated dual FP32 baselines: source FP32 (`torch-export`, GPU if available) vs. CPU FP32 TFLite (`conversion_loss` vs. `quantization_loss`) | `run-record` (`evaluation.schema.json` v1.3.0) | `tests/unit/test_eval_metrics.py` + `tests/integration/test_evaluate_tiny_cnn.py` |
| `FR-003` | Per-variant metrics, abs drop (pp), rel drop (%), size (bytes / KB / MB), compression ratio, wall time, MCU deployability | `run-record` (`evaluation.schema.json` v1.3.0), `summary.md` | `tests/unit/test_eval_metrics.py` + `tests/integration/test_evaluate_tiny_cnn.py` |
| `FR-004` | CPU-only TFLite evaluation (`execution_device: "cpu"`), never GPU-accelerated; `ProcessPoolExecutor` over `ai-edge-litert`; progress on `stderr`; deterministic across worker counts | `run-record` (`evaluation.schema.json`), `litert_eval_worker.py` | `tests/unit/test_litert_eval_worker.py` + `tests/integration/test_evaluate_tiny_cnn.py` + `tests/unit/test_import_boundaries.py` |
| `FR-005` | Calibration–evaluation disjointness enforced by content hash & sample ID; fail fast before inference | `core-facade` (`structured-error.schema.json`) | `tests/unit/test_eval_dataset.py` + `tests/integration/test_evaluate_failures.py` |
| `FR-006` | Single manifest-driven preprocessing path verified by `golden-vectors` for both source FP32 and TFLite variants | `golden-vectors` (`preprocess-vector`, `quantize-vector`) | `tests/contract/test_golden_vectors_contract.py` + `tests/unit/test_eval_dataset.py` |
| `FR-007` | `data/README.md` + dataset fetch scripts (`fetch_imagenette.py`, `fetch_imagenetv2.py`, `prepare_imagenet1k_subset.py`); datasets never committed | `../../data/README.md`, `../../data/scripts/`, `../../.gitignore` | `tests/unit/test_data_hygiene.py` |
| `FR-008` | Dataset provenance & prominent fallback dataset labeling in `evaluation.json` and human summary | `run-record` (`evaluation.schema.json` v1.3.0), `summary.md` | `tests/unit/test_eval_dataset.py` + `tests/integration/test_evaluate_tiny_cnn.py` |
| `FR-009` | Validated `evaluation.json` + human-readable summary table (CLI stdout & persisted `summary.md`) | `run-record` (`evaluation.schema.json`), `core-facade` (`cli-evaluate.schema.json`) | `tests/contract/test_run_record_contract.py` + `tests/contract/test_core_facade_contract.py` |
| `FR-010` | `run-record` stage `manifest.json` + atomic CAS & run-dir writes; zero partial artifacts on failure | `run-record` (`manifest.schema.json`), `ArtifactStore` | `tests/contract/test_run_record_contract.py` + `tests/integration/test_evaluate_failures.py` |
| `FR-011` | Canonical input-hash stage skipping on re-run; `--force` recomputation + `rerun_comparison` | `manifest.json` (`parameters.cache_hit`, `rerun_comparison`) | `tests/integration/test_evaluate_resumability.py` |
| `FR-012` | Standalone `edgeforge evaluate <model_id> --run <run_id>` (human & `--json`) + `facade.run_stage(..., "evaluate")` + `facade.get_evaluation` + structured errors | `core-facade` (`cli-evaluate.schema.json` v1.3.0, `structured-error.schema.json`) | `tests/contract/test_core_facade_contract.py` + `tests/integration/test_evaluate_failures.py` |
| `FR-013` | Contract-first additive updates & strict scope exclusions (no detection/audio/sweep/profiling/export/API/web/Pi) | `../../contracts/` (`make contracts-check`), `structured-error` on non-classification tasks | `tests/contract/*` + `tests/integration/test_evaluate_failures.py` |
