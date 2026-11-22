# Quickstart Validation Guide: `003-evaluate-classification-variants`

**Feature**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

Use this guide after implementation to verify every functional requirement, contract gate, and constitutional principle end-to-end.

---

## 1. Prerequisite: Contract-First Gate (Repo Root)

Verify additive `run-record` (`1.3.0`) and `core-facade` (`1.3.0`) contract updates pass before running core tests:

```bash
cd /home/fablabnnlh/edgeforge-studio
make contracts-check
```

**Expected**: 100% of contract schema and fixture tests pass, including backward compatibility with all `1.0.0`–`1.2.0` fixtures and validation of new `1.3.0` evaluation fixtures.

---

## 2. Fast CI Quality & Fixture Suite (Offline, No Server, No Full TensorFlow in `core`)

Run static typing, linting, import boundaries, contract tests, unit tests, and tiny-fixture integration tests:

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
ruff check src tests
mypy --strict src tests
pytest -m "not slow and not gpu and not hardware"
```

**Expected**:
- Zero `ruff` or `mypy --strict` errors.
- `tests/unit/test_import_boundaries.py` passes (zero web imports; zero `torch`/`tensorflow`/`ai_edge_litert` imports in orchestrator or FlatBuffer modules; `shell=False` on every subprocess call).
- `tests/unit/test_litert_eval_worker.py` verifies real `ai-edge-litert` CPU execution inside `ProcessPoolExecutor` with identical results across `--workers 1` and `--workers 2`.
- `tests/integration/test_evaluate_tiny_cnn.py` runs `convert -> quantize -> evaluate` on the tiny fixture + synthetic disjoint dataset, verifying:
  - `evaluation.json` validates against `contracts/run-record/schemas/evaluation.schema.json`.
  - Conversion loss (source FP32 vs. TFLite FP32) and quantization loss (TFLite FP32 vs. each variant) arithmetic pass exact assertions.
  - `execution_device == "cpu"` and fallback dataset label appears in both `evaluation.json` and `summary.md`.
- `tests/integration/test_evaluate_failures.py` confirms overlapping calibration/eval splits (by content hash or sample ID) fail fast before inference with zero partial artifacts, and non-classification models fail fast with a structured error.
- `tests/integration/test_evaluate_resumability.py` confirms re-running skips inference on cache hit (`cache_hit == true`), `--force` recomputes with identical metrics, and `rerun_comparison` is recorded in `manifest.json`.

---

## 3. Standalone CLI End-to-End Verification (Real `mobilenetv2_035_96` — Marked `@pytest.mark.slow`)

### Step A: Provision Environments & Local Fallback Dataset (Never Committed)

```bash
cd /home/fablabnnlh/edgeforge-studio
make setup-envs
# Match mobilenetv2_035_96.yaml directly (or fetch to data/local/imagenette2 and symlink/point a local manifest copy):
python3 data/scripts/fetch_imagenette.py --dest /var/lib/edgeforge/datasets/imagenette2
```

Verify `git status` shows zero untracked dataset or weight files.

### Step B: Run Headless CLI Pipeline (`convert -> quantize -> evaluate`)

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
edgeforge convert mobilenetv2_035_96 --run-id run_eval_demo
edgeforge quantize mobilenetv2_035_96 --run-id run_eval_demo --modes fp16,int8_dynamic,int8_full
edgeforge evaluate mobilenetv2_035_96 --run run_eval_demo
```

**Expected**:
- Progress updates stream to `stderr` during CPU process-pool TFLite evaluation.
- Terminal prints a readable summary table showing:
  - Dataset provenance banner explicitly flagging Imagenette2 as a fallback dataset.
  - Explicit `TFLite execution: CPU only` notice.
  - Conversion loss (PyTorch FP32 vs. TFLite FP32) separately from quantization loss (TFLite FP32 vs. `fp16`, `int8_dynamic`, `int8_full`).
  - Top-1, Top-5, absolute drop (pp), relative drop (%), size (KB/MB), compression ratio, wall time (s), and MCU deployability.
- Artifacts committed atomically under `artifacts/mobilenetv2_035_96/run_eval_demo/evaluate/`:
  - `evaluation.json` (schema-valid `run-record` v1.3.0)
  - `summary.md` (readable comparison summary)
  - `manifest.json` (complete stage provenance)

### Step C: Verify `--json` Mode & Instant Cache Hit on Re-Run

```bash
edgeforge evaluate mobilenetv2_035_96 --run run_eval_demo --json | python3 -m json.tool
```

**Expected**:
- Standard output is a single valid JSON document conforming to `contracts/core-facade/schemas/cli-evaluate.schema.json` (zero stray text or progress output on `stdout`).
- Second invocation skips inference via matching `stage_input_hash` and returns identical metrics.

### Step D: Run Marked Slow MobileNetV2 Evaluation Test (On Demand)

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
pytest -m "slow" tests/integration/test_mobilenetv2_evaluate_slow.py
```
