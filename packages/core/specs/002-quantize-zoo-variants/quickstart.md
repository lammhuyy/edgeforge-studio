# Quickstart Validation Guide: Quantize Converted Zoo Model into TFLite Variants

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Plan**: [plan.md](plan.md)

This guide lists the runnable validation commands proving end-to-end compliance with [spec.md](spec.md), [data-model.md](data-model.md), and [contract-traceability.md](contracts/contract-traceability.md).

---

## 1. Prerequisites

From the repository root (`/home/fablabnnlh/edgeforge-studio`):
- Core Python 3.11 environment provisioned (`.venv/bin/python` with `packages/core` installed in editable mode and dev tools `pytest`, `mypy`, `ruff`).
- Isolated worker environments provisioned under `packages/core/.venvs/torch-export` and `packages/core/.venvs/tf-convert` (pinned in `packages/core/toolchain.lock`).
- No `edgeforge_api` or `web` server running.

---

## 2. Step 1 — Validate Repo-Root Cross-Component Contracts (`1.2.0`)

Verify all 8 contract packages (including the additive `1.2.0` `run-record`, `core-facade`, and `zoo-manifest` updates and `1.0.0` `golden-vectors` fixtures):

```bash
make contracts-check
```

Expected outcome: Exit `0`; all valid fixtures pass and all invalid fixtures are rejected with field-level diagnostics.

---

## 3. Step 2 — Run Static Quality, Typing & Import-Boundary Gates

From `packages/core`:

```bash
../../.venv/bin/ruff check src tests
../../.venv/bin/ruff format --check src tests
../../.venv/bin/mypy src tests
../../.venv/bin/pytest tests/unit/test_import_boundaries.py
```

Expected outcome:
- Zero `ruff` lint/format errors and zero `mypy --strict` errors.
- Static AST boundary checks confirm zero web/API imports anywhere in `edgeforge_core`, zero `tensorflow`/`onnx2tf`/`torch` imports in `core` orchestrator or `tflite_inspector.py`, and explicit `shell=False` on every `subprocess` call.

---

## 4. Step 3 — Run Fast CI Suite (Tiny CNN Fixture, Leak Detection, Disjointness, Resumability)

From `packages/core`:

```bash
../../.venv/bin/pytest -m "not gpu and not slow and not hardware"
```

Expected outcome (`<30s`, offline):
- **Contract tests** (`tests/contract/`): `zoo-manifest`, `golden-vectors` (`preprocess-vector` + `quantize-vector`), `run-record` (`manifest.schema.json` with per-mode stages & `variants`), and `core-facade` (`cli-quantize` + `structured-error`) all validate with zero schema errors.
- **Unit tests** (`tests/unit/`): Direct FlatBuffer inspection (`test_tflite_inspector.py`) validates dtype, `scale > 0`, `zero_point` range, per-channel weights, and float-op leak detection with zero TensorFlow import; calibration verifier (`test_calibration.py`) enforces `[100, 300]` count bounds and fails fast on sample-ID or content-hash overlap.
- **Integration tests** (`tests/integration/`):
  - `test_quantize_tiny_cnn.py`: Converts tiny CNN fixture to FP32, then runs `edgeforge quantize` across `fp16,int8_dynamic,int8_full,int8_full_floatio` (both human and `--json`); verifies all `.tflite` artifacts, compression ratios, MCU deployability verdicts/reasons, zero float ops on `int8_full`, and INT8-vs-FP32 output correlation above threshold.
  - `test_quantize_failures.py`: Verifies fast pre-flight failure on overlapping calibration/evaluation sets, leak handling under both `fail` and `flag` policies on a deliberately leaky model, structured errors without raw tracebacks, and zero damage to sibling modes or partial files in CAS.
  - `test_quantize_resumability.py`: Verifies 100% cache-hit skip on unchanged re-run, full recomputation with `--force`, `rerun_comparison` tracking, and automatic cache invalidation when calibration content or seed changes.

---

## 5. Step 4 — Standalone CLI Smoke Run (Real `mobilenetv2_035_96`, Slow/GPU Tier)

After `edgeforge convert mobilenetv2_035_96` and provisioning disjoint calibration/evaluation images configured in `packages/core/zoo/models/mobilenetv2_035_96.yaml`:

```bash
cd packages/core
../../.venv/bin/edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full
../../.venv/bin/edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full --json
```

Or run the marked real-model integration suite on demand:

```bash
cd packages/core
../../.venv/bin/pytest -m "slow or gpu" tests/integration/test_quantize_mobilenetv2_slow.py
```

Expected outcome:
- One `.tflite` per mode under `artifacts/mobilenetv2_035_96/<run_id>/quantize_<mode>/` plus `manifest.json` and `verification_report.json`, and aggregate `quantize/manifest.json`.
- `fp16` and `int8_dynamic` flagged `mcu_deployable: false` with clear reasons; `int8_full` verified zero float ops and flagged `mcu_deployable: true` (`"all ops INT8"`).
- `--json` output validates cleanly against `contracts/core-facade/schemas/cli-quantize.schema.json`.
