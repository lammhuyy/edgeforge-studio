# Quickstart Validation Guide: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Feature**: `005-mcu-targets-compat` | **Date**: 2026-11-24 | **Plan**: [plan.md](plan.md)

This guide lists the end-to-end validation commands proving every requirement of `005-mcu-targets-compat` works offline without TensorFlow and without any API or web server running.

---

## Prerequisites

- Repository root: `/home/fablabnnlh/edgeforge-studio`
- Core package directory: `/home/fablabnnlh/edgeforge-studio/packages/core`
- Isolated `core` Python 3.11 environment activated (no `tensorflow`, `fastapi`, or `web` server running).

---

## 1. Validate Cross-Component Contracts (Prerequisite `zoo-manifest` v1.3.0)

From repository root:

```bash
make contracts-check
```

**Expected outcome**: All 8 contracts pass, including `zoo-manifest` v1.3.0 (`mcu-target.schema.json` + valid/invalid v1.3 fixtures) and all existing `run-record` v1.4.0 and `core-facade` v1.4.0 fixtures.

---

## 2. Verify Deterministic TFLM Catalog Generation from Source Tree

Regenerate a catalog from a pinned TFLite Micro checkout (or the committed C++ syntax test fixture tree):

```bash
cd packages/core
python scripts/generate_tflm_ops.py \
  --tflm-root tests/fixtures/tflm_tree \
  --tflm-version fixture-v1 \
  --output-dir /tmp/edgeforge_tflm_check
```

**Expected outcome**:
- Emits `/tmp/edgeforge_tflm_check/tflm_ops_fixture-v1.json` containing `tflm_version`, `tflm_supported_ops`, `cmsis_nn_ops` (with dtype and constraint notes), and `source_files_sha256`.
- Running the command twice produces byte-identical JSON output.
- The bundled catalog at `src/edgeforge_core/data/tflm_ops_<version>.json` validates cleanly against `TflmOpsCatalog`.

---

## 3. Validate Committed MCU Target Profiles (`zoo/mcu_targets/*.yaml`)

```bash
cd packages/core
pytest tests/contract/test_zoo_manifest_contract.py tests/unit/test_mcu_targets.py
```

**Expected outcome**:
- All four committed YAML files (`cortex_m4_64k.yaml`, `cortex_m33_256k.yaml`, `cortex_m7_512k.yaml`, `at32f435zmt7.yaml`) validate against `contracts/zoo-manifest/schemas/mcu-target.schema.json` and `McuTargetProfile`.
- `at32f435zmt7.yaml` matches exact datasheet values (`core: M4`, `total_flash_bytes: 4128768`, `total_sram_bytes: 393216`, `reserved_sram_pct: 20`, `cmsis_nn_available: true`, `dsp_available: true`) and cites `https://www.arterychip.com/download/DS/DS_AT32F435_437_V2.12_EN.pdf` in YAML comments.

---

## 4. Run Standalone CLI Profiling Against Multiple MCU Targets

Profile a `.tflite` model against a single target (`cortex_m7_512k`) in human-readable mode and against multiple targets in `--json` mode:

```bash
cd packages/core
edgeforge profile path/to/model.tflite --target cortex_m7_512k
edgeforge profile path/to/model.tflite --target cortex_m4_64k --target at32f435zmt7 --target cortex_m7_512k --json
```

**Expected outcome**:
- Human output shows:
  - Target verdict table (`FITS`, `FITS WITH MARGIN <15%`, or `DOES NOT FIT`), limiting resource (`Flash` or `SRAM`), Flash used vs. budget, SRAM used vs. available (after reserved SRAM deduction), and headroom %.
  - Recorded `tflm_ops_list_version`.
  - Per-operator classification (`OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN`) and compatibility warnings with suggested remediations.
  - Explicit static-analysis-only `"estimate"` disclaimer and Flash/SRAM separation.
- `--json` stdout emits a single valid `core-facade` (`cli-profile.schema.json`) envelope whose `data.profile` validates against `run-record` (`profile.schema.json`).
- Unknown target (e.g., `--target nonexistent_mcu`) exits `1`, emits a structured actionable error listing available targets, and writes zero partial `profile.json`.

---

## 5. Run Full Fast Verification Suite (Unit, Contract, Integration, Static Gates)

```bash
cd packages/core
pytest -m "not slow and not gpu and not hardware"
mypy --strict src tests scripts/generate_tflm_ops.py
ruff check src tests scripts/generate_tflm_ops.py
ruff format --check src tests scripts/generate_tflm_ops.py
```

**Expected outcome**:
- Same model gives different verdicts across `cortex_m4_64k`, `cortex_m33_256k`, `at32f435zmt7`, and `cortex_m7_512k`.
- All boundary cases (`-1 B`, exact limit, `+1 B`, `<15%`, `==15%`) pass with 0 off-by-one discrepancies.
- All compatibility fixtures (`OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN`, custom ops, INT8 float leak, 64-bit tensors, unsupported dtype combos, dynamic shapes) classify as expected with non-empty remediation hints.
- `test_import_boundaries.py` and `test_profile_no_tensorflow.py` prove zero TensorFlow imports, zero web imports, `shell=False`, and strict typing across all modules.
