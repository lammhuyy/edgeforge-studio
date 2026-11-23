# Quickstart Validation Guide: `002-quantize-zoo-variants`

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Plan**: [plan.md](plan.md)

## 1. Prerequisites & Contract-First Gate

1. Ensure the prerequisite additive `1.2.0` contract updates (`run-record`, `core-facade`, `zoo-manifest`) are committed at repository root and validate cleanly:
   ```bash
   # From repository root (/home/fablabnnlh/edgeforge-studio)
   make contracts-check
   ```
2. Ensure isolated Python 3.11 virtual environments matching `packages/core/toolchain.lock` (`core`, `torch-export`, `tf-convert`) are provisioned (`make setup-envs` inside `packages/core`). Notice TensorFlow MUST NOT be installed in `core`.

---

## 2. Fast CI Verification Suite (Tiny CNN + Synthetic Disjoint Calibration Set)

Run from `/home/fablabnnlh/edgeforge-studio/packages/core`:

```bash
# Default CI suite: unit + contract + golden-vectors + tiny-CNN quantize + failures + resumability
pytest -m "not gpu and not slow"
```

Expected verified outcomes in the fast suite:
1. **Golden Vectors Contract (`FR-005`)**: Both `preprocess-vector--*.json` and `quantize-vector--*.json` (affine INT8 quantization parity) pass 100% of assertions.
2. **Direct FlatBuffer Inspection Without TensorFlow (`FR-007`, `FR-008`)**: Unit tests parse real TFLite v3 FlatBuffers in `core` (with static import boundary checks proving zero `tensorflow`/`ai_edge_litert` imports), validating output dtypes, `scale > 0`, zero-point dtype bounds, and float-operator leak detection under both `flag` and `fail` policies.
3. **Tiny-CNN End-to-End Quantization (`SC-001`, `SC-002`, `SC-005`, `SC-006`)**: Synthesizes the tiny CNN fixture and a 100-sample disjoint synthetic calibration set (plus 20-sample disjoint evaluation set) in `tmp_path`, runs `convert` followed by `quantize --modes fp16,int8_dynamic,int8_full,int8_full_floatio`, and verifies:
   - All 4 `.tflite` artifacts exist in CAS and run stage dirs with file sizes and compression ratios vs. FP32.
   - `fp16` (`mcu_deployable: false`), `int8_dynamic` (`mcu_deployable: false`), `int8_full` (`mcu_deployable: true`, `"all ops INT8"`, zero float ops, valid quant params), `int8_full_floatio` (`mcu_deployable: false`, partial MCU suitability reason).
   - INT8 outputs correlate with FP32 outputs strictly above threshold (explicitly labeled `"sanity_check_only_not_accuracy_claim"`).
   - All per-mode manifests (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`), aggregate `quantize/manifest.json`, and `edgeforge quantize --json` validate against `run-record` v1.2.0 and `core-facade` v1.2.0 schemas.
4. **Negative & Failure-Isolation Tests (`SC-003`, `SC-004`, `SC-007`)**:
   - Deliberately overlapping calibration/evaluation sets (byte-identical file across splits or shared sample ID) fail fast before any quantization starts with zero artifacts created.
   - Deliberately leaky model during `int8_full` is flagged `mcu_deployable: false` with offending float op names under `flag` policy, and fails `quantize_int8_full` with `StructuredError` naming the offending op under `fail` policy while keeping sibling `fp16` and `int8_dynamic` artifacts & manifests undamaged.
   - Calibration counts outside `[100, 300]` and missing prior `convert` runs fail fast with actionable structured errors and zero raw tracebacks.
5. **Resumability & `--force` Override (`SC-007`)**: Re-running with unchanged inputs skips 100% of completed modes (`cache_hit: true`); changing calibration data invalidates only `int8_full`/`int8_full_floatio`; `--force` recomputes all modes and writes `rerun_comparison`.
6. **Static Typing & Linting**:
   ```bash
   mypy --strict src tests && ruff check src tests
   ```

---

## 3. Standalone CLI Usage (Human & `--json`)

```bash
# Prerequisite: produce validated FP32 baseline
edgeforge convert mobilenetv2_035_96 --seed 42

# Quantize into primary precision modes (human-readable table with MCU-deployable verdicts)
edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full

# Include optional Raspberry Pi convenience float-I/O variant with machine-readable JSON output
edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full,int8_full_floatio --json

# Override calibration count (within 100..300) and force recomputation ignoring stage cache
edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full --calibration-count 200 --force --json
```

Expected artifacts written atomically under `artifacts/mobilenetv2_035_96/<run_id>/`:
- `quantize_fp16/{mobilenetv2_035_96_fp16.tflite, quantization_check.json, manifest.json}`
- `quantize_int8_dynamic/{mobilenetv2_035_96_int8_dynamic.tflite, quantization_check.json, correlation_sanity.json, manifest.json}`
- `quantize_int8_full/{mobilenetv2_035_96_int8_full.tflite, quantization_check.json, correlation_sanity.json, manifest.json}`
- `quantize_int8_full_floatio/{mobilenetv2_035_96_int8_full_floatio.tflite, quantization_check.json, correlation_sanity.json, manifest.json}` (when requested)
- `quantize/manifest.json` (aggregate run record referencing all produced variants)

---

## 4. Real MobileNetV2 Quantization Suite (`@pytest.mark.gpu` / `@pytest.mark.slow`)

Run on demand when full `torch-export` + `tf-convert` toolchains are provisioned:

```bash
pytest -m "gpu or slow" tests/integration/test_mobilenetv2_quantize_gpu.py
```

Validates real `mobilenetv2_035_96` (`alpha=0.35`, `96x96`, `io_type: int8`) end-to-end across `convert` and `quantize` (`fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`) with a 200-image disjoint calibration set, asserting zero float ops in `int8_full`, valid per-channel & I/O quantization parameters, positive compression ratios vs. FP32, sanity correlation above threshold, and full `run-record` / `core-facade` schema validation.
