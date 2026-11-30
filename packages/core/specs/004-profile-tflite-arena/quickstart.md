# Quickstart Validation Guide: `004-profile-tflite-arena`

**Feature**: `004-profile-tflite-arena` | **Date**: 2026-11-23 | **Spec**: [spec.md](spec.md)

Use this guide after implementation to verify every functional requirement, contract gate, and constitutional principle end-to-end.

---

## 1. Prerequisite: Contract-First Gate (Repo Root)

Verify additive `run-record` (`1.4.0`) and `core-facade` (`1.4.0`) contract updates and the `lower_bound <= planned_estimate` semantic validator pass before running core tests:

```bash
cd /home/fablabnnlh/edgeforge-studio
make contracts-check
```

**Expected**: 100% of contract schema, self-test, and valid/invalid fixture checks pass offline, including backward compatibility with all `1.0.0`–`1.3.0` fixtures and validation of the new `1.4.0` static profile fixtures.

---

## 2. Fast CI Quality, TensorFlow-Free & Synthetic Graph Suite (Offline, No Server)

Run strict typing, linting, import boundaries, TensorFlow-absence checks, contract suites, and synthetic/converted fixture tests:

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
ruff check src tests
mypy --strict src tests
pytest -m "not slow and not gpu and not hardware"
```

**Expected**:
- Zero `ruff` or `mypy --strict` errors across all files (including vendored `src/edgeforge_core/_tflite_schema/`).
- `tests/unit/test_import_boundaries.py` passes (zero web imports; zero `tensorflow`, `ai_edge_litert`, `tflite_runtime`, or `torch` imports in `tflite_flatbuffer.py`, `arena_estimator.py`, `profile_report.py`, `stages/profile.py`, or `_tflite_schema/`).
- `tests/unit/test_profile_no_tensorflow.py` passes (blocking `tensorflow`, `tflite_runtime`, and `ai_edge_litert` via `sys.meta_path` and asserting none are present in `sys.modules` before or after profiling).
- `tests/unit/test_arena_estimator.py` verifies exact 0-byte match against hand-computed peaks on synthetic **linear chain**, **residual branch**, **greedy fragmentation**, and **concatenation** `.tflite` graphs, strict `lower_bound <= planned_estimate`, and 16-byte alignment on unaligned tensor sizes.
- `tests/contract/test_run_record_contract.py` and `tests/contract/test_core_facade_contract.py` validate `profile.json`, `manifest.json`, `run_stage(..., "profile")`, `get_profile(...)`, and `edgeforge profile --json` (both success and structured-error envelopes).

---

## 3. Standalone CLI Verification on a `.tflite` File

Profile any `.tflite` model directly with zero API/web server and zero TensorFlow dependency:

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
edgeforge profile /path/to/model.tflite
```

Check machine-readable `--json` output and custom output path:

```bash
edgeforge profile /path/to/model.tflite --output /tmp/model.profile.json --json | python3 -m json.tool
```

Verify malformed input fails cleanly with zero partial artifacts:

```bash
printf 'NOT_TFLITE' > /tmp/broken.tflite
edgeforge profile /tmp/broken.tflite --output /tmp/broken.profile.json --json
```

**Expected**:
- Human mode prints model metadata, separate Flash `"estimate"`, both labeled arena `"estimate"` rows (`lower_bound` and `planned_estimate` with `16`-byte alignment), persistent/scratch buffer notes, CMSIS-NN scratch & interpreter overhead caveats, per-operator table (highlighting peak operator, output bytes, live-set bytes, MACs, FLOPs), and tensor table (shape, dtype, quantization `scale`/`zero_point`/`per_channel`, buffer size).
- `--json` emits a single JSON envelope conforming to `contracts/core-facade/schemas/cli-profile.schema.json` with zero stray text on `stdout`.
- `/tmp/broken.profile.json` is never created on failure, and `stderr` / `--json` returns a structured error with `stage == "profile"` and zero raw tracebacks.

---

## 4. Pipeline Run Profiling & Documentation Inspection

Run against an existing converted/quantized run in the artifact store (headless CLI):

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
edgeforge profile tiny_cnn_nhwc_test --run <run_id> --variant int8_full --json
```

Inspect documented assumptions at [../../../../docs/ARENA_ESTIMATOR.md](../../../../docs/ARENA_ESTIMATOR.md) and vendored schema provenance at `packages/core/src/edgeforge_core/_tflite_schema/SCHEMA_VERSION.md`.

**Expected**:
- `artifacts/<model_id>/<run_id>/profile/<variant>/profile.json`, `summary.md`, and `artifacts/<model_id>/<run_id>/profile/manifest.json` are committed atomically and pass `run-record` v1.4.0 validation.
- Re-running without `--force` hits `stage_input_hash` cache cleanly.
- `docs/ARENA_ESTIMATOR.md` explicitly documents liveness bounds, greedy-by-size ordering and tie-breaking, 16-byte alignment, 16-byte/tensor overhead assumption, persistent/scratch buffer rules, CMSIS-NN/interpreter exclusions, and MACs/FLOPs equations.

---

## 5. Optional (Cuttable P3): Empirical TFLite Micro Arena Comparison

Only if TFLite Micro measurement toolchain is available locally (excluded from default CI):

```bash
cd /home/fablabnnlh/edgeforge-studio/packages/core
python3 scripts/validate_arena_tflm.py --output artifacts/tflm_arena_validation.json
```

**Expected**: Reports static `lower_bound`, static `planned_estimate`, measured TFLM arena bytes, and exact signed/percentage error for >=2 small models in `artifacts/tflm_arena_validation.json`, cited honestly in `docs/ARENA_ESTIMATOR.md` regardless of whether error exceeds +/-15%.
