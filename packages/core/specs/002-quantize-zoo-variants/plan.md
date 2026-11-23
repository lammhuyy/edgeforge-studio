# Implementation Plan: Quantize Converted Zoo Model into Precision Variants

**Branch**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/002-quantize-zoo-variants/spec.md` and technical constraints: continue the established subprocess-stage design where quantization runs in the isolated `tf-convert` environment as a subprocess stage; float-op detection and quantization-parameter checks read the `.tflite` FlatBuffer directly in the `core` environment with zero TensorFlow import; CI uses the tiny CNN fixture with a small synthetic disjoint calibration set; real `mobilenetv2_035_96` quantization is marked `@pytest.mark.gpu` and `@pytest.mark.slow`; explicitly state contracts consumed and produced.

## Summary

Implement the standalone `edgeforge quantize <model_id>` CLI command and `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` entrypoint to quantize a converted zoo model into `fp16`, `int8_dynamic`, `int8_full`, and optional `int8_full_floatio` `.tflite` variants while keeping `fp32` as the untouched baseline from `convert`. Before launching any quantization work, the orchestrator in `core` verifies the prior `convert` baseline, validates calibration bounds (`100..300`, default `200`, fixed seed), enforces strict byte-hash and sample-ID disjointness between calibration and evaluation sets, and preprocesses calibration and sanity-check samples strictly through the existing single manifest-driven preprocessing path (`golden-vectors`). Each requested mode executes as an independent `shell=False` subprocess stage inside `tf-convert` (`edgeforge_core.workers.tf_quantize_worker`) communicating via temp files and JSON-lines on `stdout`. Back in `core`—with zero TensorFlow imports—a pure-Python TFLite v3 FlatBuffer reader (`edgeforge_core.tflite_flatbuffer`) verifies output dtypes, I/O and weight quantization parameters (`scale > 0`, finite, zero-point in dtype range), and detects any remaining floating-point operators ("quantization leak"), enforcing the manifest's `flag` or `fail` leak policy and assigning honest `mcu_deployable` verdicts and compression ratios versus FP32. INT8 variants additionally pass a deterministic FP32-vs-INT8 output correlation sanity check explicitly labeled as a sanity check (not an accuracy claim). Each mode writes an atomic CAS `.tflite` artifact and `run-record`-compliant stage manifest keyed by canonical input hash (`--force` overrides), isolating failures so a broken mode emits a structured error without damaging sibling modes.

## Technical Context

**Language/Version**: Python 3.11 across all three isolated environments (`core`, `torch-export`, `tf-convert`)

**Primary Dependencies**:
- `core` environment: `typer`, `pydantic>=2.0`, `PyYAML`, `numpy`, `Pillow` (lightweight image decoding for real calibration datasets alongside native `.npy`), `jsonschema[format-nongpl]`, `referencing` (dev: `pytest`, `mypy`, `ruff`). Zero web frameworks; zero TensorFlow / TFLite runtime imports (`tflite_flatbuffer.py` uses Python stdlib `struct`).
- `tf-convert` subprocess venv (pinned in `toolchain.lock`): `tensorflow==2.18.0`, `onnx2tf==1.26.3`, `tf-keras==2.18.0`, `onnx==1.17.0`, `onnxruntime==1.19.2`, `numpy==1.26.4`, `pydantic==2.9.2`, `PyYAML==6.0.2`.

**Storage**: File-based content-addressed artifact store (`artifacts/.cas/sha256/`) and per-stage run directories (`artifacts/<model_id>/<run_id>/quantize_<mode>/` and `artifacts/<model_id>/<run_id>/quantize/`) committed via same-filesystem temp files + `os.fsync` + atomic `os.replace`.

**Testing**: `pytest` (default fast CI suite `-m "not gpu and not slow"` uses the tiny CNN fixture with a 100-image synthetic disjoint calibration set, deliberately overlapping datasets, and deliberately leaky models; real `mobilenetv2_035_96` quantization is marked `@pytest.mark.gpu` and `@pytest.mark.slow`), `mypy --strict`, `ruff`.

**Target Platform**: Linux host workstation & headless Linux CI runners (offline-capable once weights, datasets, and venvs are provisioned).

**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`).

**Performance Goals**: Default fast CI test suite (unit + contract + tiny-CNN 4-mode quantization + leak/overlap failure tests + resumability) completes in `<30s`; cache-hit re-run skips all modes in `<1s`; direct FlatBuffer inspection in `core` completes in `<50ms` per model.

**Constraints**: Zero FastAPI/web imports or dependencies in `edgeforge_core`; zero TensorFlow/LiteRT imports in `core` (strictly enforced by AST boundary tests); all subprocess invocations pass explicit argument lists (`shell=False`); zero model weights or real datasets committed to git; strict `mypy --strict` and `ruff` compliance.

**Scale/Scope**: 4 quantization modes (`fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`) executing as 4 independent sub-stages + 1 aggregate `quantize` stage; calibration range `100..300` images (default `200`); 4 cross-component contracts (2 consumed, 2 produced/extended via a prerequisite additive `1.2.0` repo-root commit).

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
|----------|-----------|------------------|
| **`zoo-manifest`** (`../../contracts/zoo-manifest/`) | **Consumed** (+ additive `1.2.0`) | Consumes `quantization.default_modes`, `quantization.io_type`, `datasets.calibration`, `datasets.evaluation`, `preprocess`, `input`; adds optional `1.2.0` fields `quantization.leak_policy` (`"flag"` \| `"fail"`, default `"flag"`), `quantization.correlation_min` (default `0.90`), and `"int8_full_floatio"` mode enum entry. |
| **`golden-vectors`** (`../../contracts/golden-vectors/`) | **Consumed** (`1.0.0`, unchanged) | Consumes both `preprocess-vector.schema.json` (single preprocessing path for calibration/sanity samples) and `quantize-vector.schema.json` (affine float-to-INT8 quantization math verified against `quantize-vector--affine-int8.json`). |
| **`run-record`** (`../../contracts/run-record/`) | **Produced & Changed** (additive `1.2.0`) | Emits per-mode manifests (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and aggregate `quantize/manifest.json` under `artifacts/<model_id>/<run_id>/<stage>/manifest.json`. Adds additive per-mode `stage` enum entries and optional typed `variants[]` (`file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `float_ops_detected`, `correlation_sanity`) to `manifest.schema.json`. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Produced & Changed** (additive `1.2.0`) | Exposes `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` and `edgeforge quantize --json`. Adds `"int8_full_floatio"` plus optional per-variant deployability/compression/inspection fields and `manifest` to `cli-quantize.schema.json`, and per-mode `quantize_*` stage enum entries to `structured-error.schema.json`. |

> **Contract-First Gate (Root Principle I)**: Before landing any `packages/core` implementation commits, land one dedicated repo-root `contracts/` commit bumping `run-record`, `core-facade`, and `zoo-manifest` from `1.1.0` to `1.2.0` (strictly additive, backward-compatible with all `1.0.0`/`1.1.0` fixtures) and verify `make contracts-check` passes across all contract packages. See [contracts/contract-traceability.md](contracts/contract-traceability.md) for the exact schema diff.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | Dedicated repo-root `contracts/` commit (`1.1.0 -> 1.2.0`) lands first for `run-record`, `core-facade`, and `zoo-manifest` with producer + consumer contract tests and `make contracts-check`. |
| **II. Honesty & Claim Discipline** | PASS | INT8-vs-FP32 correlation explicitly carries `"sanity_check_only_not_accuracy_claim"` (never claimed as benchmark accuracy); `mcu_deployable` states operator/dtype quantization status honestly (`fp16` & `int8_dynamic` flagged `false`; `int8_full_floatio` flagged `false` with partial MCU suitability reason); missing calibration data never silently falls back to noise; CPU inference never claims GPU acceleration. |
| **III. Core Independence** | PASS | `edgeforge quantize` runs completely headless via Typer CLI and `edgeforge_core.facade.run_stage` with zero `edgeforge_api` or `web` dependencies. |
| **IV. Reproducibility & Provenance** | PASS | Every mode stage and aggregate `quantize` manifest records input/output SHA-256 digests, calibration provenance digest, pinned `toolchain.lock` versions, parameters, RNG seed, git SHA + dirty flag, UTC ISO-8601 timestamp, duration, and `rerun_comparison`. |
| **V. File & Schema Boundaries Only** | PASS | Only `contracts/` schemas and artifact files cross component boundaries; internal FlatBuffer reader, calibration loader, and worker protocol remain strictly private. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | Zero weights or real datasets committed to git; CI synthesizes tiny CNN weights and 100-sample disjoint synthetic calibration sets inside `tmp_path`. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default CI (`-m "not gpu and not slow"`) exercises unit, contract, tiny-CNN 4-mode quantization, overlap/leak failures, and resumability; real `mobilenetv2_035_96` quantization carries `@pytest.mark.gpu` and `@pytest.mark.slow`. |
| **VIII. Scope Discipline & Protected Core** | PASS | Strictly scoped to quantization modes, verification, calibration disjointness, and provenance; explicitly excludes real-dataset accuracy evaluation, static MCU profiling, export, QAT, per-layer sensitivity, calibration sweeps, YOLOv8, API, web, and Pi. |
| **IX. Security Baseline** | PASS | All subprocess calls use explicit argument lists (`shell=False`); `SAFE_ID_PATTERN` guards `model_id` / `run_id`; no path traversal in dataset or artifact paths. |

### Component Constitution (`packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | Zero web/ASGI packages in `pyproject.toml`; AST boundary tests block web imports across `src/edgeforge_core/`. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | `tensorflow` and `onnx2tf` execute exclusively inside `tf-convert` via `edgeforge_core.workers.tf_quantize_worker` (`shell=False`, temp files + JSON-lines `stdout`); pinned in `toolchain.lock`. |
| **III. Single Manifest-Driven Preprocessing** | PASS | Calibration and sanity-check samples preprocess exclusively through `edgeforge_core.preprocess.preprocess_image_array`; affine quantization verified against `golden-vectors`. |
| **IV. Direct FlatBuffers Static Profiling** | PASS | `edgeforge_core.tflite_flatbuffer` parses `.tflite` v3 FlatBuffers directly via Python stdlib `struct` in `core` with zero TensorFlow/LiteRT imports (verified by AST import-boundary test). |
| **V. Honest, Segregated Arena Estimates** | N/A | Static SRAM/Flash arena profiling is out of scope for `002-quantize-zoo-variants`. |
| **VI. Data-Driven TFLM Compatibility** | N/A | TFLM operator catalog analysis is out of scope for `002-quantize-zoo-variants`. |
| **VII. Content-Addressed Atomic Store** | PASS | Every `.tflite` variant, report, and manifest writes to a same-filesystem temp file + `os.fsync` + `os.replace` into CAS & run dir; failed modes clean temp files, write `error.json`, and leave zero partial artifacts. |
| **VIII. Actionable Conversion Failures** | PASS | Failed modes emit `StructuredError` with failing `stage`, `op_name_if_known`, bounded `log_excerpt`, and `remediation` without raw tracebacks, leaving sibling modes undamaged. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | All new `src/` and `tests/` files enforce `from __future__ import annotations`, `mypy --strict`, `ruff`, JSON-lines worker logging, per-stage timings, seeded deterministic calibration/sanity checks, and per-mode `stage_input_hash` caching (`--force` overrides). |
| **X. Strict Public Surface** | PASS | Public surface remains strictly `edgeforge_core.facade` and `edgeforge` CLI `--json` conforming to `../../contracts/core-facade/`. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 design artifacts ([research.md](research.md), [data-model.md](data-model.md), [contracts/contract-traceability.md](contracts/contract-traceability.md), [contracts/subprocess-stage-protocol.md](contracts/subprocess-stage-protocol.md), [quickstart.md](quickstart.md)) comply with every root and component principle with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
specs/002-quantize-zoo-variants/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 technical decisions
├── data-model.md                            # Phase 1 entities, schemas, isolation state machine
├── quickstart.md                            # Phase 1 validation & runnable verification guide
├── checklists/
│   └── requirements.md                      # Specification quality checklist
└── contracts/
    ├── contract-traceability.md             # Consumed & produced contracts + 1.2.0 additive delta
    └── subprocess-stage-protocol.md         # Internal tf_quantize_worker request & JSON-lines IPC
```

### Source Code (`packages/core` + prerequisite root `contracts/`)

```text
../../contracts/                             # Prerequisite dedicated additive 1.2.0 commit first
├── run-record/schemas/manifest.schema.json  # + quantize_* stages & optional variants[]
├── core-facade/schemas/
│   ├── cli-quantize.schema.json             # + int8_full_floatio, deployability/compression, manifest
│   └── structured-error.schema.json         # + quantize_* stages
└── zoo-manifest/schemas/
    └── model-manifest.schema.json           # + int8_full_floatio, leak_policy, correlation_min

packages/core/
├── pyproject.toml                           # Add Pillow to core deps (zero web/ML deps)
├── toolchain.lock                           # Pin Pillow in core environment
├── zoo/
│   └── models/
│       └── mobilenetv2_035_96.yaml          # Calibration count 200 (default in [100, 300]), io_type: int8
├── src/
│   └── edgeforge_core/
│       ├── manifest.py                      # Extend QuantizationSpec (int8_full_floatio, leak_policy, correlation_min)
│       ├── provenance.py                    # Extend StageName (quantize_*), QuantizedVariantRecord, RunStageManifest.variants
│       ├── errors.py                        # Extend ErrorStage (quantize_*), QuantizeCliData, QuantizeCliEnvelope
│       ├── quantize_math.py                 # NEW: golden-vectors affine INT8 quantize/dequantize + Pearson sanity correlation
│       ├── tflite_flatbuffer.py             # NEW: pure-Python TFLite v3 FlatBuffer reader, quant-param & float-op leak checker (zero TF)
│       ├── calibration.py                   # NEW: calibration/eval loader, SHA-256 & sample-ID disjointness check, single-path preprocess
│       ├── stages/
│       │   ├── runner.py                    # Extend WorkerStageName & request runner for tf_quantize_worker
│       │   └── quantize.py                  # NEW: per-mode isolated quantization orchestrator, caching, failure isolation, aggregate manifest
│       ├── workers/
│       │   └── tf_quantize_worker.py        # NEW: isolated tf-convert subprocess worker (FP16, INT8-dyn, INT8-full, INT8-full-floatio + CPU sanity inference)
│       ├── facade.py                        # Wire stage="quantize" (modes, calibration_count, force, seed, run_id)
│       └── cli.py                           # Add `edgeforge quantize <model_id>` (human table & --json)
└── tests/
    ├── conftest.py                          # Extend with synthetic disjoint calibration/eval dataset & leaky-model helpers
    ├── contract/
    │   ├── test_golden_vectors_contract.py  # Extend with quantize-vector--*.json affine INT8 assertions
    │   ├── test_zoo_manifest_contract.py    # Extend with v1.2.0 leak_policy, correlation_min, int8_full_floatio tests
    │   ├── test_run_record_contract.py      # Extend with per-mode & aggregate quantize manifest schema tests
    │   └── test_core_facade_contract.py     # Extend with run_stage("quantize") & `edgeforge quantize --json` ok/error tests
    ├── unit/
    │   ├── test_tflite_flatbuffer.py        # NEW: TFLite v3 FlatBuffer parsing, quant params, float-op leak detection (no TF)
    │   ├── test_calibration.py              # NEW: calibration bounds [100, 300], SHA-256 & sample-ID overlap fail-fast, single preprocess path
    │   ├── test_quantize_math.py            # NEW: affine quantization & correlation sanity edge cases (NaN, Inf, constant vector)
    │   └── test_import_boundaries.py        # Extend to forbid ai_edge_litert/tflite_runtime in core orchestrator & parser
    └── integration/
        ├── test_quantize_tiny_cnn.py        # NEW: fast CI e2e 4-mode quantization on tiny CNN + synthetic calibration set
        ├── test_quantize_failures.py        # NEW: overlap fail-fast, leaky model (flag & fail), sibling mode isolation, missing convert baseline
        ├── test_quantize_resumability.py    # NEW: per-mode input-hash skip, selective calibration invalidation, --force override
        └── test_mobilenetv2_quantize_gpu.py # NEW: @pytest.mark.gpu + @pytest.mark.slow real mobilenetv2_035_96 quantization
```

**Structure Decision**: Continue the `src/`-layout Python 3.11 package architecture established in `001-convert-zoo-fp32`. Place TensorFlow-free analysis (`tflite_flatbuffer.py`, `calibration.py`, `quantize_math.py`) and per-mode orchestration (`stages/quantize.py`) in `core`, while isolating all `tensorflow` / `onnx2tf` / TFLite interpreter work inside `workers/tf_quantize_worker.py` running in the pinned `tf-convert` venv.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
