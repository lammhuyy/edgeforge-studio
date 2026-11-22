# Implementation Plan: Quantize Converted Zoo Model into TFLite Variants

**Branch**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/002-quantize-zoo-variants/spec.md` and technical constraints: continue the established subprocess-stage design (`tf-convert` isolated subprocess stage for quantization); perform float-op detection and quantization-parameter checks by reading the `.tflite` FlatBuffer directly in the `core` environment with zero TensorFlow import; run default fast CI against the tiny CNN fixture with a synthetic disjoint calibration set, marking real `mobilenetv2_035_96` quantization `@pytest.mark.gpu` or `@pytest.mark.slow`; explicitly document contracts consumed and produced.

## Summary

Implement the standalone `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full[,int8_full_floatio]` CLI command and `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` entrypoint to produce verified precision variants from a converted zoo model's FP32 baseline. Pre-flight verification in the lightweight `core` environment enforces calibration count bounds (`100`–`300`, default `200`), verifies strict calibration/evaluation disjointness by canonical path, sample ID, and content SHA-256 hash before any quantization starts, and prepares calibration batches exclusively through the single `golden-vectors`-verified `edgeforge_core.preprocess` path. Each requested mode executes as an isolated, hash-keyed resumable stage (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) invoking a `shell=False` subprocess worker (`edgeforge_core.workers.tf_quantize_worker`) in the pinned `tf-convert` environment via files and JSON-lines on `stdout`. Post-quantization inspection runs purely inside `core` via a zero-dependency, pure-Python FlatBuffer reader (`edgeforge_core.tflite_inspector`) that checks output dtypes, I/O quantization parameters (`scale > 0`, `zero_point` within dtype bounds), per-channel weights, and floating-point operator leaks without importing TensorFlow, enforcing the manifest's `leak_policy` (`fail` or `flag`) and recording file size, compression ratio vs. FP32, sanity-check correlation (explicitly labeled non-accuracy), and `mcu_deployable` verdicts/reasons into atomically written `run-record` stage manifests and `core-facade` JSON envelopes.

## Technical Context

**Language/Version**: Python 3.11 across `core`, `torch-export`, and `tf-convert` environments
**Primary Dependencies**:
- `core` venv: `typer`, `pydantic>=2.7`, `PyYAML`, `numpy`, `jsonschema[format-nongpl]`, `referencing` (dev: `pytest`, `mypy`, `ruff`, `types-PyYAML`); optional `Pillow` for decoding real JPEG/PNG calibration datasets (fast CI uses `.npy`/`.ppm` with zero extra deps); **zero** TensorFlow, LiteRT, `flatbuffers` third-party, or web imports in `core`
- `tf-convert` subprocess venv: `tensorflow==2.18.0`, `onnx2tf==1.26.3`, `tf-keras==2.18.0`, `onnx==1.17.0`, `onnxruntime==1.19.2`, `numpy==1.26.4` (pinned in `packages/core/toolchain.lock`)
**Storage**: File-based content-addressed artifact store (`artifacts/.cas/sha256/`) and per-mode run stage directories (`artifacts/<model_id>/<run_id>/quantize_<mode>/` + aggregate `quantize/manifest.json`) written via same-filesystem temp files + `os.fsync` + atomic `os.replace`
**Testing**: `pytest` (default fast CI suite uses the tiny CNN fixture with a synthetic disjoint calibration set of `>=100` compact `.npy` samples, real `TFL3` FlatBuffer binaries, deliberately overlapping dataset tests, and a deliberately leaky model fixture; real `mobilenetv2_035_96` quantization marked `@pytest.mark.slow` / `@pytest.mark.gpu`), `mypy --strict`, `ruff`
**Target Platform**: Linux host workstation & Linux CI runners (headless standalone CLI, offline-capable)
**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`)
**Performance Goals**: Default fast CI suite (unit + contract + tiny-CNN multi-mode quantization + leak/overlap failure tests + cache-hit resumability) completes in `<30s`; cache-hit re-run completes in `<1s`
**Constraints**: Zero FastAPI/web imports in `edgeforge_core`; zero TensorFlow/LiteRT imports in `core` orchestrator or `.tflite` FlatBuffer inspector; all heavy framework calls run in isolated `shell=False` subprocesses communicating via files + `stdout` JSON-lines; zero model weights or datasets committed to git; strict `mypy --strict` and `ruff` compliance
**Scale/Scope**: 4 quantization modes (`fp16`, `int8_dynamic`, `int8_full`, optional `int8_full_floatio`) preserving `fp32` baseline; calibration sets of `100`–`300` images (default `200`); 4 cross-component contracts (2 consumed, 2 produced)

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
|----------|-----------|------------------|
| **`zoo-manifest`** (`../../contracts/zoo-manifest/`) | **Consumed** | Reads `datasets.calibration`, `datasets.evaluation`, `preprocess`, `quantization.default_modes`, `quantization.io_type`, and `1.2.0` additive optional `int8_full_floatio`, `quantization.leak_policy` (`"fail" \| "flag"`, default `"fail"`), and `quantization.sanity_correlation_min` (default `0.90`). |
| **`golden-vectors`** (`../../contracts/golden-vectors/`) | **Consumed** | Unchanged (`1.0.0`); verifies single manifest-driven calibration preprocessing (`preprocess-vector`) and affine float-to-int8 quantization math (`quantize-vector`). |
| **`run-record`** (`../../contracts/run-record/`) | **Produced** | Emits atomic per-mode `manifest.json` (`stage` in `quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and aggregate `quantize/manifest.json` with `1.2.0` additive optional `variants` array recording `file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, and `quantization_checks`. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Produced** | Exposes `edgeforge_core.facade.run_stage(..., "quantize", modes=...)` and `edgeforge quantize --json` conforming to `cli-quantize.schema.json` and `structured-error.schema.json` (`1.2.0` additive `int8_full_floatio`, optional variant deployability/compression fields, and per-mode error stage names). |

> **Contract-First Gate (Root Principle I)**: Before any `packages/core` implementation commits land, commit a single dedicated strictly-additive `1.2.0` update to `../../contracts/{run-record,core-facade,zoo-manifest}/` at the repository root and verify `make contracts-check` passes with all legacy `1.0.0`/`1.1.0` and new `1.2.0` fixtures. Full schema delta is documented in [contract-traceability.md](contracts/contract-traceability.md).

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | Dedicated repo-root `contracts/` `1.2.0` additive commit precedes implementation; `run-record`, `core-facade`, and `zoo-manifest` keep single owner (`core`) and backward compatibility; `make contracts-check` + core contract tests verify both sides. |
| **II. Honesty & Claim Discipline** | PASS | `fp16`, `int8_dynamic`, and `int8_full_floatio` honestly report `mcu_deployable: false` with reasons; `int8_full` reports `true` only when verified zero float ops & integer I/O; correlation check is explicitly labeled `"quantization_sanity_check_not_accuracy_claim"`; TFLite inference runs on CPU. |
| **III. Core Independence** | PASS | `edgeforge quantize` runs completely headless via Typer CLI with zero `edgeforge_api` or `web` server or imports. |
| **IV. Reproducibility & Provenance** | PASS | Every per-mode stage manifest records input/output SHA-256 hashes (including calibration selection & batch digests), pinned tool versions, parameters, seed, git SHA/dirty flag, UTC ISO-8601 timestamp, duration, and `rerun_comparison`. |
| **V. File & Schema Boundaries Only** | PASS | All external interactions cross only `contracts/` schemas, `edgeforge_core.facade.run_stage`, and `edgeforge quantize --json`. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | Zero weights or calibration datasets committed to git; CI synthesizes tiny CNN weights and synthetic `.npy` calibration/evaluation sets exclusively in `tmp_path`. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default CI tests tiny CNN multi-mode quantization, direct FlatBuffer leak detection, overlap rejection, and resumability; real `mobilenetv2_035_96` quantization is marked `@pytest.mark.slow` / `@pytest.mark.gpu`. |
| **VIII. Scope Discipline & Protected Core** | PASS | Delivers protected `INT8` full-integer pipeline & CLI independence; explicitly excludes real-dataset accuracy evaluation, static MCU profiling, export, QAT, per-layer sensitivity, calibration sweeps, YOLO, API, web, and Pi. |
| **IX. Security Baseline** | PASS | Every subprocess call uses explicit argument lists (`shell=False`); `safe_id` patterns reject path traversal in `model_id`/`run_id`. |

### Component Constitution (`packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | Zero web/ASGI packages added; `tests/unit/test_import_boundaries.py` enforces zero web imports. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | All TensorFlow/`onnx2tf` quantization runs strictly in `tf-convert` via `edgeforge_core.workers.tf_quantize_worker` (`shell=False`, files + `stdout` JSON-lines, pinned in `toolchain.lock`). |
| **III. Single Manifest-Driven Preprocessing** | PASS | Calibration loading in `calibration.py` delegates 100% of transforms to `edgeforge_core.preprocess.preprocess_image_array` verified against `golden-vectors`. |
| **IV. Direct FlatBuffers Static Profiling (No TF Import)** | PASS | `edgeforge_core/tflite_inspector.py` parses `.tflite` `TFL3` FlatBuffers directly via Python stdlib `struct` with zero TensorFlow/LiteRT imports, enforced by static AST import checks. |
| **V. Honest, Segregated Tensor Arena Estimates** | N/A | Static MCU memory/arena profiling is out of scope for `002-quantize-zoo-variants` (deferred to profile feature). |
| **VI. Data-Driven TFLM Operator Compatibility** | N/A | TFLM operator catalog compatibility is out of scope for `002-quantize-zoo-variants` (deferred to profile feature). |
| **VII. Content-Addressed Atomic Store** | PASS | Every `.tflite`, `verification_report.json`, and `manifest.json` writes to a temp file + `os.fsync` + `os.replace`; per-mode failures clean `.tmp` files, write `error.json`, and never damage sibling modes or CAS blobs. |
| **VIII. Actionable Conversion Failure Reporting** | PASS | Pre-flight errors and per-mode failures (converter crash, unsupported op, quantization leak under `fail` policy, invalid quant params, low correlation) return `StructuredError` with `stage`, `op_name_if_known`, bounded `log_excerpt`, and `remediation`; zero raw tracebacks. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | Strict `mypy --strict` + `ruff`, JSON-lines worker events, per-mode durations, deterministic seeded calibration sampling, and canonical `stage_input_hash` caching with `--force` override. |
| **X. Strict Public Surface** | PASS | Exposes only `edgeforge_core.facade.run_stage(..., "quantize", ...)` and `edgeforge quantize --json`; `tflite_inspector`, `calibration`, `quantize_math`, and `workers/tf_quantize_worker` remain internal. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 artifacts ([research.md](research.md), [data-model.md](data-model.md), [contract-traceability.md](contracts/contract-traceability.md), [quantize-worker-protocol.md](contracts/quantize-worker-protocol.md), [quickstart.md](quickstart.md)) satisfy every root and component constitutional principle with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
packages/core/specs/002-quantize-zoo-variants/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 technical decisions & FlatBuffer/PTQ research
├── data-model.md                            # Phase 1 entities, MCU deployability matrix, stage lifecycle
├── quickstart.md                            # Phase 1 end-to-end validation & test commands
├── checklists/
│   └── requirements.md                      # Specification quality checklist
└── contracts/
    ├── contract-traceability.md             # Consumed & produced contracts + 1.2.0 repo-root delta
    └── quantize-worker-protocol.md          # Internal tf-convert subprocess worker request & JSON-lines spec
```

### Source Code (repository root & `packages/core`)

```text
contracts/                                   # Dedicated prerequisite 1.2.0 additive commit at repo root
├── run-record/
│   ├── CONTRACT.md                          # Bumped 1.1.0 -> 1.2.0
│   ├── schemas/
│   │   ├── manifest.schema.json             # + per-mode quantize stages, optional variants[] metadata
│   │   ├── evaluation.schema.json           # + optional int8_full_floatio enum value
│   │   └── profile.schema.json              # + optional int8_full_floatio enum value
│   └── fixtures/{valid,invalid}/            # New 1.2.0 quantize stage manifest valid & invalid fixtures
├── core-facade/
│   ├── CONTRACT.md                          # Bumped 1.1.0 -> 1.2.0
│   ├── schemas/
│   │   ├── cli-quantize.schema.json         # + int8_full_floatio, optional compression/mcu fields & manifest
│   │   └── structured-error.schema.json     # + per-mode quantize_* error stages
│   └── fixtures/{valid,invalid}/            # New 1.2.0 cli-quantize & leak error fixtures
└── zoo-manifest/
    ├── CONTRACT.md                          # Bumped 1.1.0 -> 1.2.0
    ├── schemas/
    │   └── model-manifest.schema.json       # + int8_full_floatio, optional leak_policy & sanity_correlation_min
    └── fixtures/{valid,invalid}/            # New 1.2.0 quantize policy valid & invalid fixtures

packages/core/
├── src/
│   └── edgeforge_core/
│       ├── manifest.py                      # Extended QuantizationSpec (int8_full_floatio, leak_policy, sanity_correlation_min)
│       ├── provenance.py                    # Extended StageName + VariantQuantizationRecord on RunStageManifest
│       ├── errors.py                        # Extended ErrorStage + QuantizeCliVariant/Data/Envelope models
│       ├── quantize_math.py                 # Affine float-to-int8/uint8 quantize/dequantize (verified vs golden-vectors) + correlation
│       ├── calibration.py                   # Dataset discovery, path/ID/SHA-256 disjointness verification, manifest-driven batch prep
│       ├── tflite_inspector.py              # Pure-Python TFL3 FlatBuffer reader, I/O param checks, float-op leak detector (zero TF)
│       ├── facade.py                        # Wire run_stage(..., "quantize", modes=...)
│       ├── cli.py                           # Add `edgeforge quantize` command (human table & `--json`)
│       ├── stages/
│       │   ├── runner.py                    # Extend WorkerStageName + QuantizeWorkerRequest runner support
│       │   └── quantize.py                  # Per-mode isolated stage orchestrator, CAS caching, --force, aggregate manifest
│       └── workers/
│           ├── _fixture_tflite_builder.py   # Deterministic valid TFL3 FlatBuffer binary writer for fast CI & leaky fixtures
│           └── tf_quantize_worker.py        # Isolated tf-convert subprocess worker (onnx2tf + TFLiteConverter + CPU sanity eval)
└── tests/
    ├── conftest.py                          # Extended with synthetic disjoint calibration/eval & leaky CNN fixture helpers
    ├── contract/
    │   ├── test_zoo_manifest_contract.py    # + 1.2.0 leak_policy & int8_full_floatio manifest validation
    │   ├── test_golden_vectors_contract.py  # + quantize-vector affine quantization parity assertions
    │   ├── test_run_record_contract.py      # + per-mode quantize_* & aggregate quantize manifest validation
    │   └── test_core_facade_contract.py     # + cli-quantize & quantize_* structured-error validation
    ├── unit/
    │   ├── test_tflite_inspector.py         # Direct FlatBuffer parsing, quant params, float-op leak detection (zero TF)
    │   ├── test_calibration.py              # [100, 300] bounds, seed determinism, ID/hash overlap fail-fast
    │   ├── test_quantize_math.py            # Affine quantization & Pearson/cosine correlation edge cases
    │   └── test_import_boundaries.py        # Extended to verify tflite_inspector & quantize orchestrator import zero TF/LiteRT
    └── integration/
        ├── test_quantize_tiny_cnn.py        # Fast CI e2e multi-mode quantize, correlation sanity, human & --json CLI
        ├── test_quantize_failures.py        # Overlap fail-fast, leaky model (fail & flag policies), per-mode isolation
        ├── test_quantize_resumability.py    # Cache-hit skip, --force recompute, calibration change invalidation
        └── test_quantize_mobilenetv2_slow.py # `@pytest.mark.slow` / `@pytest.mark.gpu` real MobileNetV2 quantization
```

**Structure Decision**: Extend the existing `packages/core/src/edgeforge_core/` package with cleanly scoped internal modules (`quantize_math.py`, `calibration.py`, `tflite_inspector.py`, `stages/quantize.py`, `workers/tf_quantize_worker.py`) while keeping `facade.py` and `cli.py` as the sole public surfaces. Prerequisite additive `1.2.0` schema updates live under repository-root `contracts/` in a standalone commit prior to core implementation.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
