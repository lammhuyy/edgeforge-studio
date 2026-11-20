# Implementation Plan: Convert Zoo Model to Validated FP32 TFLite

**Branch**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-convert-zoo-fp32/spec.md` and technical constraints: Python 3.11, Typer, Pydantic, NumPy; isolated stage venvs (`torch-export` and `tf-convert`) communicating via files and JSON-lines on `stdout` with versions pinned in `toolchain.lock`; fast CI suite using a tiny purpose-built CNN fixture and `@pytest.mark.gpu` for real MobileNetV2 parity; explicit contract consumption (`zoo-manifest`, `golden-vectors`) and production (`run-record`, `core-facade`).

## Summary

Implement the standalone `edgeforge convert <model_id>` pipeline stage and `edgeforge_core.facade.run_stage(..., "convert")` entrypoint to convert a curated zoo model (starting with PyTorch `mobilenetv2_035_96`, alpha `0.35`, `96x96`, `NCHW -> NHWC`) into a numerically verified FP32 `.tflite` artifact stored in a content-addressed atomic artifact store. The orchestrator in the lightweight `core` environment validates YAML manifests against `zoo-manifest`, generates deterministic 16-sample parity inputs via the single manifest-driven `golden-vectors`-verified preprocessing path, and executes `source_to_onnx` (`torch-export` venv) and `onnx_to_tflite_fp32` (`tf-convert` venv) as isolated `shell=False` subprocess stages communicating strictly via temp files and JSON-lines on `stdout`. Each stage emits an atomic `manifest.json` and `parity_report.json` under `artifacts/<model_id>/<run_id>/<stage>/`, supports canonical input-hash resumability (`--force` overrides), and returns `core-facade`-compliant JSON envelopes or actionable `StructuredError` diagnostics (`stage`, `op_name_if_known`, `log_excerpt`, `remediation`) without raw tracebacks.

## Technical Context

**Language/Version**: Python 3.11 across all three environments (`core`, `torch-export`, `tf-convert`)
**Primary Dependencies**:
- `core` venv: `typer`, `pydantic>=2.0`, `PyYAML`, `numpy`, `jsonschema[format-nongpl]`, `referencing` (dev: `pytest`, `mypy`, `ruff`)
- `torch-export` subprocess venv: `torch`, `torchvision`, `onnx`, `onnxruntime`, `numpy` (exact pins recorded in `toolchain.lock`)
- `tf-convert` subprocess venv: `tensorflow`, `onnx2tf`, `onnx`, `onnxruntime`, `numpy` (exact pins recorded in `toolchain.lock`)
**Storage**: File-based content-addressed artifact store (`artifacts/.cas/sha256/`) and run directories (`artifacts/<model_id>/<run_id>/<stage>/`) written via same-filesystem temp files + `os.fsync` + atomic `os.replace`
**Testing**: `pytest` (default fast CI suite uses a deterministic tiny purpose-built CNN fixture synthesized in `tmp_path` plus deliberately broken models; real `mobilenetv2_035_96` end-to-end parity marked `@pytest.mark.gpu`), `mypy --strict`, `ruff`
**Target Platform**: Linux host workstation & Linux CI runners (headless CLI, offline-capable once weights and venvs are provisioned)
**Project Type**: Standalone Python library (`edgeforge_core`) + Typer CLI (`edgeforge`)
**Performance Goals**: Default fast CI test suite (unit + contract + tiny-CNN conversion + broken-model failure + cache hit) completes in `<30s`; cache-hit re-run completes in `<1s`
**Constraints**: Zero FastAPI/web imports or dependencies in `edgeforge_core`; heavy ML frameworks (`PyTorch`, `TensorFlow`, `onnx2tf`) run strictly in isolated `shell=False` subprocess stages; zero model weights or datasets committed to git; strict `mypy --strict` and `ruff` compliance
**Scale/Scope**: Single initial curated zoo manifest (`mobilenetv2_035_96`) plus multi-framework (`pytorch`, `keras`) schema validation; 2 conversion sub-stages (`source_to_onnx`, `onnx_to_tflite_fp32`) + aggregate `convert` record; 4 cross-component contracts (2 consumed, 2 produced)

## Contracts Consumed & Produced

| Contract | Direction | Scope in Feature |
|----------|-----------|------------------|
| **`zoo-manifest`** (`../../contracts/zoo-manifest/`) | **Consumed** | Typed YAML validation via `model-manifest.schema.json` (plus `1.1.0` additive optional `export.parity_atol`, default `1e-4`), dataset disjointness, and `committed_to_repo: false`. |
| **`golden-vectors`** (`../../contracts/golden-vectors/`) | **Consumed** | Shared NumPy preprocessing implementation verified directly against `preprocess-vector.schema.json` and `fixtures/valid/preprocess-vector--*.json`. |
| **`run-record`** (`../../contracts/run-record/`) | **Produced** | Emits `artifacts/<model_id>/<run_id>/<stage>/manifest.json` (`stage` in `source_to_onnx`, `onnx_to_tflite_fp32`, `convert`) with input/output SHA-256 digests, tool versions, parameters, seed, git SHA/dirty flag, UTC timestamp, duration, and `rerun_comparison`. |
| **`core-facade`** (`../../contracts/core-facade/`) | **Produced** | Exposes `edgeforge_core.facade.run_stage` and `edgeforge convert --json` conforming to `cli-convert.schema.json` and `structured-error.schema.json` (with `1.1.0` additive `source_to_onnx`/`onnx_to_tflite_fp32` error `stage` values). |

> **Contract-First Gate (Root Principle I)**: Prior to writing `packages/core` implementation code, land one dedicated `contracts/` commit bumping `zoo-manifest`, `run-record`, and `core-facade` from `1.0.0` to `1.1.0` (adding optional `export.parity_atol` and `"source_to_onnx"` / `"onnx_to_tflite_fp32"` `stage` enum entries) and verify `make contracts-check` passes.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design.*

### Root Constitution (`../../.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. Contract-First Interfaces** | PASS | Prerequisite dedicated `1.1.0` commit updates `zoo-manifest`, `run-record`, and `core-facade` in `../../contracts/` before code changes; producer & consumer contract tests run in CI. |
| **II. Honesty & Claim Discipline** | PASS | No GPU acceleration claims; TFLite parity check explicitly uses CPU interpreter inside `tf-convert`; `mobilenetv2_035_96` parity tests marked accurately; no unbacked benchmark numbers. |
| **III. Core Independence** | PASS | `edgeforge convert` runs completely headless via Typer CLI with zero `edgeforge_api` or `web` dependencies. |
| **IV. Reproducibility & Provenance** | PASS | Every stage `manifest.json` records input/output SHA-256 hashes, pinned `toolchain.lock` versions, parameters, seed, git SHA + dirty flag, UTC ISO-8601 timestamp, duration, and `rerun_comparison`. |
| **V. File & Schema Boundaries Only** | PASS | Only `contracts/` schemas and files cross component boundaries; external callers use `edgeforge_core.facade` or `edgeforge convert --json`. |
| **VI. Deliberate Licensing & Repository Hygiene** | PASS | No weights/datasets committed (`committed_to_repo: false`); `zoo/models/mobilenetv2_035_96.yaml` declares explicit `license`; CI tests synthesize tiny CNN weights in `tmp_path`. |
| **VII. Mandatory Testing, Conventional Commits & CI Discipline** | PASS | Fast default suite uses tiny CNN & broken-op fixtures; real `mobilenetv2_035_96` parity is marked `@pytest.mark.gpu`; both-side contract tests included. |
| **VIII. Scope Discipline & Protected Core** | PASS | Delivers protected CLI independence and automated tests; explicitly excludes out-of-scope features (`quantize`, `evaluate`, `profile`, `export`, `YOLOv8`, `api`, `web`, `edge`). |
| **IX. Security Baseline** | PASS | Every `subprocess.run` invocation uses explicit argument lists (`shell=False`); `safe_id` regexes reject path traversal in `model_id` / `run_id`. |

### Component Constitution (`../../.specify/memory/constitution.md` -> `packages/core/.specify/memory/constitution.md`)

| Principle | Gate Status | Compliance Design |
|-----------|-------------|-------------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | `packages/core/pyproject.toml` declares zero web/ASGI packages; static import check blocks FastAPI/web imports. |
| **II. Subprocess-Isolated Heavy Frameworks** | PASS | `torch`/`onnx`/`onnxruntime` run in `torch-export` and `tensorflow`/`onnx2tf` run in `tf-convert` via `shell=False` subprocesses communicating via files + `stdout` JSON-lines; pinned in `toolchain.lock`. |
| **III. Single Manifest-Driven Preprocessing** | PASS | `edgeforge_core.preprocess` is the single preprocessing implementation, parameterized solely by `ZooModelManifest` and validated by `golden-vectors`. |
| **IV. Direct FlatBuffers Static Profiling** | PASS | `core` venv never imports TensorFlow; TFLite FP32 parity runs solely inside the isolated `tf-convert` conversion worker (`ING-3`), keeping `core` and future static profiler TensorFlow-free. |
| **V. Honest, Segregated Arena Estimates** | N/A | Static profiler is out of scope for `001-convert-zoo-fp32` (not altered or introduced here). |
| **VI. Data-Driven TFLM Compatibility** | N/A | TFLM op compatibility catalog is out of scope for `001-convert-zoo-fp32`. |
| **VII. Content-Addressed Atomic Store** | PASS | CAS store writes via same-filesystem temp files + `os.fsync` + `os.replace`; failures clean temp files and leave `error.json` + `stage.log` without partial blobs. |
| **VIII. Actionable Conversion Failures** | PASS | `StructuredError` reports failing `stage`, extracted `op_name_if_known` (or `null`), bounded `log_excerpt`, and `remediation`; raw tracebacks suppressed. |
| **IX. Strict Typing, Logging, Determinism & Resumability** | PASS | Enforces `mypy --strict` + `ruff`, JSON-lines worker logs, per-stage timings, seeded deterministic parity metrics, and canonical `stage_input_hash` caching (`--force` bypasses). |
| **X. Strict Public Surface** | PASS | Only `edgeforge_core.facade` and `edgeforge` CLI `--json` are public; all workers, store, and internal modules live under private/internal modules. |

**Post-Design Re-Check**: All Phase 0 and Phase 1 artifacts ([research.md](research.md), [data-model.md](data-model.md), [contract-traceability.md](contracts/contract-traceability.md), [subprocess-stage-protocol.md](contracts/subprocess-stage-protocol.md), [quickstart.md](quickstart.md)) satisfy every root and component constitutional rule with zero violations or waivers.

## Project Structure

### Documentation (this feature)

```text
specs/001-convert-zoo-fp32/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 technical decisions
├── data-model.md                            # Phase 1 entities, schemas, state machine
├── quickstart.md                            # Phase 1 validation & test commands
├── checklists/
│   └── requirements.md                      # Specification quality checklist
└── contracts/
    ├── contract-traceability.md             # Consumed & produced contract mapping + 1.1.0 delta
    └── subprocess-stage-protocol.md         # Internal worker request & stdout JSON-lines protocol
```

### Source Code (`packages/core`)

```text
packages/core/
├── pyproject.toml                           # Python 3.11 metadata, deps (no web/ML in core), mypy/ruff/pytest config
├── toolchain.lock                           # Pinned Python + package versions for core, torch-export, tf-convert
├── zoo/
│   └── models/
│       └── mobilenetv2_035_96.yaml          # Curated MobileNetV2 alpha=0.35 96x96 manifest (NCHW -> NHWC)
├── src/
│   └── edgeforge_core/
│       ├── __init__.py                      # Minimal package export
│       ├── facade.py                        # Public core-facade API (run_stage, list_models, doctor, etc.)
│       ├── cli.py                           # Typer `edgeforge` CLI (`convert` human & `--json`)
│       ├── errors.py                        # StructuredError builder + converter log/op extractors
│       ├── manifest.py                      # Typed ZooModelManifest loader & validator (`zoo-manifest`)
│       ├── preprocess.py                    # Single manifest-driven preprocessing (`golden-vectors`)
│       ├── store.py                         # Content-addressed atomic artifact store + stage cache index
│       ├── provenance.py                    # Git metadata, toolchain.lock loader, RunStageManifest & ParityReport writers
│       ├── zoo/
│       │   └── entrypoints.py               # Curated source model constructors (e.g. mobilenetv2_035_96)
│       ├── stages/
│       │   ├── runner.py                    # Subprocess (`shell=False`) executor & JSON-lines parser
│       │   └── convert.py                   # Two-stage (`source_to_onnx` -> `onnx_to_tflite_fp32`) orchestrator
│       └── workers/
│           ├── torch_export_worker.py       # Runs inside `torch-export` venv (`source_to_onnx`)
│           └── tf_convert_worker.py         # Runs inside `tf-convert` venv (`onnx_to_tflite_fp32`)
└── tests/
    ├── conftest.py                          # Shared tmp store, tiny-CNN generator, broken-op fixtures
    ├── contract/
    │   ├── test_zoo_manifest_contract.py    # Consumed `zoo-manifest` schema & invalid fixtures
    │   ├── test_golden_vectors_contract.py  # Consumed `golden-vectors` preprocess parity assertions
    │   ├── test_run_record_contract.py      # Produced `run-record` manifest validation
    │   └── test_core_facade_contract.py     # Produced `core-facade` envelope & StructuredError validation
    ├── unit/
    │   ├── test_manifest.py                 # Field-level validation & disjoint dataset tests
    │   ├── test_store.py                    # Atomic write & fault-injection cleanup tests
    │   ├── test_errors.py                   # Op extraction & bounded log excerpt tests
    │   └── test_subprocess_runner.py        # `shell=False` & JSON-lines protocol unit tests
    └── integration/
        ├── test_convert_tiny_cnn.py         # Fast CI e2e conversion + 16-sample parity + CLI `--json`
        ├── test_convert_failures.py         # Deliberately broken model & parity failure diagnostics
        ├── test_convert_resumability.py     # Input-hash stage skip, `--force` override, rerun hash tracking
        └── test_mobilenetv2_gpu.py          # `@pytest.mark.gpu` real `mobilenetv2_035_96` parity suite
```

**Structure Decision**: Organize `packages/core` as a `src/`-layout Python 3.11 package (`edgeforge_core`) separating the public facade (`facade.py`) and Typer CLI (`cli.py`) from internal orchestration (`stages/`, `store.py`, `provenance.py`, `preprocess.py`, `manifest.py`) and environment-isolated workers (`workers/`). This isolates heavy framework imports to worker entrypoints while keeping `core` lightweight, strictly typed (`mypy --strict`), and cleanly testable against `../../contracts/`.

## Complexity Tracking

No constitutional violations exist; no complexity waivers are required.
