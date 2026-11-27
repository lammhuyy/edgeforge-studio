# Implementation Plan: Firmware-Ready Bundle Export with Compile-Tested C Array

**Branch**: `006-export-firmware-bundle` | **Date**: 2026-11-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/006-export-firmware-bundle/spec.md`

## Summary

Implement `edgeforge export <model_id> --run <run_id> --mode <mode> --out <bundle.zip>` (and its `core-facade` stage entry point) to produce a deterministic, atomically written `.zip` firmware bundle containing:
1. `model_<id>_<mode>.tflite`
2. `model_data.h` and `model_data.cc` (`alignas(16)` byte array, `const unsigned int <name>_len`, include guards, `extern "C"`, generated-file provenance header, and Keil/GCC/IAR-overridable `MODEL_DATA_SECTION` hooks)
3. `model_metadata.json` (validated against the finalized `model-metadata` contract, including tensor I/O quantization params, manifest preprocessing, labels, operators, segregated `"estimate"` arena/Flash, target verdicts, resolver snippet, and `mcu_ready` with reasons)
4. `model_ops_resolver.h` (data-driven `MicroMutableOpResolver<N>` generated strictly from `tflm_ops_<version>.json`)
5. `README_integration.md` (copy-pasteable TFLite Micro guide with real input scale and zero-point)

C/C++ and Markdown artifacts are generated using pure-Python deterministic string templates (`string.Template` / typed formatters, zero new runtime dependencies), packaged deterministically via stdlib `zipfile`, and written atomically via `store.atomic_write_bytes()`. Automated tests verify host `g++` compilation (invoked via explicit argument list, `shell=False`), optional `arm-none-eabi-gcc -mcpu=cortex-m4` compilation guarded by a dedicated `arm_compile` pytest marker, byte-exact C-array round-trip fidelity, idempotency, and safe `NOT MCU-READY` export for `UNSUPPORTED`-op variants.

## Technical Context

**Language/Version**: Python 3.11 (`mypy --strict`, `ruff`), generating C/C++17 (`model_data.h`, `model_data.cc`, `model_ops_resolver.h`)

**Primary Dependencies**: Stdlib (`string.Template`, `zipfile`, `io`, `hashlib`, `subprocess`), existing `edgeforge_core` deps (`typer`, `pydantic`, `jsonschema`, `referencing`, `flatbuffers`, `PyYAML`). Zero new runtime dependencies.

**Storage**: Content-addressed atomic filesystem artifact store (`artifacts/.cas/sha256/`, `artifacts/<model_id>/<run_id>/export/`) plus atomic `--out` `.zip` write via `os.replace`.

**Testing**: `pytest` (unit, contract, integration), host `g++` via `subprocess.run([...], shell=False)`, optional `arm-none-eabi-gcc -mcpu=cortex-m4` under `@pytest.mark.arm_compile`.

**Target Platform**: Linux host CLI (`edgeforge_core`), producing firmware bundles targeting ARM Cortex-M (M4/M7/M33) TFLite Micro projects (GCC / Keil / IAR toolchains).

**Project Type**: Standalone Python library + Typer CLI (`packages/core`).

**Performance Goals**: Export a typical zoo model (e.g., MobileNetV2 0.35 96x96 INT8, ~400–600 KB) in under 1 second on host CPU with deterministic byte-for-byte output.

**Constraints**: Zero web/API dependencies (Principle I), zero TensorFlow imports in export/profiler (Principle IV), `shell=False` argument lists only for compiler subprocess tests (Principle II), data-driven TFLM resolver methods from `tflm_ops_<version>.json` (Principle VI), atomic writes only (Principle VII), root `contracts/model-metadata/` commit first (Principle X).

**Scale/Scope**: Single-variant firmware bundle export (`edgeforge export` + `core-facade` `run_stage(..., "export", ...)`). API download endpoints, web UI, Raspberry Pi, and physical MCU flashing are explicitly out of scope.

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-verified after Phase 1 design.*

| Principle | Compliance | Verification |
|-----------|------------|--------------|
| **I. No Web Dependencies & Standalone CLI** | PASS | `edgeforge export` runs completely offline in `core` venv with zero FastAPI/web imports. |
| **II. Subprocess-Isolated Heavy Frameworks & `shell=False`** | PASS | No heavy ML frameworks imported; `g++` and optional `arm-none-eabi-gcc` in tests are invoked strictly with explicit argument lists and `shell=False`. |
| **III. Single Manifest-Driven Preprocessing Path** | PASS | `model_metadata.json` and `README_integration.md` read preprocessing exclusively from `ZooModelManifest.preprocess`. |
| **IV. Direct FlatBuffers Static Profiling (No TF Import)** | PASS | Tensor I/O names, shapes, dtypes, scales, and zero-points are extracted via `tflite_flatbuffer.inspect_tflite_flatbuffer()` with zero TensorFlow imports. |
| **V. Honest, Segregated Tensor Arena Estimates** | PASS | `model_metadata.json` and `README_integration.md` reuse `ArenaEstimatesSection` (`lower_bound`, `planned_estimate`, `label: "estimate"`) strictly segregated from `FlashEstimateSection` (`folded_into_arena: false`). |
| **VI. Data-Driven TFLM Operator Compatibility** | PASS | `model_ops_resolver.h` reads `resolver_method` (`Add<Op>`) directly from `tflm_ops_<version>.json` (`TflmOpsCatalog`) — zero hand-typed operator tables. |
| **VII. Content-Addressed Atomic Artifact Store** | PASS | Both store artifacts (`export/` + CAS) and `--out` `.zip` use `atomic_write_bytes()` (same-filesystem temp file + `fsync` + `os.replace`); failures leave zero partial files. |
| **VIII. Actionable Conversion Failure Reporting** | PASS | Export errors raise `EdgeForgeConvertError` with structured `StructuredError` (`stage="export"`, actionable `remediation`, zero raw tracebacks). |
| **IX. Strict Typing, Observability, Determinism & Resumability** | PASS | `mypy --strict`, `ruff`, deterministic run-timestamped headers & ZIP entries, input-hash resumable stage with `--force` override, and per-stage wall-clock timing in `export/manifest.json`. |
| **X. Strict Public Surface (Facade & CLI `--json` Only)** | PASS | Finalize `../../contracts/model-metadata/` (and `cli-export.schema.json` if needed) in a root `contracts/` commit first; expose export only via `facade.run_stage(..., "export", ...)` and `edgeforge export --json`. |

**Gate Result**: ALL GATES PASS (0 violations, 0 unjustified complexities).

## Project Structure

### Documentation (this feature)

```text
specs/006-export-firmware-bundle/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 research & technical decisions
├── data-model.md                        # Phase 1 entity schemas & invariants
├── quickstart.md                        # Phase 1 end-to-end validation guide
├── contracts/
│   └── contract-traceability.md         # Consumed & finalized contract mapping
└── tasks.md                             # Phase 2 output (/speckit-tasks - NOT created here)
```

### Source Code (repository root & `packages/core`)

```text
# Root contracts commit (lands FIRST per Principle X)
../../contracts/
├── model-metadata/
│   ├── schemas/model-metadata.schema.json
│   └── fixtures/{valid,invalid}/model-metadata--*.json
└── core-facade/
    ├── schemas/cli-export.schema.json
    └── fixtures/{valid,invalid}/cli-export--*.json

# packages/core implementation
packages/core/
├── pyproject.toml                       # Register pytest `arm_compile` marker
├── src/edgeforge_core/
│   ├── export_codegen.py                # C-array (.h/.cc), ops resolver (.h), README, C-array parser
│   ├── export_metadata.py               # MCU readiness evaluator & ModelMetadataReport builder
│   ├── export_bundle.py                 # Deterministic ZIP builder & atomic bundle writer
│   ├── stages/export.py                 # Export stage orchestrator (resumable, CAS, manifest)
│   ├── errors.py                        # Add ExportCliData & ExportCliEnvelope
│   ├── facade.py                        # Wire run_stage(..., "export", ...)
│   └── cli.py                           # Add `edgeforge export` command & human/JSON renderers
└── tests/
    ├── unit/
    │   ├── test_export_codegen.py       # C-array format, round-trip parser, resolver, README, idempotency
    │   ├── test_export_metadata.py      # MCU-ready vs NOT MCU-READY logic, tensor quant params
    │   └── test_export_compile.py       # Host g++ compile + macro override + optional @arm_compile
    ├── contract/
    │   ├── test_model_metadata_contract.py  # Validate emitted model_metadata.json against root schema
    │   └── test_core_facade_contract.py     # Extend with export CLI & facade envelope checks
    └── integration/
        └── test_export_stage.py         # End-to-end bundle export, UNSUPPORTED ops, atomic fault injection
```

**Structure Decision**: Extends the existing flat `src/edgeforge_core/` + `src/edgeforge_core/stages/` layout used by `convert`, `quantize`, `evaluate`, and `profile` (`001`–`005`), keeping code generation (`export_codegen.py`), metadata/readiness evaluation (`export_metadata.py`), deterministic ZIP packaging (`export_bundle.py`), and stage orchestration (`stages/export.py`) cleanly separated and independently testable.

## Complexity Tracking

No constitution violations; no complexity exceptions required.
