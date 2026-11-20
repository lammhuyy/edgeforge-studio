<!--
Sync Impact Report (temporary review note; remove before committing)
- Version change: unratified template -> 1.0.0 (initial ratification)
- Modified principles:
  - [PRINCIPLE_1_NAME] -> I. No Web Dependencies & Standalone CLI Execution
  - [PRINCIPLE_2_NAME] -> II. Subprocess-Isolated Heavy Framework Stages
  - [PRINCIPLE_3_NAME] -> III. Single Manifest-Driven Preprocessing Path
  - [PRINCIPLE_4_NAME] -> IV. Direct FlatBuffers Static Profiling (No TensorFlow Import)
  - [PRINCIPLE_5_NAME] -> V. Honest, Segregated Tensor Arena Estimates
  - (added) -> VI. Data-Driven TFLM Operator Compatibility
  - (added) -> VII. Content-Addressed Atomic Artifact Store
  - (added) -> VIII. Actionable Conversion Failure Reporting
  - (added) -> IX. Strict Typing, Structured Observability, Determinism & Resumable Stages
  - (added) -> X. Strict Public Surface (Facade & CLI `--json` Only)
- Added sections:
  - Component Scope & Public Surface (populated from [SECTION_2_NAME])
  - Quality Gates & Verification Workflow (populated from [SECTION_3_NAME])
- Removed sections: None
- Follow-up TODOs: None (all placeholders resolved)
-->

# EdgeForge Core (`edgeforge_core`) Constitution

This component constitution governs `edgeforge_core` (the host Python library and Typer CLI named `edgeforge`). It inherits all principles, scope rules, and governance requirements from the root constitution at `../../.specify/memory/constitution.md` and may only add stricter or component-specific rules.

## Core Principles

### I. No Web Dependencies & Standalone CLI Execution

- `edgeforge_core` MUST NEVER import FastAPI, ASGI/WSGI servers, web frameworks, or any module from `edgeforge_api` or `web`, and MUST NOT declare web packages as runtime dependencies.
- The entire host pipeline MUST be runnable end-to-end from the `edgeforge` Typer CLI (and via the `edgeforge_core` library) without starting any API or web server.
- **Rationale**: Keeping `edgeforge_core` completely free of web dependencies enforces root Principles III (Core Independence) and V (File & Schema Boundaries Only), guarantees headless reproducibility, avoids dependency bloat, and enables clean offline testing.
- **Verification**: CI runs static import and dependency-manifest checks rejecting FastAPI or any web/API imports in `edgeforge_core`, plus an end-to-end headless `edgeforge` CLI pipeline smoke test executed in an environment without web packages installed.

### II. Subprocess-Isolated Heavy Framework Stages

- Heavy ML frameworks (`PyTorch`/`Ultralytics`, `TensorFlow`, `onnx2tf`) MUST execute exclusively as subprocess stages inside isolated environments (`core`, `torch-export`, `tf-convert`) and MUST NOT be imported into the main `edgeforge_core` orchestrator process.
- Exact pinned package versions for every environment (`core`, `torch-export`, `tf-convert`) MUST be recorded in `toolchain.lock`.
- Subprocess stages MUST communicate exclusively through filesystem artifacts (files) and structured JSON-lines on `stdout`.
- Every `subprocess` invocation MUST pass an explicit argument list (`shell=False`) and MUST NEVER execute shell command strings.
- Even if runtime environments are later consolidated or merged, the stage boundary MUST remain subprocess-based using the same file and JSON-lines protocol.
- **Rationale**: Isolating conflicting ML framework stacks prevents native library and dependency collisions, keeps the core CLI responsive and lightweight, prevents command injection (root Principle IX), and guarantees a uniform, crash-contained stage interface regardless of environment layout.
- **Verification**: CI verifies via static import checks that `edgeforge_core` orchestrator code never imports `torch`, `ultralytics`, `tensorflow`, or `onnx2tf`; validates `toolchain.lock` pins versions for `core`, `torch-export`, and `tf-convert`; runs security linting forbidding `shell=True` and shell-string subprocess calls; and runs stage contract tests exercising the file and JSON-lines `stdout` protocol.

### III. Single Manifest-Driven Preprocessing Path

- Input preprocessing MUST have exactly one authoritative code path, driven declaratively by the curated model zoo manifest.
- Quantization calibration, accuracy evaluation, and host verification checks MUST all execute that same preprocessing code path rather than duplicating or reimplementing transforms.
- The preprocessing implementation MUST pass the `golden-vectors` contract suite for every supported zoo model.
- **Rationale**: Any preprocessing divergence between calibration, evaluation, and host verification silently invalidates INT8 quantization ranges and accuracy-loss measurements; a single manifest-driven path anchored by golden vectors eliminates skew.
- **Verification**: CI executes the `golden-vectors` contract tests against the shared preprocessing module, and unit tests plus code review verify that calibration, evaluation, and host checks all delegate to the single manifest-driven preprocessing entry point.

### IV. Direct FlatBuffers Static Profiling (No TensorFlow Import)

- The static MCU profiler MUST parse `.tflite` FlatBuffers binaries directly and MUST NEVER import TensorFlow (`tensorflow`, `tf_lite`, or `ai_edge_litert`) or instantiate or run the TFLite interpreter.
- **Rationale**: Direct FlatBuffers parsing guarantees fast, deterministic, dependency-free static analysis in the lightweight `core` environment and prevents host interpreter behavior from polluting static MCU memory and operator reports.
- **Verification**: CI runs static import checks forbidding TensorFlow and TFLite interpreter imports in profiler modules, and executes the static profiler test suite inside the isolated `core` environment where TensorFlow is not installed.

### V. Honest, Segregated Tensor Arena Estimates

- Every tensor arena and SRAM value produced by the static profiler MUST be explicitly labeled `"estimate"` (reinforcing root Principle II).
- Arena estimates MUST be reported as both a theoretical lower bound and a planned estimate.
- Tensor arena (peak SRAM) estimates MUST NEVER be mixed, summed, or conflated with Flash footprint or runtime scratch buffers; Flash, tensor arena (lower bound and planned estimate), and scratch buffers MUST occupy separate fields and report entries.
- **Rationale**: Static analysis cannot measure target-specific runtime allocator fragmentation or kernel scratch usage without physical MCU hardware; reporting both a lower bound and a planned estimate—strictly segregated from Flash and scratch buffers—keeps memory verdicts transparent and auditable.
- **Verification**: Schema and unit tests on static profiler outputs assert that arena values carry `"estimate"` labels, report both lower bound and planned estimate fields, and keep Flash, tensor arena, and scratch buffers strictly separated.

### VI. Data-Driven TFLM Operator Compatibility

- Operator compatibility analysis (covering TFLite Micro and CMSIS-NN support) MUST be data-driven from a generated `tflm_ops_<version>.json` catalog and MUST NEVER rely on hand-typed operator tables or hardcoded allowlists.
- `tflm_ops_<version>.json` MUST be generated by a committed script from the pinned TFLM source tree.
- Every operator compatibility report MUST record the exact TFLM version corresponding to the `tflm_ops_<version>.json` catalog used.
- **Rationale**: Hand-maintained compatibility lists drift silently from upstream TFLM releases and undermine verdict trustworthiness; generating the catalog from a pinned TFLM source tree makes every pass/fail verdict traceable to a specific TFLM release.
- **Verification**: CI validates the schema of `tflm_ops_<version>.json`, verifies the committed generator script reproduces deterministic output on test fixtures from the pinned source format, and asserts that every compatibility report records the exact TFLM version.

### VII. Content-Addressed Atomic Artifact Store

- Every pipeline output MUST be stored in the content-addressed artifact store keyed by SHA-256 content digest.
- Every store write MUST write completely to a temporary file on the same filesystem and commit via an atomic rename/replace (`os.replace`).
- A failed or aborted stage MUST leave behind a readable, structured error record and MUST NEVER leave a half-written, corrupted, or partial artifact in the store.
- **Rationale**: Content addressing guarantees integrity, deduplication, and provenance linkage (root Principle IV), while atomic temp-file promotion prevents corrupted cache entries or partial files after crashes.
- **Verification**: Unit and fault-injection tests simulate mid-write errors and stage crashes to verify atomic temp-file-to-final moves, SHA-256 integrity checks, readable failure records, and zero partial artifacts remaining in the store.

### VIII. Actionable Conversion Failure Reporting

- Conversion and quantization failures MUST produce structured, actionable errors containing at minimum: the failing stage name, the offending operator name (when known or extractable), and a bounded, relevant excerpt of the converter log.
- User-facing CLI outputs and `core-facade` errors MUST NEVER expose raw, unhandled Python tracebacks in place of actionable conversion errors.
- **Rationale**: Raw stack traces from `torch-export`, `onnx2tf`, or TFLite converters obscure root causes behind hundreds of framework lines; structured errors with stage, op name, and targeted log excerpts make failures immediately diagnosable in both CLI and UI workflows.
- **Verification**: Automated negative tests trigger conversion failures (including unsupported operators and subprocess crashes) and assert that returned errors and `edgeforge --json` error payloads include stage, op name when available, and converter log excerpt without raw Python tracebacks.

### IX. Strict Typing, Structured Observability, Determinism & Resumable Stages

- All `edgeforge_core` Python code MUST pass `mypy --strict` and `ruff` linting and formatting checks with zero errors.
- Runtime diagnostics MUST use structured JSON-lines logging and MUST NOT emit unstructured text to `stdout` that could corrupt machine-readable output.
- Every run record MUST record per-stage wall-clock timing alongside all root-constitution provenance fields (input SHA-256 hashes, tool/runtime versions, parameters, RNG seed, git SHA and dirty flag, UTC ISO-8601 timestamp, and total duration).
- Evaluation metrics MUST be deterministic given identical inputs, RNG seed, and pinned toolchain.
- Pipeline stages MUST be resumable and keyed by a canonical hash of all stage inputs (artifacts, parameters, and relevant toolchain versions); matching completed stages MUST be reused unless `--force` is explicitly specified.
- **Rationale**: Strict static typing and linting eliminate whole classes of defects; structured logs and per-stage timings make headless runs observable; deterministic metrics and hash-keyed resumability deliver reproducible results without redundant heavy conversions.
- **Verification**: CI runs `mypy --strict` and `ruff` checks; schema tests validate JSON-lines log output and per-stage timing entries in run records; repeatability tests run identical inputs and seed twice to verify identical metrics; and resumability tests verify cached stage reuse by input hash plus full recomputation when `--force` is passed.

### X. Strict Public Surface (Facade & CLI `--json` Only)

- All other components (including `edgeforge_api` and external callers) MUST interact with `edgeforge_core` exclusively through the `core-facade` contract defined in `../../contracts/core-facade/` and the `edgeforge` CLI `--json` output contract.
- Every module, class, function, subprocess adapter, FlatBuffers parser detail, and artifact-store internal outside `core-facade` and CLI `--json` is strictly private and MUST NOT be imported or relied upon by other components.
- Any modification to the `core-facade` surface or CLI `--json` schema MUST follow root Principle I (dedicated `contracts/` commit first, explicit `schema_version`, and producer + consumer contract tests).
- **Rationale**: Limiting cross-component coupling to a single versioned facade and CLI JSON contract preserves internal refactorability and enforces root Principles I and V.
- **Verification**: CI runs static import-boundary checks rejecting imports from private `edgeforge_core` internals by other components and executes producer and consumer contract tests against `../../contracts/core-facade/` and the CLI `--json` schemas.

## Component Scope & Public Surface

- **Component Role**: `edgeforge_core` is the standalone host Python library and Typer CLI (`edgeforge`) responsible for loading curated zoo models, running subprocess conversion and quantization stages, executing manifest-driven preprocessing and CPU evaluation, performing direct FlatBuffers static MCU profiling and data-driven TFLM compatibility analysis, and exporting content-addressed firmware and report artifacts.
- **Inherited Governance**: Inherits `../../.specify/memory/constitution.md` in full; every root principle applies alongside Principles I–X above.
- **Public Contract Surface**: Defined exclusively by `../../contracts/core-facade/` and the versioned `edgeforge` CLI `--json` output schemas. All other symbols and modules inside `edgeforge_core` are private.
- **Execution Environments**: Three isolated environments pinned in `toolchain.lock`—`core` (library, CLI, FlatBuffers profiler, artifact store, evaluation), `torch-export` (PyTorch/Ultralytics ONNX export stage), and `tf-convert` (TensorFlow/`onnx2tf` TFLite conversion and quantization stage)—communicating strictly via files and JSON-lines on `stdout`.

## Quality Gates & Verification Workflow

- **Static & Hygiene Gates**: Every push and pull request MUST pass `mypy --strict`, `ruff` lint/format checks, static import-boundary checks (no web imports, no TensorFlow in `core`/profiler, no private imports from other packages), and static security checks (`shell=False`, argument lists only).
- **Contract & Golden-Vector Gates**: Every change affecting `core-facade`, CLI `--json` schemas, or preprocessing MUST pass producer and consumer contract tests in `../../contracts/core-facade/` and the `golden-vectors` preprocessing contract suite.
- **Functional & Reliability Gates**: Automated tests MUST verify direct FlatBuffers profiling without TensorFlow installed, `"estimate"`-labeled segregated arena outputs, generated `tflm_ops_<version>.json` provenance, atomic artifact-store writes under fault injection, actionable conversion failure payloads without raw tracebacks, metric determinism across repeated seeded runs, and input-hash stage resumability with `--force` override.
- **Headless CLI Smoke Gate**: CI MUST run the `edgeforge` CLI end-to-end without any web or API server or web dependencies installed.

## Governance

- **Hierarchy & Non-Weakening Rule**: This constitution is subordinate to the root constitution at `../../.specify/memory/constitution.md`. In any conflict, the root constitution prevails. Amendments to this document MAY add stricter or `edgeforge_core`-specific rules, but MUST NEVER weaken, contradict, or waive any root principle.
- **Amendment Procedure**:
  1. Every amendment MUST land in its own dedicated commit scoped to governance changes, documenting the rationale in the commit message or pull request description.
  2. Every amendment MUST increment `Version` using semantic versioning (`MAJOR` for backward-incompatible removals or redefinitions of component principles/governance, `MINOR` for new principles or materially expanded requirements, `PATCH` for clarifications or editorial refinements) and update `Last Amended` to the ISO `YYYY-MM-DD` date.
  3. Any amendment affecting `core-facade` or CLI `--json` contracts MUST coordinate a dedicated `contracts/` commit first per root Principle I.
- **Compliance Review**: Every specification, implementation plan, task list, and pull request touching `packages/core` MUST verify compliance with both the root constitution and Principles I–X of this component constitution. Undocumented exceptions are prohibited.

**Version**: 1.0.0 | **Ratified**: 2026-11-20 | **Last Amended**: 2026-11-20
