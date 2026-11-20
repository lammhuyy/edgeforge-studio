# Feature Specification: Convert Zoo Model to Validated FP32 TFLite

**Feature Branch**: `001-convert-zoo-fp32`

**Created**: 2026-11-21

**Status**: Draft

**Input**: User description: "Feature: convert a zoo model to a validated FP32 TFLite file. Why: every later stage (quantize, evaluate, profile, export) depends on it, and conversion is the most fragile part of the whole project. User story: as a developer I run `edgeforge convert mobilenetv2_035_96` and get a validated FP32 .tflite in the artifact store, or an actionable error telling me which stage and which op failed."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Convert a Curated Zoo Model to Validated FP32 TFLite (Priority: P1)

As a developer, I run `edgeforge convert mobilenetv2_035_96` from the command line so that I obtain a verified FP32 `.tflite` model stored safely in the artifact store, accompanied by a numerical parity report and a complete provenance run record, ready for downstream quantization, evaluation, profiling, and export stages.

**Why this priority**: Conversion from a source model to a numerically verified FP32 `.tflite` artifact is the foundational milestone of the host pipeline. Every later stage depends on its output, and format conversion is the highest-risk point of failure in the project.

**Independent Test**: Can be fully tested by executing `edgeforge convert mobilenetv2_035_96` (both default human-readable output and `--json` output) on a clean workspace with no API or web server running, then verifying that the `.tflite` artifact, stage manifests, parity reports, and run record are written atomically under `artifacts/mobilenetv2_035_96/<run_id>/` and validate against the `core-facade` and `run-record` contracts.

**Acceptance Scenarios**:

1. **Given** a valid curated model zoo manifest defining `mobilenetv2_035_96` (PyTorch MobileNetV2 alpha 0.35, 96x96 input, NCHW source layout, NHWC canonical TFLite layout) and pinned toolchain environments, **When** the developer runs `edgeforge convert mobilenetv2_035_96`, **Then** the system executes the Source → ONNX stage followed by the ONNX → TFLite FP32 stage, verifies structural integrity and 16-sample numerical parity at both stages, stores the validated FP32 `.tflite` file in the content-addressed artifact store, writes stage manifests under `artifacts/mobilenetv2_035_96/<run_id>/<stage>/`, and displays a clear human-readable summary including artifact locations and parity results.
2. **Given** the same valid manifest and model, **When** the developer runs `edgeforge convert mobilenetv2_035_96 --json`, **Then** standard output emits a single machine-readable JSON payload conforming strictly to the `core-facade` contract, referencing the run record and output artifact digests, with no stray unstructured text on standard output.
3. **Given** a completed conversion run, **When** the resulting run record is validated against the `run-record` contract, **Then** every required provenance field (input SHA-256 hashes, output artifact SHA-256 hashes, pinned tool/runtime versions, stage parameters, RNG seed, git commit SHA and dirty flag, UTC ISO-8601 timestamp, and per-stage wall-clock durations) is present and valid.

---

### User Story 2 - Manifest Validation and Single-Source Preprocessing (Priority: P1)

As a developer, I rely on a strictly validated YAML zoo manifest as the sole source of model metadata and preprocessing configuration so that malformed manifests fail immediately with clear errors and every downstream stage applies identical, golden-tested preprocessing.

**Why this priority**: Silent preprocessing drift or unchecked manifest configuration invalidates numerical parity checks and corrupts downstream quantization calibration and evaluation.

**Independent Test**: Can be fully tested independently by running manifest validation against valid and intentionally malformed YAML manifests, and running the preprocessing golden-vector test suite against the manifest-defined preprocessing for `mobilenetv2_035_96`.

**Acceptance Scenarios**:

1. **Given** a valid YAML zoo manifest that includes model metadata, source framework declaration (supporting both PyTorch and Keras/TensorFlow source schemas across the zoo), tensor layout declarations (NCHW/NHWC), parity thresholds, and preprocessing parameters, **When** the manifest is loaded, **Then** it validates cleanly into a typed representation without warning or fallback defaults overriding explicit fields.
2. **Given** a malformed YAML zoo manifest (e.g., missing required fields, invalid tensor dimensions, unsupported layout value, negative parity threshold, or invalid preprocessing specification), **When** the developer runs `edgeforge convert <model_id>`, **Then** the command fails immediately before launching any conversion stage and returns a clear, structured validation error pinpointing the offending manifest fields.
3. **Given** the golden input fixtures and expected reference tensors for `mobilenetv2_035_96`, **When** the single manifest-driven preprocessing path processes those inputs, **Then** the resulting tensors match the golden reference values within the contract's specified tolerance.

---

### User Story 3 - Actionable Failure Diagnostics and Atomic Rollback on Errors (Priority: P2)

As a developer, when conversion or numerical parity validation fails on a broken or incompatible model, I receive a structured, actionable error identifying the failing stage, the offending operator (when known), and a concise excerpt of the converter log, while the artifact store remains completely free of half-written files.

**Why this priority**: Model conversion frequently fails due to unsupported operators, shape mismatches, or numerical drift; actionable diagnostics eliminate hours of sifting through raw converter logs, and atomic writes protect the artifact store from corruption.

**Independent Test**: Can be fully tested by invoking conversion on a deliberately broken model (e.g., a model containing an unsupported or unconvertible operator, and a case triggering a parity threshold violation) and verifying both the structured error output (human and `--json`) and the absence of partial artifacts in the artifact store.

**Acceptance Scenarios**:

1. **Given** a deliberately broken model that fails during ONNX export or TFLite conversion (such as an unsupported operator or converter error), **When** the developer runs `edgeforge convert <broken_model_id>` (with or without `--json`), **Then** the command exits non-zero and reports a structured error containing the failing stage name, the offending operator name (when identifiable from the converter output), and a bounded, relevant excerpt of the converter log, with no raw unhandled traceback displayed as the user-facing error.
2. **Given** a converted FP32 `.tflite` model whose outputs deviate from the ONNX reference outputs beyond the manifest-configured parity threshold on one or more of the 16 test samples, **When** the TFLite validation step executes, **Then** the stage fails with a structured parity diagnostic stating the stage name, observed maximum absolute difference, configured threshold, and failing sample summary.
3. **Given** a stage that fails or is interrupted mid-write, **When** the artifact store and `artifacts/<model_id>/<run_id>/<stage>/` directory are inspected afterward, **Then** a readable error record is preserved and zero partial, corrupted, or half-written output artifacts exist in the store.

---

### User Story 4 - Resumable Stages, Determinism, and `--force` Override (Priority: P2)

As a developer, when I re-run conversion with unchanged inputs, manifest, toolchain, and seed, completed stages are automatically skipped via input-hash matching, while `--force` lets me recompute from scratch and still obtain identical parity metrics.

**Why this priority**: Conversion stages are slow and computationally expensive; hash-keyed resumability speeds up iterative development and failure recovery, while deterministic metrics guarantee reproducible science.

**Independent Test**: Can be fully tested by running `edgeforge convert mobilenetv2_035_96` twice consecutively with the same seed (verifying stage reuse and wall-clock speedup on the second run), then running a third time with `--force` (verifying full stage re-execution, identical parity metrics, and recorded output hash-match comparison).

**Acceptance Scenarios**:

1. **Given** a prior successful conversion run for `mobilenetv2_035_96` with unchanged input files, manifest parameters, seed, and pinned toolchain, **When** the developer re-runs `edgeforge convert mobilenetv2_035_96`, **Then** the system matches the canonical stage input hashes, skips both completed stages without invoking the heavy converter subprocesses, and reports the reused artifacts and stage status cleanly.
2. **Given** a prior run where Source → ONNX succeeded but ONNX → TFLite FP32 failed (and the underlying issue is then fixed without changing ONNX inputs), **When** the developer re-runs `edgeforge convert <model_id>`, **Then** the completed Source → ONNX stage is skipped and execution resumes at ONNX → TFLite FP32.
3. **Given** a prior successful run, **When** the developer runs `edgeforge convert mobilenetv2_035_96 --force` with the same inputs and RNG seed, **Then** every stage re-executes from scratch, produces identical numerical parity metrics, writes a fresh run record, and records the output artifact SHA-256 digests along with whether they matched the previous reference run.

---

### Edge Cases

- **Unknown model identifier**: Running `edgeforge convert nonexistent_model` MUST fail fast with a clear error listing available zoo model IDs and MUST NOT create partial run directories.
- **Corrupted or missing source weights**: If declared source weights are missing or fail SHA-256 verification before export, the run MUST fail before conversion with a clear integrity error.
- **Non-finite numerical outputs (`NaN` / `Inf`)**: If either the ONNX or FP32 TFLite model produces `NaN` or `Inf` on any of the 16 parity samples, numerical parity validation MUST fail immediately even if naive difference calculations would evaluate abnormally.
- **Unidentifiable operator name in converter failure**: When a converter crashes without naming a specific operator (e.g., generic graph/shape error or non-zero exit), the structured error MUST still report the failing stage, set the operator field to null/unknown explicitly, and include the bounded converter log excerpt.
- **Layout mismatch between source (NCHW) and canonical TFLite (NHWC)**: Parity comparison between ONNX (NCHW) and TFLite FP32 (NHWC) MUST correctly transpose inputs/outputs according to manifest layout declarations so layout differences do not cause false parity failures or silent accuracy corruption.
- **Changed manifest parameter or toolchain version**: Modifying any manifest parameter (such as parity threshold, input resolution, or preprocessing constant), RNG seed, or pinned version in `toolchain.lock` MUST change the canonical stage input hash and invalidate cached stage reuse automatically.
- **Dirty git working tree**: When conversion runs on a repository with uncommitted modifications, the stage manifest and run record MUST still succeed and record the git commit SHA with `git_dirty: true`.
- **Standalone execution without web/API services**: Running `edgeforge convert` in an environment where no API server, web frontend, or web packages exist MUST succeed with zero web-related imports or errors.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Zoo Manifest Schema & Validation — ZOO-4)**: The system MUST load and validate the YAML model zoo manifest against a strict typed schema before executing any pipeline stage; any invalid, incomplete, or out-of-range manifest MUST fail immediately with a clear, structured validation error identifying the invalid fields.
- **FR-002 (Multi-Framework Zoo Support & Initial Model — ZOO-1)**: The zoo manifest schema MUST support both PyTorch and Keras/TensorFlow model source definitions across the project; this feature MUST ship the validated manifest entry and conversion workflow for the PyTorch `mobilenetv2_035_96` model (MobileNetV2 width multiplier 0.35, 96x96 RGB input, source layout NCHW, canonical TFLite layout NHWC).
- **FR-003 (Single Manifest-Driven Preprocessing — ZOO-5)**: All input preprocessing (resize, channel order, scaling, normalization, layout formatting) MUST execute through one authoritative code path driven exclusively by the zoo manifest, and MUST pass golden-vector verification tests conforming to the `golden-vectors` contract.
- **FR-004 (Staged Conversion Pipeline — ING-1)**: Conversion MUST execute as two distinct, isolated subprocess stages—(1) `source_to_onnx` (Source → ONNX) and (2) `onnx_to_tflite_fp32` (ONNX → TFLite FP32)—operating inside their pinned environments recorded in `toolchain.lock` and communicating strictly through files and structured JSON-lines on standard output using argument lists only (never shell command strings).
- **FR-005 (ONNX Structural & Numerical Validation — ING-2)**: The `source_to_onnx` stage MUST validate the exported ONNX graph via structural model checking (`onnx.checker`), complete shape inference, and numerical parity comparison against the source framework across 16 deterministic sample inputs, recording the maximum absolute difference and pass/fail verdict against a manifest-configurable threshold.
- **FR-006 (FP32 TFLite Numerical Parity Validation — ING-3)**: The `onnx_to_tflite_fp32` stage MUST run inference on the produced FP32 `.tflite` model and compare its outputs against ONNX Runtime inference outputs on the exact same 16 sample inputs (accounting for NCHW/NHWC layout transposition per the manifest); any non-finite value or maximum absolute difference exceeding the manifest-configurable threshold MUST fail the stage with a structured diagnostic report.
- **FR-007 (Actionable Conversion Failure Errors — ING-6)**: Any failure during manifest loading, source export, ONNX validation, TFLite conversion, or parity verification MUST produce a structured error containing the failing stage identifier, the offending operator name (when identifiable, or explicit `null` when unknown), a human-readable summary message, and a bounded excerpt of the converter log—never an unhandled raw traceback.
- **FR-008 (Stage Manifests & Provenance Run Record — ARC-8)**: Each stage MUST write a stage manifest under `artifacts/<model_id>/<run_id>/<stage>/` containing input SHA-256 hashes, output artifact SHA-256 hashes, pinned tool/runtime versions, stage parameters, RNG seed, git commit SHA and dirty flag, UTC ISO-8601 timestamp, and stage wall-clock duration; the overall conversion run MUST emit a run record validating against the `run-record` contract.
- **FR-009 (Content-Addressed Atomic Artifact Persistence — NFR-5)**: Every output artifact, parity report, stage manifest, and run record MUST be persisted to the content-addressed artifact store and run directory by writing to a temporary file on the same filesystem and atomically moving it into place; a failed or interrupted stage MUST leave a readable error record and MUST NEVER leave a half-written artifact.
- **FR-010 (Input-Hash Resumability & `--force` Override — CLI-2)**: Each stage MUST compute a canonical input hash covering its input artifact digests, relevant manifest parameters, seed, and pinned stage tool versions; re-running `edgeforge convert` MUST skip stages whose canonical input hash matches a previously completed valid stage unless `--force` is specified to recompute all stages.
- **FR-011 (Metric Determinism & Hash Tracking — ARC-9)**: Given identical inputs, manifest parameters, RNG seed, and pinned toolchain, repeated runs MUST produce identical numerical parity metrics; every run record MUST record output artifact SHA-256 hashes and, when compared against a prior/reference run, explicitly state whether binary file hashes matched.
- **FR-012 (Standalone CLI & Contract-Compliant `--json` Output)**: The `edgeforge convert <model_id>` CLI command MUST operate standalone with zero web or API dependencies, support explicit options including `--seed`, `--force`, and `--json`, emit human-readable progress and summary output by default, and emit valid JSON conforming strictly to the `core-facade` contract when `--json` is passed.
- **FR-013 (Scope Boundaries)**: This feature MUST NOT include quantization (`FP16`, `INT8` dynamic, `INT8` full-integer), dataset accuracy evaluation, static MCU profiling, firmware/C-header export, API/web integration, Raspberry Pi benchmarking, or `YOLOv8` conversion.

### Key Entities

- **Zoo Manifest (`ModelSpec`)**: Typed declarative specification for each curated model, including unique `model_id`, source framework (`pytorch` or `keras`), architecture/variant parameters, weight provenance (source reference and expected checksum), input/output tensor shapes and layouts (`NCHW`/`NHWC`), authoritative preprocessing specification, and stage-specific parity tolerances.
- **Conversion Run (`RunRecord`)**: Top-level provenance and status document conforming to the `run-record` contract, uniquely identified by `<run_id>` for a `<model_id>`, aggregating stage manifests, per-stage durations, parity reports, output artifact SHA-256 digests, git state, RNG seed, and final status (`succeeded` or `failed`).
- **Stage Manifest (`StageManifest`)**: Per-stage provenance artifact stored at `artifacts/<model_id>/<run_id>/<stage>/`, capturing stage name, canonical stage input hash, input/output SHA-256 digests, pinned tool versions, stage parameters, RNG seed, git commit SHA and dirty flag, UTC timestamp, duration, cache-hit indicator, and outcome.
- **Parity Report (`ParityReport`)**: Structured numerical verification record produced for each conversion boundary (`source_vs_onnx` and `onnx_vs_tflite_fp32`), recording sample count (16), RNG seed, maximum absolute difference, mean absolute difference, configured threshold, non-finite check status, and pass/fail verdict.
- **Artifact Entry (`ArtifactRef`)**: Immutable content-addressed object keyed by SHA-256 digest representing an exported `.onnx` model, validated FP32 `.tflite` model, report, or manifest, written atomically.
- **Conversion Error (`ConversionError`)**: Structured failure payload conforming to the `core-facade` error contract, containing error code, failing stage name, offending operator name (optional/nullable), diagnostic message, parity details (when applicable), and bounded converter log excerpt.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Executing `edgeforge convert mobilenetv2_035_96` on a clean environment with no web or API server running produces a validated FP32 `.tflite` artifact in the content-addressed artifact store and completes end-to-end without manual intervention.
- **SC-002**: The golden-vector preprocessing verification test suite passes 100% of assertions for `mobilenetv2_035_96` using the single manifest-driven preprocessing path.
- **SC-003**: Both numerical parity checks (Source vs. ONNX and ONNX vs. FP32 TFLite) execute across all 16 deterministic sample inputs, emit complete parity reports, and verify maximum absolute difference within the manifest-configured threshold with zero non-finite outputs.
- **SC-004**: 100% of generated run records and CLI `--json` outputs validate with zero schema errors against the `run-record` and `core-facade` contracts, including all required provenance fields and per-stage timings.
- **SC-005**: An automated failure-path test using a deliberately broken model fails cleanly at the expected stage, emits a structured actionable error identifying the failing stage, offending operator (when known), and converter log excerpt with zero unhandled raw tracebacks, and leaves zero partial files in the artifact store.
- **SC-006**: Re-running conversion with unchanged inputs and seed skips 100% of previously completed stages; re-running with `--force` and the same seed reproduces identical numerical parity metrics across runs.
- **SC-007**: Submitting malformed zoo manifests fails 100% of invalid test cases prior to stage execution with explicit field-level error diagnostics.

## Assumptions

- **Default Parity Threshold**: Unless overridden in a model's zoo manifest entry, the default FP32 maximum absolute difference threshold is `1e-4` for both Source → ONNX and ONNX → TFLite FP32 parity checks.
- **16 Parity Sample Inputs**: The 16 sample inputs are deterministically generated from the run's RNG seed (default seed `42` when `--seed` is omitted) in the input domain defined by the model manifest and processed through the single manifest-driven preprocessing path so both parity checks compare identical tensors without requiring external dataset downloads.
- **Model Weights Provenance**: In accordance with root Constitution Principle VI, binary model weights are never committed to git. For `mobilenetv2_035_96`, the zoo manifest specifies a reproducible pretrained weight source and checksum (with support for a local weight cache/override for offline runs), while automated fast CI tests may use deterministic seeded fixtures where appropriate.
- **Contract Alignment**: The `core-facade`, `run-record`, and `golden-vectors` contracts in `../../contracts/` are the authoritative schemas; if any schema files do not yet exist in `../../contracts/`, they MUST be authored and committed in a dedicated `contracts/` commit before implementation begins (per root Constitution Principle I).
- **Converter Log Excerpt Bounds**: The bounded converter log excerpt in structured conversion errors defaults to capturing the most relevant diagnostic lines (up to 40 lines / 4 KB) focused around error and operator messages while keeping the full stage log accessible in the run's stage directory for deep debugging.
- **Scope Exclusions**: Quantization (`FP16`, `INT8`), accuracy evaluation on benchmark datasets, static MCU profiling, firmware/C-header export, API/web services, Raspberry Pi edge execution, and `YOLOv8` are explicitly excluded from this feature and deferred to subsequent features.
