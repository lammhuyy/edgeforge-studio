# Feature Specification: Firmware-Ready Bundle Export with Compile-Tested C Array

**Feature Branch**: `006-export-firmware-bundle`

**Created**: 2026-11-27

**Status**: Draft

**Input**: User description: "Feature: export a firmware-ready bundle with a compile-tested C array. Why: the output must be directly usable by an MCU engineer, and a bundle that does not compile or does not match the .tflite byte for byte is worthless. User story: as a developer I run `edgeforge export mobilenetv2_035_96 --run <run_id> --mode int8_full --out bundle.zip` and get a bundle I can drop into a TFLite Micro project."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Export a Complete Firmware-Ready Bundle from a Pipeline Run (Priority: P1)

As an embedded ML developer, I run `edgeforge export mobilenetv2_035_96 --run <run_id> --mode int8_full --out bundle.zip` so that I receive a self-contained `.zip` archive containing the `.tflite` model, compile-ready C/C++ model byte array files (`model_data.h` and `model_data.cc`), contract-validated `model_metadata.json`, an exact `model_ops_resolver.h` header, and a copy-pasteable `README_integration.md` guide that I can drop directly into a TensorFlow Lite for Microcontrollers (TFLite Micro) firmware project.

**Why this priority**: Producing a drop-in, self-contained firmware bundle is the primary end-user deliverable of the export workflow; without all five cohesive artifacts, an MCU engineer cannot integrate the model without manual error-prone conversion and lookup steps.

**Independent Test**: Can be fully tested by executing `edgeforge export <model_id> --run <run_id> --mode <mode> --out bundle.zip` against a completed run containing converted, quantized, and profiled artifacts, inspecting the `.zip` archive to verify all five required deliverables are present and non-empty, validating `model_metadata.json` against the finalized `model-metadata` contract, and verifying that `README_integration.md` contains real input quantization scale and zero-point values from the exported model.

**Acceptance Scenarios**:

1. **Given** a completed pipeline run `<run_id>` for `mobilenetv2_035_96` with a profiled `int8_full` variant, **When** the developer runs `edgeforge export mobilenetv2_035_96 --run <run_id> --mode int8_full --out bundle.zip`, **Then** `bundle.zip` is written atomically and contains all five required deliverables:
   - `model_mobilenetv2_035_96_int8_full.tflite`
   - `model_data.h` and `model_data.cc`
   - `model_metadata.json`
   - `model_ops_resolver.h`
   - `README_integration.md`
2. **Given** an exported `model_metadata.json`, **When** it is inspected and validated against the `model-metadata` contract, **Then** it passes schema validation with zero errors and includes: input/output tensor names, shapes, dtypes, quantization scales and zero-points; preprocessing description; class labels; ordered operator list; estimated tensor arena (lower bound and planned estimate, explicitly labeled as estimates) segregated from estimated Flash; per-target fit verdicts; an operator resolver code snippet; and `mcu_ready` boolean with explicit reasons.
3. **Given** an exported `model_ops_resolver.h`, **When** it is inspected against the model's operator list, **Then** it defines a `MicroMutableOpResolver<N>` registration function where `N` equals the exact count of distinct TFLite Micro operators required by the model and registers each required operator with zero missing or extraneous operators.
4. **Given** an exported `README_integration.md`, **When** an MCU engineer reads it, **Then** it provides a concise, copy-pasteable integration guide covering tensor arena allocation (using the model's estimated arena size with an explicit static-estimate disclaimer), TFLite Micro interpreter setup referencing `model_data.h` and `model_ops_resolver.h`, and an input quantization snippet populated with the model's actual input tensor scale and zero-point values.

---

### User Story 2 - Guarantee C-Array Compilation, Byte-Exact Round-Trip Fidelity, and Idempotency (Priority: P1)

As an MCU engineer, I rely on the exported `model_data.h` and `model_data.cc` compiling cleanly with standard C/C++ toolchains (host `g++`, and `arm-none-eabi-gcc -mcpu=cortex-m4` when available), supporting toolchain-overridable flash-placement macros (Keil, GCC, IAR), matching the `.tflite` binary byte for byte on round-trip parsing, and producing identical outputs across repeated exports.

**Why this priority**: A generated C array that fails to compile, corrupts even a single byte of the FlatBuffer payload, lacks 16-byte alignment for CMSIS-NN/SIMD loads, or produces non-deterministic diffs is unusable in production firmware and breaks reproducible builds.

**Independent Test**: Can be fully tested by (a) compiling the generated `model_data.cc` and `model_data.h` with host `g++` (and with `arm-none-eabi-gcc -mcpu=cortex-m4` when installed) plus checking custom `MODEL_DATA_SECTION` macro overrides, (b) parsing all hex byte literals back out of `model_data.cc` and comparing the reconstructed bytes and declared `<name>_len` against `model_<id>_<mode>.tflite`, and (c) running export twice for the same run and verifying byte-identical generated source files and metadata.

**Acceptance Scenarios**:

1. **Given** exported `model_data.h` and `model_data.cc`, **When** their structure is inspected, **Then** they include:
   - Header include guards and `extern "C"` linkage guards where applicable for C/C++ interoperability.
   - A generated-file header comment recording tool version, model SHA-256 hash, and generation date.
   - A `16`-byte aligned (`alignas(16)`) constant byte array and matching `const unsigned int <name>_len` symbol.
   - Overridable flash-placement macro hooks (such as `MODEL_DATA_SECTION`) with documented toolchain-aware defaults/overrides for GCC, Keil (Arm Compiler), and IAR.
2. **Given** exported `model_data.h` and `model_data.cc`, **When** compiled on the host with `g++`, **Then** compilation succeeds with exit code `0` and zero errors.
3. **Given** an environment where `arm-none-eabi-gcc` is installed, **When** `model_data.cc` and `model_data.h` are compiled with `-mcpu=cortex-m4`, **Then** cross-compilation succeeds with exit code `0` and zero errors.
4. **Given** exported `model_data.cc` and `model_<id>_<mode>.tflite`, **When** the byte values are parsed back from the C array and compared to the `.tflite` file, **Then** the byte sequence is 100% identical byte for byte, the byte count equals `<name>_len`, and the SHA-256 hash in the header comment matches the `.tflite` file's SHA-256 digest.
5. **Given** the same completed run, model, and mode exported twice, **When** the outputs of both exports are compared, **Then** the generated files are deterministic and identical (idempotent generation).

---

### User Story 3 - Safely Export Non-MCU-Ready Variants with Explicit `NOT MCU-READY` Markings (Priority: P1)

As a developer evaluating a model variant that contains `UNSUPPORTED` TFLite Micro operators (or other blocking MCU deployment hazards), I can still export the bundle for inspection, debugging, or host/custom-kernel prototyping, while the bundle metadata, integration guide, resolver header, and CLI output unambiguously mark the variant as `NOT MCU-READY` with concrete reasons so it can never be mistaken for production-ready firmware.

**Why this priority**: Blocking export completely prevents engineers from inspecting models or prototyping custom TFLM kernels, whereas silently exporting an incompatible model as MCU-ready causes wasted hours debugging firmware failures on target hardware.

**Independent Test**: Can be fully tested by exporting a model variant containing at least one `UNSUPPORTED` operator, verifying that the `.zip` bundle is still produced with all five items and passes `model-metadata` schema validation, `g++` compile testing, and byte-exact round-trip verification, while confirming `model_metadata.json` sets `mcu_ready: false` with non-empty `mcu_ready_reasons` naming the unsupported operator(s), and CLI output plus `README_integration.md` prominently display `NOT MCU-READY` with those reasons.

**Acceptance Scenarios**:

1. **Given** a profiled model variant containing one or more `UNSUPPORTED` operators, **When** `edgeforge export` is executed, **Then** the command succeeds in producing the complete `.zip` bundle (all five items) rather than silently dropping the artifact, and the generated `model_data.h`/`model_data.cc` still pass compile and round-trip checks.
2. **Given** that exported `UNSUPPORTED`-op bundle, **When** `model_metadata.json`, `README_integration.md`, `model_ops_resolver.h`, and the CLI output (both human-readable and `--json`) are inspected, **Then** `mcu_ready` is `false`, `NOT MCU-READY` is prominently displayed, and explicit reasons list every unsupported operator (and any additional blocking deployment hazards or failed target fits).
3. **Given** an `UNSUPPORTED`-op variant, **When** `model_ops_resolver.h` is generated, **Then** it registers only valid TFLite Micro supported operators, annotates each unsupported operator clearly as unregistrable/missing with a `NOT MCU-READY` warning comment, and never emits nonexistent TFLite Micro registration calls.

---

### User Story 4 - Atomic Persistence, Contract Compliance, and Standalone CLI / Facade Operation (Priority: P2)

As a developer or downstream integrator, I invoke export via the standalone `edgeforge export` CLI (human or `--json` mode) or the public `core-facade` interface without starting any API or web server, confident that both the content-addressed artifact store entry and the `--out` `.zip` file are written atomically and that invalid inputs fail fast with actionable structured errors and zero partial files.

**Why this priority**: Atomic outputs and strict contract compliance guarantee that downstream tools and CI pipelines never consume half-written archives or unvalidated metadata, while preserving standalone core independence.

**Independent Test**: Can be fully tested by running `edgeforge export ... --json` and the `core-facade` export entry point offline without web packages, verifying atomic replacement behavior (including failure/fault injection leaving no partial `--out` `.zip` or store files), and testing invalid run IDs, missing variants, or unwritable output paths for structured actionable errors.

**Acceptance Scenarios**:

1. **Given** a valid run and variant, **When** `edgeforge export` runs with `--json` (or via `core-facade`), **Then** the bundle is stored atomically in the content-addressed artifact store, copied/written atomically to `--out`, and the returned envelope validates against the `core-facade` contract while referencing the finalized `model-metadata` schema version.
2. **Given** an error during export (e.g., unknown `--run`, missing `--mode` artifact, corrupt `.tflite`, or I/O failure mid-write), **When** `edgeforge export` fails, **Then** it exits non-zero, emits a structured actionable error naming the stage and cause with zero raw tracebacks, and leaves no partial or corrupted `.zip` file at `--out` or in the artifact store.

---

### Edge Cases

- **Variant with `UNSUPPORTED` or `CUSTOM` operators**: Export MUST still succeed and produce all five items, MUST set `mcu_ready: false` with reasons naming each unsupported/custom operator, MUST mark CLI output, `README_integration.md`, and `model_ops_resolver.h` as `NOT MCU-READY`, and MUST NOT emit invalid `Add*()` resolver calls for unsupported ops.
- **Variant with zero supported ops (e.g., all ops unsupported or pass-through model)**: `model_ops_resolver.h` MUST remain syntactically valid (avoiding invalid `MicroMutableOpResolver<0>` template instantiations or documenting a safe minimum capacity with clear comments) while accurately reporting the model's op list in `model_metadata.json`.
- **Variant with floating-point inputs (`fp32` / `fp16` / `int8_full_floatio`)**: `README_integration.md` MUST adapt the input preparation snippet cleanly for float inputs (instead of fabricating fake scale/zero-point values) while still providing the real scale and zero-point quantization formula whenever the input tensor is quantized (`int8` / `uint8`).
- **Multiple input or output tensors / per-channel quantization scales**: `model_metadata.json` MUST preserve all input and output tensors in order, including multi-element scale/zero-point arrays when present, and `README_integration.md` MUST use the primary input tensor's real scale and zero-point without crashing on list-valued quantization parameters.
- **Model IDs or mode names containing hyphens or leading digits**: C/C++ symbol names (`<name>` and `<name>_len`) and header include guards MUST be sanitized into valid C/C++ identifiers so generated `.h`/`.cc` files always compile cleanly.
- **Existing `--out` file**: Overwriting an existing file at `--out` MUST happen via atomic temp-file replacement on the same filesystem so a crash mid-write never corrupts a previously exported bundle.
- **Missing profile data for a run variant**: If `profile.json` has not yet been generated for the requested `(--run, --mode)`, export MUST either fail fast with an actionable error instructing the user to run profiling first (or run static profiling deterministically if configured) rather than emitting empty/fabricated arena, Flash, or compatibility fields.
- **Optional `arm-none-eabi-gcc` unavailable**: Absence of `arm-none-eabi-gcc` on the host MUST NOT fail export or host CI; host `g++` compile verification MUST still pass, and cross-compile verification executes automatically whenever `arm-none-eabi-gcc` is present.
- **No labels configured for a model**: If a model manifest has no class labels file or an empty label list, `model_metadata.json` MUST record an empty labels list rather than failing or fabricating labels.
- **Repeated runs / deterministic ZIP archive**: Re-exporting the same `(--run, --mode)` MUST produce identical generated file contents (using deterministic run provenance date/timestamps and sorted archive entry order) so repeated runs are idempotent.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Export CLI & Facade Invocation)**: System MUST provide an `edgeforge export <model_id> --run <run_id> --mode <mode> --out <path>` CLI command (supporting both human-readable summary output and `--json` machine-readable output) as well as a corresponding `core-facade` export entry point, operating completely offline without any API or web server dependencies.
- **FR-002 (Required Five-Item Bundle Contents)**: The exported `.zip` archive MUST contain all five deliverables at its root:
  1. `model_<id>_<mode>.tflite` — the exact `.tflite` binary for the selected run variant.
  2. `model_data.h` and `model_data.cc` — the C/C++ model byte array declaration and definition.
  3. `model_metadata.json` — contract-validated deployment metadata.
  4. `model_ops_resolver.h` — generated TFLite Micro operator resolver header.
  5. `README_integration.md` — concise, copy-pasteable TFLite Micro integration guide.
- **FR-003 (C/C++ Model Array Specification — `model_data.h` & `model_data.cc`)**: The generated `model_data.h` and `model_data.cc` MUST include:
  - Header include guards (`#ifndef` / `#define` / `#endif`) in `model_data.h`.
  - `extern "C"` linkage guards (`#ifdef __cplusplus`) where applicable so C and C++ translation units can link cleanly.
  - A generated-file header comment in both files recording the EdgeForge tool version, the `.tflite` SHA-256 hash, and the generation date.
  - Overridable flash-placement macro hooks (including `MODEL_DATA_SECTION`) with toolchain-specific defaults/override hooks supporting GCC, Keil (Arm Compiler), and IAR.
  - A 16-byte aligned (`alignas(16)`) `const unsigned char` byte array containing the exact bytes of `model_<id>_<mode>.tflite`.
  - A matching `const unsigned int <name>_len` length constant equal to the exact byte length of the `.tflite` file.
- **FR-004 (Deployment Metadata Specification — `model_metadata.json`)**: `model_metadata.json` MUST validate strictly against the finalized `model-metadata` contract and MUST contain:
  - Schema version and provenance fields (model ID, mode, run ID, `.tflite` SHA-256 hash, tool version, TFLM operator catalog version).
  - Input and output tensor descriptors: name, shape, dtype, quantization scales, and zero-points.
  - Preprocessing description derived from the single authoritative zoo manifest preprocessing definition.
  - Class labels list (from the model/dataset configuration, or empty list if none).
  - Operator list with per-operator compatibility classifications.
  - Estimated tensor arena (reporting both theoretical lower bound and planned estimate, explicitly labeled as `"estimate"`) strictly segregated from estimated Flash footprint.
  - Per-target MCU fit verdicts (from the run's profile report, preserving static-estimate labeling).
  - An operator resolver snippet matching `model_ops_resolver.h`.
  - `mcu_ready` boolean accompanied by a list of human-readable `mcu_ready_reasons` explaining readiness or every blocking issue.
- **FR-005 (Generated Operator Resolver — `model_ops_resolver.h`)**: `model_ops_resolver.h` MUST declare a TFLite Micro `MicroMutableOpResolver<N>` registration helper containing include guards, a generated-file header comment, and exact `Add<Op>()` registrations matching the distinct supported TFLite Micro operators required by the model, with `N` equal to the exact count of registered operators.
- **FR-006 (Integration Guide — `README_integration.md`)**: `README_integration.md` MUST provide a short, copy-pasteable TFLite Micro integration guide containing:
  - Prominent MCU-readiness banner (`MCU-READY` or `NOT MCU-READY` with reasons).
  - Static tensor arena allocation snippet sized from the model's estimated arena (with an explicit static-estimate disclaimer).
  - Interpreter setup snippet wiring `model_data.h` and `model_ops_resolver.h`.
  - Input quantization (or float-input preparation) snippet populated with the exported model's actual input tensor scale, zero-point, shape, and dtype.
- **FR-007 (Compile-Test Guarantee)**: Generated `model_data.h` and `model_data.cc` MUST compile cleanly with `g++` on the host (zero errors). When `arm-none-eabi-gcc` is available in the environment, they MUST also compile cleanly with `-mcpu=cortex-m4`. Toolchain flash-placement macro overrides (e.g., `-DMODEL_DATA_SECTION=...`) MUST compile cleanly.
- **FR-008 (Byte-Exact Round-Trip & Idempotency)**: Parsing the byte literals back out of `model_data.cc` MUST yield a byte sequence identical byte for byte to `model_<id>_<mode>.tflite`, with length equal to `<name>_len`. Repeated exports of the same run, model, and mode MUST be idempotent, producing identical generated files and deterministic archive structure.
- **FR-009 (Non-MCU-Ready / `UNSUPPORTED`-Op Export Policy)**: A model variant containing one or more `UNSUPPORTED` operators MUST still be exportable, MUST NEVER be labeled MCU-ready, and MUST set `mcu_ready: false` with explicit reasons naming each unsupported operator across `model_metadata.json`, `README_integration.md`, `model_ops_resolver.h` comments, and CLI output (`NOT MCU-READY`).
- **FR-010 (Contract Governance & Finalization)**: System MUST consume the `run-record`, `model-metadata`, and `core-facade` contracts, and MUST finalize the `model-metadata` contract in a dedicated root `contracts/` commit first before core implementation depends on any finalized fields.
- **FR-011 (Atomic Outputs & Content-Addressed Storage)**: All generated outputs (the content-addressed artifact store bundle/files and the user-specified `--out` `.zip` archive) MUST be written via temporary files on the same filesystem and promoted atomically so crashes or errors never leave half-written or corrupted files.
- **FR-012 (Structured Actionable Errors)**: Invalid arguments, missing run or variant artifacts, missing profile data, contract validation failures, or I/O failures MUST fail fast with structured actionable errors (no raw unhandled tracebacks) and leave zero partial artifacts.
- **FR-013 (Explicit Scope Exclusions)**: API download endpoints (`edgeforge_api`), web UI components, Raspberry Pi deployment/benchmarking, and on-device MCU flashing/execution are explicitly out of scope for this feature.

### Key Entities

- **Firmware Export Bundle**: A deterministic, atomically written `.zip` archive packaging the five deliverables (`model_<id>_<mode>.tflite`, `model_data.h`/`model_data.cc`, `model_metadata.json`, `model_ops_resolver.h`, and `README_integration.md`) for a specific `(model_id, run_id, mode)` variant.
- **C-Array Model Artifact (`model_data.h` / `model_data.cc`)**: Pair of compile-tested C/C++ source files encoding the exact `.tflite` bytes in an `alignas(16)` constant array with `<name>_len`, include guards, `extern "C"` linkage, provenance header comment, and overridable Keil/GCC/IAR flash-placement macros.
- **Model Deployment Metadata (`model_metadata.json`)**: Contract-validated structured summary capturing tensor I/O quantization parameters, manifest preprocessing, labels, operator list, segregated Flash and static arena estimates, per-target fit verdicts, operator resolver snippet, and `mcu_ready` boolean with explicit reasons.
- **Operator Resolver Header (`model_ops_resolver.h`)**: Generated C++ header defining a `MicroMutableOpResolver<N>` setup helper registering the exact distinct TFLite Micro operators needed by the model (and annotating any unsupported ops as `NOT MCU-READY`).
- **MCU Readiness Verdict**: A boolean (`mcu_ready`) plus ordered list of human-readable reasons determining whether a variant can be deployed directly to TFLite Micro without operator or hardware blockers.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of exported `.zip` bundles for valid run variants contain all five required deliverables (`model_<id>_<mode>.tflite`, `model_data.h` + `model_data.cc`, `model_metadata.json`, `model_ops_resolver.h`, and `README_integration.md`) and pass `model-metadata` contract validation with zero schema errors.
- **SC-002**: 100% of exported C-array pairs (`model_data.h` and `model_data.cc`) compile with zero errors on the host compiler (`g++`), and 100% compile with zero errors under `arm-none-eabi-gcc -mcpu=cortex-m4` whenever the ARM cross-compiler is present in the environment.
- **SC-003**: 100% of round-trip verification checks reconstruct a byte sequence from `model_data.cc` that is 100% byte-for-byte identical to `model_<id>_<mode>.tflite` with zero length or checksum discrepancies.
- **SC-004**: 100% of repeated export runs for the same `(model_id, run_id, mode)` produce byte-identical generated source files, metadata, resolver headers, and integration guides (100% idempotency).
- **SC-005**: 100% of exported variants containing `UNSUPPORTED` operators still produce a complete, valid `.zip` bundle while unambiguously reporting `mcu_ready: false` (`NOT MCU-READY`) with explicit reasons naming every unsupported operator in metadata, guide, and CLI output—0% false-positive MCU-ready labels.
- **SC-006**: 100% of simulated mid-write failures and invalid-input invocations produce structured actionable errors with zero raw tracebacks and leave zero partial or corrupted `.zip` files at the destination path or in the artifact store.

## Assumptions

- **Deterministic Generation Date for Idempotency**: To satisfy both the requirement for a generation date in the header comment of `model_data.h`/`model_data.cc` and the requirement that generation is idempotent, the date/timestamp embedded in generated headers and ZIP entry metadata will be derived deterministically from the source run's recorded UTC provenance timestamp (from `run.json` / `profile.json`) rather than wall-clock time at export invocation.
- **C Symbol Naming Convention**: The C array symbol `<name>` defaults to a sanitized, deterministic identifier derived from `model_<id>_<mode>_data` (e.g., `model_mobilenetv2_035_96_int8_full_data` with length `model_mobilenetv2_035_96_int8_full_data_len`), ensuring valid C/C++ identifiers across all zoo model IDs and quantization modes.
- **Flash-Placement Macro Hook**: `model_data.h` / `model_data.cc` define a default `#ifndef MODEL_DATA_SECTION` guard with documented toolchain blocks for GCC (`__attribute__((section(...)))` or empty default), Keil/Arm Compiler, and IAR (`_Pragma(...)` / `@`), allowing firmware projects to override placement cleanly via `-DMODEL_DATA_SECTION=...` without modifying generated files.
- **MCU-Readiness Criteria**: A variant is marked `mcu_ready: true` only when it has zero `UNSUPPORTED` or `UNKNOWN` operators, zero blocking static hazards (such as dynamic-shape tensors or unsupported dtype combinations), and—when target verdicts are present—at least one evaluated target does not report `DOES_NOT_FIT` (with reasons listing any non-fitting targets or warnings clearly). Any `UNSUPPORTED` operator unconditionally forces `mcu_ready: false` (`NOT MCU-READY`).
- **Prerequisite Run Artifacts**: `edgeforge export` consumes an existing completed run (`run.json`, the variant `.tflite` artifact, and its `profile.json`) via the `run-record` contract; if required profile data is missing for the requested variant, export fails fast with an actionable message telling the user to run `edgeforge profile` first.
- **Resolver Header Compile Scope**: Host `g++` and optional `arm-none-eabi-gcc -mcpu=cortex-m4` compile tests validate `model_data.h` and `model_data.cc` standalone (which have zero external TFLM header dependencies); `model_ops_resolver.h` targets TFLite Micro's `tensorflow/lite/micro/micro_mutable_op_resolver.h` and can additionally be syntax-checked against a minimal TFLM mock header in unit tests.
- **Contract-First Sequencing**: Finalizing `contracts/model-metadata/` lands in a dedicated root commit prior to `packages/core` implementation consuming the finalized schema, preserving backward compatibility with existing contract governance.
- **Out-of-Scope Boundaries**: `edgeforge_api` download routes, `web` UI download flows, Raspberry Pi targets, and physical MCU board flashing/execution remain out of scope.
