# Feature Specification: Quantize Converted Zoo Model into TFLite Variants

**Feature Branch**: `002-quantize-zoo-variants`

**Created**: 2026-11-22

**Status**: Draft

**Input**: User description: "Feature: quantize a converted zoo model into FP16, INT8-dynamic and INT8-full-integer TFLite variants. Why: the project's central claim is a quantitative comparison of precision modes, and MCU suitability depends on having a true full-integer model. A variant that only looks INT8 but contains float ops would silently break that. User story: as a developer I run `edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full` after convert, and get one .tflite per mode in the artifact store, each with a clear statement of whether it is MCU-deployable and why."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Quantize a Converted Model into Precision Variants with MCU Deployability Verdicts (Priority: P1)

As a developer, after converting a zoo model to a validated FP32 `.tflite` baseline, I run `edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full` (and optionally include `int8_full_floatio`) so that I obtain one verified `.tflite` artifact per requested precision mode in the content-addressed artifact store, with each variant recording its file size, compression ratio against the FP32 baseline, and an honest, human-readable verdict stating whether it is MCU-deployable and why.

**Why this priority**: Generating trustworthy precision variants (`fp16`, `int8_dynamic`, `int8_full`, and optional `int8_full_floatio`) is the foundation of EdgeForge Studio's quantitative precision comparison and MCU readiness analysis. Without verified full-integer variants and explicit MCU deployability verdicts, downstream accuracy evaluation, static MCU profiling, and firmware export cannot substantiate their claims.

**Independent Test**: Can be fully tested on a tiny CNN fixture (and `mobilenetv2_035_96`) after a completed conversion run by invoking `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full,int8_full_floatio` standalone with no API or web server running, then verifying that each requested `.tflite` file exists in the artifact store, the FP32 baseline remains intact, and every variant record includes file size, compression ratio vs. FP32, and the expected `mcu_deployable` flag and human-readable reason.

**Acceptance Scenarios**:

1. **Given** a completed conversion run containing a validated FP32 `.tflite` baseline for a curated model (such as `mobilenetv2_035_96` or a tiny CNN test fixture) and a valid disjoint calibration dataset, **When** the developer runs `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full`, **Then** the system produces one `.tflite` file in the content-addressed artifact store for each requested mode while preserving the FP32 baseline unchanged.
2. **Given** a produced `fp16` variant, **When** its metadata and run record are inspected, **Then** its weights are stored at half precision (dequantized to float at runtime), its file size and compression ratio relative to FP32 are recorded, and it is flagged `mcu_deployable: false` with a clear reason explaining that FP16 weight quantization dequantizes to floating point at runtime.
3. **Given** a produced `int8_dynamic` variant, **When** its metadata and run record are inspected, **Then** it stores 8-bit integer weights with floating-point activations, its file size and compression ratio relative to FP32 are recorded, and it is flagged `mcu_deployable: false` with a clear reason explaining that floating-point activations still require float kernels.
4. **Given** a produced `int8_full` variant using full-integer post-training quantization (PTQ) with per-channel weights, the manifest's representative calibration dataset, and the manifest's configured `io_type` (`int8`, `uint8`, or `float32`), **When** all operators inside the model are verified integer-only and I/O tensors match the manifest's `io_type`, **Then** its file size and compression ratio relative to FP32 are recorded and it is flagged `mcu_deployable: true` with a clear reason (e.g., `"all ops INT8"`).
5. **Given** the developer explicitly requests the optional `int8_full_floatio` mode, **When** quantization completes with integer internal compute operators and `float32` input/output tensors, **Then** the `.tflite` variant is stored with its file size and compression ratio vs. FP32 and flagged as partial MCU suitability (`mcu_deployable: false` with a clear human-readable reason noting integer internals with float32 I/O intended as a Raspberry Pi convenience variant).

---

### User Story 2 - Verify Quantization Parameters, Detect Quantization Leaks Without Core TensorFlow, and Sanity-Check Correlation (Priority: P1)

As a developer, I rely on automatic post-quantization verification so that a model claiming to be full-integer can never silently harbor floating-point operators ("quantization leaks"), invalid quantization parameters, or corrupted numerical outputs, and so that float-operator inspection runs purely in the lightweight core environment without requiring TensorFlow.

**Why this priority**: A full-integer variant that silently falls back to float ops breaks the project's central MCU suitability claim. Detecting leaks deterministically without loading TensorFlow in the core environment also preserves strict environment isolation and fast verification.

**Independent Test**: Can be fully tested by running post-quantization verification against (a) a clean full-integer tiny CNN variant (asserting valid dtype, `scale > 0`, valid `zero_point`, zero float ops, and INT8-vs-FP32 output correlation above the configured threshold), and (b) a deliberately leaky model containing a floating-point operator (asserting that the offending op name is detected without TensorFlow in the core environment and handled strictly according to the manifest's leak policy).

**Acceptance Scenarios**:

1. **Given** any produced quantized `.tflite` variant, **When** post-quantization verification runs, **Then** it checks that output tensor data types match the mode and manifest `io_type`, confirms required I/O quantization parameters are present, and verifies `scale > 0` and `zero_point` lies strictly within the target integer dtype range (`[-128, 127]` for `int8`, `[0, 255]` for `uint8`).
2. **Given** a produced `int8_full` variant that contains one or more floating-point operators (a quantization leak), **When** static operator inspection runs in the core environment without TensorFlow, **Then** every offending float operator is identified by name and the system enforces the manifest's quantization-leak policy: failing the `int8_full` mode with a structured error naming the offending operators when policy is `fail`, or recording the variant with `mcu_deployable: false` and a human-readable reason listing the offending operator names when policy is `flag`.
3. **Given** a clean `int8_full` (and optional `int8_full_floatio`) variant produced from the test fixture, **When** the quantization sanity check evaluates both the FP32 baseline and the quantized variant on a fixed deterministic sample set, **Then** output correlation exceeds the configured threshold and the result is recorded explicitly as a quantization sanity check (never presented as a dataset accuracy claim).
4. **Given** a quantized variant whose outputs on the fixed sample set produce non-finite values (`NaN`/`Inf`) or fall below the configured correlation threshold relative to the FP32 baseline, **When** post-quantization verification completes, **Then** the mode fails with a structured diagnostic naming the observed correlation, configured threshold, and remediation guidance.

---

### User Story 3 - Enforce Disjoint Calibration/Evaluation Data and Manifest-Driven Preprocessing (Priority: P1)

As a developer, I want full-integer calibration to draw exclusively from the manifest's declared calibration dataset using the single manifest-driven preprocessing path, and to fail fast before any quantization work begins if the calibration set overlaps with the evaluation set, so that post-training quantization never leaks evaluation data and never suffers preprocessing skew.

**Why this priority**: Data leakage between calibration and evaluation invalidates all downstream accuracy comparisons, and preprocessing divergence between calibration and evaluation silently corrupts INT8 activation ranges.

**Independent Test**: Can be fully tested by (a) invoking quantization with a manifest whose calibration and evaluation sets share at least one sample (same sample ID or identical content hash) and asserting immediate pre-flight failure before any quantization stage executes, and (b) verifying that calibration samples pass through the existing golden-vector-tested preprocessing path with deterministic selection governed by the manifest's count (`100`–`300`, default `200`) and fixed seed.

**Acceptance Scenarios**:

1. **Given** a manifest declaring calibration and evaluation datasets that share one or more samples (whether declared under the same path/split or placed in separate directories with matching sample IDs or identical file content hashes), **When** `edgeforge quantize` starts, **Then** pre-flight disjointness verification fails immediately before launching any quantization mode, emitting a structured error identifying the overlapping sample identifiers or content hashes and remediation steps.
2. **Given** a manifest declaring disjoint calibration and evaluation sets with a calibration sample count between `100` and `300` (defaulting to `200` when omitted) and a fixed RNG seed, **When** `int8_full` or `int8_full_floatio` calibration runs, **Then** the system deterministically selects the configured number of calibration samples using the seed and transforms every sample exclusively through the single manifest-driven preprocessing path defined in the `preprocess` block.
3. **Given** a manifest or CLI override requesting a calibration sample count outside the allowed `100`–`300` range, **When** `edgeforge quantize` is invoked, **Then** validation rejects the configuration before starting quantization with a clear structured error naming the requested count and valid `[100, 300]` bounds.

---

### User Story 4 - Per-Mode Resumable Stages, Atomic Provenance, and Isolated Failure Diagnostics (Priority: P2)

As a developer, I want each requested quantization mode to execute as its own isolated, resumable stage with an atomically written stage manifest so that unchanged modes are skipped on re-run, `--force` recomputes cleanly, and a failure in one mode produces an actionable structured error without damaging or losing artifacts from sibling modes.

**Why this priority**: Full-integer calibration is significantly slower than FP16 or dynamic-range quantization and more prone to operator-level failures. Per-mode stage isolation protects completed modes, accelerates iteration via hash-keyed resumability, and delivers complete provenance conforming to the `run-record` contract.

**Independent Test**: Can be fully tested by (a) running `edgeforge quantize` twice with identical inputs and seed and verifying 100% stage reuse on the second run, (b) running a third time with `--force` and verifying full recomputation with recorded output hash comparisons, and (c) triggering a failure in one mode (such as a quantization leak in `int8_full`) while `fp16` and `int8_dynamic` succeed, verifying that sibling modes retain valid artifacts and manifests while the failed mode emits a structured error and leaves zero half-written files.

**Acceptance Scenarios**:

1. **Given** a quantization run for multiple modes (e.g., `fp16,int8_dynamic,int8_full`), **When** execution completes, **Then** each mode has its own stage directory and atomically written stage manifest recording input SHA-256 hashes, output SHA-256 hashes, pinned tool versions, quantization parameters (mode, `io_type`, calibration count, leak policy), RNG seed, git commit SHA and dirty flag, UTC ISO-8601 timestamp, wall-clock duration, and `rerun_comparison`.
2. **Given** previously completed mode stages whose canonical input hashes (FP32 baseline digest, manifest parameters, calibration sample digests, seed, and pinned toolchain versions) are unchanged, **When** the developer re-runs `edgeforge quantize`, **Then** completed modes are skipped automatically without re-running converter subprocesses and their verified artifacts are reused.
3. **Given** previously completed mode stages, **When** the developer runs `edgeforge quantize <model_id> --force`, **Then** every requested mode recomputes from scratch, writes a fresh atomic stage manifest, and records `rerun_comparison` indicating whether output artifact SHA-256 hashes matched the prior reference run.
4. **Given** a multi-mode run where one mode fails (e.g., converter failure, unsupported operator, or quantization leak under `fail` policy), **When** the run concludes, **Then** the failed mode produces a structured error (`stage`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`) and leaves zero half-written artifacts, while every other requested mode that succeeded retains its intact `.tflite` artifact and valid stage manifest.

---

### User Story 5 - Standalone CLI Output for Humans and Machine Consumers (`--json`) (Priority: P2)

As a developer or automated orchestrator, I can run `edgeforge quantize` standalone without any API or web server running and inspect either a clear human-readable summary table or a single strict `--json` document conforming to the `core-facade` contract.

**Why this priority**: Standalone CLI execution and strict `--json` contract compliance guarantee headless reproducibility and keep `edgeforge_core` cleanly decoupled from `edgeforge_api` and `web`.

**Independent Test**: Can be fully tested by running `edgeforge quantize <model_id> --modes fp16,int8_dynamic,int8_full` both with and without `--json` in an environment without web or API dependencies, verifying human-readable output displays mode, file size, compression ratio, and MCU deployability reason, and verifying `--json` stdout parses as a single JSON object validating cleanly against the `core-facade` contract on both success and failure.

**Acceptance Scenarios**:

1. **Given** a successful quantization run without `--json`, **When** `edgeforge quantize` finishes, **Then** it prints a clear human-readable summary listing each variant's mode, artifact path, file size, compression ratio vs. FP32, `mcu_deployable` verdict, and human-readable reason (plus cache-hit status when skipped).
2. **Given** a quantization run with `--json`, **When** all requested modes succeed, **Then** standard output emits a single valid JSON document conforming to the `core-facade` `cli-quantize` contract (`schema_version`, `command: "quantize"`, `ok: true`, `data`, `error: null`) with no stray unstructured text on standard output.
3. **Given** a quantization run with `--json` where pre-flight validation or a quantization mode fails, **Then** the command exits non-zero and standard output emits a single valid JSON envelope conforming to the `core-facade` contract (`ok: false`, `data: null`, and `error` conforming to `structured-error`) with no raw unhandled traceback.

---

### Edge Cases

- **Missing prerequisite FP32 baseline**: Running `edgeforge quantize <model_id>` before a valid FP32 conversion artifact exists for the target model/run MUST fail fast with a structured error instructing the user to run `edgeforge convert <model_id>` first.
- **Unrecognized or duplicate mode names**: Supplying an unknown mode (e.g., `--modes int4`) MUST fail fast before starting any stage, listing the valid modes (`fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`). Duplicate modes in `--modes` (e.g., `fp16,fp16`) MUST be deduplicated cleanly or rejected consistently without running duplicate work.
- **Calibration dataset with fewer samples than configured count**: If the resolved calibration directory contains fewer readable samples than the configured calibration count (e.g., fewer than 100 or fewer than the requested count), pre-flight validation MUST fail fast before starting quantization with a clear structured error rather than silently duplicating or proceeding with fewer samples.
- **Overlapping samples disguised by different filenames or folders**: Even if calibration and evaluation datasets reside in different paths or splits, identical sample content (matching SHA-256 content hash) MUST be detected as overlap and fail pre-flight validation before any quantization work starts.
- **Evaluation set unavailable when checking disjointness**: If the manifest declares an evaluation dataset path that is missing or unreadable when verifying disjointness for full-integer PTQ, pre-flight validation MUST fail explicitly rather than silently skipping the disjointness check (never assuming disjointness without verification).
- **`int8_full` with manifest `io_type: float32`**: If a manifest specifies `io_type: float32` for `int8_full` (or when `int8_full_floatio` is requested), input/output tensors are float while internal compute ops are verified integer-only; MCU deployability MUST honestly reflect that float32 I/O is present (`mcu_deployable: false` with a clear reason noting float I/O tensors) rather than falsely claiming pure integer I/O.
- **Zero or non-positive scale / out-of-range zero-point**: If a quantized tensor reports `scale <= 0`, missing quantization parameters, or a `zero_point` outside `[-128, 127]` (for `int8`) or `[0, 255]` (for `uint8`), post-quantization verification MUST fail the mode with an explicit parameter-integrity diagnostic.
- **Non-finite outputs or constant/degenerate outputs during correlation sanity check**: If FP32 or INT8 outputs contain `NaN`/`Inf`, or have zero variance such that standard correlation is undefined, the sanity check MUST handle the condition explicitly (failing on `NaN`/`Inf` and reporting an unambiguous diagnostic if degenerate outputs prevent meaningful correlation).
- **Changed calibration image content with same filenames**: Because canonical stage input hashes include content digests of the selected calibration samples (along with the FP32 baseline digest, manifest parameters, seed, and pinned tool versions), modifying any calibration image MUST invalidate cached stage reuse automatically.
- **Subprocess crash or mid-write interruption**: If a quantization subprocess crashes or fails mid-write, temporary files MUST NOT remain in the content-addressed store, sibling modes MUST remain unaffected, and a readable structured failure record MUST be preserved.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Supported Quantization Precision Modes)**: The system MUST support quantizing a converted FP32 `.tflite` model into the following modes selected via `--modes` (defaulting to the manifest's configured quantization modes excluding `fp32`):
  - `fp16`: FP16 weight quantization storing half-precision weights that dequantize to float at runtime; MUST be marked `mcu_deployable: false` with a clear human-readable reason.
  - `int8_dynamic`: Dynamic-range quantization with INT8 weights and floating-point activations; MUST be marked `mcu_deployable: false` with a clear human-readable reason stating that float kernels are still required.
  - `int8_full`: Full-integer post-training quantization using a representative calibration dataset, per-channel weight quantization, and input/output tensor type taken from the manifest's `quantization.io_type` (`int8`, `uint8`, or `float32`); MUST be marked `mcu_deployable: true` only when all operators are verified integer-only and I/O tensors are integer (`int8`/`uint8`).
  - `int8_full_floatio` (optional): Full-integer internal operator quantization with `float32` input and output tensors as a convenience variant for Raspberry Pi execution; MUST be marked `mcu_deployable: false` with a human-readable reason stating partial MCU suitability (integer internals with float32 I/O).
  - `fp32` MUST remain untouched as the baseline artifact produced by the `convert` stage and used as the reference for file-size compression ratios and output-correlation sanity checks.

- **FR-002 (Calibration Dataset Configuration & Determinism)**: Full-integer quantization modes (`int8_full`, `int8_full_floatio`) MUST use the representative calibration dataset declared in the model's zoo manifest (`datasets.calibration`), defaulting to `200` samples when unspecified, configurable strictly within the inclusive range `[100, 300]`, and deterministically sampled using a fixed RNG seed (`seed` from CLI or manifest). Any configured count outside `[100, 300]` or exceeding the available unique samples MUST fail pre-flight validation before quantization starts.

- **FR-003 (Pre-Flight Calibration/Evaluation Disjointness Verification)**: Before executing any quantization work for modes requiring calibration (and during pre-flight validation of any quantization run referencing calibration data), the system MUST verify that the calibration sample set and the manifest's evaluation sample set (`datasets.evaluation`) are strictly disjoint by both canonical sample identifier and content SHA-256 hash. If any overlap is detected (or if either set cannot be verified), the run MUST fail fast with a structured error reporting the overlapping sample ID(s) or hash(es) and remediation steps before launching any converter subprocess.

- **FR-004 (Single Manifest-Driven Preprocessing Path)**: All calibration sample loading and preprocessing (and any sample preprocessing used for sanity verification) MUST read transform parameters exclusively from the zoo manifest's `preprocess` block and execute through the existing single manifest-driven preprocessing code path verified against the `golden-vectors` contract. No duplicate or mode-specific preprocessing logic is permitted.

- **FR-005 (Manifest-Driven I/O Type Enforcement)**: For `int8_full`, the quantized model's input and output tensor data types MUST be configured from the zoo manifest's `quantization.io_type` (`int8`, `uint8`, or `float32`) and verified on the resulting `.tflite` file. For `int8_full_floatio`, input and output tensor data types MUST be `float32` and verified on the resulting `.tflite` file.

- **FR-006 (Post-Quantization Tensor & Parameter Verification)**: Every produced quantized `.tflite` variant MUST undergo automated post-quantization checks verifying:
  - Output tensor data types match the expected mode and manifest `io_type`.
  - Required input and output quantization parameters are present for quantized I/O tensors.
  - Every quantization `scale` is strictly greater than `0`.
  - Every `zero_point` falls strictly within the valid range of its tensor data type (`[-128, 127]` for `int8`, `[0, 255]` for `uint8`).

- **FR-007 (Core-Environment Float-Operator / Quantization Leak Detection)**: For `int8_full` (and internal compute operators of `int8_full_floatio`), the system MUST inspect the serialized `.tflite` model graph directly in the core environment—WITHOUT importing or requiring TensorFlow—to detect any remaining floating-point operators ("quantization leaks"). When float operators are detected in `int8_full`, the system MUST apply the manifest's quantization-leak policy:
  - `fail` (default): fail the mode with a structured error listing the offending float operator names and remediation guidance.
  - `flag`: complete the mode but flag the variant `mcu_deployable: false` with a human-readable reason explicitly listing the offending float operator names.

- **FR-008 (Per-Variant Metadata: Size, Compression Ratio, MCU Deployability)**: For every produced variant, the system MUST record:
  - File size in bytes (`file_size_bytes`) and content SHA-256 digest (`model_sha256`).
  - Compression ratio versus the FP32 baseline (`fp32_file_size_bytes / variant_file_size_bytes`).
  - Boolean `mcu_deployable` flag paired with a non-empty, human-readable `mcu_deployable_reason` (e.g., `"all ops INT8"`, `"contains float ops: <op_names>"`, `"FP16 weights dequantize to float at runtime"`, `"INT8 weights with float activations require float kernels"`, or `"integer internals with float32 I/O (partial MCU suitability)"`).

- **FR-009 (INT8 vs. FP32 Output Correlation Sanity Check)**: For integer-quantized variants (`int8_full`, `int8_full_floatio`, and `int8_dynamic`), the system MUST evaluate both the FP32 baseline and the quantized variant on a fixed deterministic sample set (using the run's seed) and verify that output correlation exceeds a configurable minimum threshold with zero non-finite (`NaN`/`Inf`) outputs. The result MUST be recorded explicitly as a quantization sanity check and MUST NOT be reported as a dataset accuracy metric.

- **FR-010 (Isolated Per-Mode Stages, Atomic Manifests, Resumability & `--force`)**: Each requested quantization mode MUST execute as its own stage under `artifacts/<model_id>/<run_id>/<stage>/` with a stage `manifest.json` written atomically (write to temporary file on the same filesystem followed by atomic replace) containing all provenance fields required by the `run-record` contract (input SHA-256 hashes, output SHA-256 hashes, pinned tool versions, quantization parameters, RNG seed, git commit SHA and dirty flag, UTC ISO-8601 timestamp, wall-clock duration, and `rerun_comparison`). Each mode MUST compute a canonical input hash (covering FP32 baseline digest, manifest parameters, selected calibration sample digests when applicable, seed, and pinned toolchain versions); re-running with unchanged input hashes MUST skip already-completed valid modes unless `--force` is passed.

- **FR-011 (Subprocess Isolation for Heavy Conversion Toolchains)**: Any heavy ML framework quantization step requiring TensorFlow MUST execute in its isolated subprocess environment pinned in `toolchain.lock` using explicit argument lists only (never shell command strings) and communicating strictly via files and structured JSON-lines on standard output. The core orchestrator and float-op leak detector MUST NEVER require or load TensorFlow.

- **FR-012 (Structured Error Isolation Across Modes)**: A failure in any individual quantization mode (converter crash, unsupported operator, quantization leak under `fail` policy, invalid quantization parameters, or failed correlation sanity check) MUST produce a structured error conforming to the `core-facade` `structured-error` contract (`schema_version`, `stage`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`), MUST leave zero half-written files in the artifact store, and MUST NOT corrupt, delete, or prevent completion of other requested modes in the same command invocation.

- **FR-013 (Standalone CLI, Human Output & `--json` Contract Compliance)**: The `edgeforge quantize <model_id>` CLI command (supporting `--modes`, `--run-id`, `--seed`, `--calibration-count`, `--force`, and `--json`) MUST operate standalone with zero web or API dependencies. Default output MUST present a clear human-readable summary of each mode's status, artifact location, size, compression ratio, and MCU deployability verdict/reason; `--json` MUST emit a single JSON document conforming strictly to the `core-facade` contract with zero unstructured text on standard output.

- **FR-014 (Additive Contract Governance)**: The feature consumes `zoo-manifest`, `run-record`, `core-facade`, and `golden-vectors`. Where per-variant quantization fields (such as `mcu_deployable`, `mcu_deployable_reason`, `compression_ratio`, per-mode stage names, optional `int8_full_floatio` mode, or manifest `leak_policy` / sanity correlation threshold) are absent from current `1.x` schemas, any schema additions MUST be strictly additive and backward-compatible within the `1.x` major version and MUST be committed in `contracts/` at the repository root in a dedicated commit with updated fixtures before implementation commits land.

- **FR-015 (Explicit Scope Boundaries)**: This feature MUST NOT implement dataset accuracy evaluation on real datasets, static MCU memory/operator profiling, firmware/C-header export, Quantization-Aware Training (QAT), per-layer sensitivity analysis, calibration-size sweeps, `YOLOv8` quantization workflows, `edgeforge_api` endpoints, `web` UI changes, or Raspberry Pi runtime execution.

### Key Entities

- **Quantization Mode (`QuantizationMode`)**: Enumeration of supported quantization modes (`fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`) with `fp32` reserved as the immutable conversion baseline.
- **Calibration Dataset Spec & Verification Result (`CalibrationCheck`)**: Record of the resolved calibration and evaluation sample sets, configured calibration count (`100`–`300`), RNG seed, sample content SHA-256 digests, and disjointness verdict proving zero sample ID or content-hash overlap.
- **Quantized Variant Record (`VariantRecord`)**: Per-mode output summary capturing `variant`, relative artifact path, content `model_sha256`, `file_size_bytes`, `compression_ratio` vs. FP32, verified I/O tensor dtypes and quantization parameters (`scale`, `zero_point`), detected float operator list, sanity-check correlation score and threshold, and `mcu_deployable` boolean with human-readable `mcu_deployable_reason`.
- **Per-Mode Stage Manifest (`StageManifest`)**: Atomically written `manifest.json` per quantization mode stage conforming to the `run-record` contract, capturing canonical input hashes, output digests, pinned tool versions, quantization parameters, RNG seed, git commit SHA and dirty flag, UTC timestamp, wall-clock duration, and `rerun_comparison`.
- **Quantization Leak Policy (`LeakPolicy`)**: Manifest-declared policy (`fail` or `flag`) governing whether floating-point operators detected inside an `int8_full` model fail the stage or complete with `mcu_deployable: false` and the offending operator names.
- **Structured Quantization Error (`StructuredError`)**: Actionable failure payload conforming to `core-facade`'s `structured-error` schema (`schema_version`, `stage`, `op_name_if_known`, `message`, `log_excerpt`, `remediation`), emitted on pre-flight or per-mode failure without exposing raw tracebacks.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: On a tiny CNN test fixture with a validated FP32 baseline, executing `edgeforge quantize <fixture_id> --modes fp16,int8_dynamic,int8_full,int8_full_floatio` standalone (with zero API/web processes running) produces 100% of requested `.tflite` variants in the content-addressed artifact store, with each variant recording valid file size, compression ratio > 1.0x vs. FP32, and its expected `mcu_deployable` boolean and human-readable reason.
- **SC-002**: The produced `int8_full` variant on the tiny CNN fixture passes 100% of post-quantization integrity checks: verified integer output dtype matching manifest `io_type`, present I/O quantization parameters with `scale > 0` and `zero_point` within valid dtype bounds, zero floating-point operators detected without requiring TensorFlow in the core environment, and `mcu_deployable: true`.
- **SC-003**: On a deliberately constructed overlapping calibration and evaluation dataset (tested for both matching sample ID and matching content hash across distinct paths), `edgeforge quantize` fails 100% of overlap test cases during pre-flight verification before any quantization stage executes, emitting a clear structured error naming the conflict.
- **SC-004**: On a deliberately leaky model containing a floating-point operator inside an `int8_full` artifact, float-operator inspection in the TensorFlow-free core environment detects 100% of offending float operators by name and enforces both manifest policies (`fail` produces a structured error naming the offending op; `flag` marks `mcu_deployable: false` with the offending op name in `mcu_deployable_reason`).
- **SC-005**: On the fixed deterministic sample set for the tiny CNN fixture, output correlation between the FP32 baseline and each INT8 variant (`int8_dynamic`, `int8_full`, and optional `int8_full_floatio`) exceeds the configured sanity-check threshold with zero non-finite outputs, and the report explicitly labels the check as a quantization sanity check rather than an accuracy measurement.
- **SC-006**: 100% of emitted per-mode stage manifests and CLI `--json` outputs (both success and failure envelopes) validate with zero schema errors against the `run-record` and `core-facade` contracts.
- **SC-007**: Re-running `edgeforge quantize` with unchanged inputs and seed skips 100% of previously completed modes; re-running with `--force` recomputes all requested modes and records `rerun_comparison`; inducing a failure in one mode leaves 100% of sibling completed modes intact and leaves zero partial artifacts in the store.
- **SC-008**: Calibration preprocessing uses the single manifest-driven preprocessing path and passes 100% of existing `golden-vectors` preprocessing assertions without regressions.

## Assumptions

- **Default Calibration Sample Count**: When `datasets.calibration.count` is not overridden, the recommended default calibration set size for full-integer PTQ is `200` images, with any manifest or CLI value strictly validated within `[100, 300]` inclusive (note: existing `mobilenetv2_035_96.yaml` currently specifies `count: 128`, which falls cleanly within `[100, 300]` and remains valid). The tiny CNN CI test fixture provides at least `100` compact synthetic calibration samples (and disjoint evaluation samples) so automated tests exercise the exact `[100, 300]` production validation rules without special-case bypasses.
- **Default Quantization Leak Policy**: Unless a model's zoo manifest explicitly sets `quantization.leak_policy: flag`, the default policy for `int8_full` quantization leaks is `fail` (failing the mode with a structured error listing offending float op names) so silent non-MCU-deployable `int8_full` artifacts cannot slip through unnoticed.
- **Default Sanity-Check Correlation Threshold & Sample Set**: Unless overridden in the model's zoo manifest, the quantization sanity check compares FP32 baseline outputs against quantized variant outputs across a fixed deterministic set of `16` seeded samples using Pearson correlation (or cosine similarity when variance is uniform) with a default minimum threshold of `0.90`. This check is strictly a numerical sanity guard and is never reported as dataset accuracy.
- **Additive Contract Updates Prior to Implementation**: Per root Constitution Principle I, `contracts/run-record/` (stage manifest per-mode stage names and optional per-variant quantization metadata such as `mcu_deployable`, `mcu_deployable_reason`, and `compression_ratio`), `contracts/core-facade/` (`cli-quantize.schema.json` additive optional fields and optional `int8_full_floatio` variant enum value), and `contracts/zoo-manifest/` (optional `int8_full_floatio`, `leak_policy`, and `sanity_correlation_min`) will be audited and updated in a dedicated additive `contracts/` commit at the repository root before core implementation commits land.
- **Partial Multi-Mode Failure Exit & Reporting Semantics**: When multiple modes are requested and one mode fails while others succeed, every non-failing mode still executes and commits its atomic stage manifest and artifact; the overall CLI invocation exits with a non-zero status code and reports the structured error for the failed mode (preserving completed sibling stage artifacts on disk so a subsequent re-run after fixing the failing mode automatically skips the already-completed modes).
- **Float Operator Inspection Scope for `int8_full_floatio`**: Because `int8_full_floatio` intentionally preserves `float32` input and output tensors for Raspberry Pi convenience, boundary `QUANTIZE`/`DEQUANTIZE` I/O adapter operators directly attached to graph input/output tensors are expected; any other floating-point compute operator inside the graph is still treated as a quantization leak.
- **Artifact Store & Run ID Linkage**: `edgeforge quantize` resolves the FP32 baseline from an explicitly supplied `--run-id` or the latest valid conversion run for `<model_id>`, writing each quantization mode stage under the same run directory (`artifacts/<model_id>/<run_id>/<stage>/`) so conversion and quantization provenance stay linked under one cohesive run record.
