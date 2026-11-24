# Feature Specification: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Feature Branch**: `005-mcu-targets-compat`

**Created**: 2026-11-24

**Status**: Draft

**Input**: User description: "Feature: MCU target profiles, data-driven operator compatibility, and FITS / DOES NOT FIT verdicts. Why: this is the feature that proves the project understands MCU deployment. A model that is too large for a Cortex-M must be correctly rejected, with the limiting resource named. User story: as a developer I run `edgeforge profile model.tflite --target cortex_m7_512k` and see the verdict, the limiting resource, and operator compatibility warnings with suggested fixes."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Evaluate Model Fit Against Data-Driven MCU Target Profiles (Priority: P1)

As a developer, I run `edgeforge profile model.tflite --target cortex_m7_512k` (or evaluate a model variant across multiple configured MCU target profiles) so that I immediately see whether the model `FITS`, `FITS WITH MARGIN <X%`, or `DOES NOT FIT` on each target, which resource (`Flash` or `SRAM`) is the limiting constraint, how much headroom remains after reserving SRAM for stack/heap/application code, and an honest reminder that all verdicts are static-analysis estimates.

**Why this priority**: Correctly rejecting models that exceed a Cortex-M device's Flash or usable SRAM budget—while naming the exact limiting resource and remaining headroom—is the core proof of MCU deployment understanding and directly protects embedded engineers from futile firmware builds.

**Independent Test**: Can be fully tested by profiling a single `.tflite` model against multiple MCU target profiles spanning 64 KB, 256 KB, and 512 KB SRAM classes (plus the vendor-datasheet-backed Artery AT32 profile) and against synthetic boundary fixtures positioned just below, exactly at, and just above Flash, usable SRAM, and margin thresholds, verifying that the same model receives different verdicts on different targets and every boundary case resolves deterministically with the exact limiting resource named.

**Acceptance Scenarios**:

1. **Given** a profiled `.tflite` model and the configured MCU target profiles under `zoo/mcu_targets/*.yaml` (spanning ~64 KB, ~256 KB, and ~512 KB SRAM classes plus the datasheet-backed Artery AT32 target), **When** the developer runs `edgeforge profile model.tflite --target cortex_m7_512k`, **Then** the output displays the target verdict (`FITS`, `FITS WITH MARGIN <X%`, or `DOES NOT FIT`), names the limiting resource (`Flash` or `SRAM`), shows estimated Flash used vs. total Flash budget, estimated peak SRAM used vs. available SRAM budget (after subtracting the target's reserved SRAM percentage), and reports the limiting headroom percentage.
2. **Given** the same `.tflite` model evaluated against a constrained target (e.g., 64 KB SRAM class) and a larger target (e.g., 512 KB SRAM class), **When** profiling runs for each target, **Then** the smaller target rejects the model with `DOES NOT FIT` naming the exceeded resource (`SRAM` or `Flash`) while the larger target reports `FITS` or `FITS WITH MARGIN <X%>`, proving target-sensitive verdicts.
3. **Given** synthetic `.tflite` models crafted around exact Flash and usable SRAM boundaries (1 byte under limit, exactly at limit, 1 byte over limit, and immediately inside/outside the tight-margin band `X%`), **When** target fit verdicts are computed, **Then** every boundary case classifies deterministically (`DOES NOT FIT` when used > budget, `FITS WITH MARGIN <X%` when `0% <= limiting_margin < X%`, and `FITS` when `limiting_margin >= X%`) and names the tighter resource (`Flash` or `SRAM`) as `limiting_resource`.
4. **Given** a target profile with a configurable `reserved_sram_pct` for stack, heap, and application code, **When** available SRAM is calculated, **Then** only the non-reserved SRAM portion is available to the model, Flash is never folded into SRAM, and every memory figure and verdict remains explicitly labeled as a static-analysis-only `"estimate"`.

---

### User Story 2 - Classify Operators via a Script-Generated TFLM Catalog & Emit Actionable Warnings (Priority: P1)

As a developer, I inspect the operator compatibility section of `edgeforge profile model.tflite --target cortex_m7_512k` so that every operator in execution order is classified as `OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, or `UNKNOWN` from a versioned, script-generated TFLite Micro + CMSIS-NN catalog—and every compatibility or deployment hazard (unsupported builtin ops, custom ops, float quantization leaks inside an INT8 model, 64-bit tensor types, unsupported dtype combinations, and dynamic-shape tensors) is flagged with a concrete remediation step.

**Why this priority**: A model can fit inside Flash and SRAM budgets and still fail to deploy—or run orders of magnitude slower—on a microcontroller due to unsupported TFLite Micro operators, missing CMSIS-NN kernels, silent float fallbacks, 64-bit tensors, or dynamic shapes. Data-driven classification tied to a real TFLM release prevents hand-typed table drift and tells the developer exactly how to fix each issue.

**Independent Test**: Can be fully tested by (a) regenerating `edgeforge_core/data/tflm_ops_<version>.json` from the committed generator script against the pinned TFLM source format and verifying deterministic output with an explicit TFLM version string, and (b) profiling dedicated synthetic `.tflite` fixtures containing CMSIS-NN-optimizable ops, reference-only ops, unsupported builtin codes, `CUSTOM` ops, float ops inside an INT8 model (quantization leak), 64-bit (`INT64`/`FLOAT64`) tensors, unsupported dtype combinations, and dynamic-shape (`-1`) tensors, verifying exact classifications, recorded TFLM catalog version, and non-empty actionable remediation suggestions.

**Acceptance Scenarios**:

1. **Given** a `.tflite` model with standard quantized operators (such as INT8 `CONV_2D` or `DEPTHWISE_CONV_2D`) evaluated against a target with `cmsis_nn_available: true` and `dsp_available: true`, **When** operator compatibility runs using `edgeforge_core/data/tflm_ops_<version>.json`, **Then** operators matching cataloged CMSIS-NN kernel constraints are classified `OPTIMIZED`, supported TFLM operators without a matching CMSIS-NN kernel (or evaluated on a target without CMSIS-NN/DSP) are classified `REFERENCE`, and the report records the exact `tflm_ops_list_version`.
2. **Given** fixtures containing (a) an unsupported builtin operator code and (b) a `CUSTOM` operator, **When** profiling runs, **Then** each is classified `UNSUPPORTED` and emits a warning with a concrete suggested remediation (such as replacing the operator at export time or implementing/registering a custom TFLM kernel).
3. **Given** an INT8 model fixture containing an internal `FLOAT32` operator (quantization leak), **When** profiling runs, **Then** the leaking operator is flagged as a quantization leak with a concrete remediation suggestion (such as inspecting calibration coverage, adjusting quantization export settings, or replacing the unquantizable op).
4. **Given** fixtures containing (a) 64-bit tensor types (`INT64` or `FLOAT64`), (b) unsupported input/weight/output dtype combinations, or (c) dynamic-shape tensors (dimension `<= 0`), **When** profiling runs, **Then** each hazard is explicitly flagged on the affected operator(s) and report summary with a specific remediation hint (such as "re-export with fixed input shape" or "cast 64-bit tensors to 32-bit before export").
5. **Given** the committed catalog generator script and pinned TFLM source tree inputs, **When** the script is executed, **Then** it deterministically regenerates `edgeforge_core/data/tflm_ops_<version>.json` recording TFLM-supported operators, CMSIS-NN optimized operators with dtype/constraint notes, and the exact TFLM version identifier without any hand-typed operator tables in profiler logic.

---

### User Story 3 - Validate Target Definitions, Extend `profile.json`, and Serve Standalone CLI & Facade Contracts (Priority: P1)

As a developer or downstream consumer, I manage MCU target profiles as validated YAML data in `zoo/mcu_targets/*.yaml` and consume the extended `profile.json` via `edgeforge profile` (human or `--json` mode) and the public `core-facade` entry points—completely offline, without TensorFlow, and without running any API or web server—confident that all outputs validate cleanly against the `zoo-manifest`, `run-record`, and `core-facade` contracts.

**Why this priority**: Contract-validated target profiles and `profile.json` reports allow downstream stages (firmware export, API, web dashboard) to consume MCU verdicts and operator diagnostics cleanly without coupling to profiler internals.

**Independent Test**: Can be fully tested by validating all committed `zoo/mcu_targets/*.yaml` files against the `zoo-manifest` MCU target schema, running `edgeforge profile model.tflite --target cortex_m7_512k --json` and `run_stage(..., "profile", targets=[...])` in an environment with no TensorFlow and no API/web server running, verifying `profile.json` and CLI JSON envelopes pass `run-record` and `core-facade` contract validation, and asserting invalid target names or malformed target files produce actionable structured errors with zero partial artifacts.

**Acceptance Scenarios**:

1. **Given** the target YAML files in `zoo/mcu_targets/*.yaml`, **When** target discovery and validation execute, **Then** every profile conforms strictly to the `zoo-manifest` MCU target contract (including any strictly additive optional metadata fields), and the Artery AT32-family profile cites its official vendor datasheet URL in YAML comments with zero guessed values.
2. **Given** a valid `.tflite` model (standalone file or pipeline run variant) and one or more valid `--target` identifiers, **When** `edgeforge profile` runs in default or `--json` mode (or via `core-facade` `run_stage(..., "profile", targets=...)`), **Then** `profile.json` is atomically written with populated `tflm_ops_list_version`, per-operator `classification` and `remediation_hint`, and `target_verdicts[]`, and validates cleanly against `run-record` (`profile.schema.json`) and `core-facade` (`cli-profile.schema.json`).
3. **Given** an unknown `--target` name, malformed target YAML, or missing/corrupt `tflm_ops_<version>.json` catalog, **When** `edgeforge profile` runs, **Then** the command exits non-zero, emits a structured actionable error naming the stage, offending target/file, and remediation (including available target names when a target is unknown), exposes zero raw tracebacks, and leaves zero partial `profile.json` artifacts.

---

### Edge Cases

- **Exact resource limit boundaries**:
  - Used Flash equals `total_flash_bytes` (0% margin): MUST classify as `FITS WITH MARGIN <X%` (not `DOES NOT FIT`), whereas `total_flash_bytes + 1` MUST classify as `DOES NOT FIT` with `limiting_resource: "Flash"`.
  - Used SRAM equals `sram_available_bytes` (0% margin): MUST classify as `FITS WITH MARGIN <X%`, whereas `sram_available_bytes + 1` MUST classify as `DOES NOT FIT` with `limiting_resource: "SRAM"`.
  - Limiting resource remaining margin equals exactly `X%` (e.g., `15.0%`): MUST classify as `FITS`, whereas strictly below `X%` (e.g., `14.99%`) MUST classify as `FITS WITH MARGIN <X%`.
- **Both Flash and SRAM exceed budget simultaneously**: When both Flash and SRAM exceed their budgets, the verdict MUST be `DOES NOT FIT` and `limiting_resource` MUST deterministically name the resource with the worse (more negative) margin percentage (breaking exact ties deterministically, e.g., `SRAM` first).
- **Zero-operator pass-through model with target specified**: A valid `.tflite` model with zero operators MUST still evaluate Flash/SRAM target verdicts, record the active `tflm_ops_list_version`, and flag any model-level tensor hazards (such as 64-bit or dynamic-shape subgraph I/O tensors) in the report without crashing.
- **Target without CMSIS-NN or without DSP**: A target with `cmsis_nn_available: false` (or `dsp_available: false` when a CMSIS-NN kernel requires DSP extensions) MUST demote otherwise CMSIS-NN-eligible operators from `OPTIMIZED` to `REFERENCE` with a clear note/remediation explaining that the target lacks CMSIS-NN/DSP acceleration.
- **INT8 model vs. FP32/FP16 model float-op detection**: Float operators inside an explicitly FP32 or FP16 model MUST NOT be falsely flagged as an INT8 "quantization leak"; float-leak detection MUST trigger only for INT8-targeted variants (`int8_full`, `int8_full_floatio`, `int8_dynamic`, or models inferred as quantized INT8 with internal float compute ops).
- **Multiple hazards on the same operator**: If a single operator exhibits more than one issue (for example, both a dynamic-shape input tensor and an unsupported dtype combination or float leak), all applicable warnings and remediation hints MUST be preserved in a deterministic, readable remediation message rather than silently overwriting earlier warnings.
- **Backward compatibility when `--target` is omitted**: Running `edgeforge profile model.tflite` without `--target` MUST continue to work seamlessly—performing operator compatibility classification against the bundled `tflm_ops_<version>.json` catalog (evaluating target-independent TFLM support, or evaluating default/requested targets when configured) without breaking existing standalone profiling workflows.
- **Configurable reserved SRAM percentage**: Target profiles with `reserved_sram_pct` near boundary values (`0%` up to schema maximum `90%`) MUST compute integer `sram_available_bytes` conservatively (flooring fractional bytes so available SRAM is never overstated) and reject out-of-range percentages (`< 0` or `> 90`) during target validation.
- **Unrecognized / future builtin operator code**: If a `.tflite` binary contains a numeric builtin opcode not mapped to a known canonical name in the schema definitions or catalog, it MUST classify as `UNKNOWN` with an actionable warning recommending checking the TFLite schema / TFLM catalog version rather than crashing.
- **Honesty and non-endorsement**: Target profiles (including the Artery AT32 datasheet profile) MUST NOT claim vendor endorsement, affiliation, or feature parity, and MUST keep static-analysis-only estimate disclaimers intact.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001 (Declarative MCU Target Profiles in `zoo/mcu_targets/*.yaml`)**: MCU targets MUST be stored as data files under `zoo/mcu_targets/*.yaml`, each declaring: `schema_version`, `name`, `core` (`M4`, `M7`, or `M33`), `total_flash_bytes` (total Flash), `total_sram_bytes` (total SRAM), `reserved_sram_pct` (configurable percentage reserved for stack, heap, and application firmware), `cmsis_nn_available`, and `dsp_available`.
- **FR-002 (Required Target Set & Datasheet-Sourced Artery AT32 Profile)**: The repository MUST ship at least four MCU target profiles under `zoo/mcu_targets/*.yaml`:
  - At least three generic reference Cortex-M profiles spanning roughly 64 KB, 256 KB, and 512 KB SRAM classes (including `cortex_m7_512k`).
  - One Artery AT32-family MCU profile (`AT32F435ZMT7`) using exact vendor datasheet values with zero guessed values and the official datasheet URL cited in YAML comments:
    - Part number: `AT32F435ZMT7` (profile identifier e.g. `at32f435zmt7`)
    - ARM Cortex-M core: `M4`
    - Total Flash: `4032 KB` (`4,128,768` bytes)
    - Total SRAM: `384 KB` (`393,216` bytes)
    - Reserved SRAM: `20%` (stack/heap/application overhead)
    - `cmsis_nn_available: true`, `dsp_available: true`
    - Datasheet source cited in YAML comments: `https://www.arterychip.com/download/DS/DS_AT32F435_437_V2.12_EN.pdf`
- **FR-003 (Additive-Only `zoo-manifest` Contract Governance)**: All target files in `zoo/mcu_targets/*.yaml` MUST validate against the `zoo-manifest` MCU target schema (`mcu-target.schema.json`). Any additions to `zoo-manifest` (such as optional descriptive metadata, datasheet source fields, or optional per-target margin threshold) MUST be strictly additive and backward-compatible and MUST land in a dedicated contracts commit first. `run-record` and `core-facade` contracts MUST be consumed without breaking changes.
- **FR-004 (Per-Variant x Target Memory Fit Verdict & Limiting Resource)**: For each `(model variant x MCU target)` pair, the profiler MUST compute:
  - `flash_budget_bytes = total_flash_bytes` and `flash_used_bytes = flash_estimate.bytes` (Flash strictly segregated from SRAM).
  - `sram_available_bytes = floor(total_sram_bytes * (1 - reserved_sram_pct / 100))` and `sram_used_bytes` based on the conservative planned tensor arena estimate (plus any statically determinable persistent buffers).
  - Remaining headroom percentages for Flash (`(flash_budget_bytes - flash_used_bytes) / flash_budget_bytes * 100`) and SRAM (`(sram_available_bytes - sram_used_bytes) / sram_available_bytes * 100`).
  - `limiting_resource` (`"Flash"` or `"SRAM"`), selecting whichever resource has the lower remaining headroom percentage.
  - Verdict classification using the tight-margin threshold `X%` (`margin_threshold_pct`):
    - `DOES_NOT_FIT` (human label `"DOES NOT FIT"`) if Flash margin `< 0%` or SRAM margin `< 0%`.
    - `FITS_WITH_MARGIN` (human label `"FITS WITH MARGIN <X%"`) if both margins `>= 0%` and limiting margin `< X%`.
    - `FITS` (human label `"FITS"`) if both margins `>= 0%` and limiting margin `>= X%`.
- **FR-005 (CLI Target Selection & Human/JSON Reporting)**: The `edgeforge profile` CLI MUST support selecting MCU targets via `--target <name>` (supporting single target as in `edgeforge profile model.tflite --target cortex_m7_512k`, multiple `--target` flags, or evaluating configured targets for a run/variant), and MUST display the per-target verdict, limiting resource, Flash/SRAM used vs. budget, remaining headroom margin, TFLM catalog version, operator classifications, and compatibility warnings with suggested remediations in human-readable output and in `--json` envelopes.
- **FR-006 (Script-Generated Data-Driven TFLM & CMSIS-NN Catalog)**: Operator compatibility MUST be driven solely by a versioned data catalog at `edgeforge_core/data/tflm_ops_<version>.json` containing:
  - The list of operators supported by TFLite Micro.
  - The list of operators with CMSIS-NN optimized kernels together with their dtype and constraint notes (such as symmetric INT8 quantization, per-channel support, or DSP extension requirements).
  - The exact TFLite Micro version/commit identifier from which the catalog was generated.
  The catalog MUST be generated deterministically by a committed script from the pinned TFLM source tree (never hand-typed inside profiler source code), and every emitted profile report MUST record the catalog's exact `tflm_ops_list_version`.
- **FR-007 (Per-Operator Classification)**: Every operator in execution order MUST be classified against the loaded catalog and target capabilities into one of:
  - `OPTIMIZED`: Supported by TFLM, has a CMSIS-NN optimized kernel in the catalog, the evaluated target enables CMSIS-NN (and DSP where required), and the operator's tensor dtypes and constraints satisfy the CMSIS-NN kernel requirements.
  - `REFERENCE`: Supported by TFLM, but does not qualify for CMSIS-NN acceleration (no CMSIS-NN kernel, target lacks CMSIS-NN/DSP, or operator dtypes/constraints fall back to TFLM reference kernel).
  - `UNSUPPORTED`: Builtin operator not supported by TFLM, `CUSTOM` operator, or operator using dtypes/combinations unsupported by TFLM.
  - `UNKNOWN`: Unrecognized opcode outside known schema/catalog definitions (or un-evaluated state).
- **FR-008 (Deployment Hazard Detection)**: The compatibility analyzer MUST statically detect and flag all of the following hazards:
  1. Unsupported builtin operator codes.
  2. Custom operators (`CUSTOM`, naming `custom_op_name` when present).
  3. Float operators inside an INT8 model (quantization leak).
  4. 64-bit tensor types (`INT64`, `FLOAT64`).
  5. Unsupported dtype combinations across an operator's input, weight/filter, bias, and output tensors.
  6. Dynamic-shape tensors (any tensor dimension `<= 0`, such as `-1`).
- **FR-009 (Actionable Remediation Suggestions)**: Every compatibility warning or flagged hazard MUST include a specific, human-actionable remediation suggestion (for example: `"Replace op <OP> with <ALTERNATIVE> at export time"`, `"Re-export model with fixed static input shape"`, `"Eliminate float quantization leak by verifying full-integer calibration/export settings for <OP>"`, `"Cast 64-bit tensor(s) to INT32/FLOAT32 prior to TFLite export"`, `"Align input/weight/output tensor dtypes to a TFLM-supported combination"`).
- **FR-010 (`profile.json` Extension & Contract Validation)**: Compatibility classifications, remediation hints, `tflm_ops_list_version`, and `target_verdicts[]` MUST extend `profile.json` and validate strictly against the `run-record` contract (`profile.schema.json`), as well as `core-facade` (`cli-profile.schema.json` and `run_stage(..., "profile", targets=...)` / `get_profile(...)`), persisted atomically.
- **FR-011 (Honesty, Static-Only & Standalone Constraints)**: All Flash, SRAM, arena, and verdict outputs MUST remain explicitly labeled as static-analysis-only `"estimate"` results (disclosing uncaptured CMSIS-NN kernel scratch and TFLM interpreter overhead), MUST execute without importing TensorFlow or running any API/web server, and MUST NOT claim affiliation with, endorsement by, or parity with any MCU vendor product.
- **FR-012 (Structured Actionable Errors)**: Invalid target names, malformed target YAML files, invalid reserved-SRAM/margin overrides, or missing/invalid operator catalogs MUST fail fast with structured actionable errors (listing valid targets on unknown target lookup) and zero raw tracebacks or partial output files.
- **FR-013 (Explicit Scope Exclusions)**: Firmware export (C-array headers, metadata bundles), `edgeforge_api` endpoints, `web` UI components, physical MCU board flashing/benchmarking, and additional model families beyond the curated zoo are explicitly out of scope.

### Key Entities

- **MCU Target Profile (`McuTargetProfile`)**: Declarative hardware resource and ISA capability specification loaded from `zoo/mcu_targets/*.yaml` containing `schema_version`, `name`, `core` (`M4`/`M7`/`M33`), `total_flash_bytes`, `total_sram_bytes`, `reserved_sram_pct`, `cmsis_nn_available`, `dsp_available`, and optional additive descriptive/source metadata.
- **TFLM Operator Catalog (`TflmOpsCatalog`)**: Versioned, script-generated JSON dataset (`edgeforge_core/data/tflm_ops_<version>.json`) recording the pinned TFLM version/source provenance, TFLM-supported builtin operators, and CMSIS-NN optimized kernel entries with supported dtype combinations and constraint notes.
- **Operator Compatibility Result**: Per-operator classification (`OPTIMIZED`, `REFERENCE`, `UNSUPPORTED`, `UNKNOWN`), detected hazard flags (unsupported builtin, custom op, INT8 float leak, 64-bit tensor, unsupported dtype combo, dynamic shape), and actionable `remediation_hint` merged into `profile.json`'s `operators[]`.
- **Target Fit Verdict (`TargetVerdictEntry`)**: Per `(model variant x MCU target)` static fit decision recording `target_name`, `verdict` (`FITS`, `FITS_WITH_MARGIN`, `DOES_NOT_FIT`), human-readable `verdict_label`, `margin_pct`, `margin_threshold_pct`, `limiting_resource` (`Flash` or `SRAM`), `flash_used_bytes`, `flash_budget_bytes`, `sram_used_bytes`, and `sram_available_bytes`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Profiling the same `.tflite` model across at least three MCU target profiles spanning the 64 KB, 256 KB, and 512 KB SRAM classes produces distinct verdicts (e.g., `DOES NOT FIT` on a smaller target and `FITS` or `FITS WITH MARGIN <X%` on a larger target), accurately naming the limiting resource (`Flash` or `SRAM`) in 100% of cases.
- **SC-002**: 100% of boundary test cases around Flash limits, available SRAM limits (including reserved SRAM percentage deductions), and the tight-margin threshold `X%` classify identically to hand-computed expected verdicts with zero off-by-one discrepancies.
- **SC-003**: 100% of dedicated compatibility test fixtures—covering CMSIS-NN-optimized ops, reference-only ops, unsupported builtin codes, `CUSTOM` ops, float quantization leaks inside INT8 models, 64-bit tensors, unsupported dtype combinations, and dynamic-shape tensors—receive the expected classification and include a non-empty actionable remediation suggestion.
- **SC-004**: Running the committed catalog generator script against pinned TFLM source inputs reproduces `edgeforge_core/data/tflm_ops_<version>.json` deterministically (byte-identical or canonically identical JSON) and 100% of generated `profile.json` reports record that exact `tflm_ops_list_version`.
- **SC-005**: 100% of target YAML files in `zoo/mcu_targets/*.yaml` (including the three SRAM-class profiles and the datasheet-cited Artery AT32 profile) pass `zoo-manifest` validation, and 100% of emitted `profile.json` files and `--json` CLI envelopes pass `run-record` and `core-facade` contract validation with zero TensorFlow imports and zero running API/web servers.
- **SC-006**: Every emitted report and terminal summary preserves explicit static-analysis-only `"estimate"` labeling, keeps Flash separated from SRAM, and emits actionable structured errors with zero partial files on 100% of invalid target or malformed input cases.

## Assumptions

- **Default Tight-Margin Threshold (`X%`)**: Unless explicitly overridden by a target profile or CLI option, the tight-margin threshold `margin_threshold_pct` defaults to `15.0` (so remaining headroom `< 15%` and `>= 0%` yields `FITS WITH MARGIN <15%`, and `>= 15%` yields `FITS`).
- **Conservative SRAM Usage Input for Verdicts**: Target SRAM verdicts evaluate `sram_used_bytes = arena_estimates.planned_estimate.bytes + (arena_estimates.persistent_buffers_bytes or 0)` against `sram_available_bytes = floor(total_sram_bytes * (1 - reserved_sram_pct / 100))`, ensuring alignment and overhead estimates are respected while never folding Flash into SRAM. Both `lower_bound` and `planned_estimate` remain visible in the report.
- **Reference SRAM-Class Profiles**: The three generic Cortex-M SRAM-class reference profiles (spanning ~64 KB, ~256 KB, and ~512 KB SRAM) will use representative, non-vendor-specific names (including `cortex_m7_512k` from the user story, e.g., `cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`) with sensible default reserved SRAM percentages (e.g., 20%–25%), explicitly avoiding any claim of vendor endorsement. Existing zoo model manifest references in `zoo/models/*.yaml` will be kept consistent during planning.
- **Target-Free Compatibility Classification**: When `edgeforge profile model.tflite` is invoked without `--target`, `target_verdicts` remains `[]` while operator compatibility is still evaluated against `tflm_ops_<version>.json` (treating CMSIS-NN acceleration as target-neutral / reference unless a CMSIS-NN-capable target is specified, or documenting the selected behavior clearly). When multiple targets with differing CMSIS-NN/DSP capabilities are requested in a single invocation, per-operator classification reflects the primary target (or conservative intersection) while warnings highlight target-specific acceleration differences.
- **Reserved SRAM Runtime Override**: Each target YAML defines its default `reserved_sram_pct` (within `[0, 90]` per `mcu-target.schema.json`), and an optional CLI override (e.g., `--reserved-sram-pct`) allows developers to run what-if headroom checks without editing YAML files.
- **Run-Record Contract Stability**: `contracts/run-record/schemas/profile.schema.json` (v1.4.0) already defines `tflm_ops_list_version`, `operators[].classification`, `operators[].remediation_hint`, and `target_verdicts[]` with `additionalProperties: false`, so all required verdict and operator compatibility fields fit inside `run-record` v1.4.0 without requiring breaking changes; only `zoo-manifest` (`mcu-target.schema.json`) may receive strictly additive optional fields if needed.
- **Scope Boundaries**: Firmware artifact export, `edgeforge_api` routes, `web` UI pages, physical MCU execution, and adding new model families are out of scope for this feature.
