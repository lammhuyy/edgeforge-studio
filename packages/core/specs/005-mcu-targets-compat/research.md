# Phase 0 Research: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Feature**: `005-mcu-targets-compat` | **Date**: 2026-11-24 | **Spec**: [spec.md](spec.md)

This document resolves all architectural, data-modeling, catalog-generation, verdict-boundary, and contract decisions for `005-mcu-targets-compat`.

---

## R1. MCU Target YAML Storage, Pydantic Model & Additive `zoo-manifest` Contract

- **Decision**:
  - Store declarative MCU target profiles under `packages/core/zoo/mcu_targets/*.yaml` (parallel to `packages/core/zoo/models/*.yaml`), loaded via a dedicated strictly-typed Pydantic v2 module `src/edgeforge_core/mcu_targets.py` (`McuTargetProfile`, `load_mcu_target`, `list_mcu_targets`, `load_mcu_target_by_name`).
  - Land a prerequisite, strictly additive `contracts/zoo-manifest/` commit bumping `zoo-manifest` from `1.2.0` to `1.3.0` that adds optional metadata properties to `schemas/mcu-target.schema.json` (`display_name`, `description`, `part_number`, `datasheet_url`, `margin_threshold_pct`) while leaving the existing `required` array (`schema_version`, `name`, `core`, `total_flash_bytes`, `total_sram_bytes`, `reserved_sram_pct`, `cmsis_nn_available`, `dsp_available`) completely untouched.
  - Ship four committed profiles in `packages/core/zoo/mcu_targets/`:
    1. `cortex_m4_64k.yaml` — generic 64 KB SRAM class (`core: M4`, Flash `256 KB` = `262,144 B`, SRAM `64 KB` = `65,536 B`, `reserved_sram_pct: 25`, `cmsis_nn_available: true`, `dsp_available: true`).
    2. `cortex_m33_256k.yaml` — generic 256 KB SRAM class (`core: M33`, Flash `1024 KB` = `1,048,576 B`, SRAM `256 KB` = `262,144 B`, `reserved_sram_pct: 20`, `cmsis_nn_available: true`, `dsp_available: true`).
    3. `cortex_m7_512k.yaml` — generic 512 KB SRAM class (`core: M7`, Flash `2048 KB` = `2,097,152 B`, SRAM `512 KB` = `524,288 B`, `reserved_sram_pct: 20`, `cmsis_nn_available: true`, `dsp_available: true`).
    4. `at32f435zmt7.yaml` — vendor-datasheet-sourced Artery AT32F435ZMT7 (`core: M4`, Flash `4032 KB` = `4,128,768 B`, SRAM `384 KB` = `393,216 B`, `reserved_sram_pct: 20`, `cmsis_nn_available: true`, `dsp_available: true`, `part_number: "AT32F435ZMT7"`, `datasheet_url: "https://www.arterychip.com/download/DS/DS_AT32F435_437_V2.12_EN.pdf"`), citing the official datasheet URL and non-endorsement notice in YAML comments.
  - Update `packages/core/zoo/models/mobilenetv2_035_96.yaml`'s `export.mcu_targets` list to reference committed target names (e.g., `cortex_m7_512k`, `at32f435zmt7`) so zoo model references align with committed targets without breaking any schema or test.
- **Rationale**:
  - `manifest.py` already locates zoo models at `PACKAGE_ROOT / "zoo" / "models"`; placing targets at `PACKAGE_ROOT / "zoo" / "mcu_targets"` mirrors the existing convention and keeps `edgeforge_core` self-contained.
  - Strict Pydantic v2 validation (`ConfigDict(extra="forbid")`) catches unknown fields, invalid cores, negative bytes, and out-of-range `reserved_sram_pct` (`< 0` or `> 90`) immediately and translates validation failures into `StructuredError(stage="profile", ...)` (or `stage="zoo"`).
  - Adding optional `part_number`, `datasheet_url`, `display_name`, `description`, and `margin_threshold_pct` to `mcu-target.schema.json` preserves 100% compatibility with existing `1.0.0`–`1.2.0` fixtures while letting YAML comments and machine-readable metadata both record provenance cleanly.
- **Alternatives Considered**:
  - Keeping `mcu-target.schema.json` unchanged and storing datasheet URLs only in YAML comments: rejected because downstream consumers (`api`/`web`) benefit from machine-readable `display_name`, `part_number`, and `datasheet_url` while YAML comments still satisfy the explicit comment-citation requirement.
  - Storing targets inside `src/edgeforge_core/data/`: rejected because the spec and `zoo-manifest` contract explicitly mandate `zoo/mcu_targets/*.yaml`.

---

## R2. TFLite Micro Source-Tree Parser & Committed Generator Script (`generate_tflm_ops.py`)

- **Decision**:
  - Commit a standalone, strictly-typed Python generator script at `packages/core/scripts/generate_tflm_ops.py` that parses a TFLite Micro (`tensorflow/tflite-micro`) source tree directly—with **zero** hand-typed operator lists—and emits `tflm_ops_<version>.json` into `packages/core/src/edgeforge_core/data/` (or a custom `--output` / `--output-dir` path).
  - **Source files parsed from `<tflm-root>`**:
    1. **TFLM op registrations**: `tensorflow/lite/micro/micro_mutable_op_resolver.h` (parsing `AddBuiltin(BuiltinOperator_<OPCODE>, Register_<KERNEL>()...)` and `Add<MethodName>()` declarations) plus `tensorflow/lite/micro/kernels/*.cc` (parsing `Register_<OP>()` symbols and referenced `kTfLite<Dtype>` tokens to determine supported dtypes per op).
    2. **CMSIS-NN optimized kernels**: `tensorflow/lite/micro/kernels/cmsis_nn/*.cc` (parsing `Register_<OP>()` definitions, `arm_*` CMSIS-NN API calls such as `arm_convolve_wrapper_s8`, `arm_convolve_wrapper_s16`, `arm_depthwise_conv_wrapper_s8`, `arm_fully_connected_wrapper_s8`, `arm_avgpool_s8`, `arm_max_pool_s8`, `arm_softmax_s8`, `arm_elementwise_add_s8`, `arm_elementwise_mul_s8`, `arm_svdf_s8`, `arm_transpose_conv_wrapper_s8`, `arm_batch_matmul_s8`, etc., alongside `kTfLiteInt8`/`kTfLiteInt16`/`kTfLiteInt4`/`kTfLiteInt32`/`kTfLiteInt64` branches and static constraint checks such as symmetric weight zero-points, per-channel quantization, and DSP extension usage).
    3. **Version provenance**: Extracted from `--tflm-version` (if explicitly provided) or derived from the source tree (`git -C <tflm-root> rev-parse --short=12 HEAD` + optional tag/date via `subprocess.run(..., shell=False)`, or a `TFLM_VERSION` marker file inside test/archive trees). Every generated JSON file records `tflm_version`, `tflm_commit`, `generator_script`, `parsed_files_count`, `source_files_sha256`, `tflm_supported_ops`, and `cmsis_nn_ops` with deterministic sorted keys.
  - **Committed generated catalog**: Commit the generated JSON catalog in `packages/core/src/edgeforge_core/data/tflm_ops_<version>.json`, include `data/*.json` in `pyproject.toml` `[tool.setuptools.package-data]`, and load it at runtime via `src/edgeforge_core/ops_compat.py` (discovering the single bundled `tflm_ops_*.json` or accepting an explicit `--ops-catalog` override).
  - **Deterministic CI verification without vendoring TFLM**: Commit a compact, realistic C++ TFLM-layout fixture tree under `packages/core/tests/fixtures/tflm_tree/` (containing real-syntax `micro_mutable_op_resolver.h`, `kernels/*.cc`, and `kernels/cmsis_nn/*.cc` excerpts) so fast CI tests run `generate_tflm_ops.py` twice and assert byte-identical JSON output, exact extracted ops/CMSIS-NN constraints, and valid catalog schema—while the bundled `src/edgeforge_core/data/tflm_ops_<version>.json` itself is generated from a real pinned upstream `tensorflow/tflite-micro` checkout during implementation (recording its exact upstream git commit SHA and date).
- **Rationale**:
  - Satisfies Component Constitution Principle VI literally: zero hardcoded op allowlists in `edgeforge_core`, full traceability from every `profile.json`'s `tflm_ops_list_version` back to the pinned TFLM tree, and deterministic offline CI verification without bloating git with a multi-megabyte C++ submodule.
- **Alternatives Considered**:
  - Adding `tensorflow/tflite-micro` as a git submodule: rejected because it adds heavy repository checkout overhead and breaks air-gapped CI setups; keeping the generator script committed and pointing it at any pinned local TFLM checkout (plus a compact C++ syntax fixture tree for unit tests) achieves full reproducibility cleanly.
  - Maintaining a hand-edited JSON file without a parser script: strictly forbidden by both the user prompt and Component Constitution Principle VI.

---

## R3. Operator Classification, Hazard Detection & Remediation Engine (`ops_compat.py`)

- **Decision**:
  - Implement a pure-Python, zero-TensorFlow compatibility analyzer in `src/edgeforge_core/ops_compat.py` consuming `TfliteModelInspection`, `TflmOpsCatalog`, resolved `variant`, and target `(cmsis_nn_available, dsp_available)` capabilities.
  - **Classification precedence** (deterministic per operator):
    1. `UNKNOWN`: `builtin_code` starts with `"UNKNOWN_BUILTIN_"` (unmapped FlatBuffer numeric opcode).
    2. `UNSUPPORTED`: `is_custom` / `builtin_code == "CUSTOM"`, OR `builtin_code` not in `catalog.tflm_supported_ops`, OR operator uses a 64-bit tensor dtype (`INT64`, `FLOAT64`, `UINT64`, `COMPLEX128`) not explicitly permitted by the catalog entry for that op, OR operator uses a dtype / input-weight-output dtype combination not supported by the catalog entry.
    3. `OPTIMIZED`: Op is in `catalog.tflm_supported_ops` AND in `catalog.cmsis_nn_ops`, AND target has `cmsis_nn_available == True` (and `dsp_available == True` when the CMSIS-NN kernel entry marks `requires_dsp: true`), AND operator dtypes match one of the kernel's cataloged CMSIS-NN dtype profiles (e.g., `INT8` input + `INT8` weight + optional `INT32` bias -> `INT8` output, or `INT16` activation + `INT8` weight where cataloged), AND static constraints hold (symmetric weight zero-points `all(zp == 0)` where required, no dynamic shapes on op tensors, no INT8 float quantization leak).
    4. `REFERENCE`: Op is supported by TFLM (`catalog.tflm_supported_ops`) and valid dtypes, but fails any CMSIS-NN qualification condition (no CMSIS-NN kernel in catalog, target lacks CMSIS-NN/DSP, `--target` omitted so target acceleration is unverified, non-CMSIS-NN dtype such as `FLOAT32`, asymmetric weights, dynamic shape, or INT8 quantization leak on a float-capable TFLM op).
  - **Six mandatory hazard flags & remediations** (accumulated cleanly so multiple hazards on one op never overwrite each other):
    1. `unsupported_builtin`: Op absent from `catalog.tflm_supported_ops` -> suggests replacing op `X` with a TFLM-supported alternative at export time.
    2. `custom_op`: `CUSTOM` operator -> names `custom_op_name` and suggests replacing with standard builtins at export time or registering a custom TFLM kernel.
    3. `quantization_leak`: Triggered ONLY for INT8-targeted variants (`int8_full`, `int8_full_floatio`, `int8_dynamic`) when an operator uses float tensors (`FLOAT32`/`FLOAT16`), excluding expected boundary `QUANTIZE`/`DEQUANTIZE` adapters in `int8_full_floatio` -> suggests fixing calibration/full-integer export or rewriting the unquantizable op. Never triggers on `fp32` or `fp16` variants.
    4. `tensor_64bit`: Any input or output tensor has dtype in `{"INT64", "FLOAT64", "UINT64", "COMPLEX128"}` -> suggests casting 64-bit tensors/indices to `INT32` or `FLOAT32` before export.
    5. `unsupported_dtype_combo`: Input/weight/output dtypes violate catalog `supported_dtypes` or mix incompatible activation dtypes (outside explicit `CAST`/`QUANTIZE`/`DEQUANTIZE`) -> suggests re-exporting with a supported TFLM dtype combination.
    6. `dynamic_shape`: Any input or output tensor has `has_dynamic_shape == True` (any dim `<= 0`) -> suggests `"Re-export with fixed static input shape"` (also flagged at model summary level for zero-op graphs).
  - **Target-less & multi-target behavior**:
    - When `--target` is omitted: `target_verdicts` is `[]`; compatibility still runs against the bundled catalog using conservative `cmsis_nn_available=False, dsp_available=False` (never assuming target ISA extensions without a target, emitting a clear note on CMSIS-NN-capable ops to pass `--target <name>` to evaluate CMSIS-NN acceleration).
    - When multiple targets are passed: if targets disagree on `(cmsis_nn_available, dsp_available)`, per-operator classification uses the conservative intersection (`all(t.cmsis_nn_available)` and `all(t.dsp_available)`) and appends a remediation note identifying which targets lack CMSIS-NN/DSP.
- **Rationale**:
  - Guarantees every `ProfileOperatorEntry` conforms strictly to `run-record` v1.4.0 (`classification` enum + `remediation_hint: str | None`) with zero schema breakage, while surfacing all six hazard categories deterministically in both `profile.json` and CLI output.
- **Alternatives Considered**:
  - Adding a new `warnings` array to `profile.schema.json`: rejected because the user explicitly specified `Contracts produced/changed: zoo-manifest (target schema) only additively` (keeping `run-record` v1.4.0 untouched) and `operators[].remediation_hint` + `estimate_disclaimer` already capture every per-op and model-level warning cleanly.

---

## R4. Target Fit Verdict Math & Boundary Rules (`verdict.py`)

- **Decision**:
  - Implement pure-Python verdict evaluation in `src/edgeforge_core/verdict.py` producing `TargetVerdictEntry` objects conforming to `run-record` v1.4.0 `profile.schema.json`.
  - **Resource budgets and usage**:
    - `flash_budget_bytes = target.total_flash_bytes`
    - `flash_used_bytes = flash_estimate.bytes` (Flash strictly segregated; `folded_into_arena: false`).
    - `sram_available_bytes = math.floor(target.total_sram_bytes * (1.0 - effective_reserved_sram_pct / 100.0))` (clamped `>= 1` only when positive; note `reserved_sram_pct <= 90` and `total_sram_bytes >= 16` in practice, with explicit error if `sram_available_bytes < 1`). Using integer-safe `Decimal` arithmetic (`(Decimal(total_sram_bytes) * (Decimal(100) - Decimal(str(pct))) / Decimal(100)).to_integral_value(rounding=ROUND_FLOOR)`) avoids binary float rounding surprises (e.g., `1000 * (1 - 20/100)` is exact `800`, never `799.9999999999999`!).
    - `sram_used_bytes = arena.planned_bytes + arena.persistent_buffers_bytes` (conservative static estimate; `lower_bound` remains separately reported).
  - **Headroom margin & limiting resource**:
    - `flash_margin_pct = ((flash_budget_bytes - flash_used_bytes) / flash_budget_bytes) * 100.0`
    - `sram_margin_pct = ((sram_available_bytes - sram_used_bytes) / sram_available_bytes) * 100.0`
    - `limiting_resource = "SRAM"` if `sram_margin_pct <= flash_margin_pct` else `"Flash"` (deterministic tie-break: `SRAM` wins exact ties because SRAM is typically harder to mitigate on MCUs).
    - `margin_pct = round(min(flash_margin_pct, sram_margin_pct), 4)` (using unrounded comparison for boundary checks so `14.99999% < 15.0%` never rounds up into `FITS`!).
  - **Threshold classification (`X = effective_margin_threshold_pct`, default `15.0`)**:
    - `flash_used_bytes > flash_budget_bytes` or `sram_used_bytes > sram_available_bytes` -> `verdict = "DOES_NOT_FIT"`, `verdict_label = "DOES NOT FIT"`.
    - Else if `limiting_margin_raw < margin_threshold_pct` -> `verdict = "FITS_WITH_MARGIN"`, `verdict_label = f"FITS WITH MARGIN <{margin_threshold_pct:g}%"`.
    - Else (`limiting_margin_raw >= margin_threshold_pct`) -> `verdict = "FITS"`, `verdict_label = "FITS"`.
- **Rationale**:
  - `Decimal` floor arithmetic eliminates floating-point boundary bugs on exact percentage deductions (e.g., `20%` of `524,288 B` = exact `419,430 B` vs `393,216 * 0.80 = 314,572.8 -> 314,572 B`), and comparing integer byte counts directly for overflow (`used > budget`) guarantees 0 off-by-one errors at exact limits.
- **Alternatives Considered**:
  - Using `lower_bound` instead of `planned_estimate` for SRAM verdicts: rejected because `lower_bound` ignores 16-byte alignment, fragmentation, and per-tensor metadata overhead and would dangerously over-report `FITS` on constrained MCUs.

---

## R5. CLI, `core-facade`, Stage Caching & Synthetic Classification Fixtures

- **Decision**:
  - **CLI (`edgeforge profile`)**: Add options:
    - `--target <name>` (repeatable `list[str] | None`, also splits comma-separated values like `--target cortex_m4_64k,cortex_m7_512k`; `--target all` loads all YAML profiles in `targets_dir`).
    - `--targets-dir <path>` (optional override for `zoo/mcu_targets`, mirroring `--zoo-dir`).
    - `--reserved-sram-pct <float>` (optional runtime override in `[0, 90]`).
    - `--margin-threshold-pct <float>` (optional runtime override in `(0, 90]`, default `15.0`).
    - `--ops-catalog <path>` (optional override for `tflm_ops_<version>.json`, useful for testing).
  - **Public facade (`edgeforge_core/facade.py`)**: Wire the existing `targets: list[str] | None = None` parameter in `run_stage(..., "profile", targets=...)` directly into `run_profile_stage(...)` (alongside optional `targets_root`, `reserved_sram_pct`, `margin_threshold_pct`, `ops_catalog_path` keyword arguments with `None` defaults for backward compatibility). Zero breaking changes to `core-facade` v1.4.0!
  - **Stage cache key (`stage_input_hash`)**: Extend `manifest_subset` and `tool_versions` in `stages/profile.py` to include the catalog version/SHA-256, sorted resolved target names + target YAML SHA-256 digests, `reserved_sram_pct` override, and `margin_threshold_pct` override—guaranteeing that changing `--target` or editing a target YAML never returns a stale cached `profile.json`.
  - **Synthetic fixture models (`tests/fixtures/tflite_graphs.py`)**: Add deterministic in-memory `.tflite` FlatBuffer builders (zero committed `.tflite` binaries per Root Constitution VI) covering every classification & boundary case:
    1. `build_cmsis_nn_optimized_int8_bytes()` — symmetric per-channel INT8 `CONV_2D` + `DEPTHWISE_CONV_2D` + `AVERAGE_POOL_2D` + `FULLY_CONNECTED` -> `OPTIMIZED` on CMSIS-NN+DSP targets, `REFERENCE` on non-CMSIS-NN targets.
    2. `build_reference_only_ops_bytes()` — TFLM-supported ops without CMSIS-NN kernels (e.g., `RESHAPE`, `CONCATENATION`, `LOGISTIC` FP32) -> `REFERENCE`.
    3. `build_unsupported_builtin_op_bytes()` — TFLite builtin op absent from TFLM (e.g., `NON_MAX_SUPPRESSION_V4` or `REVERSE_SEQUENCE` or `SCATTER_ND`) -> `UNSUPPORTED` + remediation.
    4. `build_custom_op_bytes()` — `CUSTOM` op (`EdgeForgeCustomNorm`) -> `UNSUPPORTED` + remediation naming `EdgeForgeCustomNorm`.
    5. `build_int8_float_leak_bytes()` — INT8 model with an internal `FLOAT32` op (`SOFTMAX` / `MUL`) sandwiched between quantized ops -> flagged as quantization leak + remediation.
    6. `build_tensor_64bit_bytes()` — model containing `INT64` and `FLOAT64` tensors -> flagged as 64-bit tensor hazard + `UNSUPPORTED` + remediation.
    7. `build_unsupported_dtype_combo_bytes()` — e.g., `CONV_2D` with `FLOAT16` or mismatched `INT8` input / `FLOAT32` weight -> `UNSUPPORTED` + dtype remediation.
    8. `build_dynamic_shape_compat_bytes()` — op with `[-1, 8, 8, 3]` input tensor -> flagged with `"re-export with fixed input shape"` remediation.
    9. `build_unknown_opcode_bytes()` — synthetic `.tflite` with an unmapped extended builtin code (e.g., `9999`) -> `UNKNOWN` + remediation.
    10. `build_sized_target_model_bytes(activation_bytes, weight_bytes)` — parameterized fixture generator producing exact Flash and SRAM sizes to test exact `-1 B`, `0 B`, `+1 B`, `<15%`, and `==15%` boundary verdicts and multi-target verdict divergence (`DOES NOT FIT` on 64 KB vs `FITS` on 512 KB).
- **Rationale**:
  - In-memory `.tflite` builders keep zero binary model files in git, run in milliseconds, and give exact byte-level control over every boundary and hazard test.
- **Alternatives Considered**:
  - Committing pre-built `.tflite` fixture binaries under `tests/fixtures/`: strictly forbidden by Root Constitution Principle VI.
