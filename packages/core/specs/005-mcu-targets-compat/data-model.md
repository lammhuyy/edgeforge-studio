# Data Model: MCU Target Profiles, Operator Compatibility & Fit Verdicts

**Feature**: `005-mcu-targets-compat` | **Date**: 2026-11-24 | **Spec**: [spec.md](spec.md)

All new runtime models use strictly typed Pydantic v2 (`ConfigDict(extra="forbid")`), live inside `packages/core/src/edgeforge_core/`, and require zero TensorFlow imports.

---

## 1. MCU Target Profile (`src/edgeforge_core/mcu_targets.py`)

Matches `contracts/zoo-manifest/schemas/mcu-target.schema.json` (v1.3.0 strictly additive).

### `McuTargetProfile`

| Field | Type | Required | Constraints / Notes |
| --- | --- | --- | --- |
| `schema_version` | `str` | Yes | SemVer `^[0-9]+\.[0-9]+\.[0-9]+$` (e.g., `"1.3.0"`) |
| `name` | `str` | Yes | `SAFE_ID_PATTERN` (`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`); must match filename stem when loaded by name |
| `core` | `Literal["M4", "M7", "M33"]` | Yes | ARM Cortex-M family core |
| `total_flash_bytes` | `int` | Yes | `>= 1` |
| `total_sram_bytes` | `int` | Yes | `>= 1` |
| `reserved_sram_pct` | `float` | Yes | `0.0 <= reserved_sram_pct <= 90.0` (finite, no NaN/Inf) |
| `cmsis_nn_available` | `bool` | Yes | Whether CMSIS-NN kernels are available on this target |
| `dsp_available` | `bool` | Yes | Whether ARM DSP SIMD extensions (`__ARM_FEATURE_DSP`) are available |
| `display_name` | `str \| None` | No (v1.3.0 additive) | Human-readable label (`min_length=1` if set) |
| `description` | `str \| None` | No (v1.3.0 additive) | Target profile note (`min_length=1` if set) |
| `part_number` | `str \| None` | No (v1.3.0 additive) | Exact silicon part number when sourced from a vendor datasheet |
| `datasheet_url` | `str \| None` | No (v1.3.0 additive) | Official datasheet URI (`http://` or `https://`) |
| `margin_threshold_pct` | `float \| None` | No (v1.3.0 additive) | `0.0 < margin_threshold_pct <= 90.0`; defaults to `15.0` when omitted |

**Derived helper method**:
- `effective_sram_available_bytes(reserved_sram_pct_override: float | None = None) -> int`:
  Uses `Decimal` floor arithmetic:
  `floor(Decimal(total_sram_bytes) * (Decimal(100) - Decimal(str(pct))) / Decimal(100))`.
  Raises `EdgeForgeConvertError(stage="profile", ...)` if override is outside `[0.0, 90.0]` or computed available SRAM `< 1`.

### Committed Profiles (`packages/core/zoo/mcu_targets/*.yaml`)

| File | `name` | `core` | Flash (KB / Bytes) | SRAM (KB / Bytes) | `reserved_sram_pct` | Usable SRAM (B) | CMSIS-NN / DSP | Provenance |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `cortex_m4_64k.yaml` | `cortex_m4_64k` | `M4` | 256 KB / `262,144` | 64 KB / `65,536` | `25` | `49,152` | `true` / `true` | Generic 64 KB SRAM-class reference profile (no vendor claim) |
| `cortex_m33_256k.yaml` | `cortex_m33_256k` | `M33` | 1024 KB / `1,048,576` | 256 KB / `262,144` | `20` | `209,715` | `true` / `true` | Generic 256 KB SRAM-class reference profile (no vendor claim) |
| `cortex_m7_512k.yaml` | `cortex_m7_512k` | `M7` | 2048 KB / `2,097,152` | 512 KB / `524,288` | `20` | `419,430` | `true` / `true` | Generic 512 KB SRAM-class reference profile (no vendor claim) |
| `at32f435zmt7.yaml` | `at32f435zmt7` | `M4` | 4032 KB / `4,128,768` | 384 KB / `393,216` | `20` | `314,572` | `true` / `true` | Artery `AT32F435ZMT7` vendor datasheet (`DS_AT32F435_437_V2.12_EN.pdf`) cited in YAML comments & `datasheet_url` |

---

## 2. Script-Generated TFLM Operator Catalog (`edgeforge_core/data/tflm_ops_<version>.json`)

Generated exclusively by `packages/core/scripts/generate_tflm_ops.py` from a TFLite Micro source tree and validated at runtime by Pydantic models in `src/edgeforge_core/ops_compat.py`.

### `TflmOpEntry`

| Field | Type | Description |
| --- | --- | --- |
| `builtin_code` | `str` | Canonical TFLite `BuiltinOperator` name (e.g., `"CONV_2D"`) |
| `resolver_method` | `str` | Parsed `MicroMutableOpResolver` method name (e.g., `"AddConv2D"`) |
| `registration_symbol` | `str` | Parsed C++ kernel symbol (e.g., `"Register_CONV_2D"`) |
| `supported_dtypes` | `list[str]` | Sorted unique TFLite dtypes extracted from reference kernel `kTfLite*` tokens (e.g., `["FLOAT32", "INT8", "INT16"]`) |
| `reference_source` | `str` | Relative path in TFLM tree where reference registration was found |

### `CmsisNnKernelEntry`

| Field | Type | Description |
| --- | --- | --- |
| `builtin_code` | `str` | Canonical TFLite `BuiltinOperator` name |
| `kernel_source` | `str` | Relative path under `tensorflow/lite/micro/kernels/cmsis_nn/` |
| `cmsis_nn_apis` | `list[str]` | Sorted `arm_*` CMSIS-NN function names extracted from the kernel `.cc` file |
| `supported_dtypes` | `list[str]` | Sorted CMSIS-NN accelerated activation dtypes extracted from the `.cc` file (e.g., `["INT8", "INT16"]`) |
| `supported_weight_dtypes` | `list[str]` | Weight dtypes accepted by the CMSIS-NN path (e.g., `["INT8", "INT4"]` or `[]` for weightless ops) |
| `supported_bias_dtypes` | `list[str]` | Bias dtypes accepted by the CMSIS-NN path (e.g., `["INT32", "INT64"]` or `[]`) |
| `requires_dsp` | `bool` | Whether ARM DSP extensions are required/used for optimal SIMD execution |
| `requires_symmetric_weights` | `bool` | Extracted from zero-point symmetry checks (`filter_zero_point == 0`) |
| `constraint_notes` | `list[str]` | Human-readable constraint notes extracted from source (e.g., per-channel quant, symmetric weights, 8-bit/16x8-bit constraints) |

### `TflmOpsCatalog`

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | `str` | Catalog schema version (`"1.0.0"`) |
| `tflm_version` | `str` | Exact pinned TFLM release/commit string recorded into `profile.json`'s `tflm_ops_list_version` |
| `tflm_commit` | `str` | Full or short git commit SHA (or fixture marker) of the parsed TFLM tree |
| `tflm_source_url` | `str` | Upstream source URL (`https://github.com/tensorflow/tflite-micro`) |
| `generator_script` | `str` | `"scripts/generate_tflm_ops.py"` |
| `source_files_sha256` | `str` | Deterministic SHA-256 digest over `(relative_path, content_sha256)` of all parsed TFLM files |
| `tflm_supported_ops` | `dict[str, TflmOpEntry]` | Sorted map keyed by `builtin_code` |
| `cmsis_nn_ops` | `dict[str, CmsisNnKernelEntry]` | Sorted map keyed by `builtin_code` |

---

## 3. Operator Compatibility Evaluation Model (`src/edgeforge_core/ops_compat.py`)

### `CompatibilityWarning`

| Field | Type | Description |
| --- | --- | --- |
| `code` | `Literal["unsupported_builtin", "unknown_opcode", "custom_op", "quantization_leak", "tensor_64bit", "unsupported_dtype_combo", "dynamic_shape", "cmsis_nn_unavailable", "cmsis_nn_constraint_unmet"]` | Machine-readable warning category |
| `severity` | `Literal["error", "warning", "info"]` | `error` for `UNSUPPORTED`/`UNKNOWN`, `warning` for leaks/64-bit/dynamic-shape/fallback |
| `operator_index` | `int \| None` | Execution-order operator index (or `None` for model-level/zero-op tensor warnings) |
| `message` | `str` | Concise diagnostic naming op/tensor/dtype |
| `remediation` | `str` | Concrete developer fix (non-empty) |

### `OperatorCompatibilityDecision`

| Field | Type | Maps into `profile.json` |
| --- | --- | --- |
| `index` | `int` | `operators[i].index` |
| `classification` | `Literal["OPTIMIZED", "REFERENCE", "UNSUPPORTED", "UNKNOWN"]` | `operators[i].classification` |
| `warnings` | `list[CompatibilityWarning]` | Aggregated into `operators[i].remediation_hint` (deterministic `"; "` join of `[code] message Remediation: remediation`, or `None` when clean `OPTIMIZED`) |

### `ModelCompatibilitySummary`

| Field | Type | Description |
| --- | --- | --- |
| `tflm_ops_list_version` | `str` | Copied directly from `TflmOpsCatalog.tflm_version` into `ProfileReport.tflm_ops_list_version` |
| `catalog_sha256` | `str` | File SHA-256 recorded in stage provenance/cache hash |
| `decisions` | `list[OperatorCompatibilityDecision]` | 1-to-1 with execution-order operators |
| `model_level_warnings` | `list[CompatibilityWarning]` | Model-level hazards (e.g., dynamic or 64-bit subgraph I/O on zero-op models) surfaced in `estimate_disclaimer` & CLI summary |
| `counts_by_classification` | `dict[OperatorClassification, int]` | Summary tally for human-readable report |

### Classification State Transition Table

| Condition | Classification | `remediation_hint` |
| --- | --- | --- |
| `builtin_code` starts with `UNKNOWN_BUILTIN_` | `UNKNOWN` | Non-null (`unknown_opcode`) |
| `is_custom` or `builtin_code == "CUSTOM"` | `UNSUPPORTED` | Non-null (`custom_op` naming `custom_op_name`) |
| `builtin_code` not in `catalog.tflm_supported_ops` | `UNSUPPORTED` | Non-null (`unsupported_builtin` with export-time replacement) |
| 64-bit tensor (`INT64`/`FLOAT64`/`UINT64`/`COMPLEX128`) not permitted by op's catalog entry | `UNSUPPORTED` | Non-null (`tensor_64bit` cast-to-32-bit remediation) |
| Dtype or input/weight/output dtype combination unsupported by op's catalog entry | `UNSUPPORTED` | Non-null (`unsupported_dtype_combo` remediation) |
| TFLM-supported, but INT8 model has float op (quantization leak) | `REFERENCE` | Non-null (`quantization_leak` remediation) |
| TFLM-supported, but op has dynamic-shape tensor (`dim <= 0`) | `REFERENCE` | Non-null (`dynamic_shape`: re-export with fixed static input shape) |
| TFLM-supported, in `cmsis_nn_ops`, target enables CMSIS-NN (+ DSP if required), dtypes & constraints satisfied | `OPTIMIZED` | `None` (unless a permitted 64-bit bias note applies) |
| TFLM-supported, not CMSIS-NN-qualified (no kernel, target lacks CMSIS-NN/DSP, `--target` omitted, or constraint unmet) | `REFERENCE` | Non-null actionable explanation/remediation |

---

## 4. Target Fit Verdict Model & Boundary Truth Table (`src/edgeforge_core/verdict.py`)

Emits `TargetVerdictEntry` (already defined in `src/edgeforge_core/provenance.py` and `contracts/run-record/schemas/profile.schema.json` v1.4.0).

### Formulas

- `flash_budget_bytes = target.total_flash_bytes`
- `flash_used_bytes = flash_estimate.bytes`
- `sram_available_bytes = target.effective_sram_available_bytes(reserved_sram_pct_override)`
- `sram_used_bytes = arena.planned_bytes + arena.persistent_buffers_bytes`
- `flash_margin_raw = ((flash_budget_bytes - flash_used_bytes) / flash_budget_bytes) * 100.0`
- `sram_margin_raw = ((sram_available_bytes - sram_used_bytes) / sram_available_bytes) * 100.0`
- `limiting_resource = "SRAM" if sram_margin_raw <= flash_margin_raw else "Flash"`
- `limiting_margin_raw = sram_margin_raw if limiting_resource == "SRAM" else flash_margin_raw`
- `margin_threshold_pct = override or target.margin_threshold_pct or 15.0`
- `margin_pct = round(limiting_margin_raw, 4)`

### Exact Boundary Verification Matrix (default `margin_threshold_pct = 15.0`, e.g., budget = `100,000 B`)

| Case | Used Bytes | Budget Bytes | Raw Margin % | Expected `verdict` | Expected `verdict_label` |
| --- | ---: | ---: | ---: | --- | --- |
| Comfortably fits | `84,999` | `100,000` | `15.001%` | `FITS` | `"FITS"` |
| Exact threshold boundary | `85,000` | `100,000` | `15.000%` | `FITS` | `"FITS"` |
| 1 byte inside margin band | `85,001` | `100,000` | `14.999%` | `FITS_WITH_MARGIN` | `"FITS WITH MARGIN <15%"` |
| 1 byte under hard limit | `99,999` | `100,000` | `0.001%` | `FITS_WITH_MARGIN` | `"FITS WITH MARGIN <15%"` |
| Exact hard limit | `100,000` | `100,000` | `0.000%` | `FITS_WITH_MARGIN` | `"FITS WITH MARGIN <15%"` |
| 1 byte over hard limit | `100,001` | `100,000` | `-0.001%` | `DOES_NOT_FIT` | `"DOES NOT FIT"` |
| Both Flash & SRAM over (`Flash -25%`, `SRAM -10%`) | `125,000` F / `110,000` S | `100,000` / `100,000` | `-25.0%` | `DOES_NOT_FIT` (`limiting_resource: "Flash"`) | `"DOES NOT FIT"` |
| Both exact tie (`-10%` each) | `110,000` F / `110,000` S | `100,000` / `100,000` | `-10.0%` | `DOES_NOT_FIT` (`limiting_resource: "SRAM"`) | `"DOES NOT FIT"` |

---

## 5. Fixture Model Coverage Matrix (`tests/fixtures/tflite_graphs.py`)

Every classification outcome, deployment hazard, and multi-target verdict transition is exercised by a deterministic in-memory `.tflite` fixture builder:

| Fixture Builder | Purpose / Target Classification |
| --- | --- |
| `build_cmsis_nn_optimized_int8_bytes()` | `OPTIMIZED` on CMSIS-NN+DSP target; `REFERENCE` on non-CMSIS-NN / targetless |
| `build_reference_only_ops_bytes()` | `REFERENCE` (supported TFLM ops without CMSIS-NN kernel) |
| `build_unsupported_builtin_op_bytes()` | `UNSUPPORTED` (unsupported builtin opcode + export-time replacement hint) |
| `build_custom_op_bytes()` | `UNSUPPORTED` (`CUSTOM` op naming `custom_op_name` + remediation) |
| `build_int8_float_leak_bytes()` | `REFERENCE` + quantization-leak warning on internal `FLOAT32` op in INT8 model |
| `build_tensor_64bit_bytes()` | `UNSUPPORTED` + 64-bit (`INT64`/`FLOAT64`) cast-to-32-bit remediation |
| `build_unsupported_dtype_combo_bytes()` | `UNSUPPORTED` + mismatched/unsupported dtype combination remediation |
| `build_dynamic_shape_compat_bytes()` | Dynamic shape (`-1`) warning + `"re-export with fixed input shape"` remediation |
| `build_unknown_opcode_bytes()` | `UNKNOWN` (unmapped opcode `9999` + catalog/schema update hint) |
| `build_sized_target_model_bytes(act_bytes, weight_bytes)` | Same model gives `DOES NOT FIT` on `cortex_m4_64k`, `FITS WITH MARGIN` or `FITS` on `cortex_m33_256k` / `at32f435zmt7` / `cortex_m7_512k`, plus exact Flash/SRAM boundary tests |
