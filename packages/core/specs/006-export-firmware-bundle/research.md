# Research & Design Decisions: Firmware-Ready Bundle Export

**Feature**: `006-export-firmware-bundle` | **Date**: 2026-11-27

## 1. Template Engine for C/C++ and Markdown Generation

- **Decision**: Use pure-Python deterministic string templates (`string.Template` and typed helper functions in `edgeforge_core/export_codegen.py`) rather than adding Jinja2 as a new runtime dependency.
- **Rationale**:
  - `packages/core/pyproject.toml` and `toolchain.lock` do not currently include `Jinja2`; keeping the `core` environment dependency-free of extra templating engines avoids lockfile churn and keeps CLI startup fast.
  - Only four structured text outputs are generated (`model_data.h`, `model_data.cc`, `model_ops_resolver.h`, and `README_integration.md`), all of which benefit from strict static typing (`mypy --strict`), deterministic LF (`\n`) newlines, exact 12-bytes-per-line hex formatting, and zero whitespace ambiguity around C/C++ preprocessor directives (`#ifndef`, `#ifdef __cplusplus`, `#if defined(...)`).
- **Alternatives Considered**:
  - **Jinja2**: Expressive for complex HTML/web templates, but adds an extra pinned runtime dependency to `core` and provides no safety or readability advantage for 4 small, deterministic C/C++/Markdown generators.

## 2. Deterministic ZIP Packaging & Atomic Persistence

- **Decision**: Build `.zip` archives using Python's stdlib `zipfile.ZipFile` into an in-memory `io.BytesIO` buffer with:
  - Sorted archive entry names (deterministic order).
  - Explicit `zipfile.ZipInfo(filename=name, date_time=deterministic_tuple)` derived from the source run's UTC timestamp (`timestamp_utc` from `profile` or `quantize`/`convert` manifest, clamped to ZIP minimum year `1980`).
  - Fixed POSIX file permissions (`0o644 << 16`) and `zipfile.ZIP_DEFLATED` compression.
  - Atomic persistence via existing `store.atomic_write_bytes()` (same-filesystem temp file + `fsync` + `os.replace`) for both the content-addressed artifact store (`artifacts/<model_id>/<run_id>/export/` + CAS blob) and the user-specified `--out` path.
- **Rationale**:
  - Calling `ZipFile.writestr(name, bytes)` directly stamps the current wall-clock time into each ZIP entry header, breaking byte-for-byte idempotency across repeated runs.
  - Writing the completed ZIP bytes through `atomic_write_bytes()` ensures that mid-write errors or crashes never leave a truncated `.zip` at `--out` or in the artifact store (Constitution Principle VII).
- **Alternatives Considered**:
  - Writing directly to `--out` with `ZipFile(out_path, "w")`: rejected because it violates atomic write guarantees on crashes/errors and embeds non-deterministic timestamps.

## 3. C/C++ Array Format, 16-Byte Alignment, Linkage & Toolchain Section Hooks

- **Decision**:
  - **Symbol Naming**: Sanitize `model_<id>_<mode>_data` into a valid C/C++ identifier (replacing non-`[A-Za-z0-9_]` characters with `_`, prefixing `_` if leading digit), with length symbol `<name>_len`.
  - **Include Guards & Linkage**: `model_data.h` uses `#ifndef EDGEFORGE_MODEL_DATA_H_` / `#define EDGEFORGE_MODEL_DATA_H_` / `#endif`, includes `<stddef.h>` and `<stdint.h>`, and wraps symbol declarations in `#ifdef __cplusplus` / `extern "C" { ... }`.
  - **Alignment & Definition (`model_data.cc`)**:
    - Includes `"model_data.h"` so `const` symbols inherit `extern "C"` linkage in C++ translation units (in C++, namespace-scope `const` has internal linkage unless declared `extern`).
    - Declares `alignas(16) MODEL_DATA_SECTION const unsigned char <name>[] = { ... };` with 12 lowercase `0x%02x` hex literals per line.
    - Declares `const unsigned int <name>_len = <len>u;`.
  - **Toolchain-Overridable Flash-Placement Macro (`MODEL_DATA_SECTION`)**:
    ```c
    #ifndef MODEL_DATA_SECTION
    #if defined(__GNUC__) && !defined(__ARMCC_VERSION)
    /* GCC / arm-none-eabi-gcc: override via -DMODEL_DATA_SECTION='__attribute__((section(".rodata.model_data")))' */
    #define MODEL_DATA_SECTION
    #elif defined(__CC_ARM) || defined(__ARMCC_VERSION)
    /* Keil / Arm Compiler: override via -DMODEL_DATA_SECTION='__attribute__((section(".rodata.model_data")))' */
    #define MODEL_DATA_SECTION
    #elif defined(__ICCARM__)
    /* IAR EWARM: override via -DMODEL_DATA_SECTION='_Pragma("location=\"MODEL_DATA\"")' */
    #define MODEL_DATA_SECTION
    #else
    #define MODEL_DATA_SECTION
    #endif
    #endif
    ```
  - **Header Comment**: Both `.h` and `.cc` begin with a generated-file comment containing `EdgeForge Core` version, `.tflite` SHA-256 hash, and deterministic generation date (from the source run's UTC timestamp).
- **Rationale**:
  - Leaving the default `MODEL_DATA_SECTION` empty ensures clean host `g++` and bare `arm-none-eabi-gcc -mcpu=cortex-m4` compilation without linker-script section mismatches, while giving Keil/GCC/IAR engineers an explicit, documented, compiler-branch-structured macro hook that can be overridden via `-DMODEL_DATA_SECTION=...` without modifying generated files.
  - `alignas(16)` satisfies CMSIS-NN / TFLM 16-byte tensor/model buffer alignment requirements in C++11/C++17.
- **Alternatives Considered**:
  - Hardcoding `__attribute__((section(".model_data")))` by default: rejected because host `g++` or default linker scripts on macOS/Linux/bare-metal targets can warn or fail on unknown section names unless the user's linker script defines `.model_data`.

## 4. Data-Driven Operator Resolver Generation (`model_ops_resolver.h`)

- **Decision**: Map every TFLite builtin operator name directly to its TFLite Micro `MicroMutableOpResolver` registration method using `TflmOpsCatalog.tflm_supported_ops[op_name].resolver_method` from `edgeforge_core/data/tflm_ops_<version>.json`.
- **Rationale**:
  - The existing script-generated catalog (`tflm_ops_git-20261119-38a8f0f8.json`) already stores `resolver_method` (e.g., `"AddConv2D"`, `"AddDepthwiseConv2D"`, `"AddFullyConnected"`, `"AddReshape"`, `"AddSoftmax"`) for every TFLM-supported operator.
  - Reading `resolver_method` from the catalog guarantees 100% compliance with Constitution Principle VI (zero hand-typed operator tables) and ensures `model_ops_resolver.h` stays synchronized with the pinned TFLM version.
  - For models with `UNSUPPORTED` or `UNKNOWN` ops: emit a prominent `/* WARNING: NOT MCU-READY ... */` header banner, register only the valid TFLM-supported ops, and emit commented-out annotations naming each unsupported/custom op and its remediation hint (never emitting nonexistent `Add*()` calls).
  - If a model has `0` supported ops (e.g., pass-through or all-unsupported fixture), emit `MicroMutableOpResolver<1>` with an explanatory comment so the C++ template instantiation remains syntactically valid.
- **Alternatives Considered**:
  - Hand-writing a Python dictionary mapping `BUILTIN_OP` -> `Add<Op>`: rejected because it violates Constitution Principle VI and drifts from the pinned TFLM catalog.

## 5. MCU-Readiness Evaluation (`mcu_ready` & `mcu_ready_reasons`)

- **Decision**: Compute `mcu_ready: bool` and `mcu_ready_reasons: list[str]` deterministically from the variant's `ProfileReport` and FlatBuffer inspection:
  1. **Blocking Op Incompatibility**: If any operator has `classification in {"UNSUPPORTED", "UNKNOWN"}`, append a reason naming the operator (and `custom_op_name` when present) and mark `mcu_ready = False`.
  2. **Blocking Static Hazards**: If any tensor has dynamic shape (`dim <= 0`) or any operator has an `UNSUPPORTED` classification due to 64-bit tensors or unsupported dtype combinations, record explicit reasons and mark `mcu_ready = False`.
  3. **Target Fit Gate (when targets evaluated)**: If `target_verdicts` is non-empty and *all* evaluated targets have `verdict == "DOES_NOT_FIT"`, append a reason naming the targets and limiting resources and mark `mcu_ready = False`. (If at least one target fits, `mcu_ready` remains `True`, while any non-fitting targets are still transparently reported in `target_verdicts`.)
  4. **Ready State**: When no blockers exist, set `mcu_ready = True` with an explicit summary reason (e.g., `"All <N> operators are supported by TFLite Micro (<tflm_version>); no blocking deployment hazards detected."`).
- **Rationale**:
  - Guarantees the core invariant from the spec: an `UNSUPPORTED`-op variant is *never* labeled `mcu_ready: true`, while still allowing export for inspection and custom-kernel prototyping with crystal-clear `NOT MCU-READY` warnings.

## 6. Compile Verification & Optional ARM Cross-Compile Pytest Marker

- **Decision**:
  - **Host `g++` compile test**: Always runs in unit/integration tests when `g++` is installed (asserting `shutil.which("g++")` is available in Linux CI/dev), invoking `subprocess.run([gxx_exe, "-std=c++17", "-Wall", "-Wextra", "-Werror", ...], shell=False)` (Constitution Principle II — explicit argument list, `shell=False`).
    - Compiles `model_data.cc` directly as an object file (`-c`).
    - Also compiles and executes a tiny C++ host harness that includes `model_data.h`, asserts `(reinterpret_cast<uintptr_t>(<name>) % 16) == 0`, checks `<name>_len`, and verifies custom `-DMODEL_DATA_SECTION=...` macro overrides compile cleanly.
    - Also compiles `model_ops_resolver.h` against a minimal stub `tensorflow/lite/micro/micro_mutable_op_resolver.h` header in a temp include directory to verify C++ syntax and exact `<N>` template count!
  - **Optional ARM Cortex-M4 compile test**: Register a dedicated pytest marker `arm_compile` in `pyproject.toml`:
    ```toml
    "arm_compile: optional tests requiring arm-none-eabi-gcc cross-compiler"
    ```
    Decorate the Cortex-M4 compile test with `@pytest.mark.arm_compile` and `@pytest.mark.skipif(shutil.which("arm-none-eabi-gcc") is None, reason="arm-none-eabi-gcc not installed")`. When present, invoke `[arm_gcc, "-mcpu=cortex-m4", "-mthumb", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-c", str(cc_path), "-o", str(obj_path)]` with `shell=False`.
- **Rationale**:
  - Satisfies Constitution Principle II (`shell=False`, explicit arg lists), provides genuine host + cross-compiler verification, and keeps CI green when `arm-none-eabi-gcc` is absent while letting ARM-enabled CI runners select or verify `-m arm_compile`.

## 7. Round-Trip Parsing Verification

- **Decision**: Provide a pure-Python C-array parser helper `parse_c_array_bytes(cc_source: str) -> tuple[str, bytes, int]` (used by round-trip tests and optionally self-checked during export) that extracts the byte array symbol name, all `0x[0-9a-fA-F]{2}` hex byte literals inside the initializer braces, and the declared `<name>_len` integer, asserting `reconstructed_bytes == tflite_bytes` and `len(reconstructed_bytes) == declared_len`.
- **Rationale**:
  - Guarantees 100% byte-for-byte fidelity between `model_<id>_<mode>.tflite` and `model_data.cc` independently of any C++ compiler, and provides a fast, zero-dependency verification hook.

## 8. Source Artifact Resolution & Direct FlatBuffers Inspection (Zero TensorFlow)

- **Decision**:
  - `edgeforge export <model_id> --run <run_id> --mode <mode> --out <path>` resolves:
    1. Zoo manifest (`ZooModelManifest`) for `<model_id>` -> `preprocess` description and `output.labels`.
    2. Run variant `.tflite` artifact from `artifacts/<model_id>/<run_id>/quantize/` (or `convert/` when `--mode fp32`), verifying its SHA-256 digest against the stage manifest.
    3. Profile report (`ProfileReport`) from `artifacts/<model_id>/<run_id>/profile/` matching the requested variant (or failing fast with an actionable error instructing the user to run `edgeforge profile` if missing).
    4. Direct FlatBuffers inspection via `inspect_tflite_flatbuffer(tflite_path)` to extract exact input/output tensor names, shapes, dtypes, and full quantization `scales[]` and `zero_points[]` arrays—with zero TensorFlow imports (Constitution Principle IV).
- **Rationale**:
  - Reuses the single authoritative zoo manifest preprocessing path (Principle III), direct FlatBuffers parsing (Principle IV), and existing `ProfileReport` arena/Flash/verdict data (Principles V & VI) without duplicating logic or importing heavy frameworks.
