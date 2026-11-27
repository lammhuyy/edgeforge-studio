# Quickstart Validation Guide: Firmware-Ready Bundle Export

**Feature**: `006-export-firmware-bundle` | **Date**: 2026-11-27

## Prerequisites

- Isolated `core` virtual environment active (`.venvs/core/bin/python` / `.venvs/core/bin/pytest`).
- Host `g++` available on `PATH` (for C++17 compile tests).
- Optional: `arm-none-eabi-gcc` on `PATH` (for Cortex-M4 cross-compile tests via `-m arm_compile`).
- Finalized `contracts/model-metadata/` committed at the repository root.

---

## Validation Scenario 1: End-to-End Firmware Bundle Export (MCU-Ready Variant)

1. Given a completed run `<run_id>` with converted, quantized (`int8_full`), and profiled artifacts for `mobilenetv2_035_96`:
   ```bash
   edgeforge export mobilenetv2_035_96 --run <run_id> --mode int8_full --out /tmp/bundle.zip
   ```
2. **Expected Outcomes**:
   - Command exits `0` and displays `MCU-READY` status, bundle path, SHA-256 digest, and listed files.
   - `unzip -l /tmp/bundle.zip` lists exactly:
     - `README_integration.md`
     - `model_data.cc`
     - `model_data.h`
     - `model_metadata.json`
     - `model_mobilenetv2_035_96_int8_full.tflite`
     - `model_ops_resolver.h`
   - `model_metadata.json` validates against `contracts/model-metadata/schemas/model-metadata.schema.json`, contains `mcu_ready: true`, segregated `arena_estimates` and `flash_estimate` labeled `"estimate"`, real input/output scales and zero-points, manifest preprocessing, labels, operators, target verdicts, and `op_resolver_snippet`.
   - `README_integration.md` includes copy-pasteable arena allocation, interpreter setup, and input quantization code using the model's real input scale and zero-point.

---

## Validation Scenario 2: Host `g++` Compile Test & Optional ARM Cortex-M4 Compile Test

1. Extract `model_data.h` and `model_data.cc` from `/tmp/bundle.zip` into `/tmp/export_check/`.
2. Compile with host `g++`:
   ```bash
   g++ -std=c++17 -Wall -Wextra -Werror -c /tmp/export_check/model_data.cc -o /tmp/export_check/model_data.o
   ```
3. Verify toolchain flash-placement macro override:
   ```bash
   g++ -std=c++17 -Wall -Wextra -Werror -DMODEL_DATA_SECTION='__attribute__((section(".rodata")))' \
     -c /tmp/export_check/model_data.cc -o /tmp/export_check/model_data_sec.o
   ```
4. If `arm-none-eabi-gcc` is installed, cross-compile for Cortex-M4:
   ```bash
   arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb -x c++ -std=c++17 -Wall -Wextra -Werror \
     -c /tmp/export_check/model_data.cc -o /tmp/export_check/model_data_m4.o
   ```
5. **Expected Outcomes**: All compile commands exit `0` with zero warnings and zero errors.

---

## Validation Scenario 3: Byte-Exact Round-Trip & Idempotency

1. Run export twice for the same `(--run, --mode)` to `/tmp/bundle_1.zip` and `/tmp/bundle_2.zip` (passing `--force` on the second run).
2. **Expected Outcomes**:
   - Bytes parsed back from `model_data.cc` equal `model_<id>_<mode>.tflite` byte for byte, and `<name>_len` equals `len(tflite_bytes)`.
   - `sha256sum /tmp/bundle_1.zip` and `sha256sum /tmp/bundle_2.zip` are identical (100% deterministic and idempotent).

---

## Validation Scenario 4: `UNSUPPORTED`-Op Variant Export (`NOT MCU-READY`)

1. Run export on a profiled variant containing an `UNSUPPORTED` builtin or `CUSTOM` operator (automated via synthetic FlatBuffer fixture in `tests/`).
2. **Expected Outcomes**:
   - Export still succeeds (exit `0`) and produces all 5 deliverables.
   - `model_data.h`/`model_data.cc` still pass `g++` compile and byte-exact round-trip tests.
   - `model_metadata.json` passes `model-metadata` contract validation with `mcu_ready: false`, `mcu_ready_status: "NOT MCU-READY"`, and `mcu_ready_reasons` naming the unsupported operator(s).
   - CLI output, `README_integration.md`, and `model_ops_resolver.h` prominently mark `NOT MCU-READY` with reasons, and `model_ops_resolver.h` does not emit invalid `Add*()` calls for unsupported ops.

---

## Automated Quality Gates

```bash
# Full unit, contract, and integration test suite (skips arm_compile if arm-none-eabi-gcc absent)
.venvs/core/bin/pytest

# Optional ARM cross-compile tests specifically (when arm-none-eabi-gcc is installed)
.venvs/core/bin/pytest -m arm_compile

# Static typing, lint, and format checks
.venvs/core/bin/mypy src tests
.venvs/core/bin/ruff check src tests
.venvs/core/bin/ruff format --check src tests
```
