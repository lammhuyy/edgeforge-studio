# Phase 0 Research: Convert Zoo Model to Validated FP32 TFLite

**Feature**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Spec**: [spec.md](spec.md)

## Decision 1: Three-Environment Subprocess Stage Topology & `toolchain.lock`

- **Decision**: Split execution across three isolated Python 3.11 virtual environments pinned in `packages/core/toolchain.lock`:
  1. `core`: `python 3.11`, `typer`, `pydantic>=2.0`, `PyYAML`, `numpy`, `jsonschema[format-nongpl]`, `referencing` (plus `pytest`, `mypy`, `ruff` in dev dependencies). Never imports `torch`, `torchvision`, `tensorflow`, `onnx2tf`, or any web framework (`fastapi`, `starlette`, `uvicorn`).
  2. `torch-export`: `python 3.11`, `torch`, `torchvision`, `onnx`, `onnxruntime`, `numpy`. Executes the `source_to_onnx` subprocess worker (exports PyTorch models to ONNX at `export.opset`, validates structure with `onnx.checker.check_model` and `onnx.shape_inference.infer_shapes`, and runs 16-sample Source vs. ONNX Runtime parity).
  3. `tf-convert`: `python 3.11`, `tensorflow`, `onnx2tf`, `onnx`, `onnxruntime`, `numpy`. Executes the `onnx_to_tflite_fp32` subprocess worker (converts ONNX `NCHW` to canonical `NHWC` FP32 `.tflite` via `onnx2tf` / `TFLiteConverter`, and runs 16-sample ONNX Runtime vs. TFLite FP32 CPU interpreter parity).
- **Rationale**: Enforces `edgeforge_core` Constitution Principle II by preventing PyTorch, TensorFlow, and `onnx2tf` dependency conflicts inside the core CLI environment. Keeping TFLite CPU interpreter parity (`ING-3`) inside the `tf-convert` worker also preserves Principle IV (the `core` environment and future static profiler never import TensorFlow). Recording exact pinned versions for all three environments in `toolchain.lock` feeds directly into provenance manifests (`ARC-8`) and cache-key invalidation (`CLI-2`).
- **Alternatives considered**:
  - *Single unified Python environment*: Rejected because TensorFlow, `onnx2tf`, PyTorch, and `onnxruntime` frequently impose incompatible transitive version pins (e.g., `numpy`, `protobuf`, `ml_dtypes`) and violate component Constitution Principle II.
  - *In-process worker plugins*: Rejected because crashing native C++ extensions (`onnx2tf` / `libtensorflow`) would crash the CLI before writing structured failure diagnostics or cleaning up temp files.

---

## Decision 2: Subprocess IPC Protocol & Actionable Failure Diagnostics (`ING-6`)

- **Decision**: Orchestrate stage workers from `core` via `subprocess.run([venv_python, "-m", worker_module, "--request", request_json_path], shell=False, capture_output=True, text=True)` using explicit argument lists (`shell=False`). Workers exchange binary inputs/outputs via filesystem paths inside a stage temp workspace, emit structured JSON-lines (`log`, `progress`, `result`, `error`) on `stdout`, and capture raw framework noise into a stage log file (`stage.log`). On worker failure, non-zero exit, or malformed output, `core` extracts a bounded converter log excerpt (up to 40 lines / 4 KB), runs pattern matchers across ONNX export / `onnx2tf` / TFLite converter diagnostics to populate `op_name_if_known` (or explicit `null`), and returns a `StructuredError` conforming to `../../contracts/core-facade/schemas/structured-error.schema.json`.
- **Rationale**: Satisfies `edgeforge_core` Constitution Principles II and VIII, Root Principle IX (`shell=False`), and `ING-6`. Even if environments are merged later, preserving the subprocess boundary keeps failure handling, logging, and timeouts uniform.
- **Alternatives considered**:
  - *Passing raw stderr directly to CLI*: Rejected because framework stack traces exceed hundreds of lines and violate `ING-6` and component Constitution Principle VIII.
  - *IPC over local HTTP/sockets*: Rejected to avoid port binding, network overhead, and web-stack leakage in `core` (component Constitution Principle I).

---

## Decision 3: Cross-Component Contract Alignment & Prerequisite Additive `1.1.0` Commit

- **Decision**: Explicitly bind the feature to four contracts in `../../contracts/`:
  - **Consumed**:
    1. `zoo-manifest` (`../../contracts/zoo-manifest/schemas/model-manifest.schema.json`): Validates YAML manifests into Pydantic v2 `ZooModelManifest` before running any stage (`ZOO-4`). Supports `framework` in `["pytorch", "keras", "onnx"]` (`ZOO-1`). For `mobilenetv2_035_96`, `source.entrypoint` uses a parameterized factory identifier (`"edgeforge_core.zoo.entrypoints:mobilenetv2_035_96"`) encoding `width_mult=0.35` and `96x96` input without breaking `additionalProperties: false` on `source`.
    2. `golden-vectors` (`../../contracts/golden-vectors/schemas/preprocess-vector.schema.json` and `fixtures/valid/preprocess-vector--*.json`): The single NumPy preprocessing module (`edgeforge_core.preprocess`) implements `resize_mode` (`bilinear`, `letterbox`, `nearest`, `none`), `keep_aspect`, `color_order` (`RGB`, `BGR`, `GRAY`, `NONE`), `scale`, `mean`, and `std`, outputting canonical `NHWC` `float32` tensors verified directly against `golden-vectors` (`ZOO-5`).
  - **Produced**:
    1. `run-record` (`../../contracts/run-record/schemas/manifest.schema.json`): Writes immutable stage `manifest.json` records under `artifacts/<model_id>/<run_id>/<stage>/` (`ARC-8`).
    2. `core-facade` (`../../contracts/core-facade/schemas/cli-convert.schema.json`, `structured-error.schema.json`, and `edgeforge_core.facade.run_stage`): Exposes headless Python facade and CLI `--json` output envelopes plus structured errors (`CLI-2`, `ING-6`).
  - **Prerequisite Additive `contracts/` Commit (`1.1.0`)**: Inspecting the v1.0.0 schemas revealed two strict schema constraints (`additionalProperties: false` on `model-manifest.schema.json`, and `stage` enums limited to `"convert"` without `"source_to_onnx"` / `"onnx_to_tflite_fp32"` in `manifest.schema.json` and `structured-error.schema.json`). Per Root Constitution Principle I, `core` (owner of all three contracts) will land one backward-compatible minor (`1.1.0`) `contracts/` commit prior to implementation:
    - `zoo-manifest` v1.1.0: add optional `export.parity_atol` (`number > 0`, default `1e-4`) so manifests can configure the numerical parity threshold (`ING-2`, `ING-3`) while keeping all v1.0.0 fixtures 100% valid.
    - `run-record` v1.1.0 & `core-facade` v1.1.0: add `"source_to_onnx"` and `"onnx_to_tflite_fp32"` as additive enum values in `stage`, allowing both individual sub-stage manifests (`artifacts/<model_id>/<run_id>/source_to_onnx/manifest.json`, `artifacts/<model_id>/<run_id>/onnx_to_tflite_fp32/manifest.json`) and aggregate `convert/manifest.json` (plus sub-stage-specific `StructuredError.stage`) to validate cleanly.
- **Rationale**: Keeps `packages/core` and `contracts/` in strict lockstep without loosening `additionalProperties: false` or bypassing Root Constitution Principle I.
- **Alternatives considered**:
  - *Burying `parity_atol` outside the YAML manifest or overloading `parameters` only*: Rejected because `ING-2`/`ING-3` explicitly require a manifest-configurable parity threshold and `ARC-8`/`ING-6` require distinct stage manifests and failing-stage identification.

---

## Decision 4: Single Manifest-Driven Preprocessing & Layout Transposition (`ZOO-5`, `ING-2`, `ING-3`)

- **Decision**: Build one pure-NumPy preprocessing engine (`edgeforge_core.preprocess`) accepting canonical `NHWC` `uint8` images and a `PreprocessSpec` derived from the validated YAML manifest (`input.shape` + `preprocess`). For 16-sample conversion parity, deterministic seeded images (`uint8` `HWC`) are generated from `seed` (default `42`), transformed exclusively through `edgeforge_core.preprocess` into canonical `NHWC` `float32` tensors, and saved as `parity_samples.npy`. When `input.layout_source == "NCHW"`, workers explicitly transpose the preprocessed `NHWC` tensor to `NCHW` right before PyTorch / ONNX Runtime evaluation and keep `NHWC` for TFLite FP32 evaluation; output comparisons transpose back to a canonical layout when channel axes differ, verify `np.isfinite` on every element, and compute `max_abs_diff` and `mean_abs_diff` against `export.parity_atol`.
- **Rationale**: Guarantees that calibration (future feature), evaluation, golden-vector verification, and conversion parity share the exact same resize, color-order, and affine scaling math (`ZOO-5`) and prevents false parity errors caused by `NCHW` vs. `NHWC` channel ordering (`ING-3`).
- **Alternatives considered**:
  - *Separate preprocessing helpers inside `torch-export` and `tf-convert` workers*: Rejected because duplicating resize/normalization math invites subtle numerical drift and violates component Constitution Principle III.

---

## Decision 5: Content-Addressed Atomic Store, Input-Hash Resumability & Determinism (`NFR-5`, `CLI-2`, `ARC-9`)

- **Decision**:
  - Store immutable blobs under `artifacts/.cas/sha256/<ab>/<sha256>` and per-run outputs under `artifacts/<model_id>/<run_id>/<stage>/`.
  - Perform every write through a temporary file created on the target filesystem (`NamedTemporaryFile(dir=target_dir, delete=False)`), `flush()` + `os.fsync()`, and atomic `os.replace()` into final location. On failure, remove temp files, persist `error.json` + `stage.log` in the run stage directory (never in the CAS blob store), and never leave half-written outputs.
  - Key resumability per sub-stage (`source_to_onnx`, `onnx_to_tflite_fp32`) by a canonical SHA-256 `stage_input_hash` computed over `{stage, model_id, input_digests, manifest_subset, pinned_tool_versions, seed}`. When a valid cache index entry exists and all referenced CAS blobs verify by SHA-256, skip the subprocess worker unless `--force` is passed.
  - Record `rerun_comparison` on `manifest.json`: compare the latest run's output artifact SHA-256 hashes against the most recent prior completed run for the same `model_id` (or `null` if none exists), explicitly recording `output_hashes_matched` and `mismatched_files` (`ARC-9`).
- **Rationale**: Satisfies `edgeforge_core` Constitution Principles VII and IX, `NFR-5`, `CLI-2`, and `ARC-9` without relying on fragile timestamp checks.
- **Alternatives considered**:
  - *Timestamp-based make-style caching*: Rejected because file `mtime` values do not detect seed changes, manifest threshold edits, or `toolchain.lock` bumps.

---

## Decision 6: Fast CI Tiny-CNN Fixture & `@pytest.mark.gpu` Real MobileNetV2 Parity

- **Decision**:
  - Default CI tests (`pytest -m "not gpu and not slow"`) execute against a lightweight, purpose-built PyTorch CNN fixture (`tiny_cnn_rgb_16`) synthesized deterministically in `tmp_path` during test execution (zero binary weights committed to git, per Root Constitution Principle VI) plus broken-model fixtures (e.g., an unsupported operator triggering `source_to_onnx` / `onnx_to_tflite_fp32` failure and a strict-threshold parity failure fixture).
  - Full conversion and 16-sample parity verification of the curated `mobilenetv2_035_96` zoo manifest (`zoo/models/mobilenetv2_035_96.yaml`) are marked `@pytest.mark.gpu` (and `@pytest.mark.slow`) so default CI completes in seconds while on-demand / nightly runs validate the real MobileNetV2 model end-to-end.
- **Rationale**: Directly honors Root Constitution Principle VII (fast deterministic default CI excluding marked `slow`/`gpu` tests) and the user's explicit testing strategy.
- **Alternatives considered**:
  - *Running full MobileNetV2 conversion on every PR push*: Rejected because downloading/loading real MobileNetV2 weights and running full `onnx2tf` conversion on every unit test run slows default CI and couples offline unit suites to large external weight downloads.
