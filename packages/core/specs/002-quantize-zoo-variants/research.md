# Phase 0 Research: Quantize Converted Zoo Model into Precision Variants

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## Decision 1: Subprocess Quantization Worker in `tf-convert` & Direct FlatBuffer Inspection in `core`

- **Decision**: Execute TFLite quantization (`fp16`, `int8_dynamic`, `int8_full`, and optional `int8_full_floatio`) and CPU sanity-check inference strictly inside the isolated `tf-convert` subprocess environment via a dedicated worker module (`edgeforge_core.workers.tf_quantize_worker`) invoked with `shell=False` and JSON-lines `stdout` IPC—reusing the exact runner protocol established in `001-convert-zoo-fp32`. Perform all `.tflite` structural verification, I/O dtype checks, quantization parameter checks (`scale > 0`, finite scale, zero-point in dtype range), and float-operator ("quantization leak") detection directly inside the lightweight `core` environment by parsing the `.tflite` FlatBuffer binary (`edgeforge_core.tflite_flatbuffer`) with zero TensorFlow or TFLite interpreter imports.
- **Rationale**: Enforces `edgeforge_core` Constitution Principles II (Subprocess-Isolated Heavy Framework Stages) and IV (Direct FlatBuffers Static Profiling — No TensorFlow Import). Running the TFLite CPU interpreter for the INT8-vs-FP32 sanity correlation inside `tf-convert` keeps `core` completely free of `tensorflow` / `ai_edge_litert`, while building the direct `.tflite` FlatBuffer parser in `core` now establishes the reusable foundation for the upcoming static MCU profiler stage.
- **Alternatives considered**:
  - *Installing `tflite-runtime` or `ai-edge-litert` in `core`*: Rejected because it violates Component Constitution Principle IV and introduces native C++ wheel fragility into `core`.
  - *Delegating float-op detection to `tf-convert`*: Rejected because the specification and Constitution Principle IV explicitly mandate that float-operator detection MUST NOT require TensorFlow in the `core` environment.

---

## Decision 2: Pure-Python Standard-Library TFLite v3 FlatBuffer Parser (`edgeforge_core.tflite_flatbuffer`)

- **Decision**: Implement a strictly typed (`mypy --strict`) pure-Python TFLite v3 FlatBuffer binary reader using Python's standard-library `struct` module—requiring zero additional external dependencies in `core` (`toolchain.lock` stays minimal). The reader validates the `TFL3` file identifier at bytes `4..8`, walks FlatBuffer root/vtable offsets to decode `Model`, `OperatorCode` (handling both `deprecated_builtin_code < 127`, extended `builtin_code` `int32`, and `CUSTOM` `custom_code`), `SubGraph`, `Tensor` (shape, `TensorType`, buffer index, name, `QuantizationParameters` with `scale[]`, `zero_point[]`, `quantized_dimension`), `Operator` (opcode index, input/output tensor indices), and `Buffer` lengths. Also provide a minimal FlatBuffer v3 binary writer utility for deterministic unit-test fixtures so the parser always exercises real binary FlatBuffers (never JSON shortcuts).
- **Rationale**: FlatBuffer binary layout is fixed, simple, and self-describing via vtables; a compact ~300-line typed reader has zero dependency risk, runs in sub-millisecond time in `core`, supports per-channel weight quantization parameter inspection, and scales directly to the future static MCU profiler (live tensor sets, Flash/buffer sizes, operator execution order).
- **Alternatives considered**:
  - *Adding `flatbuffers` Python runtime + generated `tflite` bindings to `core`*: Considered, but generated `flatc` Python stubs are untyped (requiring extensive `mypy --strict` ignores) and still duplicate `schema.fbs` boilerplate. A focused, strictly typed `struct`-based reader matches `edgeforge_core`'s strict typing standard (`Constitution Principle IX`) with zero extra dependencies.

---

## Decision 3: TFLiteConverter Strategy & Quantization-Leak Semantics (`flag` vs `fail`)

- **Decision**: Convert the validated `.onnx` artifact from the prior `convert` run to a temporary TensorFlow `SavedModel` inside `tf_quantize_worker` (via `onnx2tf.convert(..., non_verbose=True)`), then run `tf.lite.TFLiteConverter.from_saved_model(...)` with mode-specific settings:
  1. `fp16`: `optimizations = [Optimize.DEFAULT]`, `target_spec.supported_types = [tf.float16]`. Always flagged `mcu_deployable = False` (`"FP16 weights dequantized to float at runtime; contains float ops"`).
  2. `int8_dynamic`: `optimizations = [Optimize.DEFAULT]` (no `representative_dataset`). Always flagged `mcu_deployable = False` (`"hybrid dynamic-range quantization with float activations requires float kernels"`).
  3. `int8_full`: `optimizations = [Optimize.DEFAULT]`, `representative_dataset` yielding preprocessed calibration tensors (batch size 1, canonical `NHWC` `float32`), per-channel weights enabled (TFLite default), `inference_input_type` and `inference_output_type` mapped from `manifest.quantization.io_type` (`int8` -> `tf.int8`, `uint8` -> `tf.uint8`, `float32` -> `tf.float32`).
     - When `manifest.quantization.leak_policy == "flag"` (default): `target_spec.supported_ops = [OpsSet.TFLITE_BUILTINS_INT8, OpsSet.TFLITE_BUILTINS]` so ops lacking INT8 kernels fall back to float instead of aborting blindly; `core`'s FlatBuffer inspector then identifies every float operator by name and marks `mcu_deployable = False` with `"contains float ops: <sorted_op_names>"`.
     - When `manifest.quantization.leak_policy == "fail"`: `core`'s FlatBuffer inspector rejects any detected float operator (and any converter-raised unsupported-INT8-op failure is likewise caught), failing `quantize_int8_full` with a `StructuredError` naming the offending operator(s) and leaving zero partial artifacts while keeping sibling modes undamaged.
     - When zero float operators exist AND `io_type` is integer (`int8` or `uint8`), `mcu_deployable = True` with `"all ops INT8"` (or `"all ops INT8 (uint8 I/O)"` when `io_type == "uint8"`).
     - When zero internal float operators exist AND `io_type == "float32"`, `mcu_deployable = False` with `"partial MCU suitability: integer internals with float32 I/O"`.
  4. `int8_full_floatio` (optional): Same full-integer internal PTQ as `int8_full`, forcing `inference_input_type = tf.float32` and `inference_output_type = tf.float32`. Boundary `QUANTIZE` (subgraph float input -> int8) and `DEQUANTIZE` (int8 -> subgraph float output) adapters are permitted; any OTHER operator touching a float tensor is flagged as an internal float-op leak. `mcu_deployable` is `False` with reason `"partial MCU suitability: integer internals with float32 I/O"` (or citing leaked internal float ops if present).
- **Rationale**: Matches every requirement in `spec.md` (`FR-001`, `FR-006`, `FR-008`, `FR-009`), guarantees per-channel INT8 weights, and cleanly exercises both `flag` and `fail` leak policies on real and deliberately leaky models.
- **Alternatives considered**:
  - *Using `onnx2tf` built-in quantization CLI flags directly (`-oiqt`)*: Rejected because `onnx2tf`'s built-in quantization flags offer less deterministic control over `io_type`, `int8_full_floatio`, per-mode isolation, and explicit `representative_dataset` generators from our single manifest-driven preprocessing `.npy` tensor.

---

## Decision 4: Calibration Dataset Loading, Disjointness Verification & Single-Path Preprocessing

- **Decision**: Implement `edgeforge_core.calibration` inside `core` to resolve `manifest.datasets.calibration` and `manifest.datasets.evaluation` BEFORE launching any quantization subprocess:
  1. **Bounds Enforcement (`FR-003`)**: Effective calibration count defaults to `manifest.datasets.calibration.count` (default `200` when unspecified or overridden via `--calibration-count`) and MUST lie in `[100, 300]` inclusive; out-of-range counts fail fast with `StructuredError(stage="quantize")`.
  2. **Supported Sample Formats**: Support directory trees of `.npy` (`uint8` HWC arrays — zero extra deps, ideal for deterministic CI synthetic calibration sets) and standard image files (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.ppm`), using `Pillow` (`PIL.Image`) added as a lightweight imaging dependency in `core` (`pyproject.toml` + `toolchain.lock`), plus optional `samples.json` index files declaring explicit `sample_id`s.
  3. **Strict Disjointness Verification (`FR-004`)**: Enumerate all samples in both calibration and evaluation splits deterministically (sorted by relative POSIX path). Verify zero intersection across:
     - **Content SHA-256 hash** of raw sample bytes (catches identical duplicate files across different directories, splits, or filenames).
     - **Resolved canonical file path** (catches overlapping directory trees or symlinks).
     - **Canonical sample ID** (explicit `sample_id` from `samples.json` when present, or shared relative sample ID when explicitly indexed).
     Any overlap fails fast before any quantization mode starts, reporting overlap count and up to 5 colliding sample IDs / content-hash prefixes in `StructuredError(stage="quantize")`.
  4. **Deterministic Sampling & Single Preprocessing Path (`FR-005`)**: Sample `count` calibration items deterministically from the sorted pool using `np.random.default_rng(calibration_seed)` without replacement, preprocess every sample exclusively through `edgeforge_core.preprocess.preprocess_image_array(...)` parameterized by `manifest.preprocess` and `manifest.input.shape`, save the stacked `[count, H, W, C]` `float32` tensor to scratch `.npy`, and compute a canonical `calibration_set_sha256` digest for stage provenance and resumability caching.
- **Rationale**: Eliminates calibration/evaluation data leakage at byte and ID granularity, guarantees zero preprocessing skew (`Core Constitution Principle III`), and avoids silently substituting unlabeled noise when datasets are missing (`Root Constitution Principle II`).
- **Alternatives considered**:
  - *Metadata-only path/split string comparison*: Rejected because it misses copied files, symlinks, and duplicate samples across distinct directories—violating `FR-004`.

---

## Decision 5: INT8-vs-FP32 Sanity Correlation & `golden-vectors` Affine Quantization Verification

- **Decision**:
  1. Implement `edgeforge_core.quantize_math` containing `quantize_affine_int8(...)` (supporting `round_half_to_even` and `round_half_away_from_zero` with saturation to `[-128, 127]`), `dequantize_affine(...)`, and `compute_output_correlation(...)` (Pearson correlation over flattened dequantized outputs vs. FP32 baseline outputs across a fixed 16-sample deterministic preprocessed batch).
  2. Bind `quantize_affine_int8` directly to `../../contracts/golden-vectors/schemas/quantize-vector.schema.json` and `fixtures/valid/quantize-vector--*.json` via contract tests in `tests/contract/test_golden_vectors_contract.py`.
  3. Inside `tf_quantize_worker`, run CPU inference on both `fp32_tflite` and the newly quantized variant across the 16-sample batch, saving dequantized outputs to temp `.npy` files; `core` validates finiteness, non-zero variance, and `pearson_r >= correlation_min` (default `0.90`, configurable via manifest/CLI), persisting `correlation_report.json` with explicit `disclaimer: "sanity_check_only_not_accuracy_claim"`.
- **Rationale**: Satisfies `FR-005`, `FR-010`, and Root Constitution Principle II (explicit honesty label separating sanity checks from accuracy evaluation) while keeping `core` TensorFlow-free and directly validating `golden-vectors` quantization math.
- **Alternatives considered**:
  - *Computing correlation only inside `tf_quantize_worker`*: Rejected because keeping the threshold gate, finiteness/zero-variance validation, and report generation in `core` makes the sanity math independently unit-testable without TensorFlow.

---

## Decision 6: Cross-Component Contract Audit & Prerequisite Additive `1.2.0` Repo-Root Commit

- **Decision**: Explicitly bind `002-quantize-zoo-variants` to four contracts in `../../contracts/`:
  - **Consumed**:
    1. `zoo-manifest` (`../../contracts/zoo-manifest/schemas/model-manifest.schema.json`): Reads `quantization.default_modes`, `quantization.io_type`, `datasets.calibration`, `datasets.evaluation`, `preprocess`, `input`, and optional `1.2.0` quantization settings (`leak_policy`, `correlation_min`, `int8_full_floatio`).
    2. `golden-vectors` (`../../contracts/golden-vectors/`): Consumes both `preprocess-vector.schema.json` (single preprocessing path) and `quantize-vector.schema.json` (affine INT8 quantization parity).
  - **Produced & Changed (Strictly Additive `1.1.0 -> 1.2.0` Commit at Repo Root First)**:
    1. `run-record` (`../../contracts/run-record/schemas/manifest.schema.json`):
       - Add `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, `"quantize_int8_full_floatio"` to `properties.stage.enum` (for per-mode stage manifests alongside aggregate `"quantize"`).
       - Add optional `variants` array of typed variant records carrying `variant`, `tflite_path_rel`, `model_sha256`, `file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, and optional `io_type` / `float_ops_detected` / `correlation_sanity` so per-variant deployability and compression ratio are first-class schema-validated fields in `run-record` (matching `evaluation.schema.json`'s naming conventions while keeping all `1.0.0`/`1.1.0` manifests 100% valid).
    2. `core-facade` (`../../contracts/core-facade/schemas/cli-quantize.schema.json` and `structured-error.schema.json`):
       - Add `"int8_full_floatio"` to `cli-quantize.schema.json` `variants[].variant.enum`, and add optional per-variant fields (`compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `float_ops_detected`, `correlation_sanity`) plus optional `manifest` (`$ref: manifest.schema.json`) on `data`.
       - Add `"quantize_fp16"`, `"quantize_int8_dynamic"`, `"quantize_int8_full"`, `"quantize_int8_full_floatio"` to `structured-error.schema.json` `properties.stage.enum`.
    3. `zoo-manifest` (`../../contracts/zoo-manifest/schemas/model-manifest.schema.json`):
       - Add `"int8_full_floatio"` to `quantization.default_modes.items.enum`, optional `quantization.leak_policy` (`enum: ["flag", "fail"]`, default `"flag"`), and optional `quantization.correlation_min` (`number` in `[-1, 1]`, default `0.90`).
- **Rationale**: Strictly complies with Root Constitution Principle I (**Contract-First Interfaces**) and Core Constitution Principle X. Because existing `manifest.schema.json`, `cli-quantize.schema.json`, and `model-manifest.schema.json` all enforce `additionalProperties: false`, landing these additive optional `1.2.0` fields in one dedicated repo-root `contracts/` commit first guarantees zero schema drift and 100% backward compatibility with `1.0.0` and `1.1.0` fixtures (`make contracts-check` passing before implementation begins).
- **Alternatives considered**:
  - *Stuffing `mcu_deployable`, `mcu_deployable_reason`, and `compression_ratio` exclusively into untyped `parameters` and omitting them from `cli-quantize`*: Rejected because the spec requires `cli-quantize --json` and `run-record` to expose verified per-variant deployability verdicts and compression ratios in a contract-validated way.

---

## Decision 7: Fast CI Tiny-CNN Quantization Fixture & `@pytest.mark.gpu` / `@pytest.mark.slow` MobileNetV2 Suite

- **Decision**:
  - **Default fast CI (`pytest -m "not gpu and not slow"`)**: Synthesizes the tiny CNN fixture (`tiny_cnn_nhwc_test`) plus a disjoint synthetic calibration set (100 deterministic `16x16x3` uint8 `.npy` images, ~76 KB) and evaluation set (20 disjoint images) inside `tmp_path`. Also provides a deterministic leaky-model test case (retaining a float op during `int8_full`) and overlapping-dataset fixtures. Executes unit tests (FlatBuffer parser, calibration disjointness, affine quantization & correlation math), contract tests (`golden-vectors`, `zoo-manifest`, `run-record`, `core-facade`), and end-to-end integration tests (all modes, failure isolation, resumability, `--force`) in `<30s` with zero binary weights or datasets committed to git.
  - **Real MobileNetV2 quantization (`@pytest.mark.gpu` and `@pytest.mark.slow`)**: Runs real `mobilenetv2_035_96` conversion followed by `edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full,int8_full_floatio` using a 200-image disjoint calibration set in the real `tf-convert` venv (`tensorflow 2.18.0`, `onnx2tf 1.26.3`), verifying zero float ops in `int8_full`, valid quantization params, compression ratios, correlation above threshold, and full contract compliance.
- **Rationale**: Honors Root Constitution Principles VI and VII and the user's explicit CI/test-marker design.
- **Alternatives considered**:
  - *Running full MobileNetV2 quantization on every CI push*: Rejected due to runtime cost and heavy model/calibration footprint in fast PR CI.
