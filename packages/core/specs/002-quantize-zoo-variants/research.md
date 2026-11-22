# Research & Technical Decisions: Quantize Converted Zoo Model into TFLite Variants

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## 1. Subprocess Quantization Execution in `tf-convert` Environment

- **Decision**: Execute quantization inside the existing isolated `tf-convert` virtual environment (`packages/core/.venvs/tf-convert`, TensorFlow `2.18.0`, `onnx2tf 1.26.3`, pinned in `toolchain.lock`) via a dedicated subprocess worker module `edgeforge_core.workers.tf_quantize_worker`, invoked by `edgeforge_core.stages.runner` using `subprocess.run(..., shell=False)` and communicating strictly through request/artifact files and JSON-lines on `stdout`.
- **Rationale**:
  - Satisfies `edgeforge_core` Constitution Principle II (no `tensorflow` or `onnx2tf` imports in the `core` orchestrator) and Principle IX (`shell=False` argument lists only).
  - Reuses the exact `StageWorkerRunner`, deterministic environment variable set (`PYTHONHASHSEED`, `TF_DETERMINISTIC_OPS=1`, single-threaded BLAS/TF), log redirection (`redirect_framework_io`), and structured JSON-lines protocol already proven in `001-convert-zoo-fp32`.
  - Because `tf.lite.TFLiteConverter` cannot re-quantize an existing `.tflite` binary directly, the worker converts the validated `<model_id>.onnx` artifact produced by the `convert` stage into a temporary TensorFlow SavedModel (via `onnx2tf.convert(..., output_signaturedefs=True)`), then invokes `tf.lite.TFLiteConverter.from_saved_model(...)` with mode-specific configuration:
    - **`fp16`**: `optimizations = [Optimize.DEFAULT]`, `target_spec.supported_types = [tf.float16]`.
    - **`int8_dynamic`**: `optimizations = [Optimize.DEFAULT]` (INT8 weights, FP32 activations).
    - **`int8_full`**: `optimizations = [Optimize.DEFAULT]`, `representative_dataset` yielding preprocessed calibration samples from the `core`-prepared `.npy` batch, `target_spec.supported_ops = [OpsSet.TFLITE_BUILTINS_INT8]`, `inference_input_type` and `inference_output_type` mapped from `manifest.quantization.io_type` (`int8`, `uint8`, or `float32`), per-channel weights enabled (TFLite default).
    - **`int8_full_floatio`**: Same full-integer internal PTQ as `int8_full`, with `inference_input_type = tf.float32` and `inference_output_type = tf.float32` as a convenience variant for Raspberry Pi execution.
- **Alternatives Considered**:
  - *Re-running `onnx2tf` directly with its `-oiqt` CLI flags for all modes*: Rejected because `onnx2tf`'s built-in quantization flags couple SavedModel generation to limited converter presets, making `int8_full_floatio`, exact manifest `io_type` (`int8`/`uint8`/`float32`), and controlled `representative_dataset` error diagnostics harder to enforce uniformly. Converting ONNX → SavedModel via `onnx2tf` and driving `TFLiteConverter` explicitly gives deterministic control over every mode.
  - *Importing TensorFlow inside `core`*: Rejected — violates `edgeforge_core` Constitution Principles II and IV.

---

## 2. Direct `.tflite` FlatBuffer Parsing & Quantization Leak Detection in `core` (Zero TensorFlow)

- **Decision**: Implement a self-contained, strictly typed, pure-Python `struct`-based TFLite FlatBuffer reader in `edgeforge_core/tflite_inspector.py` covering TFLite `schema_v3.fbs` (`Model`, `OperatorCode`, `SubGraph`, `Tensor`, `QuantizationParameters`, `Operator`, `Buffer`) with zero external dependencies and zero TensorFlow/LiteRT imports.
- **Rationale**:
  - Satisfies Requirement FR-007 and `edgeforge_core` Constitution Principle IV ("parse `.tflite` FlatBuffers binaries directly and MUST NEVER import TensorFlow").
  - Requires zero additional third-party packages in `core` (works cleanly offline in the existing `core` venv, passes `mypy --strict`, and will be directly reused by Feature 004's static MCU profiler).
  - Parses exact binary structures:
    - Validates `TFL3` file identifier at bytes `4..8` and bounds-checks every table/vector offset so corrupted files fail cleanly with structured errors.
    - Resolves `OperatorCode` names via `builtin_code` (falling back to `deprecated_builtin_code` when `builtin_code == 0` and `deprecated_builtin_code < 127`) mapped against the TFLite `BuiltinOperator` enum table, or `custom_code` for custom ops (`CUSTOM`).
    - Inspects every `SubGraph` input/output tensor's `TensorType` (`FLOAT32`, `FLOAT16`, `INT8`, `UINT8`, etc.) and `QuantizationParameters` (`scale`, `zero_point`, `quantized_dimension`), verifying:
      - Expected output dtype matches the mode and manifest `io_type`.
      - Quantized I/O tensors carry non-empty `scale` (every element strictly `> 0` and finite) and `zero_point` (every element within `[-128, 127]` for `int8` or `[0, 255]` for `uint8`).
      - Per-channel weight quantization on conv/depthwise-conv filter tensors (`len(scale) > 1` when output channels `> 1`).
    - Detects **quantization leaks (float operators)** deterministically:
      - An operator is classified as a float op if any of its active (`index >= 0`) input or output tensors has a floating-point `TensorType` (`FLOAT32`, `FLOAT16`, `FLOAT64`, `BFLOAT16`).
      - For `int8_full` with integer `io_type` (`int8`/`uint8`), **every** float operator (including stray `QUANTIZE`/`DEQUANTIZE`) is reported as a quantization leak.
      - For `int8_full_floatio` (or `int8_full` with manifest `io_type == "float32"`), boundary `QUANTIZE` ops consuming subgraph inputs and boundary `DEQUANTIZE` ops producing subgraph outputs are expected I/O adapters; any *internal* operator touching a floating-point tensor is flagged as a leak.
- **Alternatives Considered**:
  - *Adding the `flatbuffers` Python package + generated `tflite` bindings*: Rejected as unnecessary bloat for `core` (`flatbuffers` is not in `core` dependencies and generated bindings are untyped and fail `mypy --strict`). A focused ~250-line typed binary reader is faster, fully `mypy --strict`, and 100% auditable.
  - *Using `tf.lite.Interpreter` or `ai_edge_litert` inside `core`*: Rejected — explicitly prohibited by the user requirement and `edgeforge_core` Constitution Principle IV.

---

## 3. Calibration Dataset Loading, Disjointness Verification & Single-Source Preprocessing

- **Decision**: Add `edgeforge_core/calibration.py` inside `core` to resolve `datasets.calibration` and `datasets.evaluation`, verify strict disjointness before any quantization stage runs, deterministically select `count` samples (default `200`, valid range `[100, 300]`) using `seed`, preprocess every sample strictly through `edgeforge_core.preprocess.preprocess_image_array`, and serialize the resulting `[N, H, W, C]` `float32` calibration batch to a temporary `.npy` file passed to the `tf-convert` worker.
- **Rationale**:
  - Keeping calibration loading and preprocessing in `core` guarantees **one authoritative preprocessing path** (`edgeforge_core.preprocess`, verified against `contracts/golden-vectors/`) and ensures the `tf-convert` worker receives already-preprocessed `float32` NHWC tensors without duplicating resize/normalization logic.
  - **Disjointness Verification (FR-003)**: Before launching any quantization subprocess, `verify_calibration_eval_disjointness` inspects both declared splits and rejects the run immediately if:
    1. Manifest `path` and `split` coincide (already caught by `DatasetsSpec`).
    2. Either resolved dataset directory is missing/unreadable or contains fewer readable samples than required (never silently skipping disjointness checks).
    3. Any resolved canonical filesystem path appears in both sets (catches symlinks or nested directories).
    4. Any canonical `sample_id` (normalized relative POSIX path within the split root) appears in both sets.
    5. Any raw file `content_sha256` appears in both sets (catches identical samples duplicated under different filenames or folders).
  - **Supported Sample File Formats**:
    - `.npy` (uint8 HWC arrays) and binary `.ppm`/`.pgm` parsed natively via NumPy/stdlib — zero extra dependencies for fast offline CI synthetic fixtures.
    - `.jpg`/`.jpeg`/`.png`/`.bmp`/`.webp` decoded via `Pillow` (lazy import with actionable remediation if absent; real ImageNet/Imagenette2 calibration uses standard JPEGs).
  - **Input-Hash Resumability**: The canonical SHA-256 digest of the selected calibration sample manifest (`[(sample_id, content_sha256), ...]`) AND the serialized preprocessed calibration `.npy` digest are folded into `stage_input_hash` for `quantize_int8_full` and `quantize_int8_full_floatio`. Modifying a single pixel of a calibration image or changing `preprocess` / `seed` / `count` invalidates cached stages automatically.
- **Alternatives Considered**:
  - *Checking disjointness only by manifest path/split strings*: Rejected — misses copied files with identical content hashes or overlapping sample IDs across distinct directories (FR-003).
  - *Doing image decoding and preprocessing inside `tf_quantize_worker.py`*: Rejected — risks duplicating preprocessing logic outside `edgeforge_core.preprocess` (violating Component Constitution Principle III).

---

## 4. INT8 vs. FP32 Output Correlation Sanity Check

- **Decision**: Compute output correlation (Pearson correlation coefficient across flattened outputs on `16` deterministic seeded samples generated via `generate_parity_samples_nhwc`, with cosine similarity fallback if one output vector is near-constant) inside `tf_quantize_worker.py` (which already runs CPU `tf.lite.Interpreter` in the isolated `tf-convert` venv) and validate the result against `manifest.quantization.sanity_correlation_min` (default `0.90`) inside `core`, labeling the result explicitly as `"quantization_sanity_check_not_accuracy_claim"`.
- **Rationale**:
  - Keeps `core` 100% free of TensorFlow/TFLite interpreter imports while still verifying that quantized outputs track FP32 outputs on real `.tflite` binaries (and on fixture models in CI).
  - For quantized integer-I/O models (`int8` or `uint8`), input quantization inside the worker uses the exact affine formula `round(x / scale) + zero_point` clamped to `[qmin, qmax]`, implemented via a shared helper in `edgeforge_core/quantize_math.py` verified directly against `contracts/golden-vectors/fixtures/valid/quantize-vector--*.json`.
  - Any `NaN`/`Inf` output fails the mode immediately. Correlation below the configured threshold fails the mode with a structured diagnostic reporting observed correlation, threshold, and remediation.
  - Explicitly tagging the metric as a sanity check (never an accuracy metric) upholds Root Constitution Principle II (Honesty & Claim Discipline).
- **Alternatives Considered**:
  - *Evaluating correlation in `core` using `ai_edge_litert`*: Rejected — violates Component Constitution Principle IV (no TFLite interpreter in `core` environment).
  - *Using `max_abs_diff` instead of correlation*: Rejected — INT8 quantization naturally introduces larger absolute logit deltas while preserving rank/linear correlation; correlation (`>= 0.90` default) is the right scale-invariant sanity guard as required by the spec.

---

## 5. Fast CI Tiny CNN Fixture & Test Strategy vs. Real MobileNetV2

- **Decision**: Support two clean execution tiers in `tf_quantize_worker.py` and the test suite:
  1. **Fast CI Tier (default `pytest`, `<30s`, offline)**: Uses the existing `tiny_cnn_nhwc_test` fixture paired with a synthetic disjoint calibration (`>=100` compact `.npy` images in `tmp_path`) and evaluation (`>=16` distinct `.npy` images in `tmp_path`) set. When running in fixture mode (input `.onnx` carries `ONNX\x01\x00` fixture magic), the worker emits **genuine, valid `TFL3` FlatBuffer `.tflite` binaries** built via a deterministic pure-Python FlatBuffer writer (`edgeforge_core/workers/_fixture_tflite_builder.py`) so `tflite_inspector.py` parses real FlatBuffer binary structures (including real `QuantizationParameters`, `TensorType`, `OperatorCode`, and realistic compressed weight buffers for `fp16`, `int8_dynamic`, `int8_full`, `int8_full_floatio`, plus a `leaky_int8_cnn_test` entrypoint that intentionally injects a `FLOAT32` `SOFTMAX` / `MUL` leak operator!). In addition, a dedicated fast integration test exercises real `tf.lite.TFLiteConverter` on a tiny Keras CNN when `packages/core/.venvs/tf-convert` is available (auto-skipped only if `tf-convert` venv is absent).
  2. **Heavy Real-Model Tier (`@pytest.mark.slow` / `@pytest.mark.gpu`)**: Runs full `edgeforge convert` + `edgeforge quantize mobilenetv2_035_96 --modes fp16,int8_dynamic,int8_full,int8_full_floatio` end-to-end inside the real `torch-export` and `tf-convert` venvs, verifying real `onnx2tf` + `TFLiteConverter` outputs against `tflite_inspector.py` and `contracts/`.
- **Rationale**:
  - Satisfies Root Constitution Principle VII (fast deterministic default CI; slow/GPU tests explicitly marked) and guarantees `edgeforge_core.tflite_inspector` is NEVER bypassed by mock JSON wrappers — every `.tflite` inspected in unit, contract, and integration tests is a real `TFL3` FlatBuffer binary!
- **Alternatives Considered**:
  - *JSON-wrapped fake `.tflite` files in CI*: Rejected — would fail to test real FlatBuffer binary parsing, quantization parameter offsets, and float-op detection in `core`.
  - *Running full MobileNetV2 on every default CI push*: Rejected — slow and requires external pretrained weights/dataset; explicitly deferred to `@pytest.mark.slow` / `@pytest.mark.gpu`.

---

## 6. Cross-Component Contract Strategy (`1.1.0 -> 1.2.0` Additive Updates)

- **Decision**: Prior to writing `packages/core` implementation code, land a single dedicated additive `1.2.0` commit in `../../contracts/` at the repository root (Root Constitution Principle I), updating:
  - `contracts/run-record` (`1.1.0 -> 1.2.0`): add per-mode stage names (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) and optional `variants` array (carrying `variant`, `tflite_path_rel`, `model_sha256`, `file_size_bytes`, `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `io_type`, `quantization_checks`) to `manifest.schema.json`; add `"int8_full_floatio"` to `evaluation.schema.json` and `profile.schema.json` variant enums.
  - `contracts/core-facade` (`1.1.0 -> 1.2.0`): add `"int8_full_floatio"` and optional `compression_ratio`, `mcu_deployable`, `mcu_deployable_reason`, `cache_hit`, `float_ops_detected`, `sanity_correlation` to `cli-quantize.schema.json` `variants[]`, plus optional `manifest` on `data`; add per-mode stage names (`quantize_fp16`, `quantize_int8_dynamic`, `quantize_int8_full`, `quantize_int8_full_floatio`) to `structured-error.schema.json`.
  - `contracts/zoo-manifest` (`1.1.0 -> 1.2.0`): add optional `"int8_full_floatio"` to `quantization.default_modes` enum, optional `quantization.leak_policy` (`"fail" | "flag"`, default `"fail"`), and optional `quantization.sanity_correlation_min` (number in `[-1, 1]`, default `0.9`) to `model-manifest.schema.json`.
- **Rationale**:
  - Every addition is strictly optional or an additive enum value; 100% of existing `1.0.0` and `1.1.0` fixtures continue to validate unchanged.
  - Keeps `run-record`, `core-facade`, and `zoo-manifest` schemas strict (`additionalProperties: false`) while carrying all per-variant quantization fields required by the spec.
- **Alternatives Considered**:
  - *Stuffing `mcu_deployable`, `mcu_deployable_reason`, and `compression_ratio` only inside untyped `manifest.parameters`*: Rejected — loses schema-enforced contract guarantees for downstream `api` and `web` consumers and contradicts the prompt's explicit guidance to make an additive `run-record` change at repo root if per-variant fields are missing.
