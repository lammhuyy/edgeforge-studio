# Phase 0 Research: Evaluate Classification Precision Variants

**Feature**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

## Research Decisions

### 1. Lightweight CPU TFLite Runtime (`ai-edge-litert`) vs. Full TensorFlow in `core`

- **Decision**: Add `ai-edge-litert` (Google's official successor to `tflite-runtime`, pinned in `toolchain.lock` for the `core` environment) and isolate all interpreter imports strictly inside `edgeforge_core/workers/litert_eval_worker.py`, executed exclusively inside `spawn`-started `concurrent.futures.ProcessPoolExecutor` worker processes.
- **Rationale**:
  - Eliminates any dependency on full `tensorflow` (~600 MB+ wheel, native library conflicts) inside the lightweight `core` environment.
  - Preserves Core Constitution Principle IV (**Direct FlatBuffers Static Profiling — No TensorFlow Import**) and existing AST boundary tests (`tests/unit/test_import_boundaries.py`), because neither the main `edgeforge_core` orchestrator (`cli.py`, `facade.py`, `stages/evaluate.py`, `eval_metrics.py`, `eval_dataset.py`) nor `tflite_flatbuffer.py` / future static profiler modules ever import `ai_edge_litert`, `tflite_runtime`, or `tensorflow`.
  - Using `multiprocessing.get_context("spawn")` guarantees that `ai_edge_litert` is loaded only inside dedicated CPU worker processes and completely avoids POSIX `fork()` deadlocks with C++/XNNPACK background threads.
- **Alternatives Considered**:
  - *Running TFLite evaluation inside `tf-convert` via `tf.lite.Interpreter`*: Rejected because it couples evaluation to the heavyweight `tensorflow==2.18.0` conversion venv and contradicts the user's explicit technical architecture (`ProcessPoolExecutor` over `ai-edge-litert` in `core`).
  - *Importing `ai_edge_litert` directly in `stages/evaluate.py`*: Rejected because it would load native TFLite/XNNPACK runtimes into the main orchestrator process and weaken the clean AST import boundary isolating `workers/`.
  - *Using deprecated `tflite-runtime`*: Rejected because `tflite-runtime` has stopped publishing Python 3.11+ wheels on PyPI and has been superseded by `ai-edge-litert`.

### 2. Multi-Core Process Pool Determinism & CPU-Only Enforcement

- **Decision**: Parallelize TFLite variant inference across CPU cores using `concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=init_litert_worker, initargs=(...))`. Each worker pins single-threaded execution (`num_threads=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`) and never requests a GPU delegate.
- **Rationale**:
  - Single-threaded execution per worker process prevents CPU oversubscription across `N` workers and eliminates multi-threaded floating-point reduction non-determinism inside XNNPACK kernels.
  - Samples are partitioned into fixed-order indexed chunks `(start_idx, sample_records_chunk)`. As futures finish via `concurrent.futures.as_completed`, logits are placed into a pre-allocated `[N, num_classes]` `float32` buffer at exact indices `start_idx : start_idx + len(chunk)`.
  - Top-1 and Top-5 ranking uses `np.argsort(-logits, axis=1, kind="stable")`, guaranteeing deterministic tie-breaking by lowest class index regardless of worker count (`--workers 1` vs `--workers 4`) or completion order.
  - Default worker count is `min(os.cpu_count() or 1, 8, max(1, num_samples // 8))` (bounded to avoid excessive process spawn overhead on tiny synthetic fixtures while utilizing host cores on 500-image validation splits), overridable via `--workers`.
- **Alternatives Considered**:
  - *`ThreadPoolExecutor`*: Rejected because Python GIL limits image decoding/preprocessing concurrency and TFLite `Interpreter` instances are not thread-safe when shared.
  - *Unindexed streaming accuracy accumulation*: Rejected because floating-point rounding or tie-order assumptions are harder to audit; index-ordered logit reassembly makes worker-count invariance mathematically trivial to prove and test.

### 3. Source-Framework FP32 Baseline Subprocess Stage (`torch-export`)

- **Decision**: Execute the source-framework FP32 baseline (`PyTorch`) as an isolated `shell=False` subprocess stage (`edgeforge_core.workers.torch_eval_worker`) inside the pinned `torch-export` venv using the existing `stages/runner.py` file + JSON-lines `stdout` protocol.
- **Rationale**:
  - Strictly enforces Core Constitution Principle II (**Subprocess-Isolated Heavy Framework Stages**): `torch` and `torchvision` are never imported in `core`.
  - Automatically selects `cuda` when `torch.cuda.is_available()` (with `torch.use_deterministic_algorithms(True, warn_only=True)`, `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`) and otherwise runs on `cpu`, returning `source_execution_device` (`"cuda"` | `"cpu"`) and `eval_wall_time_sec` in its structured JSON-line `result` payload.
  - Receives the exact same preprocessed `float32` NHWC tensor file (transposed to NCHW inside the worker when `layout_source == "NCHW"`) produced by the single manifest-driven preprocessing path in `core`, guaranteeing zero preprocessing skew between source FP32 and all TFLite variants.
  - For fast fixture-based CI tests (`tiny_cnn_nhwc_test`) when `torch-export` is not installed on the CI runner, falls back cleanly inside `torch_eval_worker` to `eval_tiny_cnn_nchw` (matching the existing `torch_export_worker.py` pattern), while real `mobilenetv2_035_96` requires the real `torch-export` stack and is marked `@pytest.mark.slow` (and `@pytest.mark.gpu` for GPU runs).
- **Alternatives Considered**:
  - *Evaluating ONNX instead of PyTorch as source baseline*: Rejected because the spec requires measuring conversion loss from the **source framework FP32 model** (PyTorch) to FP32 TFLite, isolating total framework-to-TFLite drift.

### 4. Fixture-Based Fast CI Strategy vs. Real `ai-edge-litert` Execution

- **Decision**: Support two clean, explicit test tiers matching `001-convert-zoo-fp32` and `002-quantize-zoo-variants`:
  1. **Fast CI suite (`pytest -m "not slow and not gpu"`)**:
     - Unit + contract tests validate `eval_metrics.py` (Top-1, Top-5, signed conversion/quantization drop arithmetic, zero-baseline handling, `<5` classes), `eval_dataset.py` (ImageFolder & `samples.json` loading, content-SHA-256 & sample-ID overlap fail-fast, fallback provenance labeling, single preprocessing path), `summary.md` formatting, `run-record` v1.3.0 & `core-facade` v1.3.0 schema validation, and AST import boundaries.
     - Real `ai-edge-litert` CPU `ProcessPoolExecutor` unit/integration tests verify genuine `ai_edge_litert.interpreter.Interpreter` execution across 1 vs. 2+ workers using a valid executable TFLite fixture (e.g., an executable FlatBuffer or tiny converted TFLite fixture), proving CPU-only execution, INT8 affine I/O quantization/dequantization, and cross-worker determinism.
     - End-to-end tiny classification fixture integration tests (`tiny_cnn_nhwc_test` + synthetic disjoint 20-image labeled dataset) run `convert -> quantize -> evaluate`, verifying `evaluation.json` schema compliance, exact drop arithmetic, dataset/fallback labels, overlap fail-fast, atomic outputs, and input-hash cache skip + `--force` recomputation.
  2. **Real Model Slow Suite (`@pytest.mark.slow`, optionally `@pytest.mark.gpu`)**:
     - Runs full `mobilenetv2_035_96` evaluation on Imagenette2 (or local ImageNet-1k subset) using the provisioned `torch-export` venv and `ai-edge-litert` process pool, verifying credible Top-1/Top-5 separation between conversion loss and quantization loss.
- **Rationale**: Keeps default CI fast (`<30s`), offline, and independent of heavyweight `torch`/`tensorflow` wheels while still verifying real `ai-edge-litert` multi-process execution and end-to-end pipeline semantics.
- **Alternatives Considered**:
  - *Skipping real `ai-edge-litert` tests in CI*: Rejected because mocking the runtime everywhere would leave the `ProcessPoolExecutor` + LiteRT integration untested.
  - *Running full MobileNetV2 Imagenette in default CI*: Rejected by Root Constitution Principle VII (slow/GPU tests must be marked and excluded from default CI) and Principle VI (no committed weights or datasets).

### 5. Labeled Classification Dataset Format, Fallback Detection & `data/` Fetch Scripts

- **Decision**: Support two clean, deterministic on-disk dataset formats under `eval_dataset.py` (sharing disjointness and image decoding utilities with `calibration.py`), documented in repo-root `data/README.md` with fetch scripts under `data/scripts/`:
  1. **`samples.json` labeled index**: `[{"sample_id": "...", "path": "rel/path.png", "label": 0 | "class_name"}]` (used by synthetic fixtures and custom curated subsets).
  2. **ImageFolder layout**: `<split>/<class_dir>/<image>` (native layout of Imagenette2, ImageNetV2, and ImageNet-1k `val/`), mapping folder names to class indices via optional `dataset_meta.json` (`class_to_idx` or `wnid_to_idx`), built-in Imagenette2 WordNet ID map (`n01440764` -> `tench`, etc.), integer folder names (`0..999`), or `manifest.output.labels`.
- **Fallback Identification Rule**:
  - Optional `dataset_meta.json` at the dataset root (`{name, is_fallback_dataset, fallback_label, source_url, license, sha256}`) is authoritative when present.
  - Otherwise inferred deterministically from dataset directory name/path:
    - Names matching `imagenet1k` / `imagenet-1k` / `imagenet_1k` (excluding `v2` and `imagenette`) -> `is_fallback_dataset: false`, `fallback_label: null`.
    - Names matching `imagenette` / `imagenette2` -> `is_fallback_dataset: true`, `fallback_label: "Fallback dataset: Imagenette2 validation split (10-class subset of ImageNet)"`.
    - Names matching `imagenetv2` / `imagenet-v2` / `imagenet_v2` -> `is_fallback_dataset: true`, `fallback_label: "Fallback dataset: ImageNetV2 matched-frequency test set"`.
    - Any other/synthetic dataset -> `is_fallback_dataset: true`, `fallback_label: "Fallback dataset: <name> (non-ImageNet-1k / synthetic dataset)"`.
- **Fetch Scripts & Hygiene**:
  - `data/README.md`: Documents dataset acquisition, licensing/terms, expected layouts, manifest paths, and strict no-commit rules.
  - `data/scripts/fetch_imagenette.py`: Downloads & verifies official FastAI `imagenette2-320.tgz` (or `imagenette2-160.tgz`) with SHA-256 verification into a local gitignored directory, writes `dataset_meta.json`, and prints the exact manifest paths.
  - `data/scripts/fetch_imagenetv2.py`: Downloads & verifies ImageNetV2 matched-frequency archive into a local gitignored directory and writes `dataset_meta.json`.
  - `data/scripts/prepare_imagenet1k_subset.py`: Deterministic local helper for users with their own ImageNet-1k validation archive/folder to build disjoint calibration and evaluation subsets with `dataset_meta.json` (zero hardcoded credentials or unauthorized download URLs).
  - Root `.gitignore` updated to explicitly ignore `data/local/`, `data/raw/`, `data/downloads/`, and image/archive dumps under `data/`.
- **Rationale**: Satisfies Root Constitution Principles II (Honesty & Claim Discipline) and VI (Deliberate Licensing & Repository Hygiene) while giving any reviewer a one-command reproducible local dataset setup.

### 6. Progress Feedback & `--json` Output Purity

- **Decision**: Emit structured progress lines to `sys.stderr` during human CLI evaluation (e.g., `[evaluate] int8_full (CPU, 4 workers): 128/500 samples (25.6%)`), and suppress terminal progress output when `--json` is enabled (while still recording per-variant wall-clock times in `evaluation.json` and `manifest.json`).
- **Rationale**: Satisfies Core Constitution Principle IX (never emit unstructured text to `stdout` that could corrupt machine-readable `--json` output) and FR-004 (visible progress during CPU-parallel evaluation).

### 7. Contract-First Additive Delta (`1.2.0 -> 1.3.0`)

- **Decision**: Land ONE dedicated repo-root `contracts/` commit bumping `run-record` and `core-facade` from `1.2.0` to `1.3.0` with strictly additive optional properties (zero changes to any `required` array), plus new valid and invalid contract fixtures verified by `make contracts-check`.
- **Rationale**: Existing `evaluation.schema.json` and `cli-evaluate.schema.json` enforce `"additionalProperties": false`. Adding optional `dataset_provenance.seed`, `dataset_provenance.dataset_sha256`, `conversion_loss.source_execution_device`, `conversion_loss.source_eval_wall_time_sec`, `conversion_loss.source_metrics`, `int8_full_floatio` in `variants[].variant`, and `cli-evaluate.data.summary_path_rel` + `cli-evaluate.data.manifest` gives full reproducibility and parity with `cli-convert`/`cli-quantize` while keeping 100% backward compatibility with all `1.0.0`–`1.2.0` fixtures.
- **Alternatives Considered**:
  - *Dropping `source_execution_device`, `seed`, and `summary_path_rel` from JSON outputs*: Rejected because hiding whether source FP32 ran on GPU vs CPU or omitting the evaluation seed/dataset digest from `evaluation.json` weakens provenance and honesty.
  - *Breaking v2.0.0 schema rewrite*: Rejected by Root Constitution Principle I and user requirement ("only additively and at the root first if a field is missing").
