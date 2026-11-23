# Internal Worker Protocols: Evaluation Stage

**Feature**: `003-evaluate-classification-variants` | **Date**: 2026-11-22 | **Scope**: Private to `edgeforge_core`

> **Boundary Rule (Core Constitution Principles II, IV & X)**: These protocols are strictly private to `edgeforge_core` and MUST NOT be imported or depended on by `edgeforge_api`, `web`, or `edgeforge_edge`.

---

## 1. Source-Framework FP32 Subprocess Worker (`torch_eval_worker`)

Runs inside the isolated `torch-export` environment via `edgeforge_core.stages.runner.run_torch_eval_worker` (`subprocess.run(..., shell=False)`), communicating exclusively via files and JSON-lines on `stdout`.

### 1.1 Command Invocation

```text
<torch-export-python> -m edgeforge_core.workers.torch_eval_worker --request <request.json>
```

### 1.2 Request Schema (`TorchEvalWorkerRequest`)

```json
{
  "schema_version": "1.0.0",
  "stage": "evaluate_source_fp32",
  "model_id": "mobilenetv2_035_96",
  "run_id": "run_20261122T210000Z_abc123",
  "seed": 42,
  "entrypoint": "edgeforge_core.zoo.entrypoints:mobilenetv2_035_96",
  "weights_path": "/abs/path/to/weights.pth",
  "input_shape_nhwc": [1, 96, 96, 3],
  "layout_source": "NCHW",
  "num_classes": 10,
  "samples_npy_path": "/abs/path/.tmp_evaluate/eval_samples_nhwc.npy",
  "output_logits_npy_path": "/abs/path/.tmp_evaluate/source_fp32_logits.npy",
  "batch_size": 32,
  "log_file_path": "/abs/path/evaluate/stage.log"
}
```

### 1.3 Worker Execution Rules

1. Redirects all framework stdout/stderr chatter to `log_file_path` so `stdout` carries strictly JSON-lines (`WorkerJsonLineEvent`).
2. Seeds Python, NumPy, and PyTorch RNGs deterministically (`seed_worker_rngs(req.seed, torch_mod=torch)`); enables deterministic CuDNN/CuBLAS settings when CUDA is selected.
3. Selects execution device:
   - `"cuda"` when `torch.cuda.is_available()` (unless `EDGEFORGE_FORCE_SOURCE_CPU=1` is set in tests).
   - `"cpu"` otherwise.
4. Loads preprocessed NHWC `float32` tensor `[N, H, W, C]` from `samples_npy_path`, transposes to NCHW if `layout_source == "NCHW"`, runs batched inference under `torch.no_grad()` in `model.eval()` mode, and atomically writes `float32` logits `[N, num_classes]` to `output_logits_npy_path`.
5. Emits `result` JSON-line event:

```json
{
  "event": "result",
  "stage": "evaluate_source_fp32",
  "timestamp_utc": "2026-11-22T21:15:00.000000Z",
  "payload": {
    "source_execution_device": "cuda",
    "eval_wall_time_sec": 0.4123,
    "num_samples": 500,
    "output_logits_npy_path": "/abs/path/.tmp_evaluate/source_fp32_logits.npy",
    "tool_versions": {
      "python": "3.11.10",
      "torch": "2.4.1",
      "torchvision": "0.19.1"
    }
  }
}
```

6. On any exception, emits an `error` JSON-line event with actionable `message`, bounded `log_excerpt`, and `remediation` (never a raw Python traceback on `stdout`) and exits non-zero.
7. **Error Stage Mapping**: Inside `stages/runner.py`, `run_torch_eval_worker` maps internal worker stage `"evaluate_source_fp32"` to public `StructuredError.stage = "evaluate"` so all emitted failure envelopes validate strictly against `contracts/core-facade/schemas/structured-error.schema.json`.

---

## 2. CPU Process-Pool TFLite Worker (`litert_eval_worker`)

Runs inside the `core` environment via `concurrent.futures.ProcessPoolExecutor` using `multiprocessing.get_context("spawn")`, so `ai_edge_litert` is NEVER imported in the parent orchestrator or FlatBuffer static profiler process.

### 2.1 Pool Initialization (`init_litert_worker`)

- Executed once per spawned worker process for a given variant `.tflite`:
  1. Forces CPU-only single-threaded environment inside the worker (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).
  2. Imports `ai_edge_litert.interpreter.Interpreter` lazily (never at module top-level).
  3. Instantiates `Interpreter(model_path=str(tflite_path), num_threads=1)` and calls `allocate_tensors()`.
  4. Caches input/output tensor indices, dtypes, and affine quantization parameters (`scale`, `zero_point`) in process-local state.
  5. **Synthetic CI fixture path**: ONLY when an explicit fixture context is passed (for `tiny_cnn_nhwc_test` artifacts produced without `tf-convert`), evaluates deterministic fixture logits matching the variant mode; real `.tflite` models ALWAYS execute through `ai_edge_litert.interpreter.Interpreter` and fail cleanly with a structured error if `ai-edge-litert` is missing or the binary cannot be invoked.

### 2.2 Chunk Evaluation (`eval_litert_chunk`)

- **Input**: `(start_idx: int, samples_chunk_nhwc: NDArray[np.float32])` — deterministic contiguous slice `[M, H, W, C]` of preprocessed `float32` samples.
- **Per-Sample Execution**:
  - If input tensor dtype is `int8` or `uint8` (with `scale > 0`): quantizes input using `edgeforge_core.quantize_math` affine quantization (`clip(rint(x / scale + zp), qmin, qmax)`), verified against `golden-vectors`.
  - Invokes `interpreter.invoke()` strictly on CPU.
  - If output tensor dtype is `int8` or `uint8` (with `scale > 0`): dequantizes output to `float32` via `(raw.astype(float32) - zp) * scale`.
- **Output**: `(start_idx: int, logits_chunk: NDArray[np.float32])` of shape `[M, num_classes]`.

### 2.3 Orchestrator Aggregation & Progress (`stages/evaluate.py`)

- Submits chunks covering `0..N-1` to `ProcessPoolExecutor`.
- Consumes futures via `concurrent.futures.as_completed(futures)`:
  - Places `logits_chunk` into `all_logits[start_idx : start_idx + M]` (order-independent assembly -> bit-identical result regardless of completion order or worker count).
  - Updates `completed_samples += M` and writes concise progress to `sys.stderr` when interactive/non-JSON mode is active.
- Measures per-variant wall-clock time (`eval_wall_time_sec`) via `time.monotonic()`.
- Never labels or describes TFLite execution as GPU-accelerated.
