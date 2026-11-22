# Internal Interface Contract: Quantization Subprocess Worker Protocol

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Governing Principle**: `edgeforge_core` Constitution Principles II, IV & VIII

## 1. Invocation Rules

The `core` orchestrator (`edgeforge_core.stages.quantize`) executes quantization exclusively inside the isolated `tf-convert` environment via `edgeforge_core.stages.runner` using an explicit argument list (`shell=False`):

```python
[
    str(tf_convert_python_path),
    "-m",
    "edgeforge_core.workers.tf_quantize_worker",
    "--request",
    str(request_json_path),
]
```

- `shell=True` and shell string formatting are strictly prohibited.
- `tf-convert` Python executable resolves in order: explicit override -> `EDGEFORGE_TF_CONVERT_PYTHON` -> `.venvs/tf-convert/bin/python` -> `sys.executable` fallback (for fixture-mode unit tests).
- Deterministic worker environment variables (`PYTHONUNBUFFERED=1`, `PYTHONHASHSEED`, `TF_DETERMINISTIC_OPS=1`, single-threaded BLAS/OpenMP/TF flags) are inherited from `runner._build_worker_env(seed)`.
- Verbose TensorFlow / `onnx2tf` output is redirected to `log_file_path` (`stage.log`); `stdout` carries strictly JSON-lines events.

---

## 2. Request File Schema (`QuantizeWorkerRequest`)

```json
{
  "schema_version": "1.0.0",
  "stage": "quantize_int8_full",
  "mode": "int8_full",
  "model_id": "mobilenetv2_035_96",
  "run_id": "run_20261122T150000Z_ab12cd",
  "seed": 42,
  "entrypoint": "edgeforge_core.zoo.entrypoints:mobilenetv2_035_96",
  "input_onnx_path": "/abs/path/to/convert/mobilenetv2_035_96.onnx",
  "fp32_tflite_path": "/abs/path/to/convert/mobilenetv2_035_96_fp32.tflite",
  "input_shape_nhwc": [1, 96, 96, 3],
  "io_type": "int8",
  "calibration_npy_path": "/abs/path/to/.tmp/calibration_nhwc.npy",
  "sanity_samples_npy_path": "/abs/path/to/.tmp/sanity_samples_nhwc.npy",
  "sanity_correlation_min": 0.9,
  "output_artifact_path": "/abs/path/to/.tmp/mobilenetv2_035_96_int8_full.tflite.tmp",
  "sanity_report_path": "/abs/path/to/.tmp/sanity_int8_full.json.tmp",
  "log_file_path": "/abs/path/to/quantize_int8_full/stage.log"
}
```

### Field Rules
- `stage`: `"quantize_fp16" | "quantize_int8_dynamic" | "quantize_int8_full" | "quantize_int8_full_floatio"`.
- `mode`: `"fp16" | "int8_dynamic" | "int8_full" | "int8_full_floatio"`.
- `calibration_npy_path`: Required (non-null) when `mode in {"int8_full", "int8_full_floatio"}`; `null` for `fp16` and `int8_dynamic`. Contains `[N, H, W, C]` `float32` tensors already preprocessed in `core` by `edgeforge_core.preprocess`.
- `sanity_samples_npy_path`: Required `[16, H, W, C]` `float32` batch preprocessed in `core` for CPU-only FP32-vs-quantized correlation sanity check inside `tf-convert`.
- `output_artifact_path` and `sanity_report_path`: Always `.tmp` paths inside the run scratch directory; `core` validates and promotes them atomically to CAS and the final stage directory.

---

## 3. Standard Output JSON-Lines Protocol (`stdout`)

Reuses `WorkerJsonLineEvent` (`event`, `stage`, `timestamp_utc`, `payload`):

1. **Progress Event**:
   ```json
   {"event": "progress", "stage": "quantize_int8_full", "timestamp_utc": "2026-11-22T08:05:01Z", "payload": {"message": "Running full-integer PTQ with 200 calibration samples"}}
   ```
2. **Success Result Event** (emitted right before exit `0`):
   ```json
   {
     "event": "result",
     "stage": "quantize_int8_full",
     "timestamp_utc": "2026-11-22T08:05:19Z",
     "payload": {
       "tool_versions": {"python": "3.11.10", "tensorflow": "2.18.0", "onnx2tf": "1.26.3"},
       "output_artifact_path": "/abs/path/to/.tmp/mobilenetv2_035_96_int8_full.tflite.tmp",
       "sanity_report_path": "/abs/path/to/.tmp/sanity_int8_full.json.tmp"
     }
   }
   ```
3. **Structured Error Event** (emitted right before non-zero exit):
   ```json
   {
     "event": "error",
     "stage": "quantize_int8_full",
     "timestamp_utc": "2026-11-22T08:05:12Z",
     "payload": {
       "op_name_if_known": "SOFTMAX",
       "message": "Full-integer quantization failed converting operator SOFTMAX.",
       "log_excerpt": "...bounded converter log...",
       "remediation": "Check operator INT8 kernel support or configure quantization.leak_policy."
     }
   }
   ```

---

## 4. Boundary Between Worker (`tf-convert`) and Inspector (`core`)

| Responsibility | Execution Environment | Rationale |
|----------------|-----------------------|-----------|
| Disjointness check + calibration preprocessing | `core` (`calibration.py` + `preprocess.py`) | Single manifest-driven preprocessing path (Core Principle III) |
| Model quantization (`onnx2tf` + `TFLiteConverter`) | `tf-convert` (`tf_quantize_worker.py`) | Heavy TF stack isolated in subprocess (Core Principle II) |
| CPU FP32-vs-quantized correlation sanity inference | `tf-convert` (`tf_quantize_worker.py`) | Keeps `tf.lite.Interpreter` out of `core` (Core Principle IV) |
| Direct FlatBuffer parsing, I/O dtype & `scale`/`zero_point` checks, float-op leak detection | `core` (`tflite_inspector.py`) | Zero TensorFlow import in `core` (FR-007, Core Principle IV) |
| Leak policy (`fail`/`flag`), MCU deployability verdict, compression ratio, atomic CAS & `manifest.json` | `core` (`stages/quantize.py`, `store.py`) | Atomic provenance & per-mode isolation (Core Principles VII–IX) |
