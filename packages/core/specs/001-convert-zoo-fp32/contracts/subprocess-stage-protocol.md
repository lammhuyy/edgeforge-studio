# Internal Interface Contract: Subprocess Stage Worker Protocol

**Feature**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Governing Principle**: `edgeforge_core` Constitution Principles II & VIII

## 1. Invocation Rules

The orchestrator inside the `core` environment invokes stage workers exclusively via explicit argument lists (`shell=False`):

```python
[
    str(venv_python_path),
    "-m",
    worker_module,  # "edgeforge_core.workers.torch_export_worker" | "edgeforge_core.workers.tf_convert_worker"
    "--request",
    str(request_json_path),
]
```

- `shell=True` and shell string formatting are strictly prohibited.
- Workers receive no ambient state outside `--request <path>` and controlled environment variables (`PYTHONUNBUFFERED=1`, deterministic thread/seed flags).
- Workers read inputs from disk paths specified in `request.json` and write artifacts exclusively to temporary paths inside the run's scratch/staging directory.

---

## 2. Request File Schema (`request.json`)

```json
{
  "schema_version": "1.0.0",
  "stage": "source_to_onnx",
  "model_id": "mobilenetv2_035_96",
  "run_id": "run_20261121T001500Z_ab12cd",
  "seed": 42,
  "entrypoint": "edgeforge_core.zoo.entrypoints:mobilenetv2_035_96",
  "weights_path": "/abs/path/to/weights.pth",
  "input_shape_nhwc": [1, 96, 96, 3],
  "input_dtype": "float32",
  "layout_source": "NCHW",
  "opset": 17,
  "parity_atol": 0.0001,
  "parity_samples_npy_path": "/abs/path/to/tmp/parity_samples_nhwc.npy",
  "input_artifact_path": null,
  "reference_outputs_npy_path": "/abs/path/to/tmp/reference_outputs.npy",
  "output_artifact_path": "/abs/path/to/tmp/model.onnx.tmp",
  "parity_report_path": "/abs/path/to/tmp/parity_report.json.tmp",
  "log_file_path": "/abs/path/to/tmp/stage.log"
}
```

- For `stage == "onnx_to_tflite_fp32"`:
  - `input_artifact_path` points to the validated `.onnx` file.
  - `reference_outputs_npy_path` holds the ONNX Runtime outputs (or worker re-evaluates ONNX Runtime on `parity_samples_npy_path` after verifying input `.onnx` SHA-256).
  - `output_artifact_path` is the temp `.tflite` destination path.

---

## 3. Standard Output JSON-Lines Protocol (`stdout`)

Workers emit one valid JSON object per line on `stdout`. Unstructured print output to `stdout` is forbidden; verbose framework logs are redirected to `log_file_path`.

### Event Shapes

1. **Progress / Log Event**:
   ```json
   {"event": "progress", "stage": "source_to_onnx", "timestamp_utc": "2026-11-21T00:15:01Z", "message": "Running onnx.checker and shape inference"}
   ```
2. **Success Result Event** (emitted once right before exit code `0`):
   ```json
   {
     "event": "result",
     "stage": "source_to_onnx",
     "timestamp_utc": "2026-11-21T00:15:04Z",
     "tool_versions": {"torch": "2.4.1", "onnx": "1.17.0", "onnxruntime": "1.19.2"},
     "output_artifact_path": "/abs/path/to/tmp/model.onnx.tmp",
     "parity_report_path": "/abs/path/to/tmp/parity_report.json.tmp"
   }
   ```
3. **Structured Error Event** (emitted before non-zero exit when failure is caught cleanly):
   ```json
   {
     "event": "error",
     "stage": "onnx_to_tflite_fp32",
     "timestamp_utc": "2026-11-21T00:15:08Z",
     "op_name_if_known": "CUSTOM_UNSUPPORTED_OP",
     "message": "Failed converting ONNX node to TFLite FP32.",
     "log_excerpt": "...bounded converter log...",
     "remediation": "Replace unsupported operator or verify target opset compatibility."
   }
   ```

---

## 4. Failure Extraction & Orchestrator Fallback Rules

If a worker exits non-zero (crash, OOM, native segfault, uncaught exception) without emitting an `"error"` JSON-line event, the orchestrator in `core`:

1. Tails up to the last 40 lines / 4 KB of `log_file_path` (falling back to captured `stderr`).
2. Scans the converter output for known operator error patterns (e.g., `Unsupported operator: <op>`, `ONNX export failed on operator <op>`, `onnx2tf` node `op_type`, TFLite `CUSTOM` op names) to populate `op_name_if_known` (or `null` if unknown).
3. Cleans up any `.tmp` artifact files, writes `error.json` and full `stage.log` to `artifacts/<model_id>/<run_id>/<stage>/`, and returns a valid `StructuredError` without exposing raw Python tracebacks to the CLI or `core-facade` caller.
