# Internal Interface Contract: Subprocess Quantization Worker Protocol

**Feature**: `002-quantize-zoo-variants` | **Date**: 2026-11-22 | **Governing Principle**: `edgeforge_core` Constitution Principles II, IV & VIII

## 1. Invocation Rules

The orchestrator inside the `core` environment invokes the isolated `tf-convert` quantization worker strictly via explicit argument lists (`shell=False`), extending `edgeforge_core.stages.runner`:

```python
[
    str(tf_convert_venv_python),
    "-m",
    "edgeforge_core.workers.tf_quantize_worker",
    "--request",
    str(request_json_path),
]
```

- `shell=True` and shell string formatting are strictly prohibited.
- Worker stage names mapped to `tf-convert` environment (`EDGEFORGE_TF_CONVERT_PYTHON` / `.venvs/tf-convert/bin/python`):
  - `"quantize_fp16"`
  - `"quantize_int8_dynamic"`
  - `"quantize_int8_full"`
  - `"quantize_int8_full_floatio"`
- The worker executes one single quantization mode per invocation, isolating crashes and converter errors completely from sibling modes.
- Framework logs (`tensorflow`, `onnx2tf`, `absl`) are redirected to `log_file_path` via `redirect_framework_io(log_path)`; `stdout` carries strictly JSON-lines events.

---

## 2. Request File Schema (`<stage>.request.json`)

```json
{
  "schema_version": "1.0.0",
  "stage": "quantize_int8_full",
  "mode": "int8_full",
  "model_id": "mobilenetv2_035_96",
  "run_id": "run_20261122T160000Z_ab12cd",
  "seed": 42,
  "entrypoint": "edgeforge_core.zoo.entrypoints:mobilenetv2_035_96",
  "input_shape_nhwc": [1, 96, 96, 3],
  "io_type": "int8",
  "leak_policy": "flag",
  "input_onnx_path": "/abs/path/to/artifacts/mobilenetv2_035_96/<run_id>/convert/mobilenetv2_035_96.onnx",
  "fp32_tflite_path": "/abs/path/to/artifacts/mobilenetv2_035_96/<run_id>/convert/mobilenetv2_035_96_fp32.tflite",
  "calibration_samples_npy_path": "/abs/path/to/scratch/calibration_samples_nhwc.npy",
  "sanity_samples_npy_path": "/abs/path/to/scratch/sanity_samples_nhwc.npy",
  "output_artifact_path": "/abs/path/to/scratch/mobilenetv2_035_96_int8_full.tflite.tmp",
  "fp32_outputs_npy_path": "/abs/path/to/scratch/fp32_sanity_outputs.npy.tmp",
  "variant_outputs_npy_path": "/abs/path/to/scratch/int8_full_sanity_outputs.npy.tmp",
  "log_file_path": "/abs/path/to/artifacts/mobilenetv2_035_96/<run_id>/quantize_int8_full/stage.log"
}
```

### Mode-Specific Field Rules

- `calibration_samples_npy_path`:
  - `null` for `fp16` and `int8_dynamic`.
  - Required path to `[N, H, W, C]` `float32` `.npy` (`100 <= N <= 300`, preprocessed by `core`) for `int8_full` and `int8_full_floatio`.
- `io_type`:
  - Ignored (always `float32`) for `fp16`, `int8_dynamic`, and `int8_full_floatio`.
  - Applied as `inference_input_type` and `inference_output_type` for `int8_full` (`"int8"`, `"uint8"`, or `"float32"`).
- `fp32_outputs_npy_path` & `variant_outputs_npy_path`:
  - `null` for `mode == "fp16"` (sanity correlation gate applies to INT8 variants per `FR-010`, so `fp16` skips CPU sanity inference and emits `correlation_sanity: null`).
  - For INT8 modes (`int8_dynamic`, `int8_full`, `int8_full_floatio`), worker evaluates `fp32_tflite_path` (if `fp32_outputs_npy_path` is not already cached in the run scratch dir) and evaluates the produced quantized `.tflite` on CPU across `sanity_samples_npy_path`, dequantizing integer outputs via `(q - zero_point) * scale` into `float32` `.npy`.
  - `core` performs all FlatBuffer structural/parameter/float-op checks (`tflite_flatbuffer.py`) for every mode and Pearson correlation gating (`quantize_math.py`) for INT8 modes after the worker exits `0`.

---

## 3. Standard Output JSON-Lines Protocol (`stdout`)

Reuses `WorkerJsonLineEvent` (`event` in `"log" | "progress" | "result" | "error"`):

1. **Progress Event**:
   ```json
   {"event":"progress","stage":"quantize_int8_full","timestamp_utc":"2026-11-22T16:00:02Z","payload":{"message":"Running TFLiteConverter full-integer PTQ with 200 calibration samples"}}
   ```
2. **Success Result Event** (emitted right before exit code `0`):
   ```json
   {
     "event": "result",
     "stage": "quantize_int8_full",
     "timestamp_utc": "2026-11-22T16:00:18Z",
     "payload": {
       "tool_versions": {"python": "3.11.10", "tensorflow": "2.18.0", "onnx2tf": "1.26.3", "onnxruntime": "1.19.2"},
       "output_artifact_path": "/abs/path/to/scratch/mobilenetv2_035_96_int8_full.tflite.tmp",
       "fp32_outputs_npy_path": "/abs/path/to/scratch/fp32_sanity_outputs.npy.tmp",
       "variant_outputs_npy_path": "/abs/path/to/scratch/int8_full_sanity_outputs.npy.tmp"
     }
   }
   ```
3. **Structured Error Event** (emitted right before non-zero exit):
   ```json
   {
     "event": "error",
     "stage": "quantize_int8_full",
     "timestamp_utc": "2026-11-22T16:00:09Z",
     "payload": {
       "op_name_if_known": "CUSTOM_LEAKY_OP",
       "message": "Full-integer quantization failed at operator CUSTOM_LEAKY_OP.",
       "log_excerpt": "...bounded converter excerpt...",
       "remediation": "Replace unsupported operator or set quantization.leak_policy to 'flag' if non-MCU fallback is acceptable."
     }
   }
   ```

---

## 4. Failure Isolation & Post-Worker Verification Boundary

1. If the worker exits non-zero or emits an `"error"` event, `core` deletes all temp files for that mode only, writes `artifacts/<model_id>/<run_id>/<stage>/error.json` and `stage.log`, and never alters or removes artifacts or manifests belonging to sibling modes.
2. If the worker exits `0`, `core` executes two TensorFlow-free gates BEFORE promoting the temp `.tflite` into CAS:
   - **FlatBuffer Verification Gate** (`edgeforge_core.tflite_flatbuffer`): Validates `TFL3` header, I/O dtypes, quantization parameter bounds (`scale > 0`, finite, `zero_point` in dtype range), and float-op leaks (`flag` vs `fail`).
   - **Sanity Correlation Gate** (`edgeforge_core.quantize_math`): Validates finiteness, non-degenerate outputs, and `pearson_r >= correlation_min` on INT8 variants.
3. Only after both gates succeed (or `"flagged"` under `leak_policy="flag"`) does `core` atomically promote `.tflite`, `quantization_check.json`, `correlation_sanity.json`, and `manifest.json` into CAS and the run stage directory.
