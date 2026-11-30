# Engineering Limitations & Licensing Disclosures

## 1. Ultralytics YOLOv8 (`AGPL-3.0`) Licensing Implications

- The `yolov8n_320` model definition and export dependency (`ultralytics`) are governed by the **GNU Affero General Public License v3.0 (`AGPL-3.0`)**, which is a strong copyleft license.
- **Copyleft & network-service obligations**: Distributing binaries, weights, or derivative models produced with Ultralytics YOLOv8—or interacting with users over a network using an AGPL-3.0-covered work—may trigger source-code disclosure requirements for the combined work unless you hold a separate commercial license from Ultralytics.
- **Strict repository separation**: Committed files in this repository store only declarative YAML configuration (`license: AGPL-3.0`, `committed_to_repo: false`) and framework-free runtime/postprocess code. YOLOv8 weights (`.pt`, `.onnx`, `.tflite`) and datasets are **never committed to git** and are fetched/stored solely in gitignored local directories (`packages/core/cache/weights/`, `data/local/`, or `/var/lib/edgeforge/datasets/`).

## 2. Static MCU Profiling Estimates (`static_analysis_only`)

- `edgeforge profile` performs **static FlatBuffers analysis only** (`analysis_mode: "static_analysis_only"`, `tflm_ops_list` catalog checks) without TensorFlow or physical microcontroller hardware.
- Reported Flash size and segregated tensor arena values (`lower_bound` and `planned_estimate`) are strictly **`"estimate"`-labeled bounds** (`scratch_and_interpreter_captured: false`). Kernel scratch buffers, CMSIS-NN workspace alignment, and TFLM interpreter overhead are not measured on hardware.
- Constrained Cortex-M targets (e.g., `cortex_m4_64k`, `cortex_m33_256k`, `cortex_m7_512k`, `at32f435zmt7`) record explicit `DOES_NOT_FIT` verdicts when model Flash or SRAM budgets are exceeded.

## 3. CPU-Only Evaluation, Dataset Subsets & INT8 Detection Accuracy

- All TFLite runtime evaluations execute strictly on **host CPU** (`execution_device: "cpu"`); no GPU acceleration is claimed or used.
- Curated evaluations (including the seeded `500`-image `COCO val2017` `mAP@50` detection benchmark and Imagenette/ImageNetV2 subsets) are **subsets rather than full benchmark splits** and are explicitly labeled (`is_subset: true`, `subset_label`) across CLI, JSON, and Markdown outputs.
- Even with a split quantization-safe detection head (`[1, 4, N]` normalized boxes and `[1, 80, N]` class scores), `int8_full` YOLOv8n accuracy can still degrade substantially compared to FP32. EdgeForge Studio preserves measured `int8_full` metrics and per-output collapse diagnostics honestly and recommends `fp16` when appropriate, without introducing Quantization-Aware Training (QAT).
