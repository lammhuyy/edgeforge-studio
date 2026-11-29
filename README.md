# edgeforge-studio

EdgeForge Studio is an end-to-end host-side Edge AI conversion, quantization, evaluation, and static MCU profiling toolchain (`packages/core`), governed by versioned cross-component schemas (`contracts/`) and local dataset preparation scripts (`data/`).

## Standalone CLI Quickstart

From [`packages/core/`](packages/core):

```bash
edgeforge convert <model_id> --run-id <run_id>
edgeforge quantize <model_id> --run-id <run_id> --modes fp16,int8_full
edgeforge evaluate <model_id> --run <run_id>
edgeforge profile <model_id> --run <run_id>
```

For curated model setup, offline virtual environments, and COCO 2017 / ImageNet dataset staging instructions (never committed to git), see [`data/README.md`](data/README.md) and [`packages/core/specs/007-yolov8n-detection-pipeline/quickstart.md`](packages/core/specs/007-yolov8n-detection-pipeline/quickstart.md).

## Licensing Notice (Ultralytics YOLOv8 — AGPL-3.0)

- **Ultralytics YOLOv8 (`yolov8n_320`, `ultralytics`) is licensed under `AGPL-3.0`.**
- Committed manifests (e.g., [`packages/core/zoo/models/yolov8n_320.yaml`](packages/core/zoo/models/yolov8n_320.yaml)) declare `license: AGPL-3.0` and `committed_to_repo: false`.
- **Model weights (`.pt`, `.onnx`, `.tflite`) and datasets are never committed to git** and MUST remain in gitignored local paths (`packages/core/cache/weights/`, `data/local/`, or `/var/lib/edgeforge/datasets/`).
- See [`LIMITATIONS.md`](LIMITATIONS.md) for full `AGPL-3.0` licensing implications, static MCU profiling caveats, and subset evaluation disclosures.
