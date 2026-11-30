<h1 align="center">EdgeForge Studio</h1>

<p align="center">
  <b>From a trained model to a measured, MCU-ready deployment artifact.</b><br>
  Model conversion · quantization · static MCU profiling · firmware export
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python 3.11+">
</p>

EdgeForge Studio is a host-side toolchain for the part of Edge AI that usually lives in scattered scripts: taking a model through ONNX to TFLite, quantizing it, **measuring what quantization cost in accuracy**, and answering a practical embedded question before touching hardware: *will this model fit on this microcontroller, and why or why not?*

It is built as a Python library and CLI first (`packages/core`); planned API and web interfaces are specified as thin layers over versioned contracts (`contracts/`).

> Independent project built from public documentation. Not affiliated with or endorsed by any MCU vendor.

---

## Highlights

- **Conversion with proof.** PyTorch to ONNX to TFLite, with numerical parity checks at every hop and actionable structured errors (stage, operator, converter log excerpt, remediation) instead of raw tracebacks.
- **Quantization you can trust.** FP32, FP16, INT8 dynamic-range, and INT8 full-integer (including `int8_full_floatio`) post-training quantization, with detection of float operators leaking into INT8 models and per-output tensor collapse checks for split detection heads.
- **Honest accuracy accounting.** Conversion loss and quantization loss are reported separately for image classification (Top-1 / Top-5) and object detection (`mAP@50`), on documented datasets and explicitly labeled subsets/fallback datasets, with deterministic seeds and disjoint calibration/evaluation splits.
- **Static MCU profiling, no TensorFlow required.** The `.tflite` FlatBuffer is parsed directly using vendored TFLite v3 schema bindings. Peak tensor arena is reported as a lower bound plus a greedy-by-size planned estimate, clearly separate from Flash.
- **Data-driven operator compatibility.** Operators are classified against a TFLite Micro / CMSIS-NN support catalog generated from the TFLite Micro source tree, not hand-typed.
- **Firmware-ready export.** `.tflite`, `alignas(16)` C array with flash-placement hooks, `model_metadata.json`, and a minimal `MicroMutableOpResolver` header, verified with byte-for-byte round-trip tests and C++17 compile tests.
- **Reproducible by construction.** Every run records input/output SHA-256 hashes, tool versions, parameters, seed, git commit, and timing in atomic stage manifests.

<!-- OPTIONAL SECTION: highlights-pi
Uncomment these bullets (inside the list above) once the corresponding code is verified:
- **Real ARM measurements.** A Raspberry Pi 5 benchmark runner with thread control, throttle detection (throttled runs are invalidated, not averaged in) and hash-matched import on the host.
- **Live demo.** Camera inference on the Pi with a real-time FPS and latency overlay, streamed over MJPEG.
- **A web Studio.** Run jobs, watch logs, and compare variants side by side in a dashboard.
-->

---

## How it works

```text
  Model zoo (YAML manifests)
          │
          ▼
  PyTorch ──▶ ONNX ──▶ TFLite FP32 ──▶ FP16 / INT8 dynamic / INT8 full
                │            │                      │
          parity check   parity check      accuracy evaluation (CPU)
                                                    │
                                                    ▼
                         static profiler (FlatBuffer, no TensorFlow)
                         Flash · arena estimate · operator compatibility
                                                    │
                                   ┌────────────────┴───────────────┐
                                   ▼                                ▼
                       MCU verdict per target            firmware bundle (.zip)
                       FITS / DOES NOT FIT               C array · metadata · op resolver
```

Heavy frameworks (PyTorch, TensorFlow, `onnx2tf`) run as **isolated subprocess stages** (`torch-export` and `tf-convert` virtual environments), so their dependency trees never collide with `edgeforge_core`. Each stage writes atomically to a content-addressed artifact store and is skipped on re-run when its input hashes are unchanged.

---

## Quickstart

### Requirements

- **OS:** Linux (bash shell required for environment and dataset setup scripts)
- **Python:** 3.11+ (isolated worker environments pin Python `3.11.10` in [`packages/core/toolchain.lock`](packages/core/toolchain.lock))
- **C++ compiler:** `g++` (C++17) for firmware export compile verification tests; optional `arm-none-eabi-gcc` for Cortex-M4 cross-compile tests
- **Optional tools:** `uv` (used automatically by `setup_venvs.sh` when available; falls back to `python3 -m venv` and `pip`)
- **Optional GPU:** A CUDA GPU is optional and used only for PyTorch source-framework evaluation. Conversion, quantization, TFLite evaluation (`ai-edge-litert`), static profiling, and export run on CPU.
- **Storage:** Sufficient local disk space for isolated PyTorch/TensorFlow virtual environments, cached weights, and local datasets (datasets and weights are never committed to git).

### Install

```bash
# 1. Create a Python virtual environment and install contracts tooling + core CLI
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[contracts]"
pip install -e "packages/core[dev]"

# 2. Provision isolated worker venvs (torch-export, tf-convert), datasets, and local weights
make setup-envs
```

To provision only the isolated worker environments without downloading datasets or AGPL-3.0 YOLOv8n weights:

```bash
bash packages/core/scripts/setup_venvs.sh --skip-datasets --skip-weights
```

Dataset preparation details (Imagenette2 fallback dataset, ImageNet-1k subset preparation, ImageNetV2 fallback dataset, and seeded COCO 2017 subsets) are documented in [`data/README.md`](data/README.md).

### Run the pipeline

```bash
edgeforge doctor                                      # check toolchain.lock and isolated worker envs
edgeforge zoo list                                    # list curated models
edgeforge convert  mobilenetv2_035_96 --run-id run1
edgeforge quantize mobilenetv2_035_96 --run-id run1 --modes fp16,int8_dynamic,int8_full
edgeforge evaluate mobilenetv2_035_96 --run run1
edgeforge profile  mobilenetv2_035_96 --run run1 --variant int8_full --target all
edgeforge export   mobilenetv2_035_96 --run run1 --mode int8_full --out bundle.zip
```

`edgeforge profile` also accepts a standalone `.tflite` file directly:

```bash
edgeforge profile path/to/model.tflite --target cortex_m7_512k
```

Every command supports `--json` for machine-readable output conforming to `contracts/core-facade/`.

<!-- OPTIONAL SECTION: quickstart-pipeline
Once a one-command pipeline and report exist, add:

### One command, full report

```bash
edgeforge pipeline <model_id> --all-modes --target <mcu_target>
edgeforge report   <model_id> --format md
```
-->

<!-- OPTIONAL SECTION: quickstart-studio
Once the API and web UI run end to end, add:

### Run the Studio

```bash
docker compose up
```
-->

---

## Results

> Every figure in this section must come from a committed JSON file and the command that produced it.
> Memory figures are **estimates**. MCU verdicts come from **static analysis**; no MCU board was used. TFLite evaluation runs on **CPU** (`ai-edge-litert`).

No measured run result JSON files (`evaluation.json`, `profile.json`) are committed to this repository yet (`packages/core/artifacts/` is gitignored). Run the CLI commands above to generate local reports under `packages/core/artifacts/<model_id>/<run_id>/`.

### Curated models in the zoo

| Model ID | Task | Input shape (NHWC) | Default modes | Configured dataset | Manifest |
|---|---|---|---|---|---|
| `mobilenetv2_035_96` | classification | `[1, 96, 96, 3]` | `fp32`, `fp16`, `int8_dynamic`, `int8_full` | Imagenette2 fallback dataset (`train` n=200 cal, `val` n=500 eval, seed=42) | [`mobilenetv2_035_96.yaml`](packages/core/zoo/models/mobilenetv2_035_96.yaml) |
| `yolov8n_320` | detection (`mAP@50`) | `[1, 320, 320, 3]` | `fp32`, `fp16`, `int8_full` | COCO 2017 subset (`train` n=200 cal, `val` n=500 eval, seed=42) | [`yolov8n_320.yaml`](packages/core/zoo/models/yolov8n_320.yaml) |

**Reading evaluation and profile reports**
- **Conversion loss** (source framework FP32 vs. CPU TFLite FP32) and **quantization loss** (Δ vs. CPU TFLite FP32 in percentage points) are recorded separately in `evaluation.json`.
- **Est. peak arena** is reported as both a `lower_bound` and a `planned_estimate`, and excludes kernel scratch buffers and full interpreter overhead.
- `int8_dynamic` is marked not MCU-deployable (it relies on float kernels). `int8_full` qualifies only if every operator is integer and supported on the target.

### MCU target profiles (static analysis only)

Per-variant static fit verdicts (`FITS`, `FITS WITH MARGIN <15%`, `DOES NOT FIT`, with limiting resource `SRAM` or `Flash`) are generated by `edgeforge profile ... --target all` against the committed target profiles below. No physical MCU board was used, and no committed `profile.json` verdict matrix exists in the repository yet.

| Target | Core | Total Flash (KB) | Total SRAM (KB) | Reserved SRAM | Tight-margin threshold | CMSIS-NN / DSP | Definition |
|---|---|---|---|---|---|---|---|
| `cortex_m4_64k` | Cortex-M4 | 256 | 64 | 25% | 15% | yes / yes | [`cortex_m4_64k.yaml`](packages/core/zoo/mcu_targets/cortex_m4_64k.yaml) |
| `cortex_m33_256k` | Cortex-M33 | 1024 | 256 | 20% | 15% | yes / yes | [`cortex_m33_256k.yaml`](packages/core/zoo/mcu_targets/cortex_m33_256k.yaml) |
| `cortex_m7_512k` | Cortex-M7 | 2048 | 512 | 20% | 15% | yes / yes | [`cortex_m7_512k.yaml`](packages/core/zoo/mcu_targets/cortex_m7_512k.yaml) |
| `at32f435zmt7` | Cortex-M4 | 4032 | 384 | 20% | 15% | yes / yes | [`at32f435zmt7.yaml`](packages/core/zoo/mcu_targets/at32f435zmt7.yaml) |

Public datasheet references (where applicable) are cited directly inside each target YAML file.

<!-- OPTIONAL SECTION: detection-findings
Once YOLOv8n has been run through the pipeline and its result JSON is committed, add a section like the one below with the REAL measured outcome. Write it as an engineering write-up, not a feature claim.

### Case study: quantizing YOLOv8n

Naive full-integer quantization of the standard YOLOv8n export produced zero detections.
The single output tensor concatenates pixel-space box coordinates with 0-1 class scores;
per-tensor INT8 quantization then picks a scale of roughly 2.57 and rounds every class score to zero.
A global cosine-similarity check between FP32 and INT8 outputs still reported ~0.999, because the
box values dominate the norm, so the pipeline validates each output tensor separately and detects
collapsed outputs by counting distinct quantized values.
Outcome: <fixed with a split detection head / partially recovered / FP16 recommended>, with
numbers from <path to committed JSON>.
-->

---

## Firmware export

`edgeforge export` produces a deterministic `.zip` bundle for a TensorFlow Lite Micro project:

| File | Contents |
|---|---|
| `model_<id>_<mode>.tflite` | The quantized `.tflite` FlatBuffer binary |
| `model_data.h` / `model_data.cc` | `alignas(16)` byte array, `_len` constant, include guards, `extern "C"`, and overridable `MODEL_DATA_SECTION` flash-placement macro (GCC / Keil / IAR) |
| `model_metadata.json` | Tensor names, shapes, dtypes, scales, zero-points, preprocessing, labels, operator classifications, static memory estimates, per-target verdicts, and `mcu_ready` flag |
| `model_ops_resolver.h` | `MicroMutableOpResolver<N>` registration (`edgeforge::ModelOpResolver` and `edgeforge::RegisterModelOps`) for exactly the supported operators the model uses |
| `README_integration.md` | Integration notes populated with the model's real symbol name, scale, zero-point, and static arena estimates |

**Verification:**
- Byte-for-byte round-trip check verifying that bytes parsed from `model_data.cc` match the `.tflite` payload exactly (enforced during bundle creation and in `packages/core/tests/unit/test_export_codegen.py`).
- Deterministic ZIP packaging idempotency (`test_export_codegen.py`, `packages/core/tests/integration/test_export_stage.py`).
- Host C++17 compile and runtime harness checks via `g++ -std=c++17 -Wall -Wextra -Werror` covering `model_data.cc`/`.h`, 16-byte alignment, `MODEL_DATA_SECTION` overrides, and `model_ops_resolver.h` against mock TFLM headers (`packages/core/tests/unit/test_export_compile.py`).
- Optional ARM Cortex-M4 cross-compile test via `arm-none-eabi-gcc -mcpu=cortex-m4 -mthumb` (`@pytest.mark.arm_compile` in `test_export_compile.py`).
- Schema validation of `model_metadata.json` against `contracts/model-metadata` (`packages/core/tests/contract/test_model_metadata_contract.py`).

Models containing unsupported operators or non-INT8 variants can still be exported, but `model_metadata.json` and the CLI mark them **NOT MCU-READY** with explicit reasons.

---

## Profiling and operator compatibility

- The profiler reads the `.tflite` FlatBuffer directly using vendored v3 schema bindings ([`SCHEMA_VERSION.md`](packages/core/src/edgeforge_core/_tflite_schema/SCHEMA_VERSION.md)); it never imports TensorFlow or runs the interpreter.
- **Peak arena** is reported as a *lower bound* (largest set of simultaneously live activation tensors) and a *planned estimate* (greedy-by-size planner with 16-byte alignment plus 16 bytes per tensor metadata overhead). Full equations and exclusions are documented in [`docs/ARENA_ESTIMATOR.md`](docs/ARENA_ESTIMATOR.md).
- **Flash** is reported separately (`flash_estimate.folded_into_arena = false`) and never folded into the arena figure.
- Operators are classified as `OPTIMIZED` (CMSIS-NN kernel available), `REFERENCE`, `UNSUPPORTED`, or `UNKNOWN`, with remediation hints. Float operators inside an `int8_full` model are flagged as quantization leaks.
- The support catalog is generated from the TFLite Micro source tree by [`packages/core/scripts/generate_tflm_ops.py`](packages/core/scripts/generate_tflm_ops.py) into [`packages/core/src/edgeforge_core/data/tflm_ops_git-20261119-38a8f0f8.json`](packages/core/src/edgeforge_core/data/tflm_ops_git-20261119-38a8f0f8.json) (version `git-20261119-38a8f0f8`), and every profile report records the catalog version and SHA-256.

**Estimator validation:** Not yet validated against the TFLite Micro allocator. An optional standalone harness exists at [`packages/core/scripts/validate_arena_tflm.py`](packages/core/scripts/validate_arena_tflm.py), and [`docs/ARENA_ESTIMATOR.md`](docs/ARENA_ESTIMATOR.md) records the current status as `tflm_harness_unavailable` until a local TFLite Micro binary or Python runtime is available.

---

<!-- OPTIONAL SECTION: raspberry-pi
Uncomment once the Pi benchmark runner exists and at least one VALID benchmark JSON is committed.

## ARM benchmarking on Raspberry Pi 5

Latency is measured on a Raspberry Pi 5 with a standalone runner that has no dependency on the host library.

- Warm-up iterations discarded; at least 100 measured iterations.
- Only `invoke()` is timed; preprocessing and postprocessing are timed separately.
- CPU governor, thread count and delegate (XNNPACK on/off) are recorded.
- SoC temperature and throttle flags are recorded before and after; **throttled runs are marked INVALID**.
- Reports carry the model's SHA-256 and are matched by hash when imported on the host; mismatches are rejected.

Hardware and software: [TODO(fill): Pi 5 RAM, cooling, OS version, runtime version, date]
Methodology: `docs/BENCHMARK_METHOD.md`. Raw results: [TODO(fill): JSON paths]

### Live camera demo

[TODO(fill): command, GIF, and keep this note:]
The Camera Module 3 NoIR has no IR-cut filter, so colors shift under normal lighting. The demo is for illustration; accuracy figures always come from the validation set, never from the live camera.
-->

<!-- OPTIONAL SECTION: studio
Uncomment once the API and web UI work end to end.

## Studio (API and web UI)

A FastAPI service runs pipeline jobs in a worker process (SQLite-backed queue, restart recovery, cancellation) and a Next.js interface shows run progress and a comparison dashboard. The web client is generated from the published OpenAPI schema and performs no calculations of its own: verdicts, drops and estimates all come from the API.
-->

---

## Architecture

```text
┌────────────────────────── Host workstation ───────────────────────────┐
│                                                                        │
│  edgeforge_core  (library + CLI)         <- the product                │
│     convert · quantize · evaluate · profile · export                   │
│     subprocess stages: torch-export, tf-convert (isolated envs)        │
│                              │                                         │
│                              ▼                                         │
│                    artifact store + run records                        │
└────────────────────────────────────────────────────────────────────────┘
```

### Design principles

| Principle | Reason |
|---|---|
| Core has no web dependencies; the entire pipeline runs from the CLI | The pipeline is the product, not the server |
| Heavy ML frameworks run as isolated subprocess stages | Prevents TensorFlow, PyTorch, and ONNX version conflicts |
| Components exchange only files and versioned schemas | Each part can be built and tested alone |
| One preprocessing code path, driven by the model manifest | Mismatched preprocessing is the most common hidden cause of accuracy loss |
| Atomic writes to a content-addressed artifact store | A failed stage never leaves a half-written artifact |
| Estimates are labeled as estimates | Static analysis is useful only if its limits are stated |

### Contracts

Interfaces between components are defined in [`contracts/`](contracts/) as JSON Schema or OpenAPI, each with an owner, a `schema_version`, valid/invalid fixtures, and automated validator tests (`make contracts-check`).

| Contract | Owner | Schema version | Purpose |
|---|---|---|---|
| `zoo-manifest` | `core` | `1.4.0` | Declarative YAML schemas for curated model manifests and MCU target profiles |
| `core-facade` | `core` | `1.5.0` | Public Python facade, CLI `--json` output envelopes, and structured error schema |
| `run-record` | `core` | `1.5.0` | Artifact store layout and JSON schemas for `manifest.json`, `evaluation.json`, and `profile.json` |
| `model-metadata` | `core` | `1.1.0` | Exported `model_metadata.json` schema for firmware bundles |
| `golden-vectors` | `contracts` | `1.1.0` | Shared parity test vectors for preprocessing, affine INT8 quantization, and YOLO postprocessing/NMS |
| `bench-report` | `edge` | `1.0.0` | Hardware benchmark report schema (producer/consumer implementation planned) |
| `pi-agent` | `edge` | `1.0.0` | Optional LAN-only Pi agent OpenAPI spec (implementation planned) |
| `api-openapi` | `api` | `1.0.0` | `/api/v1` REST OpenAPI spec and WebSocket progress event schema (implementation planned) |

### Repository layout

```text
edgeforge-studio/
├─ contracts/        # versioned JSON Schemas, OpenAPI specs, fixtures, and validator tests
├─ packages/core/    # edgeforge_core library, Typer CLI, scripts, tests, and zoo/
│  ├─ src/edgeforge_core/
│  ├─ zoo/           # curated model manifests (models/), MCU targets (mcu_targets/), dev manifests
│  ├─ scripts/       # isolated venv setup, TFLM op catalog generator, optional TFLM arena validator
│  └─ tests/         # unit, contract, and integration test suites
├─ data/             # dataset fetch and preparation scripts (datasets are never committed)
├─ docs/             # static arena estimator specification (ARENA_ESTIMATOR.md)
├─ LIMITATIONS.md    # licensing disclosures, static profiling caveats, and evaluation boundaries
├─ LICENSE           # Apache License 2.0
└─ Makefile          # contracts-check, setup-envs, setup-datasets targets
```

---

## Reproducibility

Each stage writes a manifest under `packages/core/artifacts/<model_id>/<run_id>/<stage>/manifest.json` with input/output SHA-256 digests, tool versions, parameters, seed, git commit SHA and dirty state, UTC timestamp, and duration (`duration_sec`). Re-running with identical inputs and seed reproduces the same evaluation metrics and static profiles. Bit-identical `.tflite` files are not guaranteed across fresh converter runs, since converters can be nondeterministic; each run record states whether output file hashes matched (`rerun_comparison.output_hashes_matched`).

## Testing

```bash
# Validate all contracts, OpenAPI specs, and valid/invalid fixtures
make contracts-check

# Run the core fast test suite (unit, contract, and lightweight integration tests)
cd packages/core
pytest -m "not slow and not gpu and not hardware"

# Run core unit tests only (includes host g++ compile checks and optional arm-none-eabi-gcc check)
pytest tests/unit

# Lint and strict type checking
ruff check src tests
mypy src
```

`pytest` markers (`gpu`, `slow`, `hardware`, `arm_compile`) separate GPU, long-running, physical-hardware, and ARM cross-compiler tests from the fast local suite. Automated CI workflows are not yet configured in this repository.

---

## Limitations

See [`LIMITATIONS.md`](LIMITATIONS.md) and [`docs/ARENA_ESTIMATOR.md`](docs/ARENA_ESTIMATOR.md) for full details.

- **No MCU hardware was used.** Fit verdicts are static analysis only (`static_analysis_only`), not on-device measurements.
- **Arena figures are estimates.** Kernel scratch buffers (such as CMSIS-NN `im2col` workspaces) and full TFLite Micro interpreter overhead beyond the modeled 16 B/tensor metadata tail are not captured (`scratch_and_interpreter_captured: false`). The estimator has not yet been validated against the TFLite Micro allocator.
- **TFLite evaluation runs on CPU only** (`ai-edge-litert`, `execution_device: "cpu"`). GPUs are optional and used only for PyTorch source-framework baselines.
- **Curated model zoo scope.** Only curated PyTorch models in `packages/core/zoo/models/` (`mobilenetv2_035_96`, `yolov8n_320`) are supported by default; arbitrary user Python entrypoints are disallowed (dev models require opting in via `EDGEFORGE_DEV_MODELS=1`; see [`packages/core/zoo/README.md`](packages/core/zoo/README.md)).
- **Subset and fallback datasets.** Curated classification evaluation defaults to the Imagenette2 10-class fallback dataset (500 validation images, seed 42; ImageNet-1k subset and ImageNetV2 fallback scripts are also provided in `data/scripts/`). Curated detection evaluation uses a seeded 500-image subset of COCO `val2017` (`mAP@50`, seed 42), not the full validation split.
- **Post-training quantization limits for detection.** Even with a split quantization-safe detection head (`boxes` and `scores` tensors separated), `int8_full` YOLOv8n accuracy can still degrade compared to FP32; Quantization-Aware Training (QAT) is not implemented.

## Roadmap

- Commit reproducible evaluation, static profile, and MCU fit result JSON reports for curated models
- Raspberry Pi 5 benchmark runner (`bench-report` producer) and live camera demo
- One-command `edgeforge pipeline` runner and combined `edgeforge report` generator
- Job API (`edgeforge_api`) and web comparison dashboard
- Additional curated models (e.g., DS-CNN keyword spotting) and Keras/TensorFlow ingestion path
- Validate the static arena estimator against the TFLite Micro allocator and add CI workflows

---

## Licensing

- **Repository license:** [Apache License 2.0](LICENSE) — permissive license with an explicit patent grant, aligned with TensorFlow and FlatBuffers ecosystem components.
- **YOLOv8 (Ultralytics) is licensed under AGPL-3.0.** Committed files in this repository store only declarative YAML configuration ([`yolov8n_320.yaml`](packages/core/zoo/models/yolov8n_320.yaml), declaring `license: AGPL-3.0` and `committed_to_repo: false`) and framework-free runtime/postprocess code. No YOLO weights or converted YOLO models are committed to this repository. Distributing binaries, weights, or derivative models produced with Ultralytics YOLOv8—or interacting with users over a network using an AGPL-3.0-covered work—may trigger AGPL-3.0 source-disclosure obligations unless covered by a separate commercial license from Ultralytics (see [`LIMITATIONS.md`](LIMITATIONS.md)).
- **Datasets and model weights** are never committed; fetch scripts live in `data/scripts/` and are documented in [`data/README.md`](data/README.md).
- **Third-party notices:** Vendored TFLite v3 FlatBuffer schema bindings (Apache-2.0, derived from TensorFlow `v2.18.0`) are attributed in [`SCHEMA_VERSION.md`](packages/core/src/edgeforge_core/_tflite_schema/SCHEMA_VERSION.md), and the generated TFLite Micro operator catalog provenance is recorded in [`tflm_ops_git-20261119-38a8f0f8.json`](packages/core/src/edgeforge_core/data/tflm_ops_git-20261119-38a8f0f8.json).

## Author

- **lammhuyy** — [GitHub](https://github.com/lammhuyy) · nnlhuy05@gmail.com
