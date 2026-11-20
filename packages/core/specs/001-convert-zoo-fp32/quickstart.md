# Quickstart Validation Guide: `001-convert-zoo-fp32`

**Feature**: `001-convert-zoo-fp32` | **Date**: 2026-11-21 | **Plan**: [plan.md](plan.md)

## 1. Prerequisites & Toolchain Environments

Ensure the three isolated Python 3.11 virtual environments matching `packages/core/toolchain.lock` exist (configured via environment variables or default paths under `.venvs/`):

- `core` (`EDGEFORGE_CORE_PYTHON` or active venv): Python 3.11, `typer`, `pydantic>=2.0`, `PyYAML`, `numpy`, `jsonschema[format-nongpl]`, `referencing`, `pytest`, `mypy`, `ruff`.
- `torch-export` (`EDGEFORGE_TORCH_EXPORT_PYTHON`): Python 3.11, `torch`, `torchvision`, `onnx`, `onnxruntime`, `numpy`.
- `tf-convert` (`EDGEFORGE_TF_CONVERT_PYTHON`): Python 3.11, `tensorflow`, `onnx2tf`, `onnx`, `onnxruntime`, `numpy`.

First verify root contracts (including the prerequisite `1.1.0` contract updates) from repository root:

```bash
make contracts-check
```

---

## 2. Fast CI Verification Suite (No GPU / No Network Weights)

Run from `/home/fablabnnlh/edgeforge-studio/packages/core`:

```bash
# Fast unit, contract, golden-vector, tiny-CNN e2e, broken-model failure, and resumability tests
pytest -m "not gpu and not slow"
```

Expected verified behaviors in the fast suite:
1. **Zoo Manifest Validation (`ZOO-4`)**: Valid PyTorch & Keras manifests pass; invalid manifests (missing license, `committed_to_repo: true`, overlapping `calibration`/`evaluation` datasets, non-positive `parity_atol`) fail before launching subprocesses with field-level diagnostics.
2. **Golden Vectors Preprocessing (`ZOO-5`)**: `edgeforge_core.preprocess` passes 100% of `../../contracts/golden-vectors/fixtures/valid/preprocess-vector--*.json` assertions within vector `atol`/`rtol`.
3. **Tiny-CNN End-to-End Conversion (`ING-1`, `ING-2`, `ING-3`, `ARC-8`, `NFR-5`)**: Synthesizes deterministic tiny PyTorch CNN weights in `tmp_path`, runs `source_to_onnx` in `torch-export` and `onnx_to_tflite_fp32` in `tf-convert`, validates 16-sample parity at both boundaries, writes CAS blobs atomically, and validates generated `manifest.json` files against `../../contracts/run-record/schemas/manifest.schema.json`.
4. **Deliberately Broken Model Failure Path (`ING-6`, `NFR-5`)**: Runs conversion on a deliberately broken model (unsupported op and forced parity threshold failure); asserts non-zero exit, valid `cli-convert` + `structured-error` JSON with `stage`, `op_name_if_known`, `log_excerpt`, and `remediation`, zero raw tracebacks, and zero partial files in CAS or output directories.
5. **Resumability & Determinism (`CLI-2`, `ARC-9`)**: Second run skips completed stages via `stage_input_hash` (`cache_hit: true`); third run with `--force` re-executes both stages, reproduces identical parity metrics, and records `rerun_comparison.output_hashes_matched`.
6. **Static Typing & Linting**:
   ```bash
   mypy --strict src tests && ruff check src tests
   ```

---

## 3. Standalone CLI Usage (Human & `--json`)

```bash
# Human-readable conversion summary
edgeforge convert mobilenetv2_035_96

# Machine-readable core-facade envelope (validates against cli-convert.schema.json)
edgeforge convert mobilenetv2_035_96 --seed 42 --json

# Re-run from scratch ignoring stage cache
edgeforge convert mobilenetv2_035_96 --seed 42 --force --json
```

Expected artifacts written atomically:
- `artifacts/.cas/sha256/<prefix>/<digest>` (immutable `.onnx` and `_fp32.tflite` blobs)
- `artifacts/mobilenetv2_035_96/<run_id>/source_to_onnx/{manifest.json,parity_report.json}`
- `artifacts/mobilenetv2_035_96/<run_id>/onnx_to_tflite_fp32/{manifest.json,parity_report.json}`
- `artifacts/mobilenetv2_035_96/<run_id>/convert/manifest.json`

---

## 4. Full Real MobileNetV2 Parity Suite (`@pytest.mark.gpu`)

Once `mobilenetv2_035_96` weights are cached/available per the zoo manifest:

```bash
pytest -m gpu
```

Validates real `mobilenetv2_035_96` (`alpha=0.35`, `[1, 96, 96, 3]` `NHWC`, `NCHW` PyTorch source) end-to-end across `source_to_onnx` and `onnx_to_tflite_fp32` with 16-sample numerical parity under `export.parity_atol` and full `run-record` / `core-facade` schema validation.
