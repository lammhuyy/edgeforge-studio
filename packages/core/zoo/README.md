# EdgeForge Core Model Zoo & Dev/Test Model Registration

## Curated vs. Dev/Debug/Test Models

Per the EdgeForge Constitution, the production model zoo (`zoo/models/`) is intentionally curated (`YOLOv8n`, `MobileNetV2`, `DS-CNN`). End users **cannot** execute arbitrary Python modules or `importlib` paths from a YAML manifest.

Every PyTorch `source.entrypoint` MUST point to an explicit symbol in `edgeforge_core.zoo.entrypoints` and resolve through one of three allowlisted registries in `packages/core/src/edgeforge_core/zoo/entrypoints.py`:

- `CURATED_PYTORCH_ENTRYPOINTS` — curated production models enabled by default (e.g., `mobilenetv2_035_96`).
- `TEST_FIXTURE_EVAL_ENTRYPOINTS` / `TEST_FIXTURE_EXPORT_ENTRYPOINTS` — deterministic synthetic tiny-CNN and negative-test traps used by automated CI tests.
- `DEV_PYTORCH_ENTRYPOINTS` — developer/debug/test models (e.g., `mobilenetv2_100_224`), **disabled by default** and enabled only when `EDGEFORGE_DEV_MODELS=1` (also accepts `true` or `yes`).

---

## Registering a Dev / Debug / Test PyTorch Model

1. **Place weights locally (never commit weights to git)**:
   - Save checkpoints under `packages/core/cache/weights/<model_id>.pth` (gitignored) or another local path outside git tracking.
   - In your YAML manifest set `source.weights.committed_to_repo: false`.

2. **Add a PyTorch builder in `packages/core/src/edgeforge_core/zoo/entrypoints.py`**:
   - Define a builder `(weights_path: Path, num_classes: int) -> torch.nn.Module` keeping `torch` / `torchvision` imports **inside** the function body (required by AST import-boundary tests so core orchestration remains framework-free).
   - Register the builder in `DEV_PYTORCH_ENTRYPOINTS`:
     ```python
     DEV_PYTORCH_ENTRYPOINTS: dict[str, PyTorchModelBuilder] = {
         "mobilenetv2_100_224": mobilenetv2_100_224,
         "<your_symbol>": <your_builder_fn>,
     }
     ```
   - Both `torch_export_worker.py` (`convert`) and `torch_eval_worker.py` (`evaluate`) resolve from this single registry—no worker edits are required.

3. **Write a `zoo-manifest` YAML file**:
   - Follow `contracts/zoo-manifest/schemas/model-manifest.schema.json`.
   - Set `source.entrypoint: edgeforge_core.zoo.entrypoints:<your_symbol>`.
   - Ensure `datasets.calibration` and `datasets.evaluation` are disjoint (different splits or paths).
   - Recommendation: store personal dev manifests outside `zoo/models/` (for example `zoo/dev_models/<model_id>.yaml`) and pass `--zoo-dir zoo/dev_models` so `zoo/models/` stays strictly curated.

4. **Run with `EDGEFORGE_DEV_MODELS=1`**:
   ```bash
   EDGEFORGE_DEV_MODELS=1 edgeforge convert mobilenetv2_100_224
   EDGEFORGE_DEV_MODELS=1 edgeforge quantize mobilenetv2_100_224
   EDGEFORGE_DEV_MODELS=1 edgeforge evaluate mobilenetv2_100_224
   ```
   Or if your dev manifest lives in a custom directory:
   ```bash
   EDGEFORGE_DEV_MODELS=1 edgeforge convert my_dev_model --zoo-dir zoo/dev_models
   ```

5. **Dataset & label alignment notes**:
   - `eval_dataset.py` resolves ImageFolder subdirectories by integer class index, exact/case-insensitive `output.labels` name, `dataset_meta.json` `class_to_idx` / `wnid_to_label`, and built-in Imagenette2 WNIDs (`n01440764`..`n03888257`) for both 10-class snake_case labels (`springer`) and 1,000-class ImageNet-1k labels (`English springer`).

---

## Graduating a Model to the Curated Zoo

1. Move the entrypoint key from `DEV_PYTORCH_ENTRYPOINTS` to `CURATED_PYTORCH_ENTRYPOINTS` in `packages/core/src/edgeforge_core/zoo/entrypoints.py`.
2. Commit the validated YAML manifest under `packages/core/zoo/models/<model_id>.yaml` with `committed_to_repo: false` and explicit `source.license`.
3. Add golden-vector contract coverage and automated unit/integration tests, and verify `ruff format --check`, `ruff check`, `mypy --strict`, `make contracts-check`, and `pytest -m "not slow and not gpu and not hardware"`.
