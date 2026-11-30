# EdgeForge Studio Datasets

Datasets, calibration corpora, and model weights are **never committed** to this repository (enforced by Root Constitution Principle VI and `.gitignore`). Every evaluation result records exact dataset provenance in `evaluation.json` and visibly labels fallback or synthetic datasets in both JSON and human-readable summaries.

---

## 1. Primary vs. Fallback Classification Datasets

### Primary Dataset: ImageNet-1k Validation Subset (User's Own Access)

If you have local access to the ImageNet-1k (`ILSVRC2012`) validation images (organized as `<val_root>/<class_dir>/*.JPEG`), use `data/scripts/prepare_imagenet1k_subset.py` to build a deterministically sampled, strictly disjoint calibration (`train/`) and evaluation (`val/`) subset:

```bash
python3 data/scripts/prepare_imagenet1k_subset.py \
  --source-val-dir /path/to/ILSVRC2012/val \
  --dest data/local/imagenet1k_subset \
  --cal-count 200 \
  --eval-count 500 \
  --seed 42
```

This generates:
- `train/samples.json` (disjoint calibration indices)
- `val/samples.json` (disjoint labeled evaluation indices)
- `dataset_meta.json` (`"name": "imagenet1k_val"`, `"is_fallback_dataset": false`, `"fallback_label": null`)

By default, selected images are copied inside `dest/train/` and `dest/val/` (or hardlinked when `--hardlink` is passed) so every file remains strictly contained within its split root under path-traversal checks.

### Fallback Dataset A: Imagenette2 (10-Class ImageNet Subset)

When ImageNet-1k is unavailable locally, fetch the official FastAI **Imagenette2** 10-class subset (`BSD-3-Clause` / ImageNet-derived subset):

```bash
python3 data/scripts/fetch_imagenette.py --dest /var/lib/edgeforge/datasets/imagenette2
```

Or fetch into the local gitignored workspace directory and symlink to the path configured in `packages/core/zoo/models/mobilenetv2_035_96.yaml`:

```bash
python3 data/scripts/fetch_imagenette.py --dest data/local/imagenette2
sudo mkdir -p /var/lib/edgeforge/datasets
sudo ln -sfn "$(pwd)/data/local/imagenette2" /var/lib/edgeforge/datasets/imagenette2
```

Or run the one-step setup helper (which also runs automatically at the end of `make setup-envs`, unless `--skip-datasets` or `SKIP_DATASET_SETUP=1` is passed):

```bash
make setup-datasets
```

> **Path Alignment**: Curated `packages/core/zoo/models/mobilenetv2_035_96.yaml` expects `/var/lib/edgeforge/datasets/imagenette2` (`train` for calibration, `val` for evaluation). Either pass `--dest /var/lib/edgeforge/datasets/imagenette2` directly, symlink `data/local/imagenette2`, or point a local copy of the zoo manifest (`--zoo-dir`) to `data/local/imagenette2`.

### Fallback Dataset B: ImageNetV2 (Matched-Frequency 1000-Class Test Set)

To fetch the **ImageNetV2** matched-frequency evaluation set into a local gitignored directory:

```bash
python3 data/scripts/fetch_imagenetv2.py --dest data/local/imagenetv2
```

Both `fetch_imagenette.py` and `fetch_imagenetv2.py` verify archive checksums when `--expected-sha256` is supplied, extract archives with path-traversal protection (`is_relative_to`), and emit `dataset_meta.json` with `"is_fallback_dataset": true` and a descriptive `"fallback_label"`.

---

## 2. Expected Dataset Directory Layouts

`edgeforge evaluate` supports two deterministic layouts inside `<dataset_root>/<split>/`:

1. **ImageFolder layout** (standard Imagenette2 / ImageNetV2 / ImageNet-1k):
   ```text
   <dataset_root>/
   ├── dataset_meta.json
   ├── train/
   │   ├── n01440764/ ...
   │   └── ...
   └── val/
       ├── n01440764/ ...
       └── ...
   ```
   Class directories map automatically via `dataset_meta.json` (`class_to_idx` or `wnid_to_label`), `manifest.output.labels`, built-in Imagenette2 WordNet IDs (`n01440764`..`n03888257`), or integer class directory names (`0`, `1`, ...).

2. **Explicit `samples.json` index** (synthetic CI fixtures & prepared subsets):
   ```json
   [
     { "sample_id": "eval_0000", "path": "eval_0000.npy", "label": 0 }
   ]
   ```
   Relative paths are strictly contained inside `<dataset_root>/<split>/`.

---

## 3. Calibration vs. Evaluation Disjointness & Honesty Rules

- **Strict Disjointness**: Before quantization (`int8_full`) or evaluation (`evaluate`) launches any worker, EdgeForge checks content SHA-256 hashes, canonical file paths, and explicit `sample_id` values across `datasets.calibration` and `datasets.evaluation`. Any overlap fails fast with zero partial artifacts.
- **Fallback Labeling**: Every evaluation on Imagenette2, ImageNetV2, or a synthetic test fixture sets `dataset_provenance.is_fallback_dataset = true` with an explicit `fallback_label` in `evaluation.json` and displays a `[FALLBACK DATASET]` banner in `summary.md` and CLI output.
- **Repository Hygiene**: Keep all downloaded or prepared datasets exclusively under gitignored paths (`data/local/`, `data/raw/`, `data/downloads/`, or `/var/lib/edgeforge/datasets/`). Never commit images, `.npy` arrays, `.tar`/`.tgz`/`.zip` archives, or model weights.

---

## COCO 2017 Detection Subsets (YOLOv8n)

For `yolov8n_320`, `packages/core/zoo/models/yolov8n_320.yaml` expects disjoint calibration and evaluation subsets under `/var/lib/edgeforge/datasets/coco2017_subset`:

- `train/`: `200` calibration images deterministically sampled from COCO `train2017`
- `val/`: `500` evaluation images deterministically sampled from COCO `val2017` (`seed=42`)
- `annotations/instances_val2017_subset500.json`: filtered COCO ground-truth annotations matching the `500` `val2017` subset images
- `dataset_meta.json`: SHA-256 checksums, seed, split sizes, and disjointness record

Run the fetcher script (outside git; datasets and weights are never committed):

```bash
python data/scripts/fetch_coco2017_subsets.py \
  --output-dir /var/lib/edgeforge/datasets/coco2017_subset \
  --calibration-count 200 \
  --evaluation-count 500 \
  --seed 42
```

For one-command provisioning of both the COCO 2017 subsets (into `data/local/coco2017_subset`, symlinked to `/var/lib/edgeforge/datasets/coco2017_subset`) and the gitignored YOLOv8n weights (`packages/core/cache/weights/yolov8n.pt`, Ultralytics AGPL-3.0), run:

```bash
./packages/core/scripts/setup_venvs.sh --yolov8n-only
```

Evaluation on the `500`-image `val2017` subset reports `mAP@50` via `pycocotools` and is always labeled as a seeded subset (`is_subset=true`, `subset_label="COCO val2017 subset (500 images, seed=42)"`) in all JSON records, Markdown summaries, and CLI output.
