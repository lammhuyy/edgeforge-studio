# `zoo-manifest` Contract

- **Owner**: `core`
- **Consumers**: `api`
- **Schema Version**: `1.4.0`

## Purpose

Defines the declarative YAML schemas for curated zoo model manifests (`model-manifest`) and reference MCU target profiles (`mcu-target`). The `preprocess` block inside `model-manifest` serves as the single source of truth across calibration, evaluation, host checks, and the Raspberry Pi 5 edge runner. Optional `1.4.0` fields add multi-output split detection descriptors (`output.kind: "yolo_split_norm"`, `output.tensors`, `output.postprocess`) and `quantization.min_unique_bins`.

## Owner

`core` (`edgeforge_core`) owns the curated model zoo manifest format and MCU target profile definitions.

## Consumers

- `api` (`edgeforge_api`): validates and serves curated model metadata and available MCU targets to `web` without parsing arbitrary undocumented YAML structures.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Strictly additive optional YAML keys or additive enum choices only.
- **MAJOR (`2.0.0+`)**: Any breaking removal, rename, or tightened requirement increments the major version in `contracts/` first.

## Invariants

1. Every YAML manifest and MCU target profile MUST carry a quoted top-level `schema_version` string matching `^[0-9]+\.[0-9]+\.[0-9]+$`.
2. `input.shape` MUST be specified in canonical `NHWC` order (`[batch, height, width, channels]`), alongside `layout_source` so conversions from `NCHW` or `NCW` frameworks are explicit.
3. `preprocess` MUST specify `resize_mode`, `keep_aspect`, `color_order`, `mean`, `std`, and `scale` as the single source of truth across all host and edge consumers.
4. `source.weights.committed_to_repo` MUST equal `false`; model weights and datasets MUST NEVER be committed to git, and `source.license` MUST be declared explicitly (e.g., `AGPL-3.0` for Ultralytics YOLOv8n).
5. `datasets.calibration` and `datasets.evaluation` MUST be disjoint (must not share identical `path` and `split`).
6. Every MCU target profile MUST specify `core` (`M4`, `M7`, or `M33`), `total_flash_bytes`, `total_sram_bytes`, `reserved_sram_pct` for stack/heap/application overhead, and `cmsis_nn_available` / `dsp_available` flags; optional `1.3.0` metadata fields (`display_name`, `description`, `part_number`, `datasheet_url`, `margin_threshold_pct`) may be included additively without breaking earlier consumers.

## Error Semantics

- **Schema or Hygiene Violation**: Missing `source.license`, `committed_to_repo: true`, non-NHWC input shapes, or invalid MCU `core` values fail YAML schema validation with exact field diagnostics.
- **Dataset Overlap Error**: When `datasets.calibration` and `datasets.evaluation` share the same `path` and `split` (or both omit `split`), validation fails immediately with an explicit disjointness error.
