# `model-metadata` Contract

- **Owner**: `core`
- **Consumers**: `edge`, `firmware-users`
- **Schema Version**: `1.1.0`

## Purpose

Defines `model_metadata.json` packaged inside every exported EdgeForge Studio firmware bundle alongside the `.tflite` flatbuffer and C array header, giving edge runners and firmware developers tensor specs, preprocessing rules, class labels, static MCU estimates, per-target verdicts, an operator resolver snippet, and an explicit MCU readiness determination.

## Owner

`core` (`edgeforge_core`) generates and owns `model_metadata.json` during the `export` stage.

## Consumers

- `edge` (`edgeforge_edge`): reads tensor quantization parameters, labels, and preprocessing configuration when inspecting exported bundles without importing `core`.
- `firmware-users`: consumes static Flash/arena estimates, target verdicts, and the TFLite Micro operator resolver snippet when integrating firmware artifacts.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Additive optional metadata fields only.
- **MAJOR (`2.0.0+`)**: Any breaking removal, rename, or tightened invariant requires a `contracts/` commit bumping the major version before code changes.

## Invariants

1. `schema_version` MUST be present and match `^[0-9]+\.[0-9]+\.[0-9]+$`.
2. `analysis_mode` MUST be `"static_analysis_only"`, `arena_estimates.label` and `flash_estimate.label` MUST be `"estimate"`, and `flash_estimate.folded_into_arena` MUST be `false` (Flash is never folded into SRAM/arena).
3. If any entry in `operators` has `classification: "UNSUPPORTED"`, then `mcu_ready` MUST be `false` and `mcu_ready_reasons` MUST contain at least one explicit reason string.
4. Exporting a firmware bundle (`.tflite`, C header, and `model_metadata.json`) remains permitted when `mcu_ready` is `false`; the bundle simply carries `mcu_ready: false` and explanatory reasons.

## Error Semantics

- **Readiness Contradiction**: Marking `mcu_ready: true` when any operator is `UNSUPPORTED` fails schema validation immediately.
- **Missing Metadata**: Omitting tensor specs, labels, preprocessing rules, or the operator resolver snippet fails validation and blocks downstream bundle verification.
