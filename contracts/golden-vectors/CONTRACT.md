# `golden-vectors` Contract

- **Owner**: `contracts`
- **Consumers**: `core`, `edge`
- **Schema Version**: `1.1.0`

## Purpose

Provides shared, deterministic numerical parity test vectors so `edgeforge_core` (host) and `edgeforge_edge` (Raspberry Pi 5) independently verify identical image preprocessing, YOLO raw output NMS decoding, split-head detection postprocessing (`yolo-postprocess-vector`), and affine float-to-int8 quantization without `edge` importing `core`.

## Owner

`contracts` owns the `golden-vectors` schemas and shared test vectors neutrally on behalf of both consumers.

## Consumers

- `core` (`edgeforge_core`): validates host preprocessing, calibration quantization, and YOLO detection decoding against these fixtures.
- `edge` (`edgeforge_edge`): validates Raspberry Pi 5 preprocessing, quantization, and YOLO detection decoding against the exact same fixtures in an isolated environment where `edgeforge_core` is NOT installed.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Additive vector fields or newly added fixture cases preserving existing expectations.
- **MAJOR (`2.0.0+`)**: Any breaking schema change, layout change, or tolerance relaxation requires a major version bump in `contracts/` before consumer changes.

## Invariants

1. Every vector fixture MUST carry `schema_version` matching `^[0-9]+\.[0-9]+\.[0-9]+$` and compact synthetic/deterministic numeric arrays (never real datasets or model weights).
2. `edgeforge_edge` MUST consume `contracts/golden-vectors/` directly and MUST NEVER import `edgeforge_core` (Constitution Principle V).
3. `preprocess-vector` fixtures MUST specify `atol >= 0` and `rtol >= 0` tolerances alongside exact expected `float32` NHWC outputs.
4. `yolo-nms-vector` and `yolo-postprocess-vector` fixtures MUST yield valid bounding boxes satisfying `x2 >= x1` and `y2 >= y1` and class scores in `[0, 1]`. Split-head `yolo-postprocess-vector` fixtures MUST have matching batch and anchor dimensions between `boxes_norm` (`[B, 4, N]`) and `class_scores` (`[B, C, N]`).
5. `quantize-vector` fixtures MUST have identical element counts for `input_float` and `expected_int8`, with all quantized outputs strictly in `[-128, 127]` and `scale > 0`.

## Error Semantics

- **Numerical Parity Divergence**: Downstream `core` or `edge` contract tests failing to match `expected_tensor`, `expected_boxes`, or `expected_int8` within documented tolerances MUST fail loudly reporting the `vector_id`, maximum observed delta, and allowed tolerance.
- **Invalid Vector Fixture**: Negative tolerances, inverted bounding-box coordinates (`x2 < x1` or `y2 < y1`), out-of-range int8 values, or mismatched vector lengths fail validation immediately.
