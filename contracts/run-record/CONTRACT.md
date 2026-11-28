# `run-record` Contract

- **Owner**: `core`
- **Consumers**: `api`, `web`
- **Schema Version**: `1.5.0`

## Purpose

Defines the immutable, versioned artifact store layout and JSON report schemas produced by `edgeforge_core` pipeline stages so `edgeforge_api` and `web` can read stage provenance, accuracy metrics, per-output quantization/collapse diagnostics, and static MCU memory/operator profiles without touching `core` internals.

Canonical artifact directory layout:

```text
artifacts/<model_id>/<run_id>/<stage>/
├── manifest.json
├── evaluation.json   # emitted by evaluate / report stages
└── profile.json      # emitted by profile stage (per variant or consolidated)
```

## Owner

`core` (`edgeforge_core`) is the sole producer and authoritative owner of `run-record` schemas and emitted artifacts.

## Consumers

- `api` (`edgeforge_api`): serves run reports, static profiles, and provenance metadata to `web`.
- `web`: renders evaluation comparisons, conversion vs. quantization deltas, static MCU profile tables, and provenance banners.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Strictly additive, backward-compatible additions (new optional fields or new additive enum values documented for consumers) only.
- **MAJOR (`2.0.0+`)**: Any breaking removal, rename, type change, or tightened invariant requires a `contracts/` commit bumping the major version prior to component implementation changes.

## Invariants

1. Every JSON artifact MUST include a top-level `schema_version` string matching `^[0-9]+\.[0-9]+\.[0-9]+$`.
2. Every stage `manifest.json` MUST record input SHA-256 hashes, tool versions, stage parameters, RNG seed, git commit SHA and dirty flag, UTC ISO-8601 timestamp, wall-clock duration, output SHA-256 hashes, and explicit `rerun_comparison` (`null` on first run, or `{reference_run_id, output_hashes_matched, mismatched_files}` on re-run).
3. `evaluation.json` MUST report **conversion loss** (source-framework FP32 vs. TFLite FP32) in `conversion_loss` separately from per-variant **quantization loss** (TFLite FP32 vs. quantized variant), MUST declare `execution_device: "cpu"` (never claiming GPU acceleration), MUST visibly flag fallback/synthetic datasets (`dataset_provenance.is_fallback_dataset` with non-empty `fallback_label`), and MUST visibly label sampled subsets (`dataset_provenance.is_subset: true` with non-empty `subset_label`). Optional `1.5.0` fields record per-output quantization/collapse diagnostics (`output_tensors[]`, `collapse_detected`) and `recommended_variant` / `recommended_variant_reason`.
4. `profile.json` MUST declare `analysis_mode: "static_analysis_only"` and a non-empty `estimate_disclaimer` noting that kernel scratch buffers and interpreter overhead are not fully captured (`arena_estimates.scratch_and_interpreter_captured: false`).
5. `profile.json` MUST report tensor arena as TWO separately labeled `"estimate"` fields—`arena_estimates.lower_bound` (max sum of simultaneously live activation tensors) and `arena_estimates.planned_estimate` (greedy-by-size planner with `alignment_bytes: 16`)—with `arena_estimates.lower_bound.bytes <= arena_estimates.planned_estimate.bytes` enforced at contract validation time, and MUST report `flash_estimate` separately with `folded_into_arena: false`.
6. Every operator in `profile.json` MUST be listed in execution order with `classification` in `{OPTIMIZED, REFERENCE, UNSUPPORTED, UNKNOWN}`, `tflm_ops_list_version`, and remediation hints where non-optimized; every MCU target verdict (`FITS`, `FITS_WITH_MARGIN`, `DOES_NOT_FIT`) MUST name the `limiting_resource` (`Flash` or `SRAM`). When static arena profiling runs without target/catalog evaluation, `variant` may be `"unknown"` (or `"int8_full_floatio"`), `tflm_ops_list_version` MUST be `"not_evaluated"`, operators MUST set `classification: "UNKNOWN"` with `remediation_hint: null`, and `target_verdicts` MUST be `[]`.

## Error Semantics

- **Schema / Invariant Violation**: Invalid or incomplete `manifest.json`, `evaluation.json`, or `profile.json` artifacts MUST be rejected with a JSON-path validation diagnostic naming the missing or violating field; consumers MUST NOT silently coerce missing estimates or zero-fill missing provenance.
- **Missing Artifact**: If a requested stage artifact does not exist under `artifacts/<model_id>/<run_id>/<stage>/`, `core` and `api` report a structured not-found error identifying `model_id`, `run_id`, and `stage`.
