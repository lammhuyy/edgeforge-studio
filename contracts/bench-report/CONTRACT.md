# `bench-report` Contract

- **Owner**: `edge`
- **Consumers**: `core`, `api`, `web`
- **Schema Version**: `1.0.0`

## Purpose

Defines the Raspberry Pi 5 hardware benchmark result schema emitted by `edgeforge_edge` (both in standalone manual CLI mode and in optional `pi-agent` mode) so `core`, `api`, and `web` can import, hash-verify, store, and render trustworthy edge latency, throughput, memory, and thermal measurements.

## Owner

`edge` (`edgeforge_edge`) is the sole owner and emitter of `bench-report` documents.

## Consumers

- `core` (`edgeforge_core`): imports `bench-report` JSON files via `bench import` and `report` commands, verifying model SHA-256 identity.
- `api` (`edgeforge_api`): receives `bench-report` files via manual import (`/api/v1/benchmarks/import`) or `pi-agent` (`GET /bench/{id}`) and exposes them to `web`.
- `web`: renders hardware benchmark tables, latency percentiles, thermal telemetry, and prominent `INVALID` / throttled warning badges.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Strictly additive optional telemetry fields only.
- **MAJOR (`2.0.0+`)**: Any breaking removal, rename, or relaxed validity invariant requires a major version bump in `contracts/` before component changes.

## Invariants

1. Every benchmark report MUST carry `schema_version` matching `^[0-9]+\.[0-9]+\.[0-9]+$`.
2. `latency_ms` (`mean`, `median`, `p95`, `p99`, `min`, `max`, `std`) MUST measure pure interpreter `invoke()` duration only; `preprocess_ms` and `postprocess_ms` MUST be reported separately, alongside both `fps.inference_only` and `fps.end_to_end`.
3. `validity` MUST be `"VALID"` or `"INVALID"`. If ANY flag inside `throttle_flags` is `true` (active or occurred under-voltage, frequency capping, throttling, or soft temperature limit), `validity` MUST be `"INVALID"` and `invalid_reasons` MUST be non-empty.
4. Benchmark import MUST match strictly against `model.model_sha256`; any hash mismatch MUST be rejected.
5. `INVALID` or throttled benchmark reports MUST be visibly flagged wherever stored or rendered and MUST NEVER be hidden or silently discarded.

## Error Semantics

- **Throttled Run Marked Valid**: A report with any `true` throttle flag and `validity: "VALID"` fails schema validation immediately.
- **Model Hash Mismatch on Import**: `core` and `api` reject benchmark imports whose `model.model_sha256` does not match the target run artifact's SHA-256 with a structured mismatch error naming expected vs. actual SHA-256 digests.
- **Missing Telemetry**: Omitting any latency percentile, RSS figure, thermal measurement, or throttle flag fails schema validation.
