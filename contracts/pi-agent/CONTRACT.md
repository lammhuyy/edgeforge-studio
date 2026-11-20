# `pi-agent` Contract

- **Owner**: `edge`
- **Consumers**: `api`
- **Schema Version**: `1.0.0`

## Purpose

Defines the optional LAN-only HTTP agent interface exposed by `edgeforge_edge` on Raspberry Pi 5 so `edgeforge_api` can upload `.tflite` artifacts with SHA-256 verification, execute exclusive hardware benchmarks returning `bench-report` payloads, and start/stop live edge demos. Manual copy-and-run CLI execution returning `bench-report` JSON remains a first-class supported fallback per Constitution Principle VIII.

## Owner

`edge` (`edgeforge_edge`) is the sole owner of the Pi agent HTTP server contract.

## Consumers

- `api` (`edgeforge_api`): acts as the sole remote client over a trusted LAN with bearer token authentication.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` and OpenAPI `info.version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Additive optional response fields or new optional demo parameters.
- **MAJOR (`2.0.0+`)**: Any breaking endpoint change, altered concurrency rule, or incompatible upload header requirement increments the major version in `contracts/` before code changes.

## Invariants

1. All endpoints require LAN-only deployment and HTTP Bearer token authentication supplied exclusively via environment variables (never hardcoded).
2. `POST /models` accepts binary `.tflite` uploads accompanied by `X-Model-Id` (`SafeId`) and `X-Model-SHA256` (`^[a-f0-9]{64}$`), enforces a configurable upload size limit (256 MB default) and `.tflite` flatbuffer type validation before writing/parsing, and rejects mismatches.
3. **Single-Benchmark Exclusivity**: The agent executes at most ONE benchmark at a time; any concurrent `POST /bench` request while a benchmark is running MUST be rejected immediately with HTTP `409 Conflict` (`BenchConflictError`) because concurrent runs corrupt latency and thermal readings.
4. Completed `GET /bench/{id}` payloads embed a benchmark report conforming strictly to `contracts/bench-report/schemas/bench-report.schema.json`.
5. **Manual Fallback Equivalence**: Copying `.tflite` manually to Raspberry Pi 5, running the standalone `edgeforge_edge` CLI, and importing the resulting `bench-report` JSON file MUST produce reports conforming to the identical `bench-report` schema (Tier 4 scope protection).

## Error Semantics

- **`401 Unauthorized`**: Missing or invalid bearer token.
- **`404 Not Found`**: Unknown `bench_id` or un-uploaded `model_sha256`.
- **`409 Conflict`**: Concurrent `POST /bench` attempted while a benchmark session is already active, or demo already running/stopped inconsistently.
- **`413 Content Too Large` / `415 Unsupported Media Type`**: Model upload exceeds 256 MB ceiling or fails `.tflite` validation.
- **`422 Unprocessable Content`**: Uploaded `.tflite` SHA-256 digest does not match `X-Model-SHA256`, or invalid request payload.
