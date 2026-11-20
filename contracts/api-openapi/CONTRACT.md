# `api-openapi` Contract

- **Owner**: `api`
- **Consumers**: `web`
- **Schema Version**: `1.0.0`

## Purpose

Defines the `/api/v1` REST API and WebSocket progress streaming protocol exposed by `edgeforge_api` so `web` can generate a strongly typed TypeScript client without manual schema edits or tight coupling to `edgeforge_core` internals.

## Owner

`api` (`edgeforge_api`) is the sole owner of the `/api/v1` HTTP and WebSocket interface contract.

## Consumers

- `web`: generates typed TypeScript API client types from `openapi.yaml` and consumes live WebSocket job stream events conforming to `schemas/ws-event.schema.json`.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` and OpenAPI `info.version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Strictly additive endpoints, optional request fields, or additive optional response fields.
- **MAJOR (`2.0.0+`)**: Any breaking path change, removed/renamed schema field, or altered authentication rule requires a major version bump in `contracts/` and `/api/v2` routing before code changes.

## Invariants

1. Every endpoint resides under `/api/v1`, exchanges JSON payloads (except downloadable export responses when explicitly negotiated), and requires HTTP Bearer token authentication supplied exclusively via environment variables (`LAN-only` deployment).
2. Clients ALWAYS pass safe resource IDs (`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`), NEVER raw filesystem paths.
3. Job lifecycle states MUST be limited to `queued`, `running`, `succeeded`, `failed`, `cancelled`, and `interrupted`. Any job in `running` state when the API process restarts MUST be transitioned to `interrupted` and NEVER left `running`.
4. Default job concurrency executes ONE conversion/pipeline job at a time; concurrent submissions enter `queued`.
5. `WS /api/v1/jobs/{id}/stream` emits JSON frames conforming to `schemas/ws-event.schema.json` (`{schema_version, ts, level, stage, message, progress}` with `progress` in `[0, 100]` or `null`).
6. `POST /api/v1/benchmarks/import` enforces explicit payload-size limits (default 5 MB JSON ceiling) and content-type validation (`413` / `415`), verifies model SHA-256 hash matching (`422` on mismatch), and retains `INVALID` / throttled reports visibly flagged rather than hidden.

## Error Semantics

- **`401 Unauthorized`**: Missing, malformed, or invalid Bearer token.
- **`404 Not Found`**: Unknown `model_id`, `job_id`, `run_id`, or `device_id`.
- **`409 Conflict`**: Invalid state transition (e.g., cancelling an already completed job).
- **`413 Content Too Large` / `415 Unsupported Media Type`**: Upload ceiling exceeded or non-JSON media type on import endpoints.
- **`422 Unprocessable Content`**: Schema validation failure, path-like ID rejection, or model SHA-256 hash mismatch on benchmark import.
