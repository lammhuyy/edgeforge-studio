# `core-facade` Contract

- **Owner**: `core`
- **Consumers**: `api`
- **Schema Version**: `1.5.0`

## Purpose

Defines the narrow, stable public interface exposed by `edgeforge_core` to `edgeforge_api` (and headless CLI automation): a five-function Python facade, standardized `--json` CLI output envelopes for every pipeline command, and an actionable structured error object replacing raw stack traces.

## Owner

`core` (`edgeforge_core`) owns and maintains the Python facade functions, CLI `--json` envelopes, and structured error schemas.

## Consumers

- `api` (`edgeforge_api`): calls ONLY the five Python facade functions (or subprocess `--json` invocations using `shell=False`) and MUST NEVER import internal modules of `edgeforge_core`.

## Versioning Rule

Follows Semantic Versioning (`MAJOR.MINOR.PATCH`) on `schema_version` (`1.0.0` baseline):

- **PATCH / MINOR (`1.x.y`)**: Additive optional CLI envelope fields, new optional facade parameters with backward-compatible defaults, or additional diagnostic keys in `doctor`.
- **MAJOR (`2.0.0+`)**: Any breaking signature change, removed envelope key, or altered error field requires a major version bump in `contracts/` before code changes.

## Python Facade Surface

`edgeforge_api` MAY import ONLY from `edgeforge_core.facade`:

```python
def run_stage(
    model_id: str,
    stage: str,
    *,
    run_id: str | None = None,
    modes: list[str] | None = None,
    mode: str | None = None,
    out_path: Path | None = None,
    targets: list[str] | None = None,
    seed: int = 42,
    force: bool = False,
    calibration_count: int | None = None,
    workers: int | None = None,
    variant: str | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]: ...

def get_evaluation(model_id: str, run_id: str) -> dict[str, Any]: ...
def get_profile(model_id: str, run_id: str, variant: str) -> dict[str, Any]: ...
def list_models() -> list[dict[str, Any]]: ...
def doctor() -> dict[str, Any]: ...
```

## Invariants

1. `edgeforge_api` MUST interact with `edgeforge_core` exclusively through the five public facade entry points above or the documented `--json` CLI outputs—never importing internal `edgeforge_core` submodules.
2. Every CLI command executed with `--json` (`zoo list`, `zoo show`, `convert`, `quantize`, `evaluate`, `profile`, `export`, `pipeline`, `bench import`, `report`, `doctor`) MUST emit a single JSON document containing `schema_version`, `command`, `ok`, `data`, and `error`.
3. When `ok` is `true`, `data` MUST conform to the command's payload schema and `error` MUST be `null`.
4. When `ok` is `false`, `data` MUST be `null` and `error` MUST conform to `structured-error.schema.json` (`{schema_version, stage, op_name_if_known, message, log_excerpt, remediation}`).
5. `structured-error` MUST provide actionable human remediation and an operator name (`op_name_if_known`) when conversion or profiling fails at a specific operator, or `null` when stage-level.

## Error Semantics

- **Structured Conversion / Pipeline Failure**: Any failure inside `run_stage` or CLI execution MUST return/emit a `StructuredError` payload (never an uncaught raw traceback) so `api` and `web` can render stage, failing op, log excerpt, and remediation steps cleanly.
- **Invalid Facade Arguments**: Unrecognized `model_id`, `run_id`, `stage`, or `variant` rejects with a structured error rather than exposing raw filesystem tracebacks.
