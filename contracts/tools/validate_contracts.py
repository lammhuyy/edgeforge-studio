"""Offline validator for EdgeForge Studio cross-component contracts.

Supports:
- Contract directory inventory & CONTRACT.md governance validation
- JSON Schema Draft 2020-12 meta-validation with offline referencing Registry
- OpenAPI 3.1.0 specification validation (structural, version, unique operationIds)
- Deterministic `<target>--<case>.{json,yaml}` fixture validation (valid & invalid)
- Validator-level semantic invariants (e.g. zoo-manifest dataset disjointness)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from openapi_spec_validator import OpenAPIV31SpecValidator, validate as validate_openapi
from referencing import Registry
from referencing.jsonschema import DRAFT202012
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONTRACTS_ROOT = REPO_ROOT / "contracts"

EXPECTED_CONTRACTS: dict[str, str] = {
    "run-record": "core",
    "bench-report": "edge",
    "golden-vectors": "contracts",
    "model-metadata": "core",
    "zoo-manifest": "core",
    "core-facade": "core",
    "api-openapi": "api",
    "pi-agent": "edge",
}

VALID_OWNERS: frozenset[str] = frozenset({"core", "api", "web", "edge", "contracts"})
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
DRAFT202012_META_URL = "https://json-schema.org/draft/2020-12/schema"
REQUIRED_SECTIONS: tuple[str, ...] = (
    "Purpose",
    "Owner",
    "Consumers",
    "Versioning Rule",
    "Invariants",
    "Error Semantics",
)
FIXTURE_EXTENSIONS: frozenset[str] = frozenset({".json", ".yaml", ".yml"})


@dataclass(frozen=True)
class ContractMetadata:
    """Parsed governance metadata from a contract's CONTRACT.md."""

    name: str
    owner: str
    consumers: list[str]
    schema_version: str


@dataclass(frozen=True)
class FixtureCase:
    """Discovered valid or invalid fixture bound to a target schema."""

    contract_name: str
    kind: str  # "valid" or "invalid"
    target: str
    path: Path


def _format_instance_path(path_parts: Any) -> str:
    parts = [str(p) for p in path_parts]
    return "$." + ".".join(parts) if parts else "$"


def _load_structured_file(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


def discover_contract_dirs(contracts_root: Path) -> list[Path]:
    """Return all contract directories under contracts_root (excluding tools and hidden dirs)."""
    if not contracts_root.is_dir():
        return []
    return sorted(
        p
        for p in contracts_root.iterdir()
        if p.is_dir() and p.name != "tools" and not p.name.startswith(".")
    )


def validate_contract_inventory(contracts_root: Path) -> list[str]:
    """Verify that contracts_root contains the exact 8 expected contracts."""
    errors: list[str] = []
    if not contracts_root.is_dir():
        return [f"Contracts root directory does not exist: {contracts_root}"]

    actual = {p.name for p in discover_contract_dirs(contracts_root)}
    expected = set(EXPECTED_CONTRACTS.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"Missing required contract directories: {', '.join(missing)}")
    if extra:
        errors.append(f"Undocumented contract directories found: {', '.join(extra)}")
    return errors


def parse_and_validate_contract_md(
    contract_dir: Path,
    expected_owner: str | None = None,
) -> tuple[ContractMetadata | None, list[str]]:
    """Parse CONTRACT.md and validate required header fields and 6 sections."""
    errors: list[str] = []
    md_path = contract_dir / "CONTRACT.md"
    if not md_path.is_file():
        return None, [f"[{contract_dir.name}] Missing required CONTRACT.md at {md_path}"]

    text = md_path.read_text(encoding="utf-8")

    def _extract_meta(label: str) -> str | None:
        pattern = re.compile(
            rf"^\s*[-*]\s*\*\*{re.escape(label)}\*\*\s*:\s*(.+?)\s*$",
            re.MULTILINE,
        )
        match = pattern.search(text)
        if not match:
            return None
        value = match.group(1).strip()
        if value.startswith("`") and value.endswith("`") and len(value) >= 2:
            value = value[1:-1].strip()
        return value

    raw_owner = _extract_meta("Owner")
    raw_consumers = _extract_meta("Consumers")
    raw_version = _extract_meta("Schema Version")

    if not raw_owner:
        errors.append(f"[{contract_dir.name}/CONTRACT.md] Missing '- **Owner**: <owner>' header")
        owner = ""
    else:
        owner = raw_owner.strip("` ")
        if any(sep in owner for sep in (",", "/", "|")) or len(owner.split()) != 1:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Owner must be a single component, got {raw_owner!r}"
            )
        elif owner not in VALID_OWNERS:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Unknown owner {owner!r}; expected one of {sorted(VALID_OWNERS)}"
            )
        elif expected_owner is not None and owner != expected_owner:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Expected owner {expected_owner!r}, found {owner!r}"
            )

    consumers: list[str] = []
    if not raw_consumers:
        errors.append(
            f"[{contract_dir.name}/CONTRACT.md] Missing '- **Consumers**: <consumers>' header"
        )
    else:
        consumers = [c.strip("` ") for c in raw_consumers.split(",") if c.strip("` ")]
        if not consumers:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Consumers header must list at least one consumer"
            )

    schema_version = ""
    if not raw_version:
        errors.append(
            f"[{contract_dir.name}/CONTRACT.md] Missing '- **Schema Version**: <MAJOR.MINOR.PATCH>' header"
        )
    else:
        schema_version = raw_version.strip("` ")
        if not SEMVER_RE.match(schema_version):
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Schema Version must be SemVer MAJOR.MINOR.PATCH, got {schema_version!r}"
            )

    heading_matches = list(re.finditer(r"^##\s+(.+?)\s*$", text, re.MULTILINE))
    sections: dict[str, str] = {}
    for idx, match in enumerate(heading_matches):
        heading = match.group(1).strip()
        start = match.end()
        end = heading_matches[idx + 1].start() if idx + 1 < len(heading_matches) else len(text)
        sections[heading] = text[start:end].strip()

    for section in REQUIRED_SECTIONS:
        if section not in sections:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Missing required section '## {section}'"
            )
        elif not sections[section]:
            errors.append(
                f"[{contract_dir.name}/CONTRACT.md] Section '## {section}' must not be empty"
            )

    if errors:
        return None, errors

    return (
        ContractMetadata(
            name=contract_dir.name,
            owner=owner,
            consumers=consumers,
            schema_version=schema_version,
        ),
        [],
    )


def build_registry(contracts_root: Path) -> Registry[Any]:
    """Build an offline referencing.Registry containing all local schemas and OpenAPI specs."""
    resources: list[tuple[str, Any]] = []
    for contract_dir in discover_contract_dirs(contracts_root):
        schemas_dir = contract_dir / "schemas"
        if schemas_dir.is_dir():
            for schema_path in sorted(schemas_dir.glob("*.schema.json")):
                schema = json.loads(schema_path.read_text(encoding="utf-8"))
                resource = DRAFT202012.create_resource(schema)
                resources.append((schema_path.resolve().as_uri(), resource))
                schema_id = schema.get("$id")
                if isinstance(schema_id, str) and schema_id:
                    resources.append((schema_id, resource))

        openapi_path = contract_dir / "openapi.yaml"
        if openapi_path.is_file():
            spec = yaml.safe_load(openapi_path.read_text(encoding="utf-8"))
            if isinstance(spec, dict):
                resources.append(
                    (openapi_path.resolve().as_uri(), DRAFT202012.create_resource(spec))
                )

    return Registry().with_resources(resources).crawl()


def _parse_semver(version: str) -> tuple[int, int, int]:
    major, minor, patch = version.split(".")
    return int(major), int(minor), int(patch)


def validate_json_schema_file(contract_name: str, schema_path: Path) -> list[str]:
    """Validate Draft 2020-12 metadata, exact $id, SemVer schema_version, and meta-schema conformance."""
    errors: list[str] = []
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"[{contract_name}/{schema_path.name}] Invalid JSON: {exc}"]

    if not isinstance(schema, dict):
        return [f"[{contract_name}/{schema_path.name}] Schema root must be a JSON object"]

    if schema.get("$schema") != DRAFT202012_META_URL:
        errors.append(
            f"[{contract_name}/{schema_path.name}] $schema must be {DRAFT202012_META_URL!r}, got {schema.get('$schema')!r}"
        )

    expected_id = f"https://edgeforge.local/contracts/{contract_name}/{schema_path.name}"
    schema_id = schema.get("$id")
    if schema_id != expected_id:
        errors.append(
            f"[{contract_name}/{schema_path.name}] $id must equal {expected_id!r}, got {schema_id!r}"
        )

    required = schema.get("required")
    if not isinstance(required, list) or "schema_version" not in required:
        errors.append(
            f"[{contract_name}/{schema_path.name}] Schema must require top-level 'schema_version'"
        )

    properties = schema.get("properties")
    sv = properties.get("schema_version") if isinstance(properties, dict) else None
    if not isinstance(sv, dict) or sv.get("type") != "string":
        errors.append(
            f"[{contract_name}/{schema_path.name}] Top-level property 'schema_version' must be of type 'string'"
        )
    else:
        pattern = sv.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            errors.append(
                f"[{contract_name}/{schema_path.name}] Top-level property 'schema_version' must declare a SemVer 'pattern'"
            )
        else:
            try:
                compiled = re.compile(pattern)
            except re.error as exc:
                errors.append(
                    f"[{contract_name}/{schema_path.name}] Invalid 'schema_version' regex pattern {pattern!r}: {exc}"
                )
            else:
                if (
                    compiled.search("1.0.0") is None
                    or compiled.search("1.0") is not None
                    or compiled.search("not-semver") is not None
                    or compiled.search("v1.0.0") is not None
                ):
                    errors.append(
                        f"[{contract_name}/{schema_path.name}] Top-level 'schema_version' pattern {pattern!r} must enforce SemVer MAJOR.MINOR.PATCH"
                    )

    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        errors.append(
            f"[{contract_name}/{schema_path.name}] Invalid Draft 2020-12 schema: {exc.message}"
        )

    return errors


def validate_openapi_file(
    contract_name: str,
    openapi_path: Path,
    expected_version: str | None = None,
) -> list[str]:
    """Validate OpenAPI 3.1.0 structure, version match, and unique operationIds."""
    errors: list[str] = []
    try:
        spec = yaml.safe_load(openapi_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [f"[{contract_name}/openapi.yaml] Invalid YAML: {exc}"]

    if not isinstance(spec, dict):
        return [f"[{contract_name}/openapi.yaml] OpenAPI document root must be a mapping"]

    if spec.get("openapi") != "3.1.0":
        errors.append(
            f"[{contract_name}/openapi.yaml] openapi version must be '3.1.0', got {spec.get('openapi')!r}"
        )

    info = spec.get("info")
    if not isinstance(info, dict):
        errors.append(f"[{contract_name}/openapi.yaml] Missing info object")
    elif expected_version is not None and info.get("version") != expected_version:
        errors.append(
            f"[{contract_name}/openapi.yaml] info.version {info.get('version')!r} does not match CONTRACT.md version {expected_version!r}"
        )

    try:
        validate_openapi(
            spec,
            base_uri=openapi_path.resolve().as_uri(),
            cls=OpenAPIV31SpecValidator,
        )
    except Exception as exc:  # noqa: BLE001 - surface full spec validation error
        errors.append(f"[{contract_name}/openapi.yaml] OpenAPI 3.1 validation failed: {exc}")

    seen_op_ids: dict[str, str] = {}
    http_methods = {"get", "put", "post", "delete", "options", "head", "patch", "trace"}
    paths = spec.get("paths") or {}
    if isinstance(paths, dict):
        for path_str, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue
            for method, operation in path_item.items():
                if method.lower() not in http_methods or not isinstance(operation, dict):
                    continue
                op_id = operation.get("operationId")
                loc = f"{method.upper()} {path_str}"
                if not isinstance(op_id, str) or not op_id.strip():
                    errors.append(
                        f"[{contract_name}/openapi.yaml] Missing operationId on {loc}"
                    )
                elif op_id in seen_op_ids:
                    errors.append(
                        f"[{contract_name}/openapi.yaml] Duplicate operationId {op_id!r} on {loc} (already used on {seen_op_ids[op_id]})"
                    )
                else:
                    seen_op_ids[op_id] = loc

    return errors


def discover_fixtures(contract_dir: Path) -> tuple[list[FixtureCase], list[str]]:
    """Discover fixtures under fixtures/valid and fixtures/invalid using `<target>--<case>` naming."""
    cases: list[FixtureCase] = []
    errors: list[str] = []
    for kind in ("valid", "invalid"):
        kind_dir = contract_dir / "fixtures" / kind
        if not kind_dir.is_dir():
            errors.append(f"[{contract_dir.name}] Missing fixtures/{kind}/ directory")
            continue
        for file_path in sorted(kind_dir.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if file_path.suffix not in FIXTURE_EXTENSIONS:
                errors.append(
                    f"[{contract_dir.name}] Unsupported fixture extension on {file_path.name}; expected .json/.yaml/.yml"
                )
                continue
            if "--" not in file_path.stem:
                errors.append(
                    f"[{contract_dir.name}] Fixture {file_path.name} must follow '<target>--<case>{file_path.suffix}'"
                )
                continue
            target, _case = file_path.stem.split("--", 1)
            if not target or not _case:
                errors.append(
                    f"[{contract_dir.name}] Fixture {file_path.name} has empty target or case name"
                )
                continue
            cases.append(
                FixtureCase(
                    contract_name=contract_dir.name,
                    kind=kind,
                    target=target,
                    path=file_path,
                )
            )
    return cases, errors


def resolve_target_schema(contract_dir: Path, target: str) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve a fixture target to a JSON Schema file or an OpenAPI components.schemas ref."""
    schema_path = contract_dir / "schemas" / f"{target}.schema.json"
    if schema_path.is_file():
        return json.loads(schema_path.read_text(encoding="utf-8")), None

    openapi_path = contract_dir / "openapi.yaml"
    if openapi_path.is_file():
        spec = yaml.safe_load(openapi_path.read_text(encoding="utf-8"))
        components = spec.get("components") if isinstance(spec, dict) else None
        schemas = components.get("schemas") if isinstance(components, dict) else None
        if isinstance(schemas, dict) and target in schemas:
            return {"$ref": f"{openapi_path.resolve().as_uri()}#/components/schemas/{target}"}, None

    return None, f"Unresolved fixture target {target!r} in contract {contract_dir.name!r}"


def check_semantic_invariants(contract_name: str, target: str, payload: Any) -> list[str]:
    """Evaluate semantic invariants that JSON Schema Draft 2020-12 cannot express natively."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return errors

    if contract_name == "zoo-manifest" and target == "model-manifest":
        datasets = payload.get("datasets")
        if isinstance(datasets, dict):
            cal = datasets.get("calibration")
            ev = datasets.get("evaluation")
            if isinstance(cal, dict) and isinstance(ev, dict):
                cal_path = cal.get("path")
                ev_path = ev.get("path")
                cal_split = (cal.get("split") or "").strip()
                ev_split = (ev.get("split") or "").strip()
                if cal_path and ev_path and cal_path == ev_path and cal_split == ev_split:
                    errors.append(
                        "$.datasets: calibration and evaluation datasets must be disjoint "
                        f"(shared path={cal_path!r}, split={cal_split!r})"
                    )

    if contract_name == "golden-vectors" and target in ("yolo-nms-vector", "yolo-postprocess-vector"):
        boxes = payload.get("expected_boxes")
        if isinstance(boxes, list):
            for idx, box in enumerate(boxes):
                if not isinstance(box, dict):
                    continue
                xyxy = box.get("xyxy")
                if isinstance(xyxy, list) and len(xyxy) == 4:
                    x1, y1, x2, y2 = xyxy
                    if all(isinstance(v, (int, float)) for v in xyxy):
                        if x2 < x1 or y2 < y1:
                            errors.append(
                                f"$.expected_boxes[{idx}].xyxy: invalid box coordinates {xyxy!r} (expected x2 >= x1 and y2 >= y1)"
                            )
        if target == "yolo-postprocess-vector":
            b_obj = payload.get("boxes_norm")
            s_obj = payload.get("class_scores")
            if isinstance(b_obj, dict) and isinstance(s_obj, dict):
                b_shape = b_obj.get("shape")
                s_shape = s_obj.get("shape")
                if (
                    isinstance(b_shape, list)
                    and isinstance(s_shape, list)
                    and len(b_shape) == 3
                    and len(s_shape) == 3
                ):
                    if b_shape[1] != 4:
                        errors.append(
                            f"$.boxes_norm.shape[1]: expected 4 box coordinates, got {b_shape[1]!r}"
                        )
                    if b_shape[0] != s_shape[0]:
                        errors.append(
                            f"$.class_scores.shape[0]: batch {s_shape[0]!r} does not match boxes_norm batch {b_shape[0]!r}"
                        )
                    if b_shape[2] != s_shape[2]:
                        errors.append(
                            f"$.class_scores.shape[2]: anchors {s_shape[2]!r} does not match boxes_norm anchors {b_shape[2]!r}"
                        )

    if contract_name == "golden-vectors" and target == "quantize-vector":
        inp = payload.get("input_float")
        exp = payload.get("expected_int8")
        if isinstance(inp, list) and isinstance(exp, list) and len(inp) != len(exp):
            errors.append(
                f"$.expected_int8: length {len(exp)} must match input_float length {len(inp)}"
            )

    if (contract_name == "run-record" and target == "profile") or (
        contract_name == "core-facade" and target == "cli-profile"
    ):
        profile_obj = (
            payload
            if target == "profile"
            else (
                (payload.get("data") or {}).get("profile")
                if isinstance(payload.get("data"), dict)
                else None
            )
        )
        if isinstance(profile_obj, dict):
            arena = profile_obj.get("arena_estimates")
            if isinstance(arena, dict):
                lb = arena.get("lower_bound")
                pe = arena.get("planned_estimate")
                if isinstance(lb, dict) and isinstance(pe, dict):
                    lb_bytes = lb.get("bytes")
                    pe_bytes = pe.get("bytes")
                    if (
                        isinstance(lb_bytes, int)
                        and not isinstance(lb_bytes, bool)
                        and isinstance(pe_bytes, int)
                        and not isinstance(pe_bytes, bool)
                        and lb_bytes > pe_bytes
                    ):
                        errors.append(
                            f"$.arena_estimates: lower_bound.bytes ({lb_bytes}) "
                            f"must be <= planned_estimate.bytes ({pe_bytes})"
                        )

    return errors


class FixtureSetupError(ValueError):
    """Raised when a fixture cannot be parsed or mapped to a valid target schema."""


def validate_fixture(
    contract_dir: Path,
    case: FixtureCase,
    registry: Registry[Any],
    *,
    contract_version: str | None = None,
) -> list[str]:
    """Validate a single fixture against its resolved schema, invariants, and contract version."""
    rel = f"{case.contract_name}/fixtures/{case.kind}/{case.path.name}"
    target_schema, resolve_error = resolve_target_schema(contract_dir, case.target)
    if resolve_error or target_schema is None:
        raise FixtureSetupError(f"[{rel}] {resolve_error}")

    try:
        payload = _load_structured_file(case.path)
    except Exception as exc:  # noqa: BLE001 - report exact parse error
        raise FixtureSetupError(f"[{rel}] Failed to parse fixture: {exc}") from exc

    validator = Draft202012Validator(
        target_schema,
        registry=registry,
        format_checker=Draft202012Validator.FORMAT_CHECKER,
    )
    schema_errors = sorted(validator.iter_errors(payload), key=lambda e: list(e.path))
    messages: list[str] = [
        f"[{rel}] {_format_instance_path(err.path)}: {err.message}" for err in schema_errors
    ]

    if not messages:
        for sem_err in check_semantic_invariants(case.contract_name, case.target, payload):
            messages.append(f"[{rel}] {sem_err}")

    if not messages and contract_version and isinstance(payload, dict):
        raw_sv = payload.get("schema_version")
        if (
            isinstance(raw_sv, str)
            and SEMVER_RE.match(raw_sv)
            and SEMVER_RE.match(contract_version)
        ):
            fixture_ver = _parse_semver(raw_sv)
            contract_ver = _parse_semver(contract_version)
            if fixture_ver[0] != contract_ver[0] or fixture_ver > contract_ver:
                messages.append(
                    f"[{rel}] $.schema_version: {raw_sv!r} is incompatible with CONTRACT.md Schema Version "
                    f"{contract_version!r} (must match major version {contract_ver[0]} and not exceed {contract_version})"
                )

    return messages


def check_fixture_coverage(contract_dir: Path, fixtures: list[FixtureCase]) -> list[str]:
    """Verify every contract has schemas and every schema/OpenAPI spec has >=1 valid and >=1 invalid fixture."""
    errors: list[str] = []
    valid_targets = {f.target for f in fixtures if f.kind == "valid"}
    invalid_targets = {f.target for f in fixtures if f.kind == "invalid"}

    schemas_dir = contract_dir / "schemas"
    schema_files = sorted(schemas_dir.glob("*.schema.json")) if schemas_dir.is_dir() else []
    openapi_path = contract_dir / "openapi.yaml"

    if not schema_files and not openapi_path.is_file():
        errors.append(
            f"[{contract_dir.name}] Contract directory contains no machine-readable schemas "
            "(expected schemas/*.schema.json or openapi.yaml)"
        )
        return errors

    for schema_path in schema_files:
        target = schema_path.name.removesuffix(".schema.json")
        if target not in valid_targets:
            errors.append(
                f"[{contract_dir.name}] Schema {schema_path.name} has no valid fixture in fixtures/valid/"
            )
        if target not in invalid_targets:
            errors.append(
                f"[{contract_dir.name}] Schema {schema_path.name} has no invalid fixture in fixtures/invalid/"
            )

    if openapi_path.is_file():
        spec = yaml.safe_load(openapi_path.read_text(encoding="utf-8"))
        comp_schemas = set((spec.get("components") or {}).get("schemas") or {})
        if not (valid_targets & comp_schemas):
            errors.append(
                f"[{contract_dir.name}] OpenAPI spec has no valid component payload fixture in fixtures/valid/"
            )
        if not (invalid_targets & comp_schemas):
            errors.append(
                f"[{contract_dir.name}] OpenAPI spec has no invalid component payload fixture in fixtures/invalid/"
            )

    return errors


def validate_all(
    contracts_root: Path = DEFAULT_CONTRACTS_ROOT,
    *,
    check_inventory: bool = True,
) -> tuple[list[str], dict[Path, list[str]]]:
    """Run full contract validation across contracts_root.

    Returns (fatal_errors, invalid_fixture_diagnostics).
    """
    fatal_errors: list[str] = []
    invalid_diagnostics: dict[Path, list[str]] = {}

    if check_inventory:
        fatal_errors.extend(validate_contract_inventory(contracts_root))

    contract_dirs = discover_contract_dirs(contracts_root)
    registry = build_registry(contracts_root)

    for contract_dir in contract_dirs:
        expected_owner = EXPECTED_CONTRACTS.get(contract_dir.name) if check_inventory else None
        meta, md_errors = parse_and_validate_contract_md(contract_dir, expected_owner=expected_owner)
        fatal_errors.extend(md_errors)

        schemas_dir = contract_dir / "schemas"
        if schemas_dir.is_dir():
            for schema_path in sorted(schemas_dir.glob("*.schema.json")):
                fatal_errors.extend(validate_json_schema_file(contract_dir.name, schema_path))

        openapi_path = contract_dir / "openapi.yaml"
        if openapi_path.is_file():
            fatal_errors.extend(
                validate_openapi_file(
                    contract_dir.name,
                    openapi_path,
                    expected_version=meta.schema_version if meta else None,
                )
            )

        fixtures, disc_errors = discover_fixtures(contract_dir)
        fatal_errors.extend(disc_errors)
        fatal_errors.extend(check_fixture_coverage(contract_dir, fixtures))

        for case in fixtures:
            try:
                case_errors = validate_fixture(
                    contract_dir,
                    case,
                    registry,
                    contract_version=meta.schema_version if meta else None,
                )
            except FixtureSetupError as exc:
                fatal_errors.append(str(exc))
                continue
            if case.kind == "valid":
                fatal_errors.extend(case_errors)
            else:
                if not case_errors:
                    rel = f"{case.contract_name}/fixtures/invalid/{case.path.name}"
                    fatal_errors.append(
                        f"[{rel}] Invalid fixture unexpectedly passed validation against target {case.target!r}"
                    )
                else:
                    invalid_diagnostics[case.path] = case_errors

    return fatal_errors, invalid_diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate EdgeForge Studio contracts and fixtures.")
    parser.add_argument(
        "--contracts-root",
        type=Path,
        default=DEFAULT_CONTRACTS_ROOT,
        help="Path to contracts/ directory",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print diagnostic failure messages for every invalid fixture",
    )
    args = parser.parse_args(argv)

    fatal_errors, invalid_diagnostics = validate_all(args.contracts_root)

    if args.verbose:
        print(f"Validated contracts under: {args.contracts_root}")
        print(f"Verified {len(invalid_diagnostics)} invalid fixtures failed as expected:")
        for path, msgs in sorted(invalid_diagnostics.items()):
            print(f"  OK (rejected) {path.relative_to(args.contracts_root)} -> {msgs[0]}")

    if fatal_errors:
        print("\nContract validation FAILED:", file=sys.stderr)
        for err in fatal_errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1

    print("All contracts, schemas, OpenAPI specs, CONTRACT.md headers, and fixtures passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
