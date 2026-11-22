"""Pytest contract validation suite invoked by `make contracts-check`."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from validate_contracts import (  # noqa: E402
    DEFAULT_CONTRACTS_ROOT,
    EXPECTED_CONTRACTS,
    FixtureCase,
    build_registry,
    check_fixture_coverage,
    discover_contract_dirs,
    discover_fixtures,
    parse_and_validate_contract_md,
    validate_contract_inventory,
    validate_fixture,
    validate_json_schema_file,
    validate_openapi_file,
)


def _contract_names() -> list[str]:
    return [p.name for p in discover_contract_dirs(DEFAULT_CONTRACTS_ROOT)]


def _schema_params() -> list[tuple[str, Path]]:
    params: list[tuple[str, Path]] = []
    for contract_dir in discover_contract_dirs(DEFAULT_CONTRACTS_ROOT):
        schemas_dir = contract_dir / "schemas"
        if schemas_dir.is_dir():
            for schema_path in sorted(schemas_dir.glob("*.schema.json")):
                params.append((contract_dir.name, schema_path))
    return params


def _openapi_params() -> list[tuple[str, Path]]:
    params: list[tuple[str, Path]] = []
    for contract_dir in discover_contract_dirs(DEFAULT_CONTRACTS_ROOT):
        openapi_path = contract_dir / "openapi.yaml"
        if openapi_path.is_file():
            params.append((contract_dir.name, openapi_path))
    return params


def _fixture_params(kind: str) -> list[tuple[Path, FixtureCase]]:
    items = []
    for contract_dir in discover_contract_dirs(DEFAULT_CONTRACTS_ROOT):
        fixtures, _ = discover_fixtures(contract_dir)
        for case in fixtures:
            if case.kind == kind:
                items.append((contract_dir, case))
    return items


@pytest.fixture(scope="session")
def registry():
    return build_registry(DEFAULT_CONTRACTS_ROOT)


def test_expected_contracts_inventory() -> None:
    errors = validate_contract_inventory(DEFAULT_CONTRACTS_ROOT)
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("contract_name", _contract_names())
def test_contract_md_governance(contract_name: str) -> None:
    contract_dir = DEFAULT_CONTRACTS_ROOT / contract_name
    meta, errors = parse_and_validate_contract_md(
        contract_dir,
        expected_owner=EXPECTED_CONTRACTS.get(contract_name),
    )
    assert not errors, "\n".join(errors)
    assert meta is not None
    assert meta.owner == EXPECTED_CONTRACTS[contract_name]


@pytest.mark.parametrize(
    ("contract_name", "schema_path"),
    _schema_params(),
    ids=lambda item: item.name if isinstance(item, Path) else str(item),
)
def test_json_schemas_valid(contract_name: str, schema_path: Path) -> None:
    errors = validate_json_schema_file(contract_name, schema_path)
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    ("contract_name", "openapi_path"),
    _openapi_params(),
    ids=lambda item: f"{item.parent.name}/{item.name}" if isinstance(item, Path) else str(item),
)
def test_openapi_specs_valid(contract_name: str, openapi_path: Path) -> None:
    meta, md_errors = parse_and_validate_contract_md(
        openapi_path.parent,
        expected_owner=EXPECTED_CONTRACTS.get(contract_name),
    )
    assert not md_errors, "\n".join(md_errors)
    assert meta is not None
    errors = validate_openapi_file(contract_name, openapi_path, expected_version=meta.schema_version)
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("contract_name", _contract_names())
def test_every_schema_has_valid_and_invalid_fixtures(contract_name: str) -> None:
    contract_dir = DEFAULT_CONTRACTS_ROOT / contract_name
    fixtures, disc_errors = discover_fixtures(contract_dir)
    assert not disc_errors, "\n".join(disc_errors)
    cov_errors = check_fixture_coverage(contract_dir, fixtures)
    assert not cov_errors, "\n".join(cov_errors)


def _contract_version(contract_dir: Path) -> str | None:
    meta, _ = parse_and_validate_contract_md(
        contract_dir,
        expected_owner=EXPECTED_CONTRACTS.get(contract_dir.name),
    )
    return meta.schema_version if meta else None


@pytest.mark.parametrize(
    ("contract_dir", "case"),
    _fixture_params("valid"),
    ids=[f"{c.contract_name}/{c.path.name}" for _, c in _fixture_params("valid")],
)
def test_valid_fixtures_pass(contract_dir: Path, case, registry) -> None:
    errors = validate_fixture(
        contract_dir,
        case,
        registry,
        contract_version=_contract_version(contract_dir),
    )
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    ("contract_dir", "case"),
    _fixture_params("invalid"),
    ids=[f"{c.contract_name}/{c.path.name}" for _, c in _fixture_params("invalid")],
)
def test_invalid_fixtures_fail_with_clear_message(contract_dir: Path, case, registry) -> None:
    errors = validate_fixture(
        contract_dir,
        case,
        registry,
        contract_version=_contract_version(contract_dir),
    )
    assert errors, (
        f"Invalid fixture unexpectedly passed validation: {case.contract_name}/fixtures/invalid/{case.path.name}"
    )
    for err in errors:
        assert case.path.name in err
        assert err.strip()
