"""Self-tests verifying that validate_contracts catches governance, schema, and fixture errors."""

from __future__ import annotations

import json
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from validate_contracts import validate_all  # noqa: E402


def _write_minimal_contract(
    root: Path,
    name: str = "sample",
    *,
    owner: str = "core",
    include_all_sections: bool = True,
    invalid_payload: dict | None = None,
    fixture_name: str = "thing--bad.json",
) -> Path:
    cdir = root / name
    (cdir / "schemas").mkdir(parents=True)
    (cdir / "fixtures" / "valid").mkdir(parents=True)
    (cdir / "fixtures" / "invalid").mkdir(parents=True)

    sections = [
        "## Purpose\nSample purpose.",
        "## Owner\nOwned by core.",
        "## Consumers\nConsumed by api.",
        "## Versioning Rule\nAdditive within major version.",
        "## Invariants\nRequired schema_version.",
    ]
    if include_all_sections:
        sections.append("## Error Semantics\nClear rejection message.")

    (cdir / "CONTRACT.md").write_text(
        f"# Sample Contract\n\n"
        f"- **Owner**: `{owner}`\n"
        f"- **Consumers**: `api`\n"
        f"- **Schema Version**: `1.0.0`\n\n"
        + "\n\n".join(sections)
        + "\n",
        encoding="utf-8",
    )

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://edgeforge.local/contracts/{name}/thing.schema.json",
        "type": "object",
        "required": ["schema_version", "count"],
        "properties": {
            "schema_version": {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+$"},
            "count": {"type": "integer", "minimum": 1},
        },
        "additionalProperties": False,
    }
    (cdir / "schemas" / "thing.schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (cdir / "fixtures" / "valid" / "thing--ok.json").write_text(
        json.dumps({"schema_version": "1.0.0", "count": 3}),
        encoding="utf-8",
    )
    bad = invalid_payload if invalid_payload is not None else {"schema_version": "1.0.0", "count": 0}
    (cdir / "fixtures" / "invalid" / fixture_name).write_text(json.dumps(bad), encoding="utf-8")
    return root


def test_self_valid_synthetic_contract_passes(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path)
    errors, invalid_diags = validate_all(root, check_inventory=False)
    assert not errors
    assert len(invalid_diags) == 1
    diag = next(iter(invalid_diags.values()))[0]
    assert "$.count" in diag


def test_self_rejects_multiple_owners_in_contract_md(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path, owner="core, api")
    errors, _ = validate_all(root, check_inventory=False)
    assert any("Owner must be a single component" in e for e in errors)


def test_self_rejects_missing_required_section_in_contract_md(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path, include_all_sections=False)
    errors, _ = validate_all(root, check_inventory=False)
    assert any("Missing required section '## Error Semantics'" in e for e in errors)


def test_self_fails_when_invalid_fixture_unexpectedly_passes(tmp_path: Path) -> None:
    root = _write_minimal_contract(
        tmp_path,
        invalid_payload={"schema_version": "1.0.0", "count": 5},
    )
    errors, _ = validate_all(root, check_inventory=False)
    assert any("unexpectedly passed validation" in e for e in errors)


def test_self_fails_on_unresolved_target_schema(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path, fixture_name="unknown--bad.json")
    errors, _ = validate_all(root, check_inventory=False)
    assert any("Unresolved fixture target 'unknown'" in e for e in errors)


def test_self_catches_overlapping_zoo_datasets(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path, name="zoo-manifest")
    cdir = root / "zoo-manifest"
    (cdir / "schemas" / "model-manifest.schema.json").write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://edgeforge.local/contracts/zoo-manifest/model-manifest.schema.json",
                "type": "object",
                "required": ["schema_version", "datasets"],
                "properties": {
                    "schema_version": {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+$"},
                    "datasets": {"type": "object"},
                },
            }
        ),
        encoding="utf-8",
    )
    (cdir / "fixtures" / "valid" / "model-manifest--ok.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "datasets": {
                    "calibration": {"path": "/data/ds", "split": "cal"},
                    "evaluation": {"path": "/data/ds", "split": "val"},
                },
            }
        ),
        encoding="utf-8",
    )
    (cdir / "fixtures" / "invalid" / "model-manifest--overlap.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "datasets": {
                    "calibration": {"path": "/data/ds", "split": "val"},
                    "evaluation": {"path": "/data/ds", "split": "val"},
                },
            }
        ),
        encoding="utf-8",
    )
    errors, invalid_diags = validate_all(root, check_inventory=False)
    assert not errors
    overlap_diag = invalid_diags[cdir / "fixtures" / "invalid" / "model-manifest--overlap.json"][0]
    assert "disjoint" in overlap_diag



def test_self_rejects_schema_less_contract(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path)
    (root / "sample" / "schemas" / "thing.schema.json").unlink()
    errors, _ = validate_all(root, check_inventory=False)
    assert any("contains no machine-readable schemas" in e for e in errors)


def test_self_rejects_schema_mismatched_id(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path)
    schema_path = root / "sample" / "schemas" / "thing.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["$id"] = "https://edgeforge.local/contracts/sample/other-name.schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    errors, _ = validate_all(root, check_inventory=False)
    assert any("$id must equal" in e for e in errors)


def test_self_rejects_schema_missing_semver_schema_version(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path)
    schema_path = root / "sample" / "schemas" / "thing.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["required"] = ["count"]
    schema["properties"]["schema_version"] = {"type": "string"}
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    errors, _ = validate_all(root, check_inventory=False)
    assert any("must require top-level 'schema_version'" in e for e in errors)
    assert any("must declare a SemVer 'pattern'" in e for e in errors)


def test_self_rejects_fixture_incompatible_schema_version(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path)
    valid_path = root / "sample" / "fixtures" / "valid" / "thing--ok.json"

    valid_path.write_text(
        json.dumps({"schema_version": "2.0.0", "count": 3}),
        encoding="utf-8",
    )
    major_errors, _ = validate_all(root, check_inventory=False)
    assert any("incompatible with CONTRACT.md Schema Version" in e for e in major_errors)

    valid_path.write_text(
        json.dumps({"schema_version": "1.2.0", "count": 3}),
        encoding="utf-8",
    )
    minor_errors, _ = validate_all(root, check_inventory=False)
    assert any("incompatible with CONTRACT.md Schema Version" in e for e in minor_errors)

    md_path = root / "sample" / "CONTRACT.md"
    md_path.write_text(
        md_path.read_text(encoding="utf-8").replace("`1.0.0`", "`1.1.0`"),
        encoding="utf-8",
    )
    valid_path.write_text(
        json.dumps({"schema_version": "1.0.0", "count": 3}),
        encoding="utf-8",
    )
    compat_errors, _ = validate_all(root, check_inventory=False)
    assert not compat_errors


def test_self_catches_profile_lower_bound_exceeding_planned_estimate(tmp_path: Path) -> None:
    root = _write_minimal_contract(tmp_path, name="run-record")
    cdir = root / "run-record"
    (cdir / "schemas" / "profile.schema.json").write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://edgeforge.local/contracts/run-record/profile.schema.json",
                "type": "object",
                "required": ["schema_version", "arena_estimates"],
                "properties": {
                    "schema_version": {"type": "string", "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+$"},
                    "arena_estimates": {
                        "type": "object",
                        "required": ["lower_bound", "planned_estimate"],
                        "properties": {
                            "lower_bound": {
                                "type": "object",
                                "required": ["bytes"],
                                "properties": {"bytes": {"type": "integer", "minimum": 0}},
                            },
                            "planned_estimate": {
                                "type": "object",
                                "required": ["bytes"],
                                "properties": {"bytes": {"type": "integer", "minimum": 0}},
                            },
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (cdir / "fixtures" / "valid" / "profile--ok.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "arena_estimates": {
                    "lower_bound": {"bytes": 128},
                    "planned_estimate": {"bytes": 256},
                },
            }
        ),
        encoding="utf-8",
    )
    bad_path = cdir / "fixtures" / "invalid" / "profile--lower-exceeds-planned.json"
    bad_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "arena_estimates": {
                    "lower_bound": {"bytes": 512},
                    "planned_estimate": {"bytes": 256},
                },
            }
        ),
        encoding="utf-8",
    )
    errors, invalid_diags = validate_all(root, check_inventory=False)
    assert not errors
    diag = invalid_diags[bad_path][0]
    assert "lower_bound.bytes" in diag
    assert "planned_estimate.bytes" in diag
