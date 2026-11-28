"""Integration tests for firmware bundle export (UNSUPPORTED ops, atomicity, caching, errors)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pytest
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.export_codegen import parse_c_array_bytes
from edgeforge_core.provenance import (
    ArtifactDigest,
    GitProvenance,
    QuantizedVariantRecord,
    RunStageManifest,
    utc_now_iso,
)
from edgeforge_core.stages.export import run_export_stage
from edgeforge_core.stages.profile import run_profile_stage
from edgeforge_core.store import atomic_write_bytes, atomic_write_json, compute_bytes_sha256
from tests.conftest import validate_against_contract_schema, write_test_manifest
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_custom_op_bytes,
    build_unsupported_builtin_op_bytes,
)


def _setup_profiled_run(
    tmp_path: Path,
    *,
    model_id: str = "tiny_export_cnn",
    run_id: str = "run_export_001",
    mode: str = "int8_full",
    tflite_bytes: bytes,
    targets: list[str] | None = None,
) -> tuple[Path, Path, Path]:
    ws_root = tmp_path / "ws"
    zoo_dir = ws_root / "zoo" / "models"
    art_dir = ws_root / "artifacts"
    weights_path = ws_root / "weights" / f"{model_id}.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(b"weights-placeholder")

    write_test_manifest(
        zoo_dir=zoo_dir,
        model_id=model_id,
        entrypoint="tests.fixtures.tiny_cnn",
        weights_path=weights_path,
        default_modes=[mode] if mode != "fp32" else ["fp32"],
    )

    run_dir = art_dir / model_id / run_id
    sha256 = compute_bytes_sha256(tflite_bytes)
    size_bytes = len(tflite_bytes)
    git_prov = GitProvenance(commit_sha="a" * 40, dirty=False)
    ts = utc_now_iso()

    if mode == "fp32":
        tflite_rel = f"artifacts/{model_id}/{run_id}/convert/model_fp32.tflite"
        atomic_write_bytes(ws_root / tflite_rel, tflite_bytes)
        conv_manifest = RunStageManifest(
            schema_version="1.2.0",
            model_id=model_id,
            run_id=run_id,
            stage="convert",
            inputs=[
                ArtifactDigest(
                    name="weights",
                    path_rel=f"weights/{model_id}.pt",
                    sha256=compute_bytes_sha256(b"weights-placeholder"),
                    size_bytes=len(b"weights-placeholder"),
                )
            ],
            outputs=[
                ArtifactDigest(
                    name="fp32_tflite",
                    path_rel=tflite_rel,
                    sha256=sha256,
                    size_bytes=size_bytes,
                )
            ],
            tool_versions={"edgeforge_core": "0.1.0"},
            parameters={"seed": 42},
            seed=42,
            git=git_prov,
            timestamp_utc=ts,
            duration_sec=0.01,
        )
        atomic_write_json(
            run_dir / "convert" / "manifest.json", conv_manifest.model_dump(mode="json")
        )
    else:
        tflite_rel = f"artifacts/{model_id}/{run_id}/quantize/{mode}.tflite"
        atomic_write_bytes(ws_root / tflite_rel, tflite_bytes)
        q_manifest = RunStageManifest(
            schema_version="1.2.0",
            model_id=model_id,
            run_id=run_id,
            stage="quantize",
            inputs=[
                ArtifactDigest(
                    name="fp32_tflite",
                    path_rel=f"artifacts/{model_id}/{run_id}/convert/model_fp32.tflite",
                    sha256=sha256,
                    size_bytes=size_bytes,
                )
            ],
            outputs=[
                ArtifactDigest(
                    name=f"{mode}_tflite",
                    path_rel=tflite_rel,
                    sha256=sha256,
                    size_bytes=size_bytes,
                )
            ],
            tool_versions={"edgeforge_core": "0.1.0"},
            parameters={"modes": [mode]},
            seed=42,
            git=git_prov,
            timestamp_utc=ts,
            duration_sec=0.01,
            variants=[
                QuantizedVariantRecord(
                    variant=mode,  # type: ignore[arg-type]
                    tflite_path_rel=tflite_rel,
                    model_sha256=sha256,
                    file_size_bytes=size_bytes,
                    compression_ratio=1.0,
                    mcu_deployable=True,
                    mcu_deployable_reason="Synthetic test fixture",
                    io_type="int8",
                )
            ],
        )
        atomic_write_json(
            run_dir / "quantize" / "manifest.json", q_manifest.model_dump(mode="json")
        )

    prof = run_profile_stage(
        model_id,
        run_id=run_id,
        variant=mode,
        targets=targets,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert prof.ok is True, prof.error
    return ws_root, zoo_dir, art_dir


@pytest.mark.parametrize(
    ("case_id", "raw_bytes_fn", "expected_token"),
    [
        ("unsupported_builtin", build_unsupported_builtin_op_bytes, "UNSUPPORTED"),
        ("custom_op", build_custom_op_bytes, "EdgeForgeCustomNorm"),
    ],
)
def test_export_unsupported_op_variant_produces_valid_not_mcu_ready_bundle(
    tmp_path: Path,
    contracts_registry: Registry[Any],
    case_id: str,
    raw_bytes_fn: Any,
    expected_token: str,
) -> None:
    """UNSUPPORTED/CUSTOM variants still export all 5 items, compile, round-trip, and warn."""
    model_id = f"tiny_{case_id}"
    run_id = "run_unsup_001"
    raw_bytes = raw_bytes_fn()
    ws_root, zoo_dir, art_dir = _setup_profiled_run(
        tmp_path,
        model_id=model_id,
        run_id=run_id,
        mode="int8_full",
        tflite_bytes=raw_bytes,
        targets=["cortex_m7_512k"],
    )
    out_zip = tmp_path / f"{case_id}_bundle.zip"
    code, stdout, stderr = invoke_cli(
        [
            "export",
            model_id,
            "--run",
            run_id,
            "--mode",
            "int8_full",
            "--out",
            str(out_zip),
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(art_dir),
            "--workspace-dir",
            str(ws_root),
        ]
    )
    assert code == 0, stderr
    assert "NOT MCU-READY" in stdout
    assert expected_token in stdout
    assert out_zip.is_file()

    extract_dir = tmp_path / f"extracted_{case_id}"
    with zipfile.ZipFile(out_zip, "r") as zf:
        expected_tflite = f"model_{model_id}_int8_full.tflite"
        assert sorted(zf.namelist()) == sorted(
            [
                expected_tflite,
                "model_data.h",
                "model_data.cc",
                "model_metadata.json",
                "model_ops_resolver.h",
                "README_integration.md",
            ]
        )
        zf.extractall(extract_dir)

    # Byte-exact round-trip
    cc_text = (extract_dir / "model_data.cc").read_text(encoding="utf-8")
    _, parsed_bytes, parsed_len = parse_c_array_bytes(cc_text)
    assert parsed_bytes == raw_bytes
    assert parsed_len == len(raw_bytes)
    assert (extract_dir / expected_tflite).read_bytes() == raw_bytes

    # Host g++ compile test on extracted C files
    gxx = shutil.which("g++")
    assert gxx is not None
    obj_file = extract_dir / "model_data.o"
    compile_res = subprocess.run(  # noqa: S603 - explicit arg list
        [
            gxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(extract_dir / "model_data.cc"),
            "-o",
            str(obj_file),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert compile_res.returncode == 0, compile_res.stderr

    # Contract-validated metadata marked NOT MCU-READY with explicit reasons
    meta_payload = json.loads((extract_dir / "model_metadata.json").read_text(encoding="utf-8"))
    validate_against_contract_schema(
        meta_payload,
        "model-metadata/schemas/model-metadata.schema.json",
        contracts_registry,
    )
    assert meta_payload["mcu_ready"] is False
    assert meta_payload["mcu_ready_status"] == "NOT MCU-READY"
    assert any(expected_token in r for r in meta_payload["mcu_ready_reasons"])

    # Resolver and README mark NOT MCU-READY and never emit bogus Add* calls
    resolver_text = (extract_dir / "model_ops_resolver.h").read_text(encoding="utf-8")
    readme_text = (extract_dir / "README_integration.md").read_text(encoding="utf-8")
    assert "NOT MCU-READY" in resolver_text
    assert "NOT MCU-READY" in readme_text
    assert f"Add{expected_token}" not in resolver_text


def test_export_atomic_fault_injection_leaves_no_partial_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-write atomic replace failures keep existing --out intact and leave zero .tmp files."""
    ws_root, zoo_dir, art_dir = _setup_profiled_run(
        tmp_path,
        model_id="tiny_fault",
        run_id="run_fault_001",
        mode="int8_full",
        tflite_bytes=build_cmsis_nn_optimized_int8_bytes(),
    )

    # 1) Pre-existing sentinel file at --out must remain untouched on failure
    sentinel_out = tmp_path / "existing_bundle.zip"
    sentinel_bytes = b"EXISTING_GOOD_BUNDLE_SENTINEL"
    sentinel_out.write_bytes(sentinel_bytes)

    real_replace = os.replace

    def failing_replace(src: Any, dst: Any) -> None:
        if Path(dst).resolve() == sentinel_out.resolve():
            raise OSError("simulated mid-write power loss")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    res = run_export_stage(
        "tiny_fault",
        run_id="run_fault_001",
        mode="int8_full",
        out_path=sentinel_out,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert res.ok is False
    assert res.error is not None
    assert res.error.stage == "export"
    assert "Traceback" not in res.error.log_excerpt
    assert sentinel_out.read_bytes() == sentinel_bytes
    assert list(tmp_path.glob("*.tmp")) == []

    # 2) Non-existent --out must not exist if atomic replace fails
    fresh_out = tmp_path / "fresh_fail.zip"

    def failing_fresh_replace(src: Any, dst: Any) -> None:
        if Path(dst).resolve() == fresh_out.resolve():
            raise OSError("simulated disk full")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_fresh_replace)
    res2 = run_export_stage(
        "tiny_fault",
        run_id="run_fault_001",
        mode="int8_full",
        out_path=fresh_out,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert res2.ok is False
    assert not fresh_out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_export_resumability_cache_hit_and_force_rerun(tmp_path: Path) -> None:
    """Export reuses CAS cache when force=False and recomputes identically when force=True."""
    ws_root, zoo_dir, art_dir = _setup_profiled_run(
        tmp_path,
        model_id="tiny_cache",
        run_id="run_cache_001",
        mode="int8_full",
        tflite_bytes=build_cmsis_nn_optimized_int8_bytes(),
        targets=["cortex_m7_512k"],
    )

    out1 = tmp_path / "bundle_1.zip"
    out2 = tmp_path / "bundle_2.zip"
    out3 = tmp_path / "bundle_3.zip"

    env1 = run_export_stage(
        "tiny_cache",
        run_id="run_cache_001",
        mode="int8_full",
        out_path=out1,
        force=False,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert env1.ok is True and env1.data is not None and env1.data.manifest is not None
    assert env1.data.manifest.parameters["cache_hit"] is False

    env2 = run_export_stage(
        "tiny_cache",
        run_id="run_cache_001",
        mode="int8_full",
        out_path=out2,
        force=False,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert env2.ok is True and env2.data is not None and env2.data.manifest is not None
    assert env2.data.manifest.parameters["cache_hit"] is True
    assert env2.data.bundle_sha256 == env1.data.bundle_sha256
    assert out2.read_bytes() == out1.read_bytes()

    env3 = run_export_stage(
        "tiny_cache",
        run_id="run_cache_001",
        mode="int8_full",
        out_path=out3,
        force=True,
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert env3.ok is True and env3.data is not None and env3.data.manifest is not None
    assert env3.data.manifest.parameters["cache_hit"] is False
    assert env3.data.manifest.rerun_comparison is not None
    assert env3.data.manifest.rerun_comparison.output_hashes_matched is True
    assert env3.data.bundle_sha256 == env1.data.bundle_sha256
    assert out3.read_bytes() == out1.read_bytes()


def test_export_structured_errors_without_tracebacks(tmp_path: Path) -> None:
    """Missing runs, modes, profiles, invalid IDs, and directory --out emit structured errors."""
    ws_root, zoo_dir, art_dir = _setup_profiled_run(
        tmp_path,
        model_id="tiny_errs",
        run_id="run_err_001",
        mode="int8_full",
        tflite_bytes=build_cmsis_nn_optimized_int8_bytes(),
    )

    def _run_err_cli(args: list[str]) -> dict[str, Any]:
        code, stdout, _ = invoke_cli(args)
        assert code == 1
        payload: dict[str, Any] = json.loads(stdout)
        assert payload["ok"] is False
        assert payload["data"] is None
        assert payload["error"]["stage"] == "export"
        assert "Traceback" not in payload["error"]["log_excerpt"]
        assert payload["error"]["remediation"]
        return payload

    # 1. Unknown run
    _run_err_cli(
        [
            "export",
            "tiny_errs",
            "--run",
            "run_missing_999",
            "--mode",
            "int8_full",
            "--out",
            str(tmp_path / "x1.zip"),
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(art_dir),
            "--workspace-dir",
            str(ws_root),
            "--json",
        ]
    )

    # 2. Missing mode variant
    _run_err_cli(
        [
            "export",
            "tiny_errs",
            "--run",
            "run_err_001",
            "--mode",
            "fp16",
            "--out",
            str(tmp_path / "x2.zip"),
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(art_dir),
            "--workspace-dir",
            str(ws_root),
            "--json",
        ]
    )

    # 3. Invalid run_id (path traversal)
    _run_err_cli(
        [
            "export",
            "tiny_errs",
            "--run",
            "../escape",
            "--mode",
            "int8_full",
            "--out",
            str(tmp_path / "x3.zip"),
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(art_dir),
            "--workspace-dir",
            str(ws_root),
            "--json",
        ]
    )

    # 4. Missing profile.json
    (art_dir / "tiny_errs" / "run_err_001" / "profile" / "int8_full" / "profile.json").unlink()
    missing_prof_payload = _run_err_cli(
        [
            "export",
            "tiny_errs",
            "--run",
            "run_err_001",
            "--mode",
            "int8_full",
            "--out",
            str(tmp_path / "x4.zip"),
            "--zoo-dir",
            str(zoo_dir),
            "--artifacts-dir",
            str(art_dir),
            "--workspace-dir",
            str(ws_root),
            "--json",
        ]
    )
    assert "profile" in missing_prof_payload["error"]["remediation"].lower()

    # 5. Unwritable --out (directory path)
    ws_root2, zoo_dir2, art_dir2 = _setup_profiled_run(
        tmp_path / "sub",
        model_id="tiny_errs",
        run_id="run_err_002",
        mode="int8_full",
        tflite_bytes=build_cmsis_nn_optimized_int8_bytes(),
    )
    dir_out = tmp_path / "existing_dir"
    dir_out.mkdir()
    _run_err_cli(
        [
            "export",
            "tiny_errs",
            "--run",
            "run_err_002",
            "--mode",
            "int8_full",
            "--out",
            str(dir_out),
            "--zoo-dir",
            str(zoo_dir2),
            "--artifacts-dir",
            str(art_dir2),
            "--workspace-dir",
            str(ws_root2),
            "--json",
        ]
    )
