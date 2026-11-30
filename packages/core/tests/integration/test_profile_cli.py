"""Integration tests for `edgeforge profile` standalone CLI, pipeline run, and error isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.ops_compat import load_tflm_ops_catalog
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
)
from tests.conftest import TinyCnnQuantizeWorkspace, validate_against_contract_schema
from tests.fixtures.tflite_graphs import (
    build_cnn_with_options_and_optional_bias_bytes,
    build_int8_float_leak_bytes,
    build_linear_chain_unaligned_bytes,
    build_sized_target_model_bytes,
    write_tflite_fixture,
)


def test_standalone_cli_human_json_and_custom_output(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """`edgeforge profile model.tflite` supports human output, sidecar, --output, and --json."""
    model_path = write_tflite_fixture(
        tmp_path / "my_cnn.tflite",
        build_cnn_with_options_and_optional_bias_bytes(),
    )

    code, stdout_text, stderr_text = invoke_cli(["profile", str(model_path)])
    assert code == 0, stderr_text
    assert stderr_text == ""
    assert "Flash Size (estimate)" in stdout_text
    assert "Lower Bound" in stdout_text
    assert "Planned Arena" in stdout_text
    assert "CONV_2D" in stdout_text
    assert "CMSIS-NN" in stdout_text
    assert "PEAK" in stdout_text

    sidecar_path = model_path.with_suffix(".profile.json")
    assert sidecar_path.is_file()
    sidecar_payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    validate_against_contract_schema(
        sidecar_payload,
        "run-record/schemas/profile.schema.json",
        contracts_registry,
    )

    custom_out = tmp_path / "custom" / "out_profile.json"
    j_code, j_stdout, j_stderr = invoke_cli(
        ["profile", str(model_path), "--output", str(custom_out), "--json"]
    )
    assert j_code == 0, j_stderr
    assert j_stderr == ""
    assert custom_out.is_file()
    envelope = json.loads(j_stdout)
    validate_against_contract_schema(
        envelope,
        "core-facade/schemas/cli-profile.schema.json",
        contracts_registry,
    )
    assert envelope["ok"] is True
    assert envelope["data"]["profile"] == json.loads(custom_out.read_text(encoding="utf-8"))

    short_out = tmp_path / "custom" / "short_profile.json"
    s_code, s_stdout, s_stderr = invoke_cli(
        ["profile", str(model_path), "-o", str(short_out), "--json"]
    )
    assert s_code == 0, s_stderr
    assert s_stderr == ""
    assert short_out.is_file()
    s_envelope = json.loads(s_stdout)
    assert s_envelope["data"]["profile"] == json.loads(short_out.read_text(encoding="utf-8"))


def test_pipeline_run_profile_cache_hit_force_and_rerun_comparison(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Pipeline `edgeforge profile` persists run artifacts, hits cache, and tracks reruns."""
    ws = tiny_cnn_quantize_env.base
    run_id = "run_profile_int_001"
    conv = run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    quant = run_quantize_stage(
        ws.model_id,
        modes=["int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert quant.ok is True, quant.error

    base_args = [
        "profile",
        ws.model_id,
        "--run",
        run_id,
        "--variant",
        "int8_full",
        "--zoo-dir",
        str(ws.zoo_dir),
        "--artifacts-dir",
        str(ws.artifacts_dir),
        "--workspace-dir",
        str(ws.workspace_root),
        "--json",
    ]
    c1, out1, err1 = invoke_cli(base_args)
    assert c1 == 0, err1
    assert err1 == ""
    env1 = json.loads(out1)
    validate_against_contract_schema(
        env1, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert env1["data"]["manifest"]["parameters"]["cache_hit"] is False
    assert env1["data"]["manifest"]["rerun_comparison"] is None
    assert [tv["target_name"] for tv in env1["data"]["profile"]["target_verdicts"]] == [
        "cortex_m7_512k"
    ]

    # Second run without --force hits stage_input_hash cache
    c2, out2, err2 = invoke_cli(base_args)
    assert c2 == 0, err2
    env2 = json.loads(out2)
    assert env2["data"]["manifest"]["parameters"]["cache_hit"] is True
    assert env2["data"]["profile"] == env1["data"]["profile"]

    # Forced rerun recomputes cleanly and matches prior output hash
    c3, out3, err3 = invoke_cli([*base_args, "--force"])
    assert c3 == 0, err3
    env3 = json.loads(out3)
    assert env3["data"]["manifest"]["parameters"]["cache_hit"] is False
    rerun_cmp = env3["data"]["manifest"]["rerun_comparison"]
    assert rerun_cmp is not None
    assert rerun_cmp["output_hashes_matched"] is True


def test_missing_or_corrupt_tflite_fails_atomically_with_structured_error(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Missing, invalid IDs, and corrupted FlatBuffers emit structured errors & 0 partials."""
    missing_path = tmp_path / "does_not_exist.tflite"
    missing_out = tmp_path / "missing.profile.json"
    c1, out1, _ = invoke_cli(["profile", str(missing_path), "--output", str(missing_out), "--json"])
    assert c1 == 1
    assert not missing_out.exists()
    p1 = json.loads(out1)
    validate_against_contract_schema(
        p1, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert p1["ok"] is False
    assert p1["error"]["stage"] == "profile"
    assert "Traceback" not in p1["error"]["log_excerpt"]

    # Truncated valid binary
    valid = build_linear_chain_unaligned_bytes()
    corrupt_path = write_tflite_fixture(tmp_path / "corrupt.tflite", valid[: len(valid) // 2])
    corrupt_out = tmp_path / "corrupt_out.profile.json"
    c2, out2, _ = invoke_cli(["profile", str(corrupt_path), "--output", str(corrupt_out), "--json"])
    assert c2 == 1
    assert not corrupt_out.exists()
    assert not corrupt_path.with_suffix(".profile.json").exists()
    p2 = json.loads(out2)
    validate_against_contract_schema(
        p2, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert p2["ok"] is False
    assert p2["error"]["stage"] == "profile"
    assert "Traceback" not in p2["error"]["log_excerpt"]

    # Non-json mode writes actionable message cleanly to stderr with zero partial output
    c3, out3, err3 = invoke_cli(["profile", str(corrupt_path), "--output", str(corrupt_out)])
    assert c3 == 1
    assert out3 == ""
    assert "ERROR [profile]" in err3
    assert "Traceback" not in err3
    assert not corrupt_out.exists()


def test_cli_profile_single_target_and_compat_warnings_human_and_json(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """`edgeforge profile model.tflite --target cortex_m7_512k` renders verdict & warnings."""
    leak_path = write_tflite_fixture(tmp_path / "leak_model.tflite", build_int8_float_leak_bytes())
    expected_catalog, _ = load_tflm_ops_catalog()

    code, stdout_text, stderr_text = invoke_cli(
        ["profile", str(leak_path), "--target", "cortex_m7_512k"]
    )
    assert code == 0, stderr_text
    assert stderr_text == ""
    assert "MCU Target Fit Verdicts" in stdout_text
    assert "cortex_m7_512k" in stdout_text
    assert "FITS" in stdout_text
    assert expected_catalog.tflm_version in stdout_text
    assert "quantization_leak" in stdout_text
    assert "Remediation:" in stdout_text

    out_json = tmp_path / "leak.profile.json"
    j_code, j_stdout, j_stderr = invoke_cli(
        [
            "profile",
            str(leak_path),
            "--target",
            "cortex_m7_512k",
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert j_code == 0, j_stderr
    payload = json.loads(j_stdout)
    validate_against_contract_schema(
        payload, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    prof = payload["data"]["profile"]
    assert prof["tflm_ops_list_version"] == expected_catalog.tflm_version
    assert prof["target_verdicts"][0]["target_name"] == "cortex_m7_512k"
    assert prof["target_verdicts"][0]["verdict"] == "FITS"
    assert prof["operators"][0]["classification"] == "OPTIMIZED"
    assert prof["operators"][1]["classification"] == "REFERENCE"
    assert "quantization_leak" in (prof["operators"][1]["remediation_hint"] or "")


def test_cli_profile_multi_target_divergent_verdicts_and_overrides(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Same model yields divergent verdicts across targets and responds to SRAM/margin flags."""
    sized_path = write_tflite_fixture(
        tmp_path / "sized_model.tflite",
        build_sized_target_model_bytes(activation_bytes=95_000, weight_bytes=16_384),
    )

    code, stdout_text, stderr_text = invoke_cli(
        [
            "profile",
            str(sized_path),
            "--target",
            "cortex_m4_64k",
            "--target",
            "cortex_m33_256k,at32f435zmt7",
            "--target",
            "cortex_m7_512k",
            "--output",
            str(tmp_path / "multi.profile.json"),
            "--json",
        ]
    )
    assert code == 0, stderr_text
    assert stderr_text == ""
    payload = json.loads(stdout_text)
    validate_against_contract_schema(
        payload, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    by_target = {tv["target_name"]: tv for tv in payload["data"]["profile"]["target_verdicts"]}
    assert by_target["cortex_m4_64k"]["verdict"] == "DOES_NOT_FIT"
    assert by_target["cortex_m4_64k"]["limiting_resource"] == "SRAM"
    assert by_target["cortex_m33_256k"]["verdict"] == "FITS_WITH_MARGIN"
    assert by_target["cortex_m33_256k"]["limiting_resource"] == "SRAM"
    assert by_target["at32f435zmt7"]["verdict"] == "FITS"
    assert by_target["cortex_m7_512k"]["verdict"] == "FITS"

    # --target all resolves every committed target profile
    all_code, all_stdout, all_err = invoke_cli(
        ["profile", str(sized_path), "--target", "all", "--json"]
    )
    assert all_code == 0, all_err
    all_payload = json.loads(all_stdout)
    all_names = {tv["target_name"] for tv in all_payload["data"]["profile"]["target_verdicts"]}
    assert {"cortex_m4_64k", "cortex_m33_256k", "cortex_m7_512k", "at32f435zmt7"}.issubset(
        all_names
    )

    # --reserved-sram-pct override shrinks usable AT32 SRAM below requirement -> DOES_NOT_FIT
    ovr_sram_code, ovr_sram_out, _ = invoke_cli(
        [
            "profile",
            str(sized_path),
            "--target",
            "at32f435zmt7",
            "--reserved-sram-pct",
            "65",
            "--json",
        ]
    )
    assert ovr_sram_code == 0
    ovr_sram_tv = json.loads(ovr_sram_out)["data"]["profile"]["target_verdicts"][0]
    assert ovr_sram_tv["verdict"] == "DOES_NOT_FIT"
    assert ovr_sram_tv["limiting_resource"] == "SRAM"

    # --margin-threshold-pct override tightens threshold -> FITS_WITH_MARGIN
    ovr_m_code, ovr_m_out, _ = invoke_cli(
        [
            "profile",
            str(sized_path),
            "--target",
            "at32f435zmt7",
            "--margin-threshold-pct",
            "50",
            "--json",
        ]
    )
    assert ovr_m_code == 0
    ovr_m_tv = json.loads(ovr_m_out)["data"]["profile"]["target_verdicts"][0]
    assert ovr_m_tv["verdict"] == "FITS_WITH_MARGIN"
    assert ovr_m_tv["verdict_label"] == "FITS WITH MARGIN <50%"


def test_pipeline_profile_cache_invalidates_on_target_or_override_change(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Changing --target or --reserved-sram-pct invalidates stage_input_hash cache cleanly."""
    ws = tiny_cnn_quantize_env.base
    run_id = "run_profile_cache_targets"
    conv = run_convert_stage(
        ws.model_id,
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv.ok is True, conv.error

    quant = run_quantize_stage(
        ws.model_id,
        modes=["int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert quant.ok is True, quant.error

    common_args = [
        "profile",
        ws.model_id,
        "--run",
        run_id,
        "--variant",
        "int8_full",
        "--zoo-dir",
        str(ws.zoo_dir),
        "--artifacts-dir",
        str(ws.artifacts_dir),
        "--workspace-dir",
        str(ws.workspace_root),
        "--json",
    ]
    c1, o1, e1 = invoke_cli([*common_args, "--target", "cortex_m7_512k"])
    assert c1 == 0, e1
    p1 = json.loads(o1)
    assert p1["data"]["manifest"]["parameters"]["cache_hit"] is False

    c2, o2, e2 = invoke_cli([*common_args, "--target", "cortex_m7_512k"])
    assert c2 == 0, e2
    p2 = json.loads(o2)
    assert p2["data"]["manifest"]["parameters"]["cache_hit"] is True

    c3, o3, e3 = invoke_cli([*common_args, "--target", "at32f435zmt7"])
    assert c3 == 0, e3
    p3 = json.loads(o3)
    validate_against_contract_schema(
        p3, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert p3["data"]["manifest"]["parameters"]["cache_hit"] is False
    assert p3["data"]["profile"]["target_verdicts"][0]["target_name"] == "at32f435zmt7"

    c4, o4, e4 = invoke_cli([*common_args, "--target", "at32f435zmt7", "--reserved-sram-pct", "35"])
    assert c4 == 0, e4
    p4 = json.loads(o4)
    assert p4["data"]["manifest"]["parameters"]["cache_hit"] is False


def test_unknown_target_and_corrupt_catalog_fail_atomically_zero_partials(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Unknown --target and corrupt --ops-catalog fail cleanly with zero partial artifacts."""
    valid_path = write_tflite_fixture(
        tmp_path / "valid_cnn.tflite",
        build_cnn_with_options_and_optional_bias_bytes(),
    )
    unknown_out = tmp_path / "unknown_target.profile.json"
    c1, out1, err1 = invoke_cli(
        [
            "profile",
            str(valid_path),
            "--target",
            "nonexistent_mcu",
            "--output",
            str(unknown_out),
            "--json",
        ]
    )
    assert c1 == 1
    assert err1 == ""
    assert not unknown_out.exists()
    assert not valid_path.with_suffix(".profile.json").exists()
    p1 = json.loads(out1)
    validate_against_contract_schema(
        p1, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert p1["ok"] is False
    assert p1["error"]["stage"] == "profile"
    assert "cortex_m7_512k" in p1["error"]["message"]
    assert "Traceback" not in p1["error"]["log_excerpt"]

    # Human mode writes actionable error to stderr with zero partial output
    c2, out2, err2 = invoke_cli(
        [
            "profile",
            str(valid_path),
            "--target",
            "nonexistent_mcu",
            "--output",
            str(unknown_out),
        ]
    )
    assert c2 == 1
    assert out2 == ""
    assert "ERROR [profile]" in err2
    assert "cortex_m7_512k" in err2
    assert "Traceback" not in err2
    assert not unknown_out.exists()

    # Corrupt catalog file via --ops-catalog writes zero partial outputs
    bad_catalog = tmp_path / "tflm_ops_corrupt.json"
    bad_catalog.write_text("{corrupt json", encoding="utf-8")
    cat_out = tmp_path / "cat_fail.profile.json"
    c3, out3, _ = invoke_cli(
        [
            "profile",
            str(valid_path),
            "--target",
            "cortex_m7_512k",
            "--ops-catalog",
            str(bad_catalog),
            "--output",
            str(cat_out),
            "--json",
        ]
    )
    assert c3 == 1
    assert not cat_out.exists()
    assert not valid_path.with_suffix(".profile.json").exists()
    p3 = json.loads(out3)
    validate_against_contract_schema(
        p3, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    assert p3["ok"] is False
    assert p3["error"]["stage"] == "profile"
    assert "Traceback" not in p3["error"]["log_excerpt"]


def test_cli_profile_zero_op_model_with_target_and_model_level_hazards(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """Zero-op CLI profiling with --target evaluates verdicts and surfaces model hazards."""
    zero_op_bytes = build_minimal_tflite_flatbuffer(
        tensors=[FlatBufferTensorSpec(name="dyn_i64", shape=[-1, 8], dtype="INT64")],
        operators=[],
        subgraph_inputs=[0],
        subgraph_outputs=[0],
        description="zero_op_hazards_cli",
    )
    model_path = write_tflite_fixture(tmp_path / "zero_op_hazards.tflite", zero_op_bytes)
    expected_catalog, _ = load_tflm_ops_catalog()

    code, stdout_text, stderr_text = invoke_cli(
        ["profile", str(model_path), "--target", "cortex_m7_512k"]
    )
    assert code == 0, stderr_text
    assert stderr_text == ""
    assert "MCU Target Fit Verdicts" in stdout_text
    assert "cortex_m7_512k" in stdout_text
    assert "FITS" in stdout_text
    assert expected_catalog.tflm_version in stdout_text
    assert "Model-level hazards:" in stdout_text
    assert "[dynamic_shape]" in stdout_text
    assert "[tensor_64bit]" in stdout_text
    assert "no operators" in stdout_text.lower()

    out_json = tmp_path / "zero_op_hazards.profile.json"
    j_code, j_stdout, j_stderr = invoke_cli(
        [
            "profile",
            str(model_path),
            "--target",
            "cortex_m7_512k",
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert j_code == 0, j_stderr
    assert j_stderr == ""
    envelope = json.loads(j_stdout)
    validate_against_contract_schema(
        envelope, "core-facade/schemas/cli-profile.schema.json", contracts_registry
    )
    prof = envelope["data"]["profile"]
    validate_against_contract_schema(
        prof, "run-record/schemas/profile.schema.json", contracts_registry
    )
    assert prof["operators"] == []
    assert prof["tflm_ops_list_version"] == expected_catalog.tflm_version
    assert len(prof["target_verdicts"]) == 1
    assert prof["target_verdicts"][0]["target_name"] == "cortex_m7_512k"
    assert prof["target_verdicts"][0]["verdict"] == "FITS"
    assert "Model-level hazards:" in prof["estimate_disclaimer"]
    assert "[dynamic_shape]" in prof["estimate_disclaimer"]
    assert "[tensor_64bit]" in prof["estimate_disclaimer"]
