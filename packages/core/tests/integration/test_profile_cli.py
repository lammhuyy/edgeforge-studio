"""Integration tests for `edgeforge profile` standalone CLI, pipeline run, and error isolation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from tests.conftest import TinyCnnQuantizeWorkspace, validate_against_contract_schema
from tests.fixtures.tflite_graphs import (
    build_cnn_with_options_and_optional_bias_bytes,
    build_linear_chain_unaligned_bytes,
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
        torch_python=sys.executable,
        tf_python=sys.executable,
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
        tf_python=sys.executable,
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
