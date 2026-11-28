"""Contract tests for produced core-facade Python API and CLI --json envelopes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from referencing import Registry

from edgeforge_core.cli import invoke_cli
from edgeforge_core.errors import EdgeForgeConvertError
from edgeforge_core.facade import doctor, get_evaluation, get_profile, list_models, run_stage
from edgeforge_core.ops_compat import load_tflm_ops_catalog
from edgeforge_core.provenance import (
    ArtifactDigest,
    GitProvenance,
    QuantizedVariantRecord,
    RunStageManifest,
    utc_now_iso,
)
from edgeforge_core.stages.convert import run_convert_stage
from edgeforge_core.stages.quantize import run_quantize_stage
from edgeforge_core.store import atomic_write_bytes, atomic_write_json, compute_bytes_sha256
from tests.conftest import (
    TinyCnnEvaluateWorkspace,
    TinyCnnQuantizeWorkspace,
    TinyCnnWorkspace,
    validate_against_contract_schema,
    write_test_manifest,
)
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_cnn_with_options_and_optional_bias_bytes,
    build_unsupported_builtin_op_bytes,
    write_tflite_fixture,
)


def test_facade_and_cli_convert_success_match_core_facade_schema(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('convert') and `edgeforge convert --json` conform to cli-convert.schema.json."""
    facade_payload = run_stage(
        tiny_cnn_env.model_id,
        "convert",
        run_id="run_facade_001",
        seed=42,
        workspace_root=tiny_cnn_env.workspace_root,
        zoo_root=tiny_cnn_env.zoo_dir,
        artifacts_root=tiny_cnn_env.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True

    code, stdout, stderr = invoke_cli(
        [
            "convert",
            tiny_cnn_env.model_id,
            "--seed",
            "42",
            "--run-id",
            "run_cli_002",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None


def test_cli_convert_failure_emits_valid_structured_error(
    tiny_cnn_env: TinyCnnWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """Unknown model IDs and failing conversion ops emit valid structured-error envelopes."""
    code, stdout, _ = invoke_cli(
        [
            "convert",
            "nonexistent_model",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code == 1
    unknown_payload = json.loads(stdout)
    validate_against_contract_schema(
        unknown_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        unknown_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert unknown_payload["error"]["stage"] == "zoo"
    assert tiny_cnn_env.model_id in unknown_payload["error"]["message"]

    write_test_manifest(
        zoo_dir=tiny_cnn_env.zoo_dir,
        model_id="broken_tflite_op_test",
        entrypoint="edgeforge_core.zoo.entrypoints:broken_tflite_op_test",
        weights_path=tiny_cnn_env.weights_path,
    )
    code_op, stdout_op, _ = invoke_cli(
        [
            "convert",
            "broken_tflite_op_test",
            "--zoo-dir",
            str(tiny_cnn_env.zoo_dir),
            "--artifacts-dir",
            str(tiny_cnn_env.artifacts_dir),
            "--workspace-dir",
            str(tiny_cnn_env.workspace_root),
            "--json",
        ]
    )
    assert code_op == 1
    op_payload = json.loads(stdout_op)
    validate_against_contract_schema(
        op_payload,
        "core-facade/schemas/cli-convert.schema.json",
        contracts_registry,
    )
    assert op_payload["ok"] is False
    assert op_payload["error"]["stage"] == "onnx_to_tflite_fp32"
    assert op_payload["error"]["op_name_if_known"] == "HardSwish"
    assert "Traceback" not in op_payload["error"]["log_excerpt"]


def test_doctor_and_zoo_list_match_core_facade_schemas(
    tiny_cnn_env: TinyCnnWorkspace,
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """doctor and zoo list (facade + CLI --json, ok + error) match core-facade schemas."""
    doc_facade = doctor()
    validate_against_contract_schema(
        doc_facade,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    assert doc_facade["ok"] is True

    code_doc, out_doc, err_doc = invoke_cli(["doctor", "--json"])
    assert code_doc == 0, err_doc
    doc_cli = json.loads(out_doc)
    validate_against_contract_schema(
        doc_cli,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    for tool_info in doc_cli["data"]["tools"].values():
        assert isinstance(tool_info["available"], bool)
        assert tool_info["version"] is None or isinstance(tool_info["version"], str)
    for chk in doc_cli["data"]["checks"]:
        assert chk["status"] in ("ok", "warn", "fail")

    missing_lock = tmp_path / "missing_toolchain.lock"
    code_bad_doc, out_bad_doc, _ = invoke_cli(
        ["doctor", "--toolchain-lock", str(missing_lock), "--json"]
    )
    assert code_bad_doc == 1
    bad_doc_payload = json.loads(out_bad_doc)
    validate_against_contract_schema(
        bad_doc_payload,
        "core-facade/schemas/cli-doctor.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_doc_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_doc_payload["error"]["stage"] == "doctor"

    listed = list_models(zoo_root=tiny_cnn_env.zoo_dir)
    assert len(listed) == 1 and listed[0]["id"] == tiny_cnn_env.model_id

    code_zoo, out_zoo, err_zoo = invoke_cli(
        ["zoo", "list", "--zoo-dir", str(tiny_cnn_env.zoo_dir), "--json"]
    )
    assert code_zoo == 0, err_zoo
    zoo_payload = json.loads(out_zoo)
    validate_against_contract_schema(
        zoo_payload,
        "core-facade/schemas/cli-zoo-list.schema.json",
        contracts_registry,
    )

    bad_zoo_dir = tmp_path / "bad_zoo"
    bad_zoo_dir.mkdir(parents=True, exist_ok=True)
    (bad_zoo_dir / "broken.yaml").write_text("schema_version: [unclosed\n", encoding="utf-8")
    code_bad_zoo, out_bad_zoo, _ = invoke_cli(
        ["zoo", "list", "--zoo-dir", str(bad_zoo_dir), "--json"]
    )
    assert code_bad_zoo == 1
    bad_zoo_payload = json.loads(out_bad_zoo)
    validate_against_contract_schema(
        bad_zoo_payload,
        "core-facade/schemas/cli-zoo-list.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_zoo_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_zoo_payload["error"]["stage"] == "zoo"


def test_facade_and_cli_quantize_match_core_facade_schema(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('quantize') and `edgeforge quantize --json` conform to cli-quantize v1.2.0."""
    ws = tiny_cnn_quantize_env.base
    conv = run_stage(
        ws.model_id,
        "convert",
        run_id="run_q_facade_001",
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    assert conv["ok"] is True

    facade_payload = run_stage(
        ws.model_id,
        "quantize",
        run_id="run_q_facade_001",
        modes=["fp16", "int8_dynamic", "int8_full"],
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True
    assert [v["variant"] for v in facade_payload["data"]["variants"]] == [
        "fp16",
        "int8_dynamic",
        "int8_full",
    ]

    code, stdout, stderr = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--modes",
            "fp16,int8_dynamic,int8_full,int8_full_floatio",
            "--run-id",
            "run_q_facade_001",
            "--seed",
            "42",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None
    assert [v["variant"] for v in cli_payload["data"]["variants"]] == [
        "fp16",
        "int8_dynamic",
        "int8_full",
        "int8_full_floatio",
    ]

    bad_code, bad_out, _ = invoke_cli(
        [
            "quantize",
            ws.model_id,
            "--modes",
            "fp32",
            "--run-id",
            "run_q_facade_001",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert bad_code == 1
    bad_payload = json.loads(bad_out)
    validate_against_contract_schema(
        bad_payload,
        "core-facade/schemas/cli-quantize.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_payload["ok"] is False
    assert bad_payload["error"]["stage"] == "quantize"


def test_facade_and_cli_evaluate_match_core_facade_schema(
    tiny_cnn_evaluate_env: TinyCnnEvaluateWorkspace,
    contracts_registry: Registry[Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_stage('evaluate'), get_evaluation, and `edgeforge evaluate --json` match v1.3.0."""
    ws = tiny_cnn_evaluate_env.base
    run_id = "run_eval_facade_001"
    monkeypatch.setenv("EDGEFORGE_TORCH_EXPORT_PYTHON", sys.executable)
    monkeypatch.setenv("EDGEFORGE_TF_CONVERT_PYTHON", sys.executable)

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
        modes=["fp16", "int8_dynamic", "int8_full"],
        run_id=run_id,
        seed=42,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
        tf_python=sys.executable,
    )
    assert quant.ok is True, quant.error

    facade_payload = run_stage(
        ws.model_id,
        "evaluate",
        run_id=run_id,
        workers=1,
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True
    assert facade_payload["error"] is None
    assert facade_payload["data"]["summary_path_rel"].endswith("summary.md")
    assert facade_payload["data"]["manifest"]["stage"] == "evaluate"

    fetched = get_evaluation(ws.model_id, run_id, artifacts_root=ws.artifacts_dir)
    validate_against_contract_schema(
        fetched,
        "run-record/schemas/evaluation.schema.json",
        contracts_registry,
    )
    assert fetched["run_id"] == run_id

    code, stdout, stderr = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run",
            run_id,
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None

    bad_code, bad_out, _ = invoke_cli(
        [
            "evaluate",
            ws.model_id,
            "--run",
            "run_missing_999",
            "--zoo-dir",
            str(ws.zoo_dir),
            "--artifacts-dir",
            str(ws.artifacts_dir),
            "--workspace-dir",
            str(ws.workspace_root),
            "--json",
        ]
    )
    assert bad_code == 1
    bad_payload = json.loads(bad_out)
    validate_against_contract_schema(
        bad_payload,
        "core-facade/schemas/cli-evaluate.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_payload["ok"] is False
    assert bad_payload["error"]["stage"] == "evaluate"
    assert "Traceback" not in bad_payload["error"]["log_excerpt"]

    with pytest.raises(EdgeForgeConvertError) as exc_info:
        get_evaluation(ws.model_id, "run_missing_999", artifacts_root=ws.artifacts_dir)
    validate_against_contract_schema(
        exc_info.value.structured_error.model_dump(mode="json"),
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert exc_info.value.structured_error.stage == "evaluate"


def test_facade_and_cli_profile_match_core_facade_schema(
    tiny_cnn_quantize_env: TinyCnnQuantizeWorkspace,
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('profile'), get_profile, and `edgeforge profile --json` match v1.4.0."""
    ws = tiny_cnn_quantize_env.base
    run_id = "run_profile_facade_001"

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

    expected_catalog, _ = load_tflm_ops_catalog()
    facade_payload = run_stage(
        ws.model_id,
        "profile",
        run_id=run_id,
        variant="int8_full",
        targets=["cortex_m7_512k", "at32f435zmt7"],
        workspace_root=ws.workspace_root,
        zoo_root=ws.zoo_dir,
        artifacts_root=ws.artifacts_dir,
    )
    validate_against_contract_schema(
        facade_payload,
        "core-facade/schemas/cli-profile.schema.json",
        contracts_registry,
    )
    assert facade_payload["ok"] is True
    assert facade_payload["error"] is None
    assert facade_payload["data"]["manifest"]["stage"] == "profile"
    assert (
        facade_payload["data"]["profile"]["tflm_ops_list_version"] == expected_catalog.tflm_version
    )
    assert [tv["target_name"] for tv in facade_payload["data"]["profile"]["target_verdicts"]] == [
        "cortex_m7_512k",
        "at32f435zmt7",
    ]

    fetched = get_profile(ws.model_id, run_id, "int8_full", artifacts_root=ws.artifacts_dir)
    validate_against_contract_schema(
        fetched,
        "run-record/schemas/profile.schema.json",
        contracts_registry,
    )
    assert fetched["run_id"] == run_id
    assert fetched["tflm_ops_list_version"] == expected_catalog.tflm_version
    assert len(fetched["target_verdicts"]) == 2

    with pytest.raises(EdgeForgeConvertError) as exc_info:
        get_profile(ws.model_id, "run_missing_999", "int8_full", artifacts_root=ws.artifacts_dir)
    validate_against_contract_schema(
        exc_info.value.structured_error.model_dump(mode="json"),
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert exc_info.value.structured_error.stage == "profile"

    # Standalone file profiling via CLI --target --json
    standalone_tflite = write_tflite_fixture(
        tmp_path / "standalone_cnn.tflite",
        build_cnn_with_options_and_optional_bias_bytes(),
    )
    out_json = tmp_path / "standalone.profile.json"
    code, stdout, stderr = invoke_cli(
        [
            "profile",
            str(standalone_tflite),
            "--target",
            "cortex_m7_512k",
            "--output",
            str(out_json),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_payload = json.loads(stdout)
    validate_against_contract_schema(
        cli_payload,
        "core-facade/schemas/cli-profile.schema.json",
        contracts_registry,
    )
    assert cli_payload["ok"] is True
    assert cli_payload["error"] is None
    assert cli_payload["data"]["profile"]["tflm_ops_list_version"] == expected_catalog.tflm_version
    assert [tv["target_name"] for tv in cli_payload["data"]["profile"]["target_verdicts"]] == [
        "cortex_m7_512k"
    ]

    # Malformed .tflite binary emits contract-valid structured error with 0 partial output
    bad_path = tmp_path / "broken.tflite"
    bad_path.write_bytes(b"NOT_A_VALID_TFLITE_BINARY")
    bad_out = tmp_path / "broken.profile.json"
    bad_code, bad_out_txt, _ = invoke_cli(
        ["profile", str(bad_path), "--output", str(bad_out), "--json"]
    )
    assert bad_code == 1
    assert not bad_out.exists()
    bad_payload = json.loads(bad_out_txt)
    validate_against_contract_schema(
        bad_payload,
        "core-facade/schemas/cli-profile.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_payload["ok"] is False
    assert bad_payload["error"]["stage"] == "profile"
    assert "Traceback" not in bad_payload["error"]["log_excerpt"]


def _seed_quantized_and_profiled_run(
    base_dir: Path,
    *,
    model_id: str,
    run_id: str,
    tflite_bytes: bytes,
) -> tuple[Path, Path, Path]:
    ws_root = base_dir / "ws"
    zoo_dir = ws_root / "zoo" / "models"
    art_dir = ws_root / "artifacts"
    weights_path = ws_root / "weights" / f"{model_id}.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(b"weights")

    write_test_manifest(
        zoo_dir=zoo_dir,
        model_id=model_id,
        entrypoint="tests.fixtures.tiny_cnn",
        weights_path=weights_path,
        default_modes=["int8_full"],
    )
    tflite_rel = f"artifacts/{model_id}/{run_id}/quantize/int8_full.tflite"
    atomic_write_bytes(ws_root / tflite_rel, tflite_bytes)
    sha256 = compute_bytes_sha256(tflite_bytes)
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
                size_bytes=len(tflite_bytes),
            )
        ],
        outputs=[
            ArtifactDigest(
                name="int8_full_tflite",
                path_rel=tflite_rel,
                sha256=sha256,
                size_bytes=len(tflite_bytes),
            )
        ],
        tool_versions={"edgeforge_core": "0.1.0"},
        parameters={"modes": ["int8_full"]},
        seed=42,
        git=GitProvenance(commit_sha="a" * 40, dirty=False),
        timestamp_utc=utc_now_iso(),
        duration_sec=0.01,
        variants=[
            QuantizedVariantRecord(
                variant="int8_full",
                tflite_path_rel=tflite_rel,
                model_sha256=sha256,
                file_size_bytes=len(tflite_bytes),
                compression_ratio=1.0,
                mcu_deployable=True,
                mcu_deployable_reason="Synthetic contract fixture",
                io_type="int8",
            )
        ],
    )
    atomic_write_json(
        art_dir / model_id / run_id / "quantize" / "manifest.json",
        q_manifest.model_dump(mode="json"),
    )
    prof_payload = run_stage(
        model_id,
        "profile",
        run_id=run_id,
        variant="int8_full",
        targets=["cortex_m7_512k"],
        workspace_root=ws_root,
        zoo_root=zoo_dir,
        artifacts_root=art_dir,
    )
    assert prof_payload["ok"] is True, prof_payload["error"]
    return ws_root, zoo_dir, art_dir


def test_facade_and_cli_export_match_core_facade_schema(
    tmp_path: Path,
    contracts_registry: Registry[Any],
) -> None:
    """run_stage('export') and `edgeforge export --json` conform to cli-export.schema.json."""
    # 1) MCU-READY export via Python facade
    ws_ready, zoo_ready, art_ready = _seed_quantized_and_profiled_run(
        tmp_path / "ready",
        model_id="tiny_ready",
        run_id="run_exp_ready_001",
        tflite_bytes=build_cmsis_nn_optimized_int8_bytes(),
    )
    ready_out = tmp_path / "ready_bundle.zip"
    facade_ready = run_stage(
        "tiny_ready",
        "export",
        run_id="run_exp_ready_001",
        mode="int8_full",
        out_path=ready_out,
        workspace_root=ws_ready,
        zoo_root=zoo_ready,
        artifacts_root=art_ready,
    )
    validate_against_contract_schema(
        facade_ready,
        "core-facade/schemas/cli-export.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        facade_ready["data"]["metadata"],
        "model-metadata/schemas/model-metadata.schema.json",
        contracts_registry,
    )
    assert facade_ready["ok"] is True
    assert facade_ready["error"] is None
    assert facade_ready["data"]["metadata"]["mcu_ready"] is True
    assert ready_out.is_file()

    # 2) NOT MCU-READY export via CLI --json
    ws_unsup, zoo_unsup, art_unsup = _seed_quantized_and_profiled_run(
        tmp_path / "unsup",
        model_id="tiny_unsup",
        run_id="run_exp_unsup_001",
        tflite_bytes=build_unsupported_builtin_op_bytes(),
    )
    unsup_out = tmp_path / "unsup_bundle.zip"
    code, stdout, stderr = invoke_cli(
        [
            "export",
            "tiny_unsup",
            "--run",
            "run_exp_unsup_001",
            "--mode",
            "int8_full",
            "--out",
            str(unsup_out),
            "--zoo-dir",
            str(zoo_unsup),
            "--artifacts-dir",
            str(art_unsup),
            "--workspace-dir",
            str(ws_unsup),
            "--json",
        ]
    )
    assert code == 0, stderr
    assert stderr == ""
    cli_unsup = json.loads(stdout)
    validate_against_contract_schema(
        cli_unsup,
        "core-facade/schemas/cli-export.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        cli_unsup["data"]["metadata"],
        "model-metadata/schemas/model-metadata.schema.json",
        contracts_registry,
    )
    assert cli_unsup["ok"] is True
    assert cli_unsup["data"]["metadata"]["mcu_ready"] is False
    assert len(cli_unsup["data"]["metadata"]["mcu_ready_reasons"]) >= 1

    # 3) Structured error envelope via CLI --json
    bad_code, bad_stdout, _ = invoke_cli(
        [
            "export",
            "tiny_ready",
            "--run",
            "run_missing_999",
            "--mode",
            "int8_full",
            "--out",
            str(tmp_path / "missing.zip"),
            "--zoo-dir",
            str(zoo_ready),
            "--artifacts-dir",
            str(art_ready),
            "--workspace-dir",
            str(ws_ready),
            "--json",
        ]
    )
    assert bad_code == 1
    bad_payload = json.loads(bad_stdout)
    validate_against_contract_schema(
        bad_payload,
        "core-facade/schemas/cli-export.schema.json",
        contracts_registry,
    )
    validate_against_contract_schema(
        bad_payload["error"],
        "core-facade/schemas/structured-error.schema.json",
        contracts_registry,
    )
    assert bad_payload["ok"] is False
    assert bad_payload["data"] is None
    assert bad_payload["error"]["stage"] == "export"
    assert "Traceback" not in bad_payload["error"]["log_excerpt"]
