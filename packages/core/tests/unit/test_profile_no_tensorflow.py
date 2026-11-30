"""Tests proving TensorFlow is neither importable nor imported during static profiling."""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from edgeforge_core.cli import invoke_cli
from edgeforge_core.tflite_flatbuffer import (
    inspect_tflite_bytes,
    inspect_tflite_flatbuffer,
    verify_quantized_tflite,
)
from tests.fixtures.tflite_graphs import (
    build_cmsis_nn_optimized_int8_bytes,
    build_cnn_with_options_and_optional_bias_bytes,
    build_concat_branch_unaligned_bytes,
    build_custom_and_extended_ops_bytes,
    build_linear_chain_unaligned_bytes,
    build_residual_branch_bytes,
    write_tflite_fixture,
)

FORBIDDEN_TF_MODULES: frozenset[str] = frozenset(
    {
        "tensorflow",
        "tflite_runtime",
        "tf_lite",
        "ai_edge_litert",
    }
)


class _ForbiddenImportBlocker(MetaPathFinder):
    """Meta-path import hook that blocks forbidden TensorFlow/LiteRT imports."""

    def __init__(self, blocked_roots: frozenset[str]) -> None:
        self._blocked_roots = blocked_roots

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        _ = path
        _ = target
        top_pkg = fullname.split(".", 1)[0]
        if top_pkg in self._blocked_roots:
            raise ModuleNotFoundError(
                f"Blocked forbidden TensorFlow/LiteRT import during profiling test: {fullname!r}",
                name=fullname,
            )
        return None


def _present_forbidden_modules() -> list[str]:
    found: list[str] = []
    for mod_name in sys.modules:
        top_pkg = mod_name.split(".", 1)[0]
        if top_pkg in FORBIDDEN_TF_MODULES:
            found.append(mod_name)
    return sorted(found)


@contextmanager
def _block_tensorflow_imports() -> Iterator[None]:
    blocker = _ForbiddenImportBlocker(FORBIDDEN_TF_MODULES)
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)


def test_tensorflow_is_not_installed_and_import_trap_blocks_all_forbidden_modules() -> None:
    """Verify forbidden TensorFlow/LiteRT modules are unloaded and blocked by the import trap."""
    assert _present_forbidden_modules() == []

    with _block_tensorflow_imports():
        for mod_name in sorted(FORBIDDEN_TF_MODULES):
            with pytest.raises(ModuleNotFoundError):
                importlib.util.find_spec(mod_name)
            with pytest.raises(ImportError):
                importlib.import_module(mod_name)

    assert _present_forbidden_modules() == []


def test_flatbuffer_parsing_and_fixtures_never_import_tensorflow(tmp_path: Path) -> None:
    """Static FlatBuffer decoding and verification succeed with zero TensorFlow imports."""
    assert _present_forbidden_modules() == []

    with _block_tensorflow_imports():
        raw_models = [
            ("linear.tflite", build_linear_chain_unaligned_bytes()),
            ("residual.tflite", build_residual_branch_bytes()),
            ("concat.tflite", build_concat_branch_unaligned_bytes()),
            ("cnn.tflite", build_cnn_with_options_and_optional_bias_bytes()),
            ("custom_ext.tflite", build_custom_and_extended_ops_bytes()),
        ]
        for filename, raw_bytes in raw_models:
            insp_mem = inspect_tflite_bytes(raw_bytes)
            assert insp_mem.schema_version == 3
            path = write_tflite_fixture(tmp_path / filename, raw_bytes)
            insp_disk = inspect_tflite_flatbuffer(path)
            assert insp_disk.model_sha256 == insp_mem.model_sha256

        cnn_path = tmp_path / "cnn.tflite"
        quant_rep = verify_quantized_tflite(
            cnn_path,
            mode="int8_full",
            manifest_io_type="int8",
            leak_policy="fail",
        )
        assert quant_rep.status == "passed"

    assert _present_forbidden_modules() == []


def test_arena_estimator_never_imports_tensorflow(tmp_path: Path) -> None:
    """Static arena estimation executes without importing TensorFlow/LiteRT."""
    assert _present_forbidden_modules() == []
    with _block_tensorflow_imports():
        model_path = write_tflite_fixture(
            tmp_path / "cnn.tflite",
            build_cnn_with_options_and_optional_bias_bytes(),
        )
        inspection = inspect_tflite_flatbuffer(model_path)
        estimator_mod: Any = importlib.import_module("edgeforge_core.arena_estimator")
        result = estimator_mod.estimate_tensor_arena(inspection)
        assert result.lower_bound_bytes <= result.planned_bytes

    assert _present_forbidden_modules() == []


def test_run_stage_and_cli_profile_never_import_tensorflow(tmp_path: Path) -> None:
    """run_stage('profile') and `edgeforge profile` execute cleanly without TensorFlow."""
    assert _present_forbidden_modules() == []
    with _block_tensorflow_imports():
        model_path = write_tflite_fixture(
            tmp_path / "model.tflite",
            build_cnn_with_options_and_optional_bias_bytes(),
        )
        facade_mod: Any = importlib.import_module("edgeforge_core.facade")
        envelope = facade_mod.run_stage(
            "model",
            "profile",
            model_path=model_path,
            artifacts_root=tmp_path / "artifacts",
            workspace_root=tmp_path,
        )
        assert envelope["ok"] is True

        out_json = tmp_path / "cli.profile.json"
        exit_code, stdout_text, stderr_text = invoke_cli(
            ["profile", str(model_path), "--json", "--output", str(out_json)]
        )
        assert exit_code == 0, stderr_text
        cli_payload = json.loads(stdout_text)
        assert cli_payload["ok"] is True

    assert _present_forbidden_modules() == []


def test_target_verdicts_and_ops_compat_never_import_tensorflow(tmp_path: Path) -> None:
    """MCU target resolution, verdicts, and operator compatibility run without TensorFlow."""
    assert _present_forbidden_modules() == []

    with _block_tensorflow_imports():
        mcu_mod: Any = importlib.import_module("edgeforge_core.mcu_targets")
        verdict_mod: Any = importlib.import_module("edgeforge_core.verdict")
        compat_mod: Any = importlib.import_module("edgeforge_core.ops_compat")
        estimator_mod: Any = importlib.import_module("edgeforge_core.arena_estimator")
        facade_mod: Any = importlib.import_module("edgeforge_core.facade")

        target_m7, _ = mcu_mod.load_mcu_target_by_name("cortex_m7_512k")
        target_at32, _ = mcu_mod.load_mcu_target_by_name("at32f435zmt7")
        catalog, catalog_sha256 = compat_mod.load_tflm_ops_catalog()

        model_path = write_tflite_fixture(
            tmp_path / "opt_cnn.tflite",
            build_cmsis_nn_optimized_int8_bytes(),
        )
        inspection = inspect_tflite_flatbuffer(model_path)
        compat = compat_mod.analyze_model_compatibility(
            inspection,
            catalog=catalog,
            catalog_sha256=catalog_sha256,
            targets=[target_m7, target_at32],
            variant="int8_full",
        )
        assert compat.counts_by_classification["OPTIMIZED"] == 4

        arena = estimator_mod.estimate_tensor_arena(inspection)
        verdicts = verdict_mod.evaluate_targets(
            [target_m7, target_at32],
            flash_used_bytes=inspection.file_size_bytes,
            arena=arena,
        )
        assert [v.verdict for v in verdicts] == ["FITS", "FITS"]

        facade_env = facade_mod.run_stage(
            "opt_cnn",
            "profile",
            model_path=model_path,
            targets=["cortex_m4_64k", "at32f435zmt7", "cortex_m7_512k"],
            artifacts_root=tmp_path / "artifacts",
            workspace_root=tmp_path,
        )
        assert facade_env["ok"] is True
        f_prof = facade_env["data"]["profile"]
        assert f_prof["tflm_ops_list_version"] == catalog.tflm_version
        assert len(f_prof["target_verdicts"]) == 3
        assert all(op["classification"] == "OPTIMIZED" for op in f_prof["operators"])

        out_json = tmp_path / "opt_cnn.profile.json"
        exit_code, stdout_text, stderr_text = invoke_cli(
            [
                "profile",
                str(model_path),
                "--target",
                "cortex_m7_512k",
                "--target",
                "at32f435zmt7",
                "--json",
                "--output",
                str(out_json),
            ]
        )
        assert exit_code == 0, stderr_text
        cli_payload = json.loads(stdout_text)
        assert cli_payload["ok"] is True
        c_prof = cli_payload["data"]["profile"]
        assert c_prof["tflm_ops_list_version"] == catalog.tflm_version
        assert len(c_prof["target_verdicts"]) == 2
        assert all(op["classification"] == "OPTIMIZED" for op in c_prof["operators"])

    assert _present_forbidden_modules() == []
