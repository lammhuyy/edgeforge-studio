"""Unit tests for the C++ TFLM operator catalog generator and bundled catalog."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from scripts.generate_tflm_ops import (
    compute_catalog_sha256,
    generate_catalog_from_tflm_tree,
)
from scripts.generate_tflm_ops import main as generator_main

from edgeforge_core.ops_compat import TflmOpsCatalog, load_tflm_ops_catalog

TESTS_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_TFLM_ROOT = TESTS_ROOT / "fixtures" / "tflm_tree"


def test_parse_fixture_tree_ops_and_cmsis_nn() -> None:
    """Fixture C++ tree parses all builtins, excludes AddCustom, and captures CMSIS-NN metadata."""
    payload = generate_catalog_from_tflm_tree(FIXTURE_TFLM_ROOT)
    catalog = TflmOpsCatalog.model_validate(payload)

    assert catalog.schema_version == "1.0.0"
    assert catalog.tflm_version == "tflm-fixture-2025.01"
    assert catalog.tflm_commit == "fixture-tree"
    assert catalog.generator_script == "scripts/generate_tflm_ops.py"
    assert re.fullmatch(r"[0-9a-f]{64}", catalog.source_files_sha256)
    assert len(catalog.tflm_supported_ops) == 22
    assert len(catalog.cmsis_nn_ops) == 8
    assert "NON_MAX_SUPPRESSION_V4" not in catalog.tflm_supported_ops
    assert "CUSTOM" not in catalog.tflm_supported_ops

    for agnostic_op in ("RESHAPE", "SQUEEZE", "BROADCAST_TO", "SHAPE"):
        assert catalog.tflm_supported_ops[agnostic_op].supported_dtypes == []
    for bool_op in ("LOGICAL_AND", "LOGICAL_OR"):
        assert catalog.tflm_supported_ops[bool_op].supported_dtypes == ["BOOL"]
    assert catalog.tflm_supported_ops["CONV_2D"].resolver_method == "AddConv2D"

    conv_cmsis = catalog.cmsis_nn_ops["CONV_2D"]
    assert conv_cmsis.requires_dsp is True
    assert conv_cmsis.requires_symmetric_weights is True
    assert "INT4" in conv_cmsis.supported_weight_dtypes
    assert "INT8" in conv_cmsis.supported_weight_dtypes
    assert "INT32" in conv_cmsis.supported_bias_dtypes
    assert len(conv_cmsis.constraint_notes) >= 1

    for weightless_op in ("AVERAGE_POOL_2D", "MAX_POOL_2D", "ADD", "MUL", "SOFTMAX"):
        entry = catalog.cmsis_nn_ops[weightless_op]
        assert entry.supported_weight_dtypes == []
        assert entry.supported_bias_dtypes == []
        assert entry.requires_dsp is True


def test_generator_regeneration_is_byte_identical(tmp_path: Path) -> None:
    """Running scripts/generate_tflm_ops.py twice emits byte-identical JSON catalogs."""
    out_dir_a = tmp_path / "run_a"
    out_dir_b = tmp_path / "run_b"

    rc_a = generator_main(["--tflm-root", str(FIXTURE_TFLM_ROOT), "--output-dir", str(out_dir_a)])
    rc_b = generator_main(["--tflm-root", str(FIXTURE_TFLM_ROOT), "--output-dir", str(out_dir_b)])
    assert rc_a == 0
    assert rc_b == 0

    file_a = out_dir_a / "tflm_ops_tflm-fixture-2025.01.json"
    file_b = out_dir_b / "tflm_ops_tflm-fixture-2025.01.json"
    assert file_a.is_file()
    assert file_b.is_file()
    assert file_a.read_bytes() == file_b.read_bytes()

    payload_a = json.loads(file_a.read_text(encoding="utf-8"))
    payload_b = json.loads(file_b.read_text(encoding="utf-8"))
    assert compute_catalog_sha256(payload_a) == compute_catalog_sha256(payload_b)


def test_generator_rejects_invalid_tree_and_missing_version(tmp_path: Path) -> None:
    """Missing headers/dirs or missing version metadata fails loudly with clear errors."""
    with pytest.raises(FileNotFoundError, match="micro_mutable_op_resolver.h"):
        generate_catalog_from_tflm_tree(tmp_path)

    micro_dir = tmp_path / "tensorflow" / "lite" / "micro"
    micro_dir.mkdir(parents=True)
    resolver = micro_dir / "micro_mutable_op_resolver.h"
    resolver.write_text(
        "class MicroMutableOpResolver { TfLiteStatus AddRelu() { "
        "return AddBuiltin(BuiltinOperator_RELU, Register_RELU(), ParseRelu); } "
        "TfLiteStatus AddAbs() { "
        "return AddBuiltin(BuiltinOperator_ABS, Register_ABS(), ParseAbs); } };\n",
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="kernels directory"):
        generate_catalog_from_tflm_tree(tmp_path)

    (micro_dir / "kernels").mkdir()
    with pytest.raises(ValueError, match="Unable to determine TFLM version"):
        generate_catalog_from_tflm_tree(tmp_path)

    (micro_dir / "kernels" / "activations.cc").write_text(
        "TFLMRegistration Register_RELU() { return tflite::micro::RegisterOp(nullptr, nullptr, "
        "nullptr); }\n",
        encoding="utf-8",
    )
    payload = generate_catalog_from_tflm_tree(tmp_path, tflm_version="custom-1.0")
    validated = TflmOpsCatalog.model_validate(payload)
    assert validated.tflm_version == "custom-1.0"
    assert "RELU" in validated.tflm_supported_ops
    assert validated.tflm_supported_ops["ABS"].supported_dtypes == []
    assert (
        validated.tflm_supported_ops["ABS"].reference_source
        == "tensorflow/lite/micro/micro_mutable_op_resolver.h"
    )


def test_bundled_upstream_catalog_validates_and_matches_constraints() -> None:
    """The committed upstream catalog in edgeforge_core/data/ validates against TflmOpsCatalog."""
    catalog, catalog_sha256 = load_tflm_ops_catalog()

    assert re.fullmatch(r"[0-9a-f]{64}", catalog_sha256)
    assert re.fullmatch(r"[0-9a-f]{40}", catalog.tflm_commit)
    assert len(catalog.tflm_supported_ops) >= 50
    assert len(catalog.cmsis_nn_ops) >= 10

    expected_ops = {
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "FULLY_CONNECTED",
        "AVERAGE_POOL_2D",
        "MAX_POOL_2D",
        "ADD",
        "MUL",
        "SOFTMAX",
        "RELU",
        "RESHAPE",
        "CONCATENATION",
        "QUANTIZE",
        "DEQUANTIZE",
        "SQUEEZE",
        "LOGICAL_AND",
        "LOGICAL_OR",
        "BROADCAST_TO",
        "SHAPE",
    }
    assert expected_ops.issubset(catalog.tflm_supported_ops)
    assert "NON_MAX_SUPPRESSION_V4" not in catalog.tflm_supported_ops

    for agnostic_op in (
        "SQUEEZE",
        "RESHAPE",
        "BROADCAST_TO",
        "SHAPE",
        "CALL_ONCE",
        "VAR_HANDLE",
        "WHILE",
    ):
        assert catalog.tflm_supported_ops[agnostic_op].supported_dtypes == []
    for bool_op in ("LOGICAL_AND", "LOGICAL_OR"):
        assert catalog.tflm_supported_ops[bool_op].supported_dtypes == ["BOOL"]

    conv = catalog.cmsis_nn_ops["CONV_2D"]
    assert "arm_convolve_wrapper_s8" in conv.cmsis_nn_apis
    assert conv.requires_symmetric_weights is True
    assert conv.requires_dsp is True
    assert catalog.cmsis_nn_ops["FULLY_CONNECTED"].requires_symmetric_weights is False

    for entry in catalog.cmsis_nn_ops.values():
        assert "FLOAT32" not in entry.supported_dtypes
        assert "FLOAT32" not in entry.supported_weight_dtypes
        assert "FLOAT32" not in entry.supported_bias_dtypes
