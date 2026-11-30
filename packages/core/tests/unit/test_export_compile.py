"""Host g++ and optional ARM Cortex-M4 compile tests for exported C/C++ artifacts (US2)."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from edgeforge_core.arena_estimator import estimate_tensor_arena
from edgeforge_core.export_codegen import (
    build_model_symbol_name,
    render_model_data_cc,
    render_model_data_h,
    render_ops_resolver_h,
)
from edgeforge_core.export_metadata import build_model_metadata
from edgeforge_core.manifest import load_zoo_model_by_id
from edgeforge_core.ops_compat import (
    analyze_model_compatibility,
    discover_default_catalog_path,
    load_tflm_ops_catalog,
)
from edgeforge_core.profile_report import build_profile_report
from edgeforge_core.tflite_flatbuffer import (
    FlatBufferOperatorSpec,
    FlatBufferTensorSpec,
    build_minimal_tflite_flatbuffer,
    inspect_tflite_flatbuffer,
)
from tests.fixtures.tflite_graphs import (
    build_unsupported_builtin_op_bytes,
    build_zero_op_passthrough_bytes,
)


def _write_generated_c_pair(tmp_path: Path) -> tuple[Path, Path, str, bytes]:
    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="input_0",
                shape=[1, 8, 8, 3],
                dtype="INT8",
                scales=[0.007843137718737125],
                zero_points=[-1],
            ),
            FlatBufferTensorSpec(
                name="output_0",
                shape=[1, 8, 8, 3],
                dtype="INT8",
                scales=[0.00390625],
                zero_points=[-128],
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[1],
        description="compile_test_fixture",
    )
    sha256 = hashlib.sha256(raw).hexdigest()
    symbol = build_model_symbol_name("mobilenetv2_035_96", "int8_full")
    h_path = tmp_path / "model_data.h"
    cc_path = tmp_path / "model_data.cc"
    h_path.write_text(
        render_model_data_h(
            symbol_name=symbol,
            model_sha256=sha256,
            tool_version="0.1.0",
            generated_date="2026-11-27T16:00:00Z",
        ),
        encoding="utf-8",
    )
    cc_path.write_text(
        render_model_data_cc(
            tflite_bytes=raw,
            symbol_name=symbol,
            model_sha256=sha256,
            tool_version="0.1.0",
            generated_date="2026-11-27T16:00:00Z",
        ),
        encoding="utf-8",
    )
    return h_path, cc_path, symbol, raw


def test_host_gxx_compiles_model_data_and_verifies_alignment_and_bytes(tmp_path: Path) -> None:
    """Generated model_data.cc/.h compiles with host g++ and passes alignment/length checks."""
    gxx = shutil.which("g++")
    assert gxx is not None, "Host g++ compiler must be installed for C-array compile verification"

    _, cc_path, symbol, raw = _write_generated_c_pair(tmp_path)
    obj_path = tmp_path / "model_data.o"

    res = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [gxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-c", str(cc_path), "-o", str(obj_path)],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"g++ failed: {res.stderr}"
    assert obj_path.is_file()

    # Verify toolchain MODEL_DATA_SECTION macro override compiles cleanly
    sec_obj = tmp_path / "model_data_sec.o"
    res_sec = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [
            gxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            '-DMODEL_DATA_SECTION=__attribute__((section(".rodata")))',
            "-c",
            str(cc_path),
            "-o",
            str(sec_obj),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_sec.returncode == 0, f"g++ section override failed: {res_sec.stderr}"

    # Compile and run a small C++17 consumer harness checking 16-byte alignment & exact bytes
    harness_cc = tmp_path / "check_harness.cc"
    harness_bin = tmp_path / "check_harness"
    harness_cc.write_text(
        f"""
#include <cstdint>
#include <cstdio>
#include "model_data.h"

int main() {{
    const uintptr_t addr = reinterpret_cast<uintptr_t>({symbol});
    if ((addr % 16u) != 0u) {{
        std::fprintf(stderr, "Unaligned pointer: %zu\\n", static_cast<size_t>(addr));
        return 2;
    }}
    if ({symbol}_len != {len(raw)}u) {{
        std::fprintf(stderr, "Length mismatch: %u\\n", {symbol}_len);
        return 3;
    }}
    if ({symbol}[0] != 0x{raw[0]:02x}u || {symbol}[{len(raw) - 1}] != 0x{raw[-1]:02x}u) {{
        std::fprintf(stderr, "Byte boundary mismatch\\n");
        return 4;
    }}
    return 0;
}}
""".lstrip(),
        encoding="utf-8",
    )
    link_res = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [
            gxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            str(harness_cc),
            str(cc_path),
            "-o",
            str(harness_bin),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert link_res.returncode == 0, f"g++ harness build failed: {link_res.stderr}"

    run_res = subprocess.run(  # noqa: S603 - compiled test harness binary
        [str(harness_bin)],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, f"harness failed: {run_res.stderr}"


def test_host_gxx_compiles_model_ops_resolver_against_tflm_mock_header(tmp_path: Path) -> None:
    """Generated model_ops_resolver.h compiles cleanly against a minimal TFLM resolver mock."""
    gxx = shutil.which("g++")
    assert gxx is not None, "Host g++ compiler must be installed"

    raw = build_minimal_tflite_flatbuffer(
        tensors=[
            FlatBufferTensorSpec(
                name="in0", shape=[1, 8], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="mid", shape=[1, 8], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
            FlatBufferTensorSpec(
                name="out0", shape=[1, 8], dtype="INT8", scales=[0.05], zero_points=[0]
            ),
        ],
        operators=[
            FlatBufferOperatorSpec(opcode_name="RELU", inputs=[0], outputs=[1]),
            FlatBufferOperatorSpec(opcode_name="SOFTMAX", inputs=[1], outputs=[2]),
        ],
        subgraph_inputs=[0],
        subgraph_outputs=[2],
        description="resolver_compile_fixture",
    )
    tflite_path = tmp_path / "model.tflite"
    tflite_path.write_bytes(raw)
    inspection = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(inspection)
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    compat = analyze_model_compatibility(
        inspection, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    profile = build_profile_report(
        inspection=inspection,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id="run_res_001",
        variant="int8_full",
        compatibility=compat,
    )
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")
    metadata = build_model_metadata(
        inspection=inspection,
        profile=profile,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )

    resolver_h = tmp_path / "model_ops_resolver.h"
    resolver_h.write_text(render_ops_resolver_h(metadata), encoding="utf-8")

    # Minimal mock of tensorflow/lite/micro/micro_mutable_op_resolver.h
    mock_dir = tmp_path / "mock_tflm" / "tensorflow" / "lite" / "micro"
    mock_dir.mkdir(parents=True, exist_ok=True)
    (mock_dir / "micro_mutable_op_resolver.h").write_text(
        """
#ifndef MOCK_TFLM_MICRO_MUTABLE_OP_RESOLVER_H_
#define MOCK_TFLM_MICRO_MUTABLE_OP_RESOLVER_H_
enum TfLiteStatus { kTfLiteOk = 0, kTfLiteError = 1 };
namespace tflite {
template <unsigned int tOpCount>
class MicroMutableOpResolver {
 public:
  static constexpr unsigned int kOpCount = tOpCount;
  TfLiteStatus AddRelu() { return kTfLiteOk; }
  TfLiteStatus AddSoftmax() { return kTfLiteOk; }
};
}  // namespace tflite
#endif
""".lstrip(),
        encoding="utf-8",
    )

    test_cc = tmp_path / "test_resolver.cc"
    test_cc.write_text(
        """
#include "model_ops_resolver.h"
int main() {
    edgeforge::ModelOpResolver resolver;
    static_assert(edgeforge::ModelOpResolver::kOpCount == 2u, "Expected exact op count");
    return edgeforge::RegisterModelOps(resolver) == kTfLiteOk ? 0 : 1;
}
""".lstrip(),
        encoding="utf-8",
    )

    res = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [
            gxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            f"-I{tmp_path / 'mock_tflm'}",
            str(test_cc),
            "-o",
            str(tmp_path / "test_resolver"),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Resolver compile failed: {res.stderr}"


@pytest.mark.arm_compile
@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None,
    reason="arm-none-eabi-gcc cross-compiler not installed",
)
def test_arm_none_eabi_gcc_compiles_model_data_for_cortex_m4(tmp_path: Path) -> None:
    """Generated model_data.cc/.h compiles cleanly with arm-none-eabi-gcc -mcpu=cortex-m4."""
    arm_gcc = shutil.which("arm-none-eabi-gcc")
    assert arm_gcc is not None

    _, cc_path, _, _ = _write_generated_c_pair(tmp_path)
    obj_path = tmp_path / "model_data_m4.o"

    res = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [
            arm_gcc,
            "-mcpu=cortex-m4",
            "-mthumb",
            "-x",
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(cc_path),
            "-o",
            str(obj_path),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"arm-none-eabi-gcc failed: {res.stderr}"
    assert obj_path.is_file()


@pytest.mark.parametrize(
    ("case_name", "raw_bytes_fn"),
    [
        ("zero_op_passthrough", build_zero_op_passthrough_bytes),
        ("all_unsupported", build_unsupported_builtin_op_bytes),
    ],
)
def test_host_gxx_compiles_zero_supported_op_resolver_header(
    tmp_path: Path,
    case_name: str,
    raw_bytes_fn: Callable[[], bytes],
) -> None:
    """Zero-op and all-unsupported models generate valid MicroMutableOpResolver<1> headers."""
    gxx = shutil.which("g++")
    assert gxx is not None, "Host g++ compiler must be installed"

    tflite_path = tmp_path / f"{case_name}.tflite"
    tflite_path.write_bytes(raw_bytes_fn())
    inspection = inspect_tflite_flatbuffer(tflite_path)
    arena = estimate_tensor_arena(inspection)
    catalog, catalog_sha256 = load_tflm_ops_catalog(discover_default_catalog_path())
    compat = analyze_model_compatibility(
        inspection, catalog=catalog, catalog_sha256=catalog_sha256, variant="int8_full"
    )
    profile = build_profile_report(
        inspection=inspection,
        arena=arena,
        model_id="mobilenetv2_035_96",
        run_id=f"run_{case_name}",
        variant="int8_full",
        compatibility=compat,
    )
    manifest, _ = load_zoo_model_by_id("mobilenetv2_035_96")
    metadata = build_model_metadata(
        inspection=inspection,
        profile=profile,
        manifest=manifest,
        catalog=catalog,
        generated_at_utc="2026-11-27T16:00:00Z",
        tool_version="0.1.0",
    )

    (tmp_path / "model_ops_resolver.h").write_text(
        render_ops_resolver_h(metadata), encoding="utf-8"
    )
    mock_dir = tmp_path / "mock_tflm" / "tensorflow" / "lite" / "micro"
    mock_dir.mkdir(parents=True, exist_ok=True)
    (mock_dir / "micro_mutable_op_resolver.h").write_text(
        """
#ifndef MOCK_TFLM_MICRO_MUTABLE_OP_RESOLVER_H_
#define MOCK_TFLM_MICRO_MUTABLE_OP_RESOLVER_H_
enum TfLiteStatus { kTfLiteOk = 0, kTfLiteError = 1 };
namespace tflite {
template <unsigned int tOpCount>
class MicroMutableOpResolver {
 public:
  static constexpr unsigned int kOpCount = tOpCount;
};
}  // namespace tflite
#endif
""".lstrip(),
        encoding="utf-8",
    )

    test_cc = tmp_path / f"test_{case_name}.cc"
    test_cc.write_text(
        """
#include "model_ops_resolver.h"
int main() {
    edgeforge::ModelOpResolver resolver;
    static_assert(edgeforge::ModelOpResolver::kOpCount == 1u, "Expected safe floor capacity 1");
    return edgeforge::RegisterModelOps(resolver) == kTfLiteOk ? 0 : 1;
}
""".lstrip(),
        encoding="utf-8",
    )

    res = subprocess.run(  # noqa: S603 - explicit executable + argument list
        [
            gxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            f"-I{tmp_path / 'mock_tflm'}",
            str(test_cc),
            "-o",
            str(tmp_path / f"test_{case_name}"),
        ],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Resolver compile failed for {case_name}: {res.stderr}"
