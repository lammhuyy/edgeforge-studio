"""Static AST boundary, security, and strict-typing verification tests."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

from tests.conftest import PACKAGE_ROOT

SRC_ROOT = PACKAGE_ROOT / "src" / "edgeforge_core"
TESTS_ROOT = PACKAGE_ROOT / "tests"

FORBIDDEN_WEB_MODULES = {
    "fastapi",
    "starlette",
    "uvicorn",
    "flask",
    "django",
    "aiohttp",
    "httpx",
    "edgeforge_api",
    "edgeforge_edge",
    "web",
}

FORBIDDEN_ORCHESTRATOR_ML_MODULES = {
    "torch",
    "torchvision",
    "ultralytics",
    "tensorflow",
    "ai_edge_litert",
    "tflite_runtime",
    "tf_lite",
    "onnx2tf",
    "onnx",
    "onnxruntime",
}

REQUIRED_TF_FREE_QUANTIZE_MODULES = (
    "tflite_flatbuffer.py",
    "calibration.py",
    "quantize_math.py",
    "quantize_collapse.py",
    "stages/quantize.py",
)

REQUIRED_TF_FREE_EVALUATE_MODULES = (
    "eval_metrics.py",
    "eval_dataset.py",
    "detect_dataset.py",
    "detect_metrics.py",
    "detect_postprocess.py",
    "stages/evaluate.py",
)

REQUIRED_TF_FREE_PROFILE_MODULES = (
    "tflite_flatbuffer.py",
    "arena_estimator.py",
    "profile_report.py",
    "stages/profile.py",
    "mcu_targets.py",
    "verdict.py",
    "ops_compat.py",
)

REQUIRED_TF_FREE_EXPORT_MODULES = (
    "export_metadata.py",
    "export_codegen.py",
    "export_bundle.py",
    "stages/export.py",
)

REQUIRED_STRICT_TYPED_PROFILE_TESTS = (
    "fixtures/tflite_graphs.py",
    "unit/test_arena_estimator.py",
    "unit/test_profile_no_tensorflow.py",
    "unit/test_profile_report.py",
    "unit/test_mcu_targets.py",
    "unit/test_verdict.py",
    "unit/test_tflm_ops_generator.py",
    "unit/test_ops_compat.py",
    "contract/test_zoo_manifest_contract.py",
    "integration/test_profile_cli.py",
    "integration/test_profile_converted_model.py",
)

REQUIRED_STRICT_TYPED_EXPORT_TESTS = (
    "unit/test_export_metadata.py",
    "unit/test_export_codegen.py",
    "unit/test_export_compile.py",
    "contract/test_model_metadata_contract.py",
    "integration/test_export_stage.py",
)


def _imported_top_modules(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def test_no_web_or_cross_component_imports() -> None:
    """edgeforge_core must never import FastAPI, web frameworks, or sibling components."""
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imported = _imported_top_modules(tree)
        violations = sorted(imported & FORBIDDEN_WEB_MODULES)
        assert not violations, f"Forbidden web/cross-component import in {py_file}: {violations}"


def test_heavy_frameworks_isolated_from_core_orchestrator() -> None:
    """Core modules must never import PyTorch, TensorFlow, LiteRT, ONNX, or onnx2tf."""
    scanned: set[str] = set()
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(SRC_ROOT).as_posix()
        if rel.startswith("workers/") or rel.startswith("zoo/"):
            continue
        scanned.add(rel)
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        imported = _imported_top_modules(tree)
        violations = sorted(imported & FORBIDDEN_ORCHESTRATOR_ML_MODULES)
        assert not violations, f"Heavy ML framework imported in core module {rel}: {violations}"

    required_modules = (
        *REQUIRED_TF_FREE_QUANTIZE_MODULES,
        *REQUIRED_TF_FREE_EVALUATE_MODULES,
        *REQUIRED_TF_FREE_PROFILE_MODULES,
        *REQUIRED_TF_FREE_EXPORT_MODULES,
    )
    for required_rel in required_modules:
        assert required_rel in scanned, (
            f"Expected TF/LiteRT-free module not scanned: {required_rel}"
        )

    schema_files = sorted((SRC_ROOT / "_tflite_schema").glob("*.py"))
    assert len(schema_files) >= 10, f"Expected vendored _tflite_schema modules, got {schema_files}"
    schema_rels = {f.relative_to(SRC_ROOT).as_posix() for f in schema_files}
    for expected_schema in (
        "_tflite_schema/__init__.py",
        "_tflite_schema/Model.py",
        "_tflite_schema/SubGraph.py",
        "_tflite_schema/Operator.py",
        "_tflite_schema/Tensor.py",
    ):
        assert expected_schema in schema_rels
    for schema_rel in sorted(schema_rels):
        assert schema_rel in scanned, f"Expected TF-free schema module not scanned: {schema_rel}"


def test_litert_worker_imports_litert_lazily_not_at_module_top_level() -> None:
    """litert_eval_worker must only import ai_edge_litert lazily inside spawned workers."""
    worker_file = SRC_ROOT / "workers" / "litert_eval_worker.py"
    tree = ast.parse(worker_file.read_text(encoding="utf-8"), filename=str(worker_file))
    top_level_imports: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top_level_imports.add(stmt.module.split(".")[0])
    violations = sorted(top_level_imports & FORBIDDEN_ORCHESTRATOR_ML_MODULES)
    assert not violations, (
        f"Top-level ML framework import forbidden in {worker_file.name}: {violations}"
    )


def _assert_subprocess_shell_false(py_file: Path, tree: ast.AST) -> None:
    subprocess_funcs = {"run", "Popen", "call", "check_call", "check_output"}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        is_subproc = (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "subprocess"
            and func.attr in subprocess_funcs
        )
        if not is_subproc:
            continue
        shell_kw = next((kw for kw in node.keywords if kw.arg == "shell"), None)
        assert shell_kw is not None, f"Missing explicit shell=False in {py_file}:{node.lineno}"
        assert isinstance(shell_kw.value, ast.Constant) and shell_kw.value.value is False, (
            f"Forbidden shell=True or dynamic shell flag in {py_file}:{node.lineno}"
        )


def _assert_file_strict_type_annotations(py_file: Path, source: str, tree: ast.AST) -> None:
    assert "from __future__ import annotations" in source, (
        f"Missing future annotations import in {py_file}"
    )
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.returns is not None, (
                f"Missing return type annotation on {node.name} in {py_file}:{node.lineno}"
            )
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg:
                all_args.append(node.args.vararg)
            if node.args.kwarg:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                if arg.arg in ("self", "cls"):
                    continue
                assert arg.annotation is not None, (
                    f"Missing type annotation for arg {arg.arg!r} "
                    f"in {node.name} ({py_file}:{node.lineno})"
                )


def test_subprocess_calls_enforce_shell_false() -> None:
    """Every subprocess invocation in edgeforge_core must explicitly specify shell=False."""
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        _assert_subprocess_shell_false(py_file, tree)


def test_strict_type_annotations_across_src_and_tests() -> None:
    """Every module and function under src/ and tests/ carries complete type annotations."""
    scanned_src: set[str] = set()
    scanned_tests: set[str] = set()
    for root in (SRC_ROOT, TESTS_ROOT):
        for py_file in sorted(root.rglob("*.py")):
            if py_file.name == "__init__.py" and py_file.parent == TESTS_ROOT:
                continue
            if root == SRC_ROOT:
                scanned_src.add(py_file.relative_to(SRC_ROOT).as_posix())
            else:
                scanned_tests.add(py_file.relative_to(TESTS_ROOT).as_posix())
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
            _assert_file_strict_type_annotations(py_file, source, tree)

    for required_src in (*REQUIRED_TF_FREE_PROFILE_MODULES, *REQUIRED_TF_FREE_EXPORT_MODULES):
        assert required_src in scanned_src, f"Missing strict-typed src module: {required_src}"
    schema_rels = {
        f.relative_to(SRC_ROOT).as_posix()
        for f in sorted((SRC_ROOT / "_tflite_schema").glob("*.py"))
    }
    assert schema_rels.issubset(scanned_src)
    for required_test in (
        *REQUIRED_STRICT_TYPED_PROFILE_TESTS,
        *REQUIRED_STRICT_TYPED_EXPORT_TESTS,
    ):
        assert required_test in scanned_tests, f"Missing strict-typed test module: {required_test}"


def test_export_tests_enforce_shell_false() -> None:
    """Export compile and integration tests must never invoke subprocess with shell=True."""
    for test_rel in ("unit/test_export_compile.py", "integration/test_export_stage.py"):
        py_file = TESTS_ROOT / test_rel
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        _assert_subprocess_shell_false(py_file, tree)


def test_generate_tflm_ops_script_boundaries_and_strict_typing() -> None:
    """scripts/generate_tflm_ops.py obeys zero-ML/web imports, shell=False, and strict typing."""
    script_path = PACKAGE_ROOT / "scripts" / "generate_tflm_ops.py"
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    imported = _imported_top_modules(tree)

    web_violations = sorted(imported & FORBIDDEN_WEB_MODULES)
    assert not web_violations, f"Forbidden web import in {script_path.name}: {web_violations}"
    ml_violations = sorted(imported & FORBIDDEN_ORCHESTRATOR_ML_MODULES)
    assert not ml_violations, f"Forbidden ML import in {script_path.name}: {ml_violations}"

    _assert_subprocess_shell_false(script_path, tree)
    _assert_file_strict_type_annotations(script_path, source, tree)


def test_detect_postprocess_imports_strictly_stdlib_and_numpy() -> None:
    """detect_postprocess.py must import strictly Python stdlib + numpy (zero ML/CV/pydantic)."""
    assert "ultralytics" in FORBIDDEN_ORCHESTRATOR_ML_MODULES
    mod_path = SRC_ROOT / "detect_postprocess.py"
    source = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(mod_path))
    imported = _imported_top_modules(tree)
    allowed = sys.stdlib_module_names | {"__future__", "numpy"}
    disallowed = sorted(imported - allowed)
    assert not disallowed, (
        f"detect_postprocess.py must import strictly stdlib + numpy, found: {disallowed}"
    )
    assert "numpy" in imported
    _assert_file_strict_type_annotations(mod_path, source, tree)
