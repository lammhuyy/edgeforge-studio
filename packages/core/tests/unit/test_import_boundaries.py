"""Static AST boundary, security, and strict-typing verification tests."""

from __future__ import annotations

import ast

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
    "stages/quantize.py",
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

    for required_rel in REQUIRED_TF_FREE_QUANTIZE_MODULES:
        assert required_rel in scanned, (
            f"Expected TensorFlow-free quantization module not scanned: {required_rel}"
        )


def test_subprocess_calls_enforce_shell_false() -> None:
    """Every subprocess invocation in edgeforge_core must explicitly specify shell=False."""
    subprocess_funcs = {"run", "Popen", "call", "check_call", "check_output"}
    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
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


def test_strict_type_annotations_across_src_and_tests() -> None:
    """Every module and function under src/ and tests/ carries complete type annotations."""
    for root in (SRC_ROOT, TESTS_ROOT):
        for py_file in sorted(root.rglob("*.py")):
            if py_file.name == "__init__.py" and py_file.parent == TESTS_ROOT:
                continue
            source = py_file.read_text(encoding="utf-8")
            assert "from __future__ import annotations" in source, (
                f"Missing future annotations import in {py_file}"
            )
            tree = ast.parse(source, filename=str(py_file))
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
