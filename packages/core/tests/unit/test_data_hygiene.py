"""Repository hygiene tests for data/README.md, dataset fetch scripts, and .gitignore."""

from __future__ import annotations

import ast
import subprocess
import sys

from tests.conftest import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"
SCRIPTS_DIR = DATA_DIR / "scripts"
EXPECTED_SCRIPTS = (
    "fetch_imagenette.py",
    "fetch_imagenetv2.py",
    "prepare_imagenet1k_subset.py",
)
FORBIDDEN_DATASET_SUFFIXES = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".ppm",
        ".tar",
        ".tgz",
        ".gz",
        ".zip",
        ".npy",
        ".npz",
    }
)


def test_data_readme_documents_datasets_scripts_and_path_alignment() -> None:
    """data/README.md exists and documents primary, fallback, path alignment & no-commit rules."""
    readme_path = DATA_DIR / "README.md"
    assert readme_path.is_file(), f"Missing dataset guide at {readme_path}"
    content = readme_path.read_text(encoding="utf-8")

    for required_term in (
        "ImageNet-1k",
        "Imagenette",
        "ImageNetV2",
        "fetch_imagenette.py",
        "fetch_imagenetv2.py",
        "prepare_imagenet1k_subset.py",
        "/var/lib/edgeforge/datasets/imagenette2",
        "data/local/imagenette2",
        "never committed",
    ):
        assert required_term.lower() in content.lower(), (
            f"data/README.md missing expected guidance for {required_term!r}"
        )


def test_dataset_fetch_scripts_exist_safe_and_runnable() -> None:
    """Fetch scripts parse cleanly, enforce safe archive extraction, and support --help."""
    for name in EXPECTED_SCRIPTS:
        script_path = SCRIPTS_DIR / name
        assert script_path.is_file(), f"Missing dataset script: {script_path}"
        source = script_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(script_path))

        # No shell=True subprocess usage anywhere in dataset scripts
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "shell":
                assert isinstance(node.value, ast.Constant) and node.value.value is False

        if name in ("fetch_imagenette.py", "fetch_imagenetv2.py"):
            assert "is_relative_to" in source, (
                f"Archive fetcher {name} must guard extraction paths with is_relative_to"
            )
            assert "dataset_meta.json" in source

        res = subprocess.run(  # noqa: S603 - explicit Python executable + local repo script
            [sys.executable, str(script_path), "--help"],
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{name} --help failed: {res.stderr}"


def test_gitignore_blocks_datasets_and_no_dataset_files_exist_in_data_dir() -> None:
    """Root .gitignore blocks local datasets/archives and repo data/ holds zero dataset blobs."""
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.is_file()
    gitignore_text = gitignore_path.read_text(encoding="utf-8")
    for pattern in ("data/local/", "data/raw/", "data/downloads/"):
        assert pattern in gitignore_text, f".gitignore missing dataset rule {pattern!r}"

    if DATA_DIR.is_dir():
        offending = [
            p.relative_to(REPO_ROOT).as_posix()
            for p in DATA_DIR.rglob("*")
            if p.is_file() and p.suffix.lower() in FORBIDDEN_DATASET_SUFFIXES
        ]
        assert not offending, f"Dataset binary/archive files found under data/: {offending}"
