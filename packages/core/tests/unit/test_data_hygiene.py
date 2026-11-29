"""Repository hygiene tests for data/README.md, dataset fetch scripts, and .gitignore."""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.conftest import REPO_ROOT

DATA_DIR = REPO_ROOT / "data"
SCRIPTS_DIR = DATA_DIR / "scripts"
EXPECTED_SCRIPTS = (
    "fetch_imagenette.py",
    "fetch_imagenetv2.py",
    "prepare_imagenet1k_subset.py",
    "fetch_coco2017_subsets.py",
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
_IGNORED_DATA_STAGING_DIRS = frozenset({"local", "raw", "downloads"})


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
        "COCO 2017",
        "fetch_coco2017_subsets.py",
        "/var/lib/edgeforge/datasets/coco2017_subset",
        "instances_val2017_subset500.json",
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

        if name in ("fetch_imagenette.py", "fetch_imagenetv2.py", "fetch_coco2017_subsets.py"):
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
        offending: list[str] = []
        for child in DATA_DIR.iterdir():
            if child.name in _IGNORED_DATA_STAGING_DIRS:
                continue
            if child.is_file() and child.suffix.lower() in FORBIDDEN_DATASET_SUFFIXES:
                offending.append(child.relative_to(REPO_ROOT).as_posix())
            elif child.is_dir():
                offending.extend(
                    p.relative_to(REPO_ROOT).as_posix()
                    for p in child.rglob("*")
                    if p.is_file() and p.suffix.lower() in FORBIDDEN_DATASET_SUFFIXES
                )
        assert not offending, (
            f"Dataset binary/archive files found outside gitignored staging dirs: {offending}"
        )

    git_exe = shutil.which("git")
    if git_exe is not None and (REPO_ROOT / ".git").exists():
        tracked_res = subprocess.run(  # noqa: S603 - explicit git executable + fixed args
            [git_exe, "ls-files", "--", "data"],
            cwd=REPO_ROOT,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        assert tracked_res.returncode == 0, tracked_res.stderr
        tracked_blobs = [
            rel
            for rel in tracked_res.stdout.splitlines()
            if rel and Path(rel).suffix.lower() in FORBIDDEN_DATASET_SUFFIXES
        ]
        assert not tracked_blobs, (
            f"Tracked dataset binary/archive files found under data/: {tracked_blobs}"
        )


def test_fetch_imagenette_is_idempotent_when_splits_exist(tmp_path: Path) -> None:
    """fetch_imagenette skips network download when train/val splits and meta already exist."""
    script_path = SCRIPTS_DIR / "fetch_imagenette.py"
    spec = importlib.util.spec_from_file_location("fetch_imagenette_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dest = tmp_path / "imagenette2"
    (dest / "train" / "n01440764").mkdir(parents=True)
    (dest / "val" / "n01440764").mkdir(parents=True)
    (dest / "train" / "n01440764" / "a.jpg").write_bytes(b"train-bytes")
    (dest / "val" / "n01440764" / "b.jpg").write_bytes(b"val-bytes")
    (dest / "dataset_meta.json").write_text('{"name": "imagenette2"}\n', encoding="utf-8")

    result = mod.fetch_imagenette(dest=dest)
    assert result == dest.resolve()


def test_setup_venvs_script_syntax_and_datasets_only_linking(tmp_path: Path) -> None:
    """setup_venvs.sh passes bash -n and --datasets-only links local splits into target paths."""
    bash_exe = shutil.which("bash") or "/bin/bash"
    setup_script = REPO_ROOT / "packages" / "core" / "scripts" / "setup_venvs.sh"
    syntax_res = subprocess.run(  # noqa: S603 - explicit bash executable + repo script
        [bash_exe, "-n", str(setup_script)],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax_res.returncode == 0, syntax_res.stderr

    local_dir = tmp_path / "local_imagenette2"
    (local_dir / "train" / "n01440764").mkdir(parents=True)
    (local_dir / "val" / "n01440764").mkdir(parents=True)
    (local_dir / "train" / "n01440764" / "a.jpg").write_bytes(b"train-bytes")
    (local_dir / "val" / "n01440764" / "b.jpg").write_bytes(b"val-bytes")
    (local_dir / "dataset_meta.json").write_text('{"name": "imagenette2"}\n', encoding="utf-8")

    local_coco_dir = tmp_path / "local_coco2017_subset"
    (local_coco_dir / "train").mkdir(parents=True)
    (local_coco_dir / "val").mkdir(parents=True)
    (local_coco_dir / "annotations").mkdir(parents=True)
    (local_coco_dir / "train" / "t0.jpg").write_bytes(b"coco-train-bytes")
    (local_coco_dir / "val" / "v0.jpg").write_bytes(b"coco-val-bytes")
    (local_coco_dir / "annotations" / "instances_val2017_subset500.json").write_text(
        '{"images": [], "annotations": [], "categories": []}\n',
        encoding="utf-8",
    )

    target_link = tmp_path / "linked" / "imagenette2"
    target_coco_link = tmp_path / "linked" / "coco2017_subset"
    env = dict(os.environ)
    env["EDGEFORGE_LOCAL_IMAGENETTE_DIR"] = str(local_dir)
    env["EDGEFORGE_IMAGENETTE_PATH"] = str(target_link)
    env["EDGEFORGE_LOCAL_COCO2017_DIR"] = str(local_coco_dir)
    env["EDGEFORGE_COCO2017_PATH"] = str(target_coco_link)

    run_res = subprocess.run(  # noqa: S603 - explicit bash executable + repo script
        [bash_exe, str(setup_script), "--datasets-only"],
        shell=False,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert target_link.is_symlink()
    assert target_link.resolve() == local_dir.resolve()
    assert (target_link / "train").is_dir()
    assert (target_link / "val").is_dir()
    assert target_coco_link.is_symlink()
    assert target_coco_link.resolve() == local_coco_dir.resolve()
    assert (target_coco_link / "annotations" / "instances_val2017_subset500.json").is_file()


def test_setup_venvs_yolov8n_only_offline_idempotent(tmp_path: Path) -> None:
    """setup_venvs.sh --yolov8n-only links COCO subset and reuses cached weights offline."""
    bash_exe = shutil.which("bash") or "/bin/bash"
    setup_script = REPO_ROOT / "packages" / "core" / "scripts" / "setup_venvs.sh"

    local_coco_dir = tmp_path / "local_coco2017_subset"
    (local_coco_dir / "train").mkdir(parents=True)
    (local_coco_dir / "val").mkdir(parents=True)
    (local_coco_dir / "annotations").mkdir(parents=True)
    (local_coco_dir / "train" / "t0.jpg").write_bytes(b"coco-train-bytes")
    (local_coco_dir / "val" / "v0.jpg").write_bytes(b"coco-val-bytes")
    (local_coco_dir / "annotations" / "instances_val2017_subset500.json").write_text(
        '{"images": [], "annotations": [], "categories": []}\n',
        encoding="utf-8",
    )

    cached_weights = tmp_path / "cache" / "weights" / "yolov8n.pt"
    cached_weights.parent.mkdir(parents=True, exist_ok=True)
    cached_weights.write_bytes(b"stub-pt-bytes")

    target_coco_link = tmp_path / "linked" / "coco2017_subset"
    env = dict(os.environ)
    env["EDGEFORGE_LOCAL_COCO2017_DIR"] = str(local_coco_dir)
    env["EDGEFORGE_COCO2017_PATH"] = str(target_coco_link)
    env["EDGEFORGE_YOLOV8N_WEIGHTS_PATH"] = str(cached_weights)

    run_res = subprocess.run(  # noqa: S603 - explicit bash executable + repo script
        [bash_exe, str(setup_script), "--yolov8n-only"],
        shell=False,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert target_coco_link.is_symlink()
    assert target_coco_link.resolve() == local_coco_dir.resolve()
    assert cached_weights.is_file()


def test_fetch_coco2017_subset_selection_and_filtered_annotations() -> None:
    """fetch_coco2017_subsets selects disjoint subsets and filters COCO annotations cleanly."""
    script_path = SCRIPTS_DIR / "fetch_coco2017_subsets.py"
    spec = importlib.util.spec_from_file_location("fetch_coco2017_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    train_images = [{"id": 100 + i, "file_name": f"00000000{100 + i}.jpg"} for i in range(12)]
    val_images = [{"id": 500 + i, "file_name": f"00000000{500 + i}.jpg"} for i in range(10)]
    # Add 2 overlapping IDs/filenames in train_images to confirm exclusion.
    train_images.append({"id": 501, "file_name": "000000000501.jpg"})
    train_images.append({"id": 9999, "file_name": "00000000502.jpg"})

    cal_sel, val_sel = mod.select_disjoint_coco_subsets(
        train_images=train_images,
        val_images=val_images,
        calibration_count=5,
        evaluation_count=4,
        seed=42,
    )
    assert len(cal_sel) == 5
    assert len(val_sel) == 4
    cal_ids = {int(item["id"]) for item in cal_sel}
    val_ids = {int(item["id"]) for item in val_sel}
    cal_names = {str(item["file_name"]) for item in cal_sel}
    val_names = {str(item["file_name"]) for item in val_sel}
    assert cal_ids.isdisjoint(val_ids)
    assert cal_names.isdisjoint(val_names)

    full_val_payload = {
        "categories": [{"id": 1, "name": "person"}],
        "images": val_images,
        "annotations": [
            {"id": i + 1, "image_id": 500 + i, "category_id": 1, "bbox": [1, 1, 10, 10]}
            for i in range(10)
        ],
    }
    filtered = mod.build_coco_val_subset_annotations(full_val_payload, val_sel, seed=42)
    assert len(filtered["images"]) == 4
    assert all(int(a["image_id"]) in val_ids for a in filtered["annotations"])
    assert len(filtered["annotations"]) == 4


def test_yolov8n_manifest_declares_agpl_and_uncommitted_weights() -> None:
    """zoo/models/yolov8n_320.yaml records Ultralytics AGPL-3.0 license and uncommitted weights."""
    import yaml

    manifest_path = REPO_ROOT / "packages" / "core" / "zoo" / "models" / "yolov8n_320.yaml"
    assert manifest_path.is_file()
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    assert payload["source"]["license"] == "AGPL-3.0"
    assert payload["source"]["weights"]["committed_to_repo"] is False
    assert payload["source"]["weights"]["location"] == "cache/weights/yolov8n.pt"


def test_root_readme_and_limitations_document_yolov8_agpl_licensing() -> None:
    """Root README.md and LIMITATIONS.md prominently document YOLOv8 AGPL-3.0 licensing."""
    readme_path = REPO_ROOT / "README.md"
    limitations_path = REPO_ROOT / "LIMITATIONS.md"
    assert readme_path.is_file(), f"Missing root README.md at {readme_path}"
    assert limitations_path.is_file(), f"Missing root LIMITATIONS.md at {limitations_path}"

    readme_text = readme_path.read_text(encoding="utf-8").lower()
    for term in ("ultralytics", "yolov8", "agpl-3.0", "limitations.md"):
        assert term in readme_text, f"Root README.md missing required term {term!r}"

    limitations_text = limitations_path.read_text(encoding="utf-8").lower()
    for term in ("ultralytics", "yolov8", "agpl-3.0", "copyleft", "never committed"):
        assert term in limitations_text, f"Root LIMITATIONS.md missing required term {term!r}"

    git_exe = shutil.which("git")
    if git_exe is not None and (REPO_ROOT / ".git").exists():
        tracked_res = subprocess.run(  # noqa: S603 - explicit git executable + fixed args
            [git_exe, "ls-files"],
            cwd=REPO_ROOT,
            shell=False,
            capture_output=True,
            text=True,
            check=False,
        )
        assert tracked_res.returncode == 0, tracked_res.stderr
        tracked_weights = [
            rel
            for rel in tracked_res.stdout.splitlines()
            if rel and Path(rel).suffix.lower() in {".pt", ".onnx", ".tflite"}
        ]
        assert not tracked_weights, f"Tracked weight/model binaries found in git: {tracked_weights}"
