#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CORE_DIR/../.." && pwd)"
LOCK_FILE="${TOOLCHAIN_LOCK:-$CORE_DIR/toolchain.lock}"
VENVS_DIR="${VENVS_DIR:-$CORE_DIR/.venvs}"

export PATH="$HOME/.local/bin:$PATH"

DATASETS_ONLY=0
SKIP_DATASETS="${SKIP_DATASET_SETUP:-0}"

for arg in "$@"; do
  case "$arg" in
    --datasets-only)
      DATASETS_ONLY=1
      ;;
    --skip-datasets)
      SKIP_DATASETS=1
      ;;
    *)
      echo "Usage: $0 [--datasets-only | --skip-datasets]" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "$LOCK_FILE" ]]; then
  echo "ERROR: toolchain.lock not found at $LOCK_FILE" >&2
  exit 1
fi

UV_BIN="$(command -v uv || true)"

provision_env() {
  local env_name="$1"
  local target_dir="$VENVS_DIR/$env_name"

  local py_mm
  py_mm="$(python3 -c '
import json, sys
lock = json.load(open(sys.argv[1], encoding="utf-8"))
ver = lock["environments"][sys.argv[2]]["python_version"]
parts = ver.split(".")
print(f"{parts[0]}.{parts[1]}")
' "$LOCK_FILE" "$env_name")"

  local -a pkg_specs=()
  while IFS= read -r spec; do
    [[ -n "$spec" ]] && pkg_specs+=("$spec")
  done < <(python3 -c '
import json, sys
lock = json.load(open(sys.argv[1], encoding="utf-8"))
pkgs = lock["environments"][sys.argv[2]]["packages"]
for name, ver in pkgs.items():
    print(f"{name}=={ver}")
' "$LOCK_FILE" "$env_name")

  echo "==> Provisioning $env_name (Python $py_mm) at $target_dir"
  mkdir -p "$VENVS_DIR"

  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" venv --python "$py_mm" --allow-existing "$target_dir"
    local py_bin="$target_dir/bin/python"
    if [[ "$env_name" == "torch-export" && -n "${EDGEFORGE_TORCH_INDEX_URL:-}" ]]; then
      "$UV_BIN" pip install --python "$py_bin" --extra-index-url "$EDGEFORGE_TORCH_INDEX_URL" "${pkg_specs[@]}"
    else
      "$UV_BIN" pip install --python "$py_bin" "${pkg_specs[@]}"
    fi
  else
    local host_py
    host_py="$(command -v "python$py_mm" || command -v python3)"
    "$host_py" -m venv "$target_dir"
    local pip_bin="$target_dir/bin/pip"
    "$pip_bin" install --upgrade pip
    if [[ "$env_name" == "torch-export" && -n "${EDGEFORGE_TORCH_INDEX_URL:-}" ]]; then
      "$pip_bin" install --extra-index-url "$EDGEFORGE_TORCH_INDEX_URL" "${pkg_specs[@]}"
    else
      "$pip_bin" install "${pkg_specs[@]}"
    fi
  fi
}

verify_env_imports() {
  local env_name="$1"
  local py_bin="$VENVS_DIR/$env_name/bin/python"
  if [[ "$env_name" == "torch-export" ]]; then
    "$py_bin" -c "import torch, torchvision, ultralytics, onnx, onnxruntime, numpy, pydantic, yaml; print(f'torch-export ok: torch={torch.__version__} ultralytics={ultralytics.__version__} onnx={onnx.__version__} ort={onnxruntime.__version__}')"
  else
    "$py_bin" -c "import tensorflow, tf_keras, onnx2tf, onnx, onnxruntime, onnx_graphsurgeon, sng4onnx, numpy, pydantic, yaml; print(f'tf-convert ok: tf={tensorflow.__version__} onnx2tf={onnx2tf.__version__} ort={onnxruntime.__version__}')"
  fi
}

verify_core_litert() {
  local default_py="$REPO_ROOT/.venv/bin/python"
  local core_py="${EDGEFORGE_CORE_PYTHON:-}"
  if [[ -z "$core_py" ]]; then
    if [[ -x "$default_py" ]]; then
      core_py="$default_py"
    else
      core_py="$(command -v python3)"
    fi
  fi
  if "$core_py" -c "import ai_edge_litert.interpreter as litert; import importlib.metadata as m; print(f'core litert ok: ai-edge-litert={m.version(\"ai-edge-litert\")} (CPU-only, no full TensorFlow)')" 2>/dev/null; then
    return 0
  fi
  echo "WARN: ai-edge-litert not yet installed in core Python ($core_py). Install packages/core (pip install -e packages/core) to enable CPU LiteRT evaluation." >&2
}

prepare_imagenette_dataset() {
  local manifest_path="${EDGEFORGE_IMAGENETTE_PATH:-/var/lib/edgeforge/datasets/imagenette2}"
  local local_dir="${EDGEFORGE_LOCAL_IMAGENETTE_DIR:-$REPO_ROOT/data/local/imagenette2}"
  local fetch_script="$REPO_ROOT/data/scripts/fetch_imagenette.py"

  if [[ -d "$manifest_path/train" && -d "$manifest_path/val" ]]; then
    echo "==> Imagenette2 dataset already ready at $manifest_path"
    return 0
  fi

  echo "==> Preparing Imagenette2 dataset at $local_dir"
  python3 "$fetch_script" --dest "$local_dir"

  if [[ "$local_dir" == "$manifest_path" ]]; then
    return 0
  fi

  local parent_dir
  parent_dir="$(dirname "$manifest_path")"
  if mkdir -p "$parent_dir" 2>/dev/null && [[ -w "$parent_dir" ]]; then
    ln -sfn "$local_dir" "$manifest_path"
    echo "==> Linked $manifest_path -> $local_dir"
  elif command -v sudo >/dev/null 2>&1; then
    echo "==> Linking $manifest_path -> $local_dir (requires sudo)"
    sudo mkdir -p "$parent_dir"
    sudo ln -sfn "$local_dir" "$manifest_path"
  else
    echo "ERROR: Cannot create $parent_dir without sudo. Run manually:" >&2
    echo "  sudo mkdir -p \"$parent_dir\" && sudo ln -sfn \"$local_dir\" \"$manifest_path\"" >&2
    return 1
  fi

  if [[ ! -d "$manifest_path/train" || ! -d "$manifest_path/val" ]]; then
    echo "ERROR: Expected Imagenette2 splits not found under $manifest_path" >&2
    return 1
  fi
  echo "==> Imagenette2 dataset ready at $manifest_path"
}

if [[ "$DATASETS_ONLY" == "1" ]]; then
  prepare_imagenette_dataset
  exit 0
fi

provision_env "torch-export"
verify_env_imports "torch-export"

provision_env "tf-convert"
verify_env_imports "tf-convert"

verify_core_litert

if [[ "$SKIP_DATASETS" != "1" ]]; then
  prepare_imagenette_dataset
fi

echo "==> Done. Isolated worker environments ready under $VENVS_DIR"
