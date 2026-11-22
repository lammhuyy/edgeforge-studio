#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CORE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCK_FILE="${TOOLCHAIN_LOCK:-$CORE_DIR/toolchain.lock}"
VENVS_DIR="${VENVS_DIR:-$CORE_DIR/.venvs}"

export PATH="$HOME/.local/bin:$PATH"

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
    "$py_bin" -c "import torch, torchvision, onnx, onnxruntime, numpy, pydantic, yaml; print(f'torch-export ok: torch={torch.__version__} onnx={onnx.__version__} ort={onnxruntime.__version__}')"
  else
    "$py_bin" -c "import tensorflow, tf_keras, onnx2tf, onnx, onnxruntime, onnx_graphsurgeon, sng4onnx, numpy, pydantic, yaml; print(f'tf-convert ok: tf={tensorflow.__version__} onnx2tf={onnx2tf.__version__} ort={onnxruntime.__version__}')"
  fi
}

verify_core_litert() {
  local core_py="${EDGEFORGE_CORE_PYTHON:-$(command -v python3)}"
  if "$core_py" -c "import ai_edge_litert.interpreter as litert; import importlib.metadata as m; print(f'core litert ok: ai-edge-litert={m.version(\"ai-edge-litert\")} (CPU-only, no full TensorFlow)')" 2>/dev/null; then
    return 0
  fi
  echo "WARN: ai-edge-litert not yet installed in core Python ($core_py). Install packages/core (pip install -e packages/core) to enable CPU LiteRT evaluation." >&2
}

provision_env "torch-export"
verify_env_imports "torch-export"

provision_env "tf-convert"
verify_env_imports "tf-convert"

verify_core_litert

echo "==> Done. Isolated worker environments ready under $VENVS_DIR"
