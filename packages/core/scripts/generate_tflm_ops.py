#!/usr/bin/env python3
"""Parse a TFLite Micro source tree and emit a deterministic operator catalog JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

PACKAGE_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
SRC_ROOT: Final[Path] = PACKAGE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from edgeforge_core.store import atomic_write_text, compute_sha256  # noqa: E402

SCHEMA_VERSION: Final[str] = "1.0.0"
DEFAULT_SOURCE_URL: Final[str] = "https://github.com/tensorflow/tflite-micro"
GENERATOR_SCRIPT_PATH: Final[str] = "scripts/generate_tflm_ops.py"
DEFAULT_OUTPUT_DIR: Final[Path] = SRC_ROOT / "edgeforge_core" / "data"

_VERSION_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")
_ADD_METHOD_RE: Final[re.Pattern[str]] = re.compile(r"\bTfLiteStatus\s+(Add[A-Za-z0-9_]+)\s*\(")
_ADD_BUILTIN_RE: Final[re.Pattern[str]] = re.compile(r"\bAddBuiltin\s*\(")
_ADD_CUSTOM_RE: Final[re.Pattern[str]] = re.compile(r"\bAddCustom\s*\(")
_BUILTIN_OP_RE: Final[re.Pattern[str]] = re.compile(r"\bBuiltinOperator_([A-Z0-9_]+)\b")
_REG_CALL_RE: Final[re.Pattern[str]] = re.compile(r"\b(Register_[A-Za-z0-9_]+)\s*\(")
_REG_DEF_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:TFLMRegistration|TfLiteRegistration)\s*(?:\*\s*)?(Register_[A-Za-z0-9_]+)\s*\("
)
_REG_FALLBACK_DEF_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(Register_[A-Za-z0-9_]+)\s*\(\s*\)\s*\{"
)
_TF_LITE_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"\b(kTfLite[A-Za-z0-9_]+)\b")
_ARM_API_RE: Final[re.Pattern[str]] = re.compile(r"\b(arm_[a-z0-9_]+)\s*\(")
_FUNC_CALL_RE: Final[re.Pattern[str]] = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_INCLUDE_KERNEL_RE: Final[re.Pattern[str]] = re.compile(
    r'#include\s+"tensorflow/lite/micro/kernels/([^"]+)"'
)
_WEIGHT_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:filter|weights?)(?:->|\.)type\s*==\s*(kTfLite[A-Za-z0-9_]+)"
    r"|\bweightsT\s*==\s*(kTfLite[A-Za-z0-9_]+)"
    r"|\brhs(?:_input)?(?:->|\.)type\s*==\s*(kTfLite[A-Za-z0-9_]+))"
)
_BIAS_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\bbias(?:_tensor)?(?:->|\.)type\s*==\s*(kTfLite[A-Za-z0-9_]+)"
)
_WEIGHT_TENSOR_HINT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:filter->|weights->|rhs(?:_input)?->|\bkFilterTensor\b|\bkWeightsTensor\b"
    r"|\bkRhsTensor\b|\bcmsis_nn_conv_params\b|\bcmsis_nn_dw_conv_params\b"
    r"|\bcmsis_nn_fc_params\b|\bcmsis_nn_transpose_conv_params\b"
    r"|\bcmsis_nn_svdf_params\b|\bcmsis_nn_lstm_params\b)"
)
_BIAS_TENSOR_HINT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\bbias->|\bkBiasTensor\b|\bGetOptionalInputTensor\b|\bGetOptionalTensorData\b)"
)
_SYMMETRIC_GUARD_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:(?:filter|weights?)(?:->|\.)params\.zero_point\s*(?:==\s*0|,\s*0\b)"
    r"|symmetric\s+weights)"
)
_FILTER_OFFSET_ASSIGN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:filter_offset|rhs_offset)\s*=\s*-"
)
_DSP_MACRO_RE: Final[re.Pattern[str]] = re.compile(r"\b(?:ARM_MATH_DSP|__ARM_FEATURE_DSP)\b")
_GET_TENSOR_DATA_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\bGetTensorData\s*<\s*(?:const\s+)?([A-Za-z0-9_]+)\s*>\s*\("
)
_GET_TENSOR_DATA_INPUT_RE: Final[re.Pattern[str]] = re.compile(
    r"\bGetTensorData\s*<[^>]+>\s*\(\s*input\b"
)
_ENSURE_NOT_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\bTF_LITE_ENSURE\s*\([^;]*?!=\s*kTfLite[A-Za-z0-9_]+\b"
)
_CASE_KTF_RE: Final[re.Pattern[str]] = re.compile(r"\bcase\s+kTfLite[A-Za-z0-9_]+\b")
_POS_INPUT_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\binput(?:_tensor)?(?:->|\.)type\s*==\s*kTfLite[A-Za-z0-9_]+"
    r"|\bkTfLite[A-Za-z0-9_]+\s*==\s*input(?:_tensor)?(?:->|\.)type"
    r"|\bTF_LITE_ENSURE_EQ\s*\([^;]*\binput(?:_tensor)?(?:->|\.)type"
    r"\s*,\s*kTfLite[A-Za-z0-9_]+)"
)
_OUTPUT_ONLY_TYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"\boutput(?:_tensor)?(?:->|\.)type\s*[!=]=\s*kTfLite[A-Za-z0-9_]+\b"
)
_IF_KW_RE: Final[re.Pattern[str]] = re.compile(r"\bif\s*\(")

_SHARED_KERNEL_UTILITY_STEMS: Final[frozenset[str]] = frozenset(
    {"kernel_util", "micro_tensor_utils", "kernel_runner"}
)

_CPP_SCALAR_TO_DTYPE: Final[dict[str, str]] = {
    "bool": "BOOL",
    "float": "FLOAT32",
    "double": "FLOAT64",
    "int8_t": "INT8",
    "uint8_t": "UINT8",
    "int16_t": "INT16",
    "uint16_t": "UINT16",
    "int32_t": "INT32",
    "uint32_t": "UINT32",
    "int64_t": "INT64",
    "uint64_t": "UINT64",
}

# Maps TFLite C++ TfLiteType enumerators found in kernel sources to canonical dtype strings.
_CPP_TYPE_TO_DTYPE: Final[dict[str, str]] = {
    "kTfLiteFloat32": "FLOAT32",
    "kTfLiteInt32": "INT32",
    "kTfLiteUInt8": "UINT8",
    "kTfLiteInt64": "INT64",
    "kTfLiteString": "STRING",
    "kTfLiteBool": "BOOL",
    "kTfLiteInt16": "INT16",
    "kTfLiteComplex64": "COMPLEX64",
    "kTfLiteInt8": "INT8",
    "kTfLiteFloat16": "FLOAT16",
    "kTfLiteFloat64": "FLOAT64",
    "kTfLiteComplex128": "COMPLEX128",
    "kTfLiteUInt64": "UINT64",
    "kTfLiteResource": "RESOURCE",
    "kTfLiteVariant": "VARIANT",
    "kTfLiteUInt32": "UINT32",
    "kTfLiteUInt16": "UINT16",
    "kTfLiteInt4": "INT4",
    "kTfLiteBFloat16": "BFLOAT16",
}

_IGNORED_CPP_TYPES: Final[frozenset[str]] = frozenset({"kTfLiteNoType"})
_CMSIS_WEIGHT_DTYPES: Final[frozenset[str]] = frozenset({"INT4", "INT8", "INT16"})
_CMSIS_BIAS_DTYPES: Final[frozenset[str]] = frozenset({"INT32", "INT64"})

_REG_PRECISION_SUFFIXES: Final[tuple[str, ...]] = (
    "_INT8",
    "_INT16",
    "_INT4",
    "_FLOAT",
    "_DEFAULT",
)

# ARM CMSIS-NN C API prefixes implementing SIMD/DSP compute loops (from arm_nnfunctions.h).
_DSP_CMSIS_API_PREFIXES: Final[tuple[str, ...]] = (
    "arm_convolve",
    "arm_depthwise_conv",
    "arm_fully_connected",
    "arm_avgpool",
    "arm_max_pool",
    "arm_softmax",
    "arm_elementwise",
    "arm_svdf",
    "arm_transpose_conv",
    "arm_nn_mat_mult",
    "arm_nn_vec_mat_mult",
    "arm_lstm",
)

_IGNORED_IDENTIFIERS: Final[frozenset[str]] = frozenset(
    {
        "nullptr",
        "tflite",
        "micro",
        "RegisterOp",
        "kTfLiteOk",
        "kTfLiteError",
        "return",
        "static",
        "const",
        "TFLMRegistration",
        "TfLiteRegistration",
        "r",
    }
)


def _strip_cpp_comments(source: str) -> str:
    """Strip C/C++ line and block comments while preserving string literals and newlines."""
    out: list[str] = []
    i = 0
    length = len(source)
    in_string: str | None = None
    while i < length:
        ch = source[i]
        if in_string is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < length:
                out.append(source[i + 1])
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < length:
            nxt = source[i + 1]
            if nxt == "/":
                i += 2
                while i < length and source[i] != "\n":
                    i += 1
                continue
            if nxt == "*":
                i += 2
                while i + 1 < length and not (source[i] == "*" and source[i + 1] == "/"):
                    if source[i] == "\n":
                        out.append("\n")
                    i += 1
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _find_matching_delimiter(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching close delimiter, or -1 if unbalanced."""
    depth = 0
    i = open_idx
    length = len(text)
    in_string: str | None = None
    while i < length:
        ch = text[i]
        if in_string is not None:
            if ch == "\\" and i + 1 < length:
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def _split_top_level_csv(expr: str) -> list[str]:
    """Split a C++ argument list on top-level commas only."""
    parts: list[str] = []
    start = 0
    paren_depth = 0
    brace_depth = 0
    angle_depth = 0
    in_string: str | None = None
    i = 0
    while i < len(expr):
        ch = expr[i]
        if in_string is not None:
            if ch == "\\" and i + 1 < len(expr):
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_string = ch
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth = max(0, brace_depth - 1)
        elif ch == "<":
            angle_depth += 1
        elif ch == ">":
            angle_depth = max(0, angle_depth - 1)
        elif ch == "," and paren_depth == 0 and brace_depth == 0 and angle_depth == 0:
            parts.append(expr[start:i].strip())
            start = i + 1
        i += 1
    tail = expr[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _run_git(tflm_root: Path, args: list[str]) -> str | None:
    """Execute a safe shell=False git query strictly within tflm_root if it owns a .git dir."""
    if not (tflm_root / ".git").exists():
        return None
    git_exe = shutil.which("git")
    if git_exe is None:
        return None
    result = subprocess.run(  # noqa: S603 - explicit git executable + arg list
        [git_exe, "-C", str(tflm_root), *args],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    stripped = result.stdout.strip()
    return stripped if stripped else None


def _resolve_provenance(
    tflm_root: Path,
    *,
    tflm_version: str | None,
    tflm_source_url: str | None,
) -> tuple[str, str, str]:
    """Resolve version token, commit marker, and source URL without guessing."""
    version_file = tflm_root / "TFLM_VERSION"
    commit_file = tflm_root / "TFLM_COMMIT"

    commit = _run_git(tflm_root, ["rev-parse", "HEAD"])
    if commit is None and commit_file.is_file():
        commit_text = commit_file.read_text(encoding="utf-8").strip()
        if commit_text:
            commit = commit_text

    resolved_version = tflm_version.strip() if tflm_version else ""
    if not resolved_version and version_file.is_file():
        resolved_version = version_file.read_text(encoding="utf-8").strip()
    if not resolved_version and commit is not None:
        tag = _run_git(tflm_root, ["describe", "--tags", "--exact-match"])
        if tag:
            resolved_version = tag
        else:
            commit_date = _run_git(tflm_root, ["show", "-s", "--format=%cs", "HEAD"])
            short_sha = commit[:8]
            if commit_date:
                resolved_version = f"git-{commit_date.replace('-', '')}-{short_sha}"
            else:
                resolved_version = f"git-{short_sha}"
    if not resolved_version:
        raise ValueError(
            "Unable to determine TFLM version from --version, TFLM_VERSION file, or .git metadata."
        )
    if not _VERSION_TOKEN_RE.match(resolved_version):
        raise ValueError(
            f"Resolved TFLM version {resolved_version!r} contains unsafe filename characters."
        )

    if commit is None:
        commit = (
            "fixture-tree" if "fixture" in resolved_version.lower() else f"tree-{resolved_version}"
        )

    resolved_url = (tflm_source_url or "").strip()
    if not resolved_url:
        git_remote = _run_git(tflm_root, ["remote", "get-url", "origin"])
        resolved_url = git_remote.removesuffix(".git") if git_remote else DEFAULT_SOURCE_URL

    return resolved_version, commit, resolved_url


def _extract_dtypes(text: str) -> list[str]:
    """Extract sorted canonical dtype strings from C++ kTfLite* tokens."""
    dtypes: set[str] = set()
    for token in _TF_LITE_TYPE_RE.findall(text):
        if token in _IGNORED_CPP_TYPES:
            continue
        mapped = _CPP_TYPE_TO_DTYPE.get(token)
        if mapped is not None:
            dtypes.add(mapped)
    return sorted(dtypes)


def _strip_error_type_rejection_ifs(text: str) -> str:
    """Remove `if (cond_on_kTfLite) { ... return kTfLiteError; }` guard blocks."""
    spans: list[tuple[int, int]] = []
    for match in _IF_KW_RE.finditer(text):
        open_paren = match.end() - 1
        close_paren = _find_matching_delimiter(text, open_paren, "(", ")")
        if close_paren == -1:
            continue
        cond = text[open_paren + 1 : close_paren]
        if "kTfLite" not in cond or "==" not in cond or "!=" in cond:
            continue
        brace_idx = close_paren + 1
        while brace_idx < len(text) and text[brace_idx].isspace():
            brace_idx += 1
        if brace_idx >= len(text) or text[brace_idx] != "{":
            continue
        close_brace = _find_matching_delimiter(text, brace_idx, "{", "}")
        if close_brace == -1:
            continue
        body = text[brace_idx + 1 : close_brace]
        if (
            "return kTfLiteError" in body
            and "return kTfLiteOk" not in body
            and "switch" not in body
        ):
            spans.append((match.start(), close_brace + 1))

    if not spans:
        return text

    out: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor:
            continue
        out.append(text[cursor:start])
        out.append(" ")
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _is_dtype_agnostic_reference_kernel(cleaned: str) -> bool:
    """Detect untyped byte-copy or output-only metadata kernels from C++ structure."""
    if _CASE_KTF_RE.search(cleaned) is not None:
        return False
    if "->data.raw" in cleaned and _POS_INPUT_TYPE_RE.search(cleaned) is None:
        return True
    return bool(
        _OUTPUT_ONLY_TYPE_RE.search(cleaned) is not None
        and _GET_TENSOR_DATA_INPUT_RE.search(cleaned) is None
        and not _extract_dtypes(_OUTPUT_ONLY_TYPE_RE.sub("", cleaned))
    )


def _extract_reference_dtypes(text: str) -> tuple[list[str], bool]:
    """Extract positive reference-kernel dtypes and whether the kernel is dtype-agnostic."""
    cleaned = _strip_error_type_rejection_ifs(text)
    if _is_dtype_agnostic_reference_kernel(cleaned):
        return [], True

    no_neg = _ENSURE_NOT_TYPE_RE.sub("", cleaned)
    dtypes = _extract_dtypes(no_neg)
    if dtypes:
        return dtypes, False

    if "->data.raw" not in cleaned:
        scalar_dtypes = {
            _CPP_SCALAR_TO_DTYPE[tok]
            for tok in _GET_TENSOR_DATA_TYPE_RE.findall(cleaned)
            if tok in _CPP_SCALAR_TO_DTYPE
        }
        if scalar_dtypes:
            return sorted(scalar_dtypes), False

    return [], False


def _extract_function_bodies(stripped_text: str) -> dict[str, str]:
    """Index simple single-file function bodies by function identifier for targeted slicing."""
    bodies: dict[str, str] = {}
    func_sig_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{")
    for match in func_sig_re.finditer(stripped_text):
        name = match.group(1)
        if name in {"if", "for", "while", "switch", "catch"}:
            continue
        open_brace = match.end() - 1
        close_brace = _find_matching_delimiter(stripped_text, open_brace, "{", "}")
        if close_brace != -1 and name not in bodies:
            bodies[name] = stripped_text[match.start() : close_brace + 1]
    return bodies


def _collect_reachable_text(
    reg_body: str,
    bodies: dict[str, str],
    extra_texts: list[str],
    *,
    max_depth: int = 6,
) -> str:
    """Follow functions referenced from Register_*() locally within a C++ source unit."""
    seen: set[str] = set()
    frontier: list[str] = [reg_body]
    collected: list[str] = [reg_body]
    all_bodies = dict(bodies)
    for extra in extra_texts:
        for fn_name, fn_body in _extract_function_bodies(extra).items():
            all_bodies.setdefault(fn_name, fn_body)

    for _ in range(max_depth):
        next_frontier: list[str] = []
        for chunk in frontier:
            for ident in _FUNC_CALL_RE.findall(chunk):
                if ident in _IGNORED_IDENTIFIERS or ident in seen:
                    continue
                target = all_bodies.get(ident)
                if target is not None:
                    seen.add(ident)
                    collected.append(target)
                    next_frontier.append(target)
        if not next_frontier:
            break
        frontier = next_frontier

    return "\n".join(collected)


def parse_resolver_registrations(resolver_path: Path) -> list[dict[str, str]]:
    """Parse Add* methods and BuiltinOperator_* bindings from micro_mutable_op_resolver.h."""
    raw = resolver_path.read_text(encoding="utf-8")
    stripped = _strip_cpp_comments(raw)
    discovered: list[dict[str, str]] = []
    seen_builtins: set[str] = set()

    for match in _ADD_METHOD_RE.finditer(stripped):
        method_name = match.group(1)
        open_paren = match.end() - 1
        close_paren = _find_matching_delimiter(stripped, open_paren, "(", ")")
        if close_paren == -1:
            continue
        params_text = stripped[open_paren + 1 : close_paren]
        rest_idx = close_paren + 1
        while rest_idx < len(stripped) and stripped[rest_idx].isspace():
            rest_idx += 1
        if rest_idx >= len(stripped) or stripped[rest_idx] != "{":
            continue
        close_brace = _find_matching_delimiter(stripped, rest_idx, "{", "}")
        if close_brace == -1:
            continue
        body_text = stripped[rest_idx + 1 : close_brace]

        if _ADD_CUSTOM_RE.search(body_text) and not _ADD_BUILTIN_RE.search(body_text):
            continue

        for call_match in _ADD_BUILTIN_RE.finditer(body_text):
            call_open = call_match.end() - 1
            call_close = _find_matching_delimiter(body_text, call_open, "(", ")")
            if call_close == -1:
                continue
            args = _split_top_level_csv(body_text[call_open + 1 : call_close])
            if not args:
                continue
            builtin_match = _BUILTIN_OP_RE.search(args[0])
            if builtin_match is None:
                continue
            builtin_code = builtin_match.group(1)
            if builtin_code in seen_builtins:
                continue

            reg_symbol: str | None = None
            if len(args) >= 2:
                reg_in_arg = _REG_CALL_RE.search(args[1])
                if reg_in_arg is not None:
                    reg_symbol = reg_in_arg.group(1)
            if reg_symbol is None:
                reg_in_param = _REG_CALL_RE.search(params_text)
                if reg_in_param is not None:
                    reg_symbol = reg_in_param.group(1)
            if reg_symbol is None:
                reg_symbol = f"Register_{builtin_code}"

            seen_builtins.add(builtin_code)
            discovered.append(
                {
                    "builtin_code": builtin_code,
                    "resolver_method": method_name,
                    "registration_symbol": reg_symbol,
                }
            )

    discovered.sort(key=lambda item: item["builtin_code"])
    return discovered


def _load_kernel_companions(
    cc_path: Path,
    kernels_dir: Path,
    micro_dir: Path,
    text_cache: dict[Path, str],
) -> tuple[list[Path], list[str]]:
    """Collect companion *_common.cc and header files referenced or stem-matched by cc_path."""
    companions: list[Path] = []
    stem = cc_path.stem
    candidate_names = [
        f"{stem}_common.cc",
        f"{stem}.h",
        f"{stem}_common.h",
    ]
    for cname in candidate_names:
        cpath = kernels_dir / cname
        if cpath.is_file():
            companions.append(cpath)

    raw = text_cache[cc_path]
    for inc in _INCLUDE_KERNEL_RE.findall(raw):
        if "/" in inc or Path(inc).stem in _SHARED_KERNEL_UTILITY_STEMS:
            continue
        inc_path = micro_dir / "kernels" / inc
        if inc_path.is_file() and inc_path not in companions:
            companions.append(inc_path)
            if inc_path.suffix == ".h":
                sibling_cc = inc_path.with_suffix(".cc")
                if sibling_cc.is_file() and sibling_cc not in companions:
                    companions.append(sibling_cc)

    stripped_companions: list[str] = []
    for path in companions:
        if path not in text_cache:
            text_cache[path] = path.read_text(encoding="utf-8")
        stripped_companions.append(_strip_cpp_comments(text_cache[path]))
    return companions, stripped_companions


def _index_registration_definitions(
    cc_paths: list[Path],
) -> tuple[dict[str, list[tuple[Path, str]]], dict[Path, str]]:
    """Index Register_<SYM>() blocks across C++ kernel files."""
    reg_index: dict[str, list[tuple[Path, str]]] = {}
    text_cache: dict[Path, str] = {}

    for path in cc_paths:
        raw = path.read_text(encoding="utf-8")
        text_cache[path] = raw
        stripped = _strip_cpp_comments(raw)
        matched_spans: set[tuple[int, int]] = set()
        for pattern in (_REG_DEF_RE, _REG_FALLBACK_DEF_RE):
            for match in pattern.finditer(stripped):
                symbol = match.group(1)
                brace_idx = stripped.find("{", match.end() - 1)
                if brace_idx == -1:
                    continue
                close_brace = _find_matching_delimiter(stripped, brace_idx, "{", "}")
                if close_brace == -1:
                    continue
                span = (match.start(), close_brace)
                if span in matched_spans:
                    continue
                matched_spans.add(span)
                reg_body = stripped[match.start() : close_brace + 1]
                reg_index.setdefault(symbol, []).append((path, reg_body))

    return reg_index, text_cache


def _match_reference_registration(
    builtin_code: str,
    registration_symbol: str,
    reg_index: dict[str, list[tuple[Path, str]]],
) -> tuple[Path, str] | None:
    """Resolve a builtin op's primary reference kernel registration from parsed C++ symbols."""
    candidates = [registration_symbol, f"Register_{builtin_code}"]
    for cand in candidates:
        hits = reg_index.get(cand)
        if hits:
            return hits[0]

    target_upper = registration_symbol.upper()
    builtin_upper = f"REGISTER_{builtin_code}".upper()
    for sym, hits in sorted(reg_index.items()):
        sym_upper = sym.upper()
        if sym_upper in {target_upper, builtin_upper}:
            return hits[0]
        for suffix in _REG_PRECISION_SUFFIXES:
            if sym_upper.removesuffix(suffix) in {target_upper, builtin_upper}:
                return hits[0]
    return None


def _resolve_cmsis_builtin(
    reg_symbol: str,
    known_reg_to_builtin: dict[str, str],
    known_builtins: set[str],
) -> str | None:
    """Resolve a CMSIS-NN Register_* symbol back to a resolver-discovered BuiltinOperator."""
    if reg_symbol in known_reg_to_builtin:
        return known_reg_to_builtin[reg_symbol]

    base = reg_symbol.removeprefix("Register_")
    if base in known_builtins:
        return base

    for suffix in _REG_PRECISION_SUFFIXES:
        if reg_symbol.endswith(suffix):
            trimmed_reg = reg_symbol[: -len(suffix)]
            if trimmed_reg in known_reg_to_builtin:
                return known_reg_to_builtin[trimmed_reg]
            trimmed_base = trimmed_reg.removeprefix("Register_")
            if trimmed_base in known_builtins:
                return trimmed_base
    return None


def _extract_cmsis_nn_entry(
    builtin_code: str,
    cc_path: Path,
    reg_entries: list[tuple[str, str]],
    *,
    builtins_in_file_count: int,
    tflm_root: Path,
    micro_dir: Path,
    text_cache: dict[Path, str],
) -> dict[str, Any]:
    """Build a CmsisNnKernelEntry dict from parsed CMSIS-NN kernel C++ source."""
    raw = text_cache[cc_path]
    stripped = _strip_cpp_comments(raw)
    local_bodies = _extract_function_bodies(stripped)

    kernels_dir = micro_dir / "kernels"
    _, stripped_companions = _load_kernel_companions(cc_path, kernels_dir, micro_dir, text_cache)

    if builtins_in_file_count <= 1:
        # Single-op files dedicate all helpers/templates in this file to this operator.
        analysis_text = stripped
        raw_scope = raw
    else:
        sliced_chunks = [
            _collect_reachable_text(reg_body, local_bodies, stripped_companions, max_depth=6)
            for _sym, reg_body in reg_entries
        ]
        analysis_text = "\n".join(sliced_chunks)
        raw_scope = analysis_text

    cmsis_apis = sorted(set(_ARM_API_RE.findall(analysis_text)))

    # Activation dtypes supported strictly by CMSIS-NN integer fast paths.
    act_dtypes: set[str] = set()
    for api in cmsis_apis:
        if api.endswith("_s8") or "_s8_" in api or api.endswith("_s4") or "_s4_" in api:
            act_dtypes.add("INT8")
        if api.endswith("_s16") or "_s16_" in api:
            act_dtypes.add("INT16")
    for sym, _body in reg_entries:
        if sym.endswith("_INT8") or sym.endswith("_INT4"):
            act_dtypes.add("INT8")
        elif sym.endswith("_INT16"):
            act_dtypes.add("INT16")
    if not act_dtypes:
        for candidate in _extract_dtypes(analysis_text):
            if candidate in {"INT8", "INT16"}:
                act_dtypes.add(candidate)

    weight_tokens = _WEIGHT_TYPE_RE.findall(analysis_text)
    weight_dtypes = sorted(
        {
            _CPP_TYPE_TO_DTYPE[tok]
            for group_tuple in weight_tokens
            for tok in group_tuple
            if tok and _CPP_TYPE_TO_DTYPE.get(tok) in _CMSIS_WEIGHT_DTYPES
        }
    )
    if not weight_dtypes and _WEIGHT_TENSOR_HINT_RE.search(analysis_text):
        inferred_weights = ["INT4", "INT8"] if any("_s4" in api for api in cmsis_apis) else ["INT8"]
        if "INT8" in act_dtypes or "INT16" in act_dtypes:
            weight_dtypes = inferred_weights

    bias_tokens = _BIAS_TYPE_RE.findall(analysis_text) or _BIAS_TYPE_RE.findall(raw_scope)
    bias_dtypes = sorted(
        {
            _CPP_TYPE_TO_DTYPE[tok]
            for tok in bias_tokens
            if _CPP_TYPE_TO_DTYPE.get(tok) in _CMSIS_BIAS_DTYPES
        }
    )
    if not bias_dtypes and weight_dtypes and _BIAS_TENSOR_HINT_RE.search(analysis_text):
        inferred_biases: set[str] = set()
        if "INT8" in act_dtypes:
            inferred_biases.add("INT32")
        if "INT16" in act_dtypes:
            inferred_biases.update({"INT32", "INT64"})
        bias_dtypes = sorted(inferred_biases)

    has_explicit_sym_guard = bool(_SYMMETRIC_GUARD_RE.search(raw_scope))
    has_asym_filter_offset = bool(_FILTER_OFFSET_ASSIGN_RE.search(analysis_text))
    has_per_channel_quant = "cmsis_nn_per_channel_quant_params" in analysis_text
    requires_symmetric_weights = bool(weight_dtypes) and (
        has_explicit_sym_guard or (has_per_channel_quant and not has_asym_filter_offset)
    )

    requires_dsp = bool(_DSP_MACRO_RE.search(raw_scope)) or any(
        api.startswith(prefix) for api in cmsis_apis for prefix in _DSP_CMSIS_API_PREFIXES
    )

    notes: list[str] = [f"Activations: {', '.join(sorted(act_dtypes)) or 'INT8'}"]
    if weight_dtypes:
        notes.append(f"Weights: {', '.join(weight_dtypes)}")
    if bias_dtypes:
        notes.append(f"Bias: {', '.join(bias_dtypes)}")
    if requires_symmetric_weights:
        notes.append("Requires symmetric weights (zero_point == 0)")
    elif weight_dtypes:
        notes.append("Supports asymmetric weight zero_point via filter_offset")
    notes.append("Requires DSP SIMD" if requires_dsp else "No DSP SIMD required")
    notes.append(f"APIs: {', '.join(cmsis_apis)}")

    return {
        "builtin_code": builtin_code,
        "kernel_source": cc_path.relative_to(tflm_root).as_posix(),
        "cmsis_nn_apis": cmsis_apis,
        "supported_dtypes": sorted(act_dtypes),
        "supported_weight_dtypes": weight_dtypes,
        "supported_bias_dtypes": bias_dtypes,
        "requires_dsp": requires_dsp,
        "requires_symmetric_weights": requires_symmetric_weights,
        "constraint_notes": notes,
    }


def generate_catalog_from_tflm_tree(
    tflm_root: Path,
    *,
    tflm_version: str | None = None,
    tflm_source_url: str | None = None,
) -> dict[str, Any]:
    """Parse a TFLite Micro source checkout and return a deterministic catalog dictionary."""
    root = tflm_root.resolve()
    micro_dir = root / "tensorflow" / "lite" / "micro"
    resolver_path = micro_dir / "micro_mutable_op_resolver.h"
    kernels_dir = micro_dir / "kernels"

    if not resolver_path.is_file():
        raise FileNotFoundError(f"Invalid TFLM tree: missing resolver header at {resolver_path}.")
    if not kernels_dir.is_dir():
        raise FileNotFoundError(f"Invalid TFLM tree: missing kernels directory at {kernels_dir}.")

    resolved_version, tflm_commit, resolved_url = _resolve_provenance(
        root,
        tflm_version=tflm_version,
        tflm_source_url=tflm_source_url,
    )

    resolver_ops = parse_resolver_registrations(resolver_path)
    if not resolver_ops:
        raise ValueError(f"No AddBuiltin operator registrations parsed from {resolver_path}.")

    ref_cc_files = sorted(
        p for p in kernels_dir.glob("*.cc") if p.is_file() and not p.name.endswith("_test.cc")
    )
    reg_index, text_cache = _index_registration_definitions(ref_cc_files)

    parsed_files: set[Path] = {resolver_path}
    supported_ops: dict[str, dict[str, Any]] = {}
    known_reg_to_builtin: dict[str, str] = {}
    known_builtins: set[str] = set()

    for op in resolver_ops:
        builtin_code = op["builtin_code"]
        reg_symbol = op["registration_symbol"]
        known_builtins.add(builtin_code)
        known_reg_to_builtin[reg_symbol] = builtin_code
        known_reg_to_builtin.setdefault(f"Register_{builtin_code}", builtin_code)

        matched = _match_reference_registration(builtin_code, reg_symbol, reg_index)
        if matched is None:
            ref_source = resolver_path.relative_to(root).as_posix()
            supported_dtypes: list[str] = []
        else:
            ref_cc_path, reg_body = matched
            parsed_files.add(ref_cc_path)
            companions, stripped_companions = _load_kernel_companions(
                ref_cc_path, kernels_dir, micro_dir, text_cache
            )
            parsed_files.update(companions)

            stripped_ref = _strip_cpp_comments(text_cache[ref_cc_path])
            local_bodies = _extract_function_bodies(stripped_ref)
            reachable = _collect_reachable_text(reg_body, local_bodies, stripped_companions)
            supported_dtypes, is_agnostic = _extract_reference_dtypes(reachable)
            if not supported_dtypes and not is_agnostic:
                supported_dtypes, _ = _extract_reference_dtypes(
                    "\n".join([stripped_ref, *stripped_companions])
                )
            ref_source = ref_cc_path.relative_to(root).as_posix()

        supported_ops[builtin_code] = {
            "builtin_code": builtin_code,
            "resolver_method": op["resolver_method"],
            "registration_symbol": reg_symbol,
            "supported_dtypes": supported_dtypes,
            "reference_source": ref_source,
        }

    cmsis_dir = kernels_dir / "cmsis_nn"
    cmsis_ops: dict[str, dict[str, Any]] = {}
    if cmsis_dir.is_dir():
        cmsis_cc_files = sorted(
            p for p in cmsis_dir.glob("*.cc") if p.is_file() and not p.name.endswith("_test.cc")
        )
        cmsis_reg_index, cmsis_cache = _index_registration_definitions(cmsis_cc_files)
        text_cache.update(cmsis_cache)

        grouped_cmsis: dict[str, tuple[Path, list[tuple[str, str]]]] = {}
        builtins_per_file: dict[Path, set[str]] = {}
        for sym, hits in sorted(cmsis_reg_index.items()):
            builtin_match = _resolve_cmsis_builtin(sym, known_reg_to_builtin, known_builtins)
            if builtin_match is None:
                continue
            for hit_path, reg_body in hits:
                parsed_files.add(hit_path)
                builtins_per_file.setdefault(hit_path, set()).add(builtin_match)
                existing = grouped_cmsis.get(builtin_match)
                if existing is None:
                    grouped_cmsis[builtin_match] = (hit_path, [(sym, reg_body)])
                elif existing[0] == hit_path:
                    existing[1].append((sym, reg_body))

        for builtin_code, (cc_path, regs) in sorted(grouped_cmsis.items()):
            entry = _extract_cmsis_nn_entry(
                builtin_code,
                cc_path,
                regs,
                builtins_in_file_count=len(builtins_per_file.get(cc_path, set())),
                tflm_root=root,
                micro_dir=micro_dir,
                text_cache=text_cache,
            )
            if entry["cmsis_nn_apis"]:
                cmsis_ops[builtin_code] = entry

    file_digest_lines = [
        f"{path.relative_to(root).as_posix()}:{compute_sha256(path)}"
        for path in sorted(parsed_files, key=lambda p: p.relative_to(root).as_posix())
    ]
    source_files_sha256 = hashlib.sha256("\n".join(file_digest_lines).encode("utf-8")).hexdigest()

    return {
        "schema_version": SCHEMA_VERSION,
        "tflm_version": resolved_version,
        "tflm_commit": tflm_commit,
        "tflm_source_url": resolved_url,
        "generator_script": GENERATOR_SCRIPT_PATH,
        "source_files_sha256": source_files_sha256,
        "tflm_supported_ops": dict(sorted(supported_ops.items())),
        "cmsis_nn_ops": dict(sorted(cmsis_ops.items())),
    }


def serialize_catalog_json(catalog: dict[str, Any]) -> str:
    """Serialize catalog dictionary to canonical deterministic UTF-8 JSON."""
    return json.dumps(catalog, indent=2, sort_keys=True) + "\n"


def compute_catalog_sha256(catalog: dict[str, Any]) -> str:
    """Compute SHA-256 hex digest over the serialized canonical JSON representation."""
    return hashlib.sha256(serialize_catalog_json(catalog).encode("utf-8")).hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for generating tflm_ops_<version>.json."""
    parser = argparse.ArgumentParser(
        description="Generate EdgeForge TFLite Micro operator compatibility catalog JSON.",
    )
    parser.add_argument(
        "--tflm-root",
        type=Path,
        required=True,
        help="Path to the TFLite Micro source tree containing tensorflow/lite/micro/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for tflm_ops_<version>.json (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output JSON file path (overrides --output-dir naming).",
    )
    parser.add_argument(
        "--tflm-version",
        "--version",
        dest="tflm_version",
        type=str,
        default=None,
        help="Optional explicit TFLM version label embedded in catalog and filename.",
    )
    parser.add_argument(
        "--source-url",
        dest="tflm_source_url",
        type=str,
        default=None,
        help="Optional upstream source URL recorded in catalog metadata.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for deterministic TFLM operator catalog generation."""
    args = parse_args(argv)
    catalog = generate_catalog_from_tflm_tree(
        args.tflm_root,
        tflm_version=args.tflm_version,
        tflm_source_url=args.tflm_source_url,
    )
    output_path: Path = (
        args.output
        if args.output is not None
        else args.output_dir / f"tflm_ops_{catalog['tflm_version']}.json"
    )
    serialized = serialize_catalog_json(catalog)
    atomic_write_text(output_path, serialized)
    cmsis_ops = catalog["cmsis_nn_ops"]
    api_count = sum(len(op["cmsis_nn_apis"]) for op in cmsis_ops.values())
    print(
        f"Generated {output_path} "
        f"(tflm_version={catalog['tflm_version']}, "
        f"supported={len(catalog['tflm_supported_ops'])}, "
        f"cmsis_nn={len(cmsis_ops)}, "
        f"cmsis_apis={api_count})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
