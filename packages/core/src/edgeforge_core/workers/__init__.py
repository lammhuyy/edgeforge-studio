"""Isolated conversion stage subprocess workers."""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


@contextlib.contextmanager
def redirect_framework_io(log_path: Path) -> Iterator[None]:
    """Redirect Python and native stdout/stderr to log_path so worker stdout stays JSON-only."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_fh:
        log_fd = log_fh.fileno()
        orig_out_fd: int | None = None
        orig_err_fd: int | None = None
        saved_out_fd: int | None = None
        saved_err_fd: int | None = None
        try:
            orig_out_fd = sys.stdout.fileno()
            orig_err_fd = sys.stderr.fileno()
            sys.stdout.flush()
            sys.stderr.flush()
            saved_out_fd = os.dup(orig_out_fd)
            saved_err_fd = os.dup(orig_err_fd)
            os.dup2(log_fd, orig_out_fd)
            os.dup2(log_fd, orig_err_fd)
        except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
            if saved_out_fd is not None:
                os.close(saved_out_fd)
                saved_out_fd = None
            if saved_err_fd is not None:
                os.close(saved_err_fd)
                saved_err_fd = None

        try:
            with contextlib.redirect_stdout(log_fh), contextlib.redirect_stderr(log_fh):
                yield
        finally:
            try:
                log_fh.flush()
            finally:
                if saved_out_fd is not None and orig_out_fd is not None:
                    try:
                        os.dup2(saved_out_fd, orig_out_fd)
                    finally:
                        os.close(saved_out_fd)
                if saved_err_fd is not None and orig_err_fd is not None:
                    try:
                        os.dup2(saved_err_fd, orig_err_fd)
                    finally:
                        os.close(saved_err_fd)


def seed_worker_rngs(seed: int, *, torch_mod: Any = None, tf_mod: Any = None) -> None:
    """Seed stdlib, NumPy, and optional framework RNGs deterministically."""
    random.seed(seed)
    try:
        np_mod: Any = importlib.import_module("numpy")
    except ImportError:
        np_mod = None
    if np_mod is not None:
        np_mod.random.seed(seed)
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        cuda_mod = getattr(torch_mod, "cuda", None)
        if (
            cuda_mod is not None
            and callable(getattr(cuda_mod, "is_available", None))
            and cuda_mod.is_available()
            and callable(getattr(cuda_mod, "manual_seed_all", None))
        ):
            cuda_mod.manual_seed_all(seed)
        backends_mod = getattr(torch_mod, "backends", None)
        cudnn_mod = getattr(backends_mod, "cudnn", None)
        if cudnn_mod is not None:
            cudnn_mod.deterministic = True
            cudnn_mod.benchmark = False
        if hasattr(torch_mod, "set_num_threads"):
            torch_mod.set_num_threads(1)
        if hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(True, warn_only=True)
    if tf_mod is not None and hasattr(tf_mod, "random"):
        tf_mod.random.set_seed(seed)


__all__ = ["redirect_framework_io", "seed_worker_rngs"]
