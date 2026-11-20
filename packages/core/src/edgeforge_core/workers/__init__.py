"""Isolated conversion stage subprocess workers."""

from __future__ import annotations

import contextlib
import importlib
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any


@contextlib.contextmanager
def redirect_framework_io(log_path: Path) -> Iterator[None]:
    """Redirect Python sys.stdout and sys.stderr to log_path so worker stdout stays JSON-only."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        log_path.open("a", encoding="utf-8") as log_fh,
        contextlib.redirect_stdout(log_fh),
        contextlib.redirect_stderr(log_fh),
    ):
        yield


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
        if hasattr(torch_mod, "set_num_threads"):
            torch_mod.set_num_threads(1)
        if hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(True, warn_only=True)
    if tf_mod is not None and hasattr(tf_mod, "random"):
        tf_mod.random.set_seed(seed)


__all__ = ["redirect_framework_io", "seed_worker_rngs"]
