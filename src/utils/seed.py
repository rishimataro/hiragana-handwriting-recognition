"""Reproducible RNG seeding utilities across Python, NumPy, and PyTorch (TRAIN-02)."""

from __future__ import annotations

import importlib
import os
import random
from typing import Any


def _optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def set_seed(seed: int = 42, *, deterministic: bool = True) -> dict[str, Any]:
    """Seed Python, NumPy, and PyTorch RNGs and return deterministic policy metadata."""
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    if not isinstance(deterministic, bool):
        raise ValueError(f"deterministic must be a boolean, got {deterministic!r}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    numpy_seeded = False
    np_mod = _optional_import("numpy")
    if np_mod is not None:
        np_mod.random.seed(seed)
        numpy_seeded = True

    torch_seeded = False
    cuda_seeded = False
    torch_mod = _optional_import("torch")
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        torch_seeded = True
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(seed)
            cuda_seeded = True
        if hasattr(torch_mod.backends, "cudnn"):
            torch_mod.backends.cudnn.deterministic = deterministic
            torch_mod.backends.cudnn.benchmark = not deterministic
        if deterministic and hasattr(torch_mod, "use_deterministic_algorithms"):
            torch_mod.use_deterministic_algorithms(True, warn_only=True)

    return {
        "seed": seed,
        "deterministic": deterministic,
        "numpy_seeded": numpy_seeded,
        "torch_seeded": torch_seeded,
        "cuda_seeded": cuda_seeded,
        "limitations": (
            "torch.use_deterministic_algorithms uses warn_only=True; exact bitwise "
            "reproducibility is not guaranteed across different CUDA architectures or GPUs."
        ),
    }


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for checkpoint resume."""
    state: dict[str, Any] = {"python": random.getstate()}
    np_mod = _optional_import("numpy")
    if np_mod is not None:
        state["numpy"] = np_mod.random.get_state()
    torch_mod = _optional_import("torch")
    if torch_mod is not None:
        state["torch_cpu"] = torch_mod.get_rng_state()
        if torch_mod.cuda.is_available():
            state["torch_cuda_all"] = torch_mod.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """Restore previously captured RNG states when available."""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    np_mod = _optional_import("numpy")
    if np_mod is not None and "numpy" in state:
        np_mod.random.set_state(state["numpy"])
    torch_mod = _optional_import("torch")
    if torch_mod is not None:
        if "torch_cpu" in state:
            torch_mod.set_rng_state(state["torch_cpu"])
        if "torch_cuda_all" in state and torch_mod.cuda.is_available():
            torch_mod.cuda.set_rng_state_all(state["torch_cuda_all"])
