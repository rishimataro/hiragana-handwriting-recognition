"""Optional per-epoch learning rate scheduler factory (TRAIN-02)."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

SUPPORTED_SCHEDULERS = frozenset({"none", "step_lr", "cosine"})


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to build LR scheduler, but torch is not installed"
        ) from exc


def validate_scheduler_config(
    scheduler_cfg: Mapping[str, Any] | None,
    *,
    epochs: int | None = None,
) -> dict[str, Any]:
    """Validate optional scheduler configuration without mutating input."""
    if scheduler_cfg is None:
        return {"name": "none"}
    if not isinstance(scheduler_cfg, Mapping):
        raise ValueError("scheduler_cfg must be a mapping")

    name = str(scheduler_cfg.get("name", "none")).strip().lower()
    if name not in SUPPORTED_SCHEDULERS:
        raise ValueError(
            f"Unsupported scheduler {scheduler_cfg.get('name')!r}; expected one of {sorted(SUPPORTED_SCHEDULERS)}"
        )
    if name == "none":
        return {"name": "none"}

    if name == "step_lr":
        step_size = scheduler_cfg.get("step_size", 10)
        if not isinstance(step_size, int) or isinstance(step_size, bool) or step_size < 1:
            raise ValueError(f"scheduler.step_size must be an integer >= 1, got {step_size!r}")
        gamma = float(scheduler_cfg.get("gamma", 0.1))
        if not math.isfinite(gamma) or gamma <= 0.0 or gamma > 1.0:
            raise ValueError(f"scheduler.gamma must be within (0, 1], got {gamma!r}")
        return {"name": "step_lr", "step_size": step_size, "gamma": gamma}

    t_max = scheduler_cfg.get("t_max", epochs if epochs is not None else 30)
    if not isinstance(t_max, int) or isinstance(t_max, bool) or t_max < 1:
        raise ValueError(f"scheduler.t_max must be an integer >= 1, got {t_max!r}")
    eta_min = float(scheduler_cfg.get("eta_min", 0.0))
    if not math.isfinite(eta_min) or eta_min < 0.0:
        raise ValueError(f"scheduler.eta_min must be >= 0, got {eta_min!r}")
    return {"name": "cosine", "t_max": t_max, "eta_min": eta_min}


def build_scheduler(
    optimizer: Any,
    scheduler_cfg: Mapping[str, Any] | None,
    *,
    epochs: int | None = None,
) -> Any | None:
    """Build an epoch-stepped LR scheduler or return None when scheduler.name == 'none'."""
    cfg = validate_scheduler_config(scheduler_cfg, epochs=epochs)
    if cfg["name"] == "none":
        return None
    torch_mod = _require_torch()
    if cfg["name"] == "step_lr":
        return torch_mod.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg["step_size"],
            gamma=cfg["gamma"],
        )
    return torch_mod.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["t_max"],
        eta_min=cfg["eta_min"],
    )
