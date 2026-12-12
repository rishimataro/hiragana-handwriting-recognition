"""Loss and optimizer builders with strict config validation (TRAIN-02)."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

SUPPORTED_OPTIMIZERS = frozenset({"adam", "adamw", "sgd"})
SUPPORTED_LOSSES = frozenset({"cross_entropy"})


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to build loss/optimizer, but torch is not installed"
        ) from exc


def validate_optimizer_config(
    optimizer_cfg: Mapping[str, Any],
    *,
    learning_rate: float,
) -> dict[str, Any]:
    """Validate optimizer name, learning rate, and weight decay into a fresh normalized dict."""
    if not isinstance(optimizer_cfg, Mapping):
        raise ValueError("optimizer_cfg must be a mapping")
    name = str(optimizer_cfg.get("name", "adam")).strip().lower()
    if name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer {optimizer_cfg.get('name')!r}; expected one of {sorted(SUPPORTED_OPTIMIZERS)}"
        )
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or float(learning_rate) <= 0.0
    ):
        raise ValueError(f"learning_rate must be a finite float > 0, got {learning_rate!r}")

    weight_decay = optimizer_cfg.get("weight_decay", 0.0)
    if (
        isinstance(weight_decay, bool)
        or not isinstance(weight_decay, (int, float))
        or not math.isfinite(weight_decay)
        or float(weight_decay) < 0.0
    ):
        raise ValueError(f"weight_decay must be a finite float >= 0, got {weight_decay!r}")

    normalized: dict[str, Any] = {
        "name": name,
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
    }
    if name in {"adam", "adamw"}:
        betas = optimizer_cfg.get("betas", (0.9, 0.999))
        if len(betas) != 2 or any(not (0.0 <= float(b) < 1.0) for b in betas):
            raise ValueError(f"betas must be 2 values in [0, 1), got {betas!r}")
        normalized["betas"] = (float(betas[0]), float(betas[1]))
        eps = float(optimizer_cfg.get("eps", 1e-8))
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        normalized["eps"] = eps
    elif name == "sgd":
        momentum = float(optimizer_cfg.get("momentum", 0.9))
        if not math.isfinite(momentum) or momentum < 0.0:
            raise ValueError(f"momentum must be >= 0, got {momentum!r}")
        normalized["momentum"] = momentum
        normalized["nesterov"] = bool(optimizer_cfg.get("nesterov", False))

    return normalized


def validate_loss_config(
    loss_name: str = "cross_entropy",
    *,
    label_smoothing: float = 0.0,
) -> dict[str, Any]:
    """Validate loss function name and optional label smoothing into a fresh normalized dict."""
    normalized = str(loss_name).strip().lower()
    if normalized not in SUPPORTED_LOSSES:
        raise ValueError(
            f"Unsupported loss {loss_name!r}; expected one of {sorted(SUPPORTED_LOSSES)}"
        )
    if (
        isinstance(label_smoothing, bool)
        or not isinstance(label_smoothing, (int, float))
        or not math.isfinite(label_smoothing)
        or not (0.0 <= float(label_smoothing) < 1.0)
    ):
        raise ValueError(
            f"label_smoothing must be a finite float in [0.0, 1.0), got {label_smoothing!r}"
        )
    return {"name": normalized, "label_smoothing": float(label_smoothing)}


def build_loss(
    loss_name: str = "cross_entropy",
    *,
    label_smoothing: float = 0.0,
) -> Any:
    """Build CrossEntropyLoss operating on raw logits (no Softmax in model)."""
    cfg = validate_loss_config(loss_name, label_smoothing=label_smoothing)
    torch_mod = _require_torch()
    return torch_mod.nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])


def build_optimizer(
    model: Any,
    optimizer_cfg: Mapping[str, Any],
    *,
    learning_rate: float,
) -> Any:
    """Construct a PyTorch optimizer from validated config and trainable model parameters."""
    cfg = validate_optimizer_config(optimizer_cfg, learning_rate=learning_rate)
    torch_mod = _require_torch()
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters (requires_grad=True)")

    if cfg["name"] == "adam":
        return torch_mod.optim.Adam(
            params,
            lr=cfg["learning_rate"],
            betas=cfg["betas"],
            eps=cfg["eps"],
            weight_decay=cfg["weight_decay"],
        )
    if cfg["name"] == "adamw":
        return torch_mod.optim.AdamW(
            params,
            lr=cfg["learning_rate"],
            betas=cfg["betas"],
            eps=cfg["eps"],
            weight_decay=cfg["weight_decay"],
        )
    return torch_mod.optim.SGD(
        params,
        lr=cfg["learning_rate"],
        momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"],
        nesterov=cfg["nesterov"],
    )
