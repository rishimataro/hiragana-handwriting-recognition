"""Early stopping monitor tracking validation metrics without touching test data (TRAIN-04)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

MonitorMode = Literal["min", "max"]


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Configuration for validation-metric early stopping."""

    enabled: bool = True
    monitor: str = "val_loss"
    mode: MonitorMode = "min"
    patience: int = 5
    min_delta: float = 0.0


@dataclass(frozen=True)
class EarlyStoppingDecision:
    """Result of evaluating one validation epoch against early stopping state."""

    improved: bool
    should_stop: bool
    best_value: float
    best_epoch: int
    bad_epochs: int
    reason: str | None


def validate_early_stopping_config(config: EarlyStoppingConfig) -> EarlyStoppingConfig:
    """Validate early stopping bounds and mode."""
    if not isinstance(config.enabled, bool):
        raise ValueError(f"early_stopping.enabled must be bool, got {config.enabled!r}")
    if not str(config.monitor).strip():
        raise ValueError("early_stopping.monitor must be a non-empty string")
    if config.mode not in {"min", "max"}:
        raise ValueError(f"early_stopping.mode must be 'min' or 'max', got {config.mode!r}")
    if (
        not isinstance(config.patience, int)
        or isinstance(config.patience, bool)
        or config.patience < 1
    ):
        raise ValueError(f"early_stopping.patience must be >= 1, got {config.patience!r}")
    if not math.isfinite(config.min_delta) or config.min_delta < 0.0:
        raise ValueError(
            f"early_stopping.min_delta must be finite and >= 0, got {config.min_delta!r}"
        )
    return config


class EarlyStopping:
    """Stateful validation plateau tracker with resumable state_dict."""

    def __init__(self, config: EarlyStoppingConfig | None = None) -> None:
        self.config = validate_early_stopping_config(config or EarlyStoppingConfig())
        self.best_value: float | None = None
        self.best_epoch: int = 0
        self.num_bad_epochs: int = 0
        self.should_stop: bool = False
        self.stop_reason: str | None = None

    def _is_improved(self, value: float) -> bool:
        if self.best_value is None:
            return True
        if self.config.mode == "min":
            return value < (self.best_value - self.config.min_delta)
        return value > (self.best_value + self.config.min_delta)

    def step(self, value: float, *, epoch: int) -> EarlyStoppingDecision:
        """Update early stopping state for a completed validation epoch."""
        if not math.isfinite(value):
            raise ValueError(
                f"Validation metric '{self.config.monitor}' at epoch {epoch} is non-finite: {value!r}"
            )
        if epoch < 1:
            raise ValueError(f"epoch must be >= 1, got {epoch!r}")

        improved = self._is_improved(float(value))
        if improved:
            self.best_value = float(value)
            self.best_epoch = epoch
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.config.enabled and self.num_bad_epochs >= self.config.patience:
            self.should_stop = True
            self.stop_reason = "early_stop"
        else:
            self.should_stop = False
            self.stop_reason = None

        assert self.best_value is not None
        return EarlyStoppingDecision(
            improved=improved,
            should_stop=self.should_stop,
            best_value=self.best_value,
            best_epoch=self.best_epoch,
            bad_epochs=self.num_bad_epochs,
            reason=self.stop_reason,
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize internal state for checkpointing and resume."""
        return {
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "num_bad_epochs": self.num_bad_epochs,
            "should_stop": self.should_stop,
            "stop_reason": self.stop_reason,
        }

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        """Restore early stopping state from a checkpoint dictionary."""
        if not state:
            return
        best_val = state.get("best_value")
        self.best_value = float(best_val) if best_val is not None else None
        self.best_epoch = int(state.get("best_epoch", 0))
        self.num_bad_epochs = int(state.get("num_bad_epochs", 0))
        self.should_stop = bool(state.get("should_stop", False))
        raw_reason = state.get("stop_reason")
        self.stop_reason = str(raw_reason) if raw_reason is not None else None
