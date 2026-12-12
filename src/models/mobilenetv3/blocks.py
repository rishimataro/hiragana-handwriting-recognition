"""Inverted residual bottleneck blocks for MobileNetV3-Small (MNV-01)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from src.models.mobilenetv3.layers import (
    ConvNormActivation,
    SqueezeExcitation,
    make_divisible,
)


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _require_torch() -> Any:
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError("PyTorch is required to instantiate InvertedResidual blocks")
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


@dataclass(frozen=True)
class InvertedResidualConfig:
    """Configuration for a single MobileNetV3 inverted residual block."""

    input_channels: int
    kernel: int
    expanded_channels: int
    out_channels: int
    use_se: bool
    activation: str
    stride: int
    width_mult: float = 1.0

    @classmethod
    def adjusted(
        cls,
        *,
        input_channels: int,
        kernel: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str,
        stride: int,
        width_mult: float = 1.0,
    ) -> InvertedResidualConfig:
        """Scale block channel widths by `width_mult` and round to multiples of 8."""
        return cls(
            input_channels=make_divisible(input_channels * width_mult, 8),
            kernel=kernel,
            expanded_channels=make_divisible(expanded_channels * width_mult, 8),
            out_channels=make_divisible(out_channels * width_mult, 8),
            use_se=use_se,
            activation=activation,
            stride=stride,
            width_mult=width_mult,
        )


class InvertedResidual(_ModuleBase):
    """MobileNetV3 inverted residual block with optional expansion, SE, and skip connection."""

    def __init__(self, cfg: InvertedResidualConfig) -> None:
        torch_mod = _require_torch()
        super().__init__()
        if cfg.stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {cfg.stride!r}")
        if cfg.kernel not in (3, 5):
            raise ValueError(f"kernel must be 3 or 5, got {cfg.kernel!r}")

        self.use_res_connect = cfg.stride == 1 and cfg.input_channels == cfg.out_channels

        layers: list[Any] = []
        if cfg.expanded_channels != cfg.input_channels:
            layers.append(
                ConvNormActivation(
                    cfg.input_channels,
                    cfg.expanded_channels,
                    kernel_size=1,
                    stride=1,
                    activation=cfg.activation,
                )
            )
        layers.append(
            ConvNormActivation(
                cfg.expanded_channels,
                cfg.expanded_channels,
                kernel_size=cfg.kernel,
                stride=cfg.stride,
                groups=cfg.expanded_channels,
                activation=cfg.activation,
            )
        )
        if cfg.use_se:
            layers.append(SqueezeExcitation(cfg.expanded_channels))
        layers.append(
            ConvNormActivation(
                cfg.expanded_channels,
                cfg.out_channels,
                kernel_size=1,
                stride=1,
                activation="none",
            )
        )
        self.block = torch_mod.nn.Sequential(*layers)

    def forward(self, x: Any) -> Any:
        out = self.block(x)
        if self.use_res_connect:
            return x + out
        return out
