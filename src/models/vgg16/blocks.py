"""Reusable convolutional stage blocks for VGG-16 built from scratch (VGG-01)."""

from __future__ import annotations

import importlib
from typing import Any


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _require_torch() -> Any:
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError("PyTorch is required to build VGG-16 blocks, but torch is not installed")
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def _validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


class VGGConvBlock(_ModuleBase):
    """Single VGG stage: N x (Conv 3x3 pad=1 -> [BatchNorm2d] -> ReLU) followed by MaxPool 2x2."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_convs: int,
        *,
        batch_norm: bool = True,
    ) -> None:
        _validate_positive_int("in_channels", in_channels)
        _validate_positive_int("out_channels", out_channels)
        _validate_positive_int("num_convs", num_convs)
        if not isinstance(batch_norm, bool):
            raise ValueError(f"batch_norm must be a bool, got {batch_norm!r}")
        torch_mod = _require_torch()
        super().__init__()

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.num_convs = int(num_convs)
        self.batch_norm = batch_norm

        layers: list[Any] = []
        current_in = self.in_channels
        for _ in range(self.num_convs):
            layers.append(
                torch_mod.nn.Conv2d(
                    current_in,
                    self.out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=not self.batch_norm,
                )
            )
            if self.batch_norm:
                layers.append(torch_mod.nn.BatchNorm2d(self.out_channels))
            layers.append(torch_mod.nn.ReLU(inplace=True))
            current_in = self.out_channels
        layers.append(torch_mod.nn.MaxPool2d(kernel_size=2, stride=2))

        self.block = torch_mod.nn.Sequential(*layers)

    def forward(self, x: Any) -> Any:
        return self.block(x)
