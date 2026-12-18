"""Reusable residual blocks for ResNet-18 built from scratch (RES-01)."""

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
        raise RuntimeError(
            "PyTorch is required to build ResNet-18 blocks, but torch is not installed"
        )
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def validate_positive_int(name: str, value: int) -> int:
    """Validate that an integer hyperparameter is >= 1 and not a bool."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def make_projection_shortcut(
    in_channels: int,
    out_channels: int,
    stride: int = 1,
) -> Any:
    """Build a 1x1 Conv2d + BatchNorm2d projection shortcut for residual shape matching."""
    validate_positive_int("in_channels", in_channels)
    validate_positive_int("out_channels", out_channels)
    validate_positive_int("stride", stride)
    torch_mod = _require_torch()
    return torch_mod.nn.Sequential(
        torch_mod.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
        ),
        torch_mod.nn.BatchNorm2d(out_channels),
    )


class BasicBlock(_ModuleBase):
    """Standard ResNet BasicBlock: two 3x3 convolutions with residual skip connection."""

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Any | None = None,
    ) -> None:
        self.in_channels = validate_positive_int("in_channels", in_channels)
        self.out_channels = validate_positive_int("out_channels", out_channels)
        self.stride = validate_positive_int("stride", stride)
        torch_mod = _require_torch()
        super().__init__()

        self.conv1 = torch_mod.nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=False,
        )
        self.bn1 = torch_mod.nn.BatchNorm2d(self.out_channels)
        self.relu = torch_mod.nn.ReLU(inplace=True)
        self.conv2 = torch_mod.nn.Conv2d(
            self.out_channels,
            self.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = torch_mod.nn.BatchNorm2d(self.out_channels)

        if downsample is not None:
            self.downsample = downsample
        elif self.stride != 1 or self.in_channels != self.out_channels:
            self.downsample = make_projection_shortcut(
                self.in_channels,
                self.out_channels,
                stride=self.stride,
            )
        else:
            self.downsample = None

    def forward(self, x: Any) -> Any:
        """Apply two 3x3 conv-BN layers and add the residual (identity or projected) path."""
        identity = self.downsample(x) if self.downsample is not None else x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        return self.relu(out)
