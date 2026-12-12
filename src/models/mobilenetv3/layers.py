"""MobileNetV3 primitive layers implemented from scratch (MNV-01).

Provides width-rounding (`make_divisible`), `HardSigmoid`, `HardSwish`,
`ConvNormActivation`, and `SqueezeExcitation` blocks without external model libraries.
"""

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
        raise RuntimeError("PyTorch is required to instantiate MobileNetV3-Small layers")
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def make_divisible(value: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round channel counts to the nearest multiple of `divisor` (MobileNetV3 convention)."""
    if divisor < 1:
        raise ValueError(f"divisor must be >= 1, got {divisor!r}")
    floor_min = divisor if min_value is None else min_value
    new_v = max(floor_min, int(value + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * value:
        new_v += divisor
    return int(new_v)


class HardSigmoid(_ModuleBase):
    """Piecewise-linear hard-sigmoid activation: relu6(x + 3) / 6."""

    def __init__(self, inplace: bool = True) -> None:
        _require_torch()
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Any) -> Any:
        torch_mod = _require_torch()
        return torch_mod.nn.functional.relu6(x + 3.0, inplace=self.inplace) / 6.0


class HardSwish(_ModuleBase):
    """Piecewise-linear hard-swish activation: x * relu6(x + 3) / 6."""

    def __init__(self, inplace: bool = True) -> None:
        _require_torch()
        super().__init__()
        self.inplace = inplace

    def forward(self, x: Any) -> Any:
        torch_mod = _require_torch()
        return x * (torch_mod.nn.functional.relu6(x + 3.0, inplace=self.inplace) / 6.0)


def make_activation(name: str, *, inplace: bool = True) -> Any:
    """Create activation layer from name ('relu', 'hard_swish', or 'none')."""
    torch_mod = _require_torch()
    normalized = name.strip().lower()
    if normalized == "relu":
        return torch_mod.nn.ReLU(inplace=inplace)
    if normalized in {"hard_swish", "hswish"}:
        return HardSwish(inplace=inplace)
    if normalized == "none":
        return torch_mod.nn.Identity()
    raise ValueError(f"Unsupported MobileNetV3 activation {name!r}")


class ConvNormActivation(_ModuleBase):
    """Standard Conv2d + BatchNorm2d + optional nonlinearity building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: str = "relu",
    ) -> None:
        torch_mod = _require_torch()
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = torch_mod.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = torch_mod.nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01)
        self.act = make_activation(activation, inplace=True)

    def forward(self, x: Any) -> Any:
        return self.act(self.bn(self.conv(x)))


class SqueezeExcitation(_ModuleBase):
    """MobileNetV3 Squeeze-and-Excitation channel attention with ReLU + HardSigmoid."""

    def __init__(self, input_channels: int, squeeze_factor: int = 4) -> None:
        torch_mod = _require_torch()
        super().__init__()
        squeeze_channels = make_divisible(input_channels / squeeze_factor, 8)
        self.pool = torch_mod.nn.AdaptiveAvgPool2d(1)
        self.fc1 = torch_mod.nn.Conv2d(input_channels, squeeze_channels, kernel_size=1)
        self.relu = torch_mod.nn.ReLU(inplace=True)
        self.fc2 = torch_mod.nn.Conv2d(squeeze_channels, input_channels, kernel_size=1)
        self.scale_activation = HardSigmoid(inplace=True)

    def forward(self, x: Any) -> Any:
        scale = self.pool(x)
        scale = self.relu(self.fc1(scale))
        scale = self.scale_activation(self.fc2(scale))
        return x * scale
