"""Building blocks for DenseNet-121 trained from scratch (DEN-01).

Reference: Huang et al. (2017), "Densely Connected Convolutional Networks" (CVPR 2017).
Implements DenseLayer (BN-ReLU-1x1-BN-ReLU-3x3 with channel concatenation),
DenseBlock (stacked DenseLayers with constant growth rate k), and Transition
(BN-ReLU-1x1 compression + 2x2 AvgPool).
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
        raise RuntimeError(
            "PyTorch is required to build DenseNet-121 blocks, but torch is not installed"
        )
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


class DenseLayer(_ModuleBase):
    """Pre-activation bottleneck layer: BN-ReLU-Conv1x1(4k)-BN-ReLU-Conv3x3(k) + concat."""

    def __init__(
        self,
        num_input_features: int,
        growth_rate: int,
        bn_size: int = 4,
        drop_rate: float = 0.0,
    ) -> None:
        torch_mod = _require_torch()
        if num_input_features < 1 or growth_rate < 1 or bn_size < 1:
            raise ValueError(
                "num_input_features, growth_rate, and bn_size must be >= 1; "
                f"got ({num_input_features}, {growth_rate}, {bn_size})"
            )
        if not (0.0 <= drop_rate < 1.0):
            raise ValueError(f"drop_rate must be in [0.0, 1.0), got {drop_rate!r}")
        super().__init__()

        self.num_input_features = int(num_input_features)
        self.growth_rate = int(growth_rate)
        self.bn_size = int(bn_size)
        self.drop_rate = float(drop_rate)
        self.out_channels = self.num_input_features + self.growth_rate

        bottleneck_channels = self.bn_size * self.growth_rate
        self.norm1 = torch_mod.nn.BatchNorm2d(self.num_input_features)
        self.relu1 = torch_mod.nn.ReLU(inplace=True)
        self.conv1 = torch_mod.nn.Conv2d(
            self.num_input_features,
            bottleneck_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.norm2 = torch_mod.nn.BatchNorm2d(bottleneck_channels)
        self.relu2 = torch_mod.nn.ReLU(inplace=True)
        self.conv2 = torch_mod.nn.Conv2d(
            bottleneck_channels,
            self.growth_rate,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

    def forward(self, x: Any) -> Any:
        """Compute bottleneck features and concatenate along channel dimension."""
        torch_mod = _require_torch()
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.conv2(self.relu2(self.norm2(out)))
        if self.drop_rate > 0.0:
            out = torch_mod.nn.functional.dropout(
                out,
                p=self.drop_rate,
                training=self.training,
            )
        return torch_mod.cat([x, out], dim=1)


class DenseBlock(_ModuleBase):
    """Stack of DenseLayers where each layer receives all preceding feature maps."""

    def __init__(
        self,
        num_layers: int,
        num_input_features: int,
        growth_rate: int,
        bn_size: int = 4,
        drop_rate: float = 0.0,
    ) -> None:
        torch_mod = _require_torch()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers!r}")
        super().__init__()

        self.num_layers = int(num_layers)
        self.in_channels = int(num_input_features)
        self.growth_rate = int(growth_rate)
        self.out_channels = self.in_channels + self.num_layers * self.growth_rate

        layers: list[Any] = []
        for idx in range(self.num_layers):
            layers.append(
                DenseLayer(
                    num_input_features=self.in_channels + idx * self.growth_rate,
                    growth_rate=self.growth_rate,
                    bn_size=bn_size,
                    drop_rate=drop_rate,
                )
            )
        self.layers = torch_mod.nn.ModuleList(layers)

    def forward(self, x: Any) -> Any:
        """Sequentially apply DenseLayers, growing channel count by growth_rate per layer."""
        for layer in self.layers:
            x = layer(x)
        return x


class Transition(_ModuleBase):
    """Transition layer between DenseBlocks: BN-ReLU-Conv1x1 compression + 2x2 AvgPool."""

    def __init__(self, num_input_features: int, num_output_features: int) -> None:
        torch_mod = _require_torch()
        if num_input_features < 1 or num_output_features < 1:
            raise ValueError(
                "num_input_features and num_output_features must be >= 1; "
                f"got ({num_input_features}, {num_output_features})"
            )
        super().__init__()

        self.in_channels = int(num_input_features)
        self.out_channels = int(num_output_features)
        self.norm = torch_mod.nn.BatchNorm2d(self.in_channels)
        self.relu = torch_mod.nn.ReLU(inplace=True)
        self.conv = torch_mod.nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=1,
            stride=1,
            bias=False,
        )
        self.pool = torch_mod.nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: Any) -> Any:
        """Compress channel count and halve spatial resolution."""
        return self.pool(self.conv(self.relu(self.norm(x))))
