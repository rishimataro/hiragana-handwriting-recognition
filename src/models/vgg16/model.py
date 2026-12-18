"""VGG-16 architecture built from scratch (VGG-01).

Reference: Simonyan & Zisserman (2014), "Very Deep Convolutional Networks for Large-Scale
Image Recognition" (arXiv:1409.1556).
Input contract: (B, 3, 64, 64) BCHW float32 tensor (also supports 224x224 via AdaptiveAvgPool2d).
Output contract: (B, num_classes) raw logits (no output probability normalization).
Weights are strictly randomly initialized; no pretrained checkpoints or downloads are used.

Differences from original ImageNet VGG-16 (Configuration D):
- BatchNorm2d enabled by default after each Conv2d (variant ``vgg16_bn_compact``) to stabilize
  from-scratch training on 64x64 inputs; can be disabled via ``batch_norm=False``.
- Compact classifier head: AdaptiveAvgPool2d((2, 2)) -> Flatten(2048) -> Linear(2048, 512) ->
  ReLU -> Dropout(0.5) -> Linear(512, num_classes), replacing the 7x7 -> 4096 -> 4096 head.
"""

from __future__ import annotations

import importlib
from typing import Any

from src.models.vgg16.blocks import VGGConvBlock

# 5 convolution stages with conv counts [2, 2, 3, 3, 3]
_VGG16_STAGE_CONFIG: tuple[tuple[int, int], ...] = (
    (64, 2),
    (128, 2),
    (256, 3),
    (512, 3),
    (512, 3),
)


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _require_torch() -> Any:
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError("PyTorch is required to build VGG-16, but torch is not installed")
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def _validate_model_args(
    *,
    num_classes: int,
    in_channels: int,
    batch_norm: bool,
    dropout: float,
    hidden_dim: int,
) -> None:
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    if not isinstance(in_channels, int) or isinstance(in_channels, bool) or in_channels < 1:
        raise ValueError(f"in_channels must be an integer >= 1, got {in_channels!r}")
    if not isinstance(batch_norm, bool):
        raise ValueError(f"batch_norm must be a bool, got {batch_norm!r}")
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not (0.0 <= float(dropout) < 1.0)
    ):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
    if not isinstance(hidden_dim, int) or isinstance(hidden_dim, bool) or hidden_dim < 1:
        raise ValueError(f"hidden_dim must be an integer >= 1, got {hidden_dim!r}")


def get_architecture_spec(
    *,
    num_classes: int = 46,
    in_channels: int = 3,
    batch_norm: bool = True,
    dropout: float = 0.5,
    hidden_dim: int = 512,
    input_size: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Return pure-Python VGG-16 stage specification and 64x64 spatial/channel schedule."""
    _validate_model_args(
        num_classes=num_classes,
        in_channels=in_channels,
        batch_norm=batch_norm,
        dropout=dropout,
        hidden_dim=hidden_dim,
    )

    if (
        not isinstance(input_size, (tuple, list))
        or len(input_size) != 2
        or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 for dim in input_size)
    ):
        raise ValueError(f"input_size must be a 2-tuple of integers >= 1, got {input_size!r}")
    h, w = int(input_size[0]), int(input_size[1])
    spatial_schedule: list[tuple[int, int]] = [(h, w)]
    stages: list[dict[str, Any]] = []
    prev_channels = in_channels

    for idx, (out_channels, num_convs) in enumerate(_VGG16_STAGE_CONFIG, start=1):
        h, w = max(1, h // 2), max(1, w // 2)
        spatial_schedule.append((h, w))
        stages.append(
            {
                "stage": f"block{idx}",
                "num_convs": num_convs,
                "kernel_size": 3,
                "padding": 1,
                "batch_norm": batch_norm,
                "in_channels": prev_channels,
                "out_channels": out_channels,
                "pool": "MaxPool2d(2, 2)",
                "spatial": (h, w),
            }
        )
        prev_channels = out_channels

    variant = "vgg16_bn_compact" if batch_norm else "vgg16_compact"
    return {
        "name": "vgg16",
        "variant": variant,
        "reference": (
            "Simonyan & Zisserman (2014), Very Deep Convolutional Networks for "
            "Large-Scale Image Recognition (arXiv:1409.1556)"
        ),
        "weights": None,
        "has_softmax": False,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "batch_norm": batch_norm,
        "conv_counts": [num_convs for _, num_convs in _VGG16_STAGE_CONFIG],
        "adaptive_pool_output": (2, 2),
        "classifier_in_features": prev_channels * 2 * 2,
        "classifier_hidden_dim": hidden_dim,
        "dropout": float(dropout),
        "stages": stages,
        "spatial_schedule_64x64": spatial_schedule,
        "differences_from_original": [
            "Compact head: AdaptiveAvgPool2d((2, 2)) + Linear(2048 -> hidden_dim -> num_classes) "
            "instead of 7x7 + 4096 -> 4096 -> 1000.",
            "Optional BatchNorm2d after each 3x3 Conv2d (enabled by default for scratch stability).",
        ],
    }


class VGG16(_ModuleBase):
    """From-scratch VGG-16 classifier outputting raw logits (B, num_classes)."""

    def __init__(
        self,
        *,
        num_classes: int = 46,
        in_channels: int = 3,
        batch_norm: bool = True,
        dropout: float = 0.5,
        hidden_dim: int = 512,
    ) -> None:
        _validate_model_args(
            num_classes=num_classes,
            in_channels=in_channels,
            batch_norm=batch_norm,
            dropout=dropout,
            hidden_dim=hidden_dim,
        )
        torch_mod = _require_torch()
        super().__init__()

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.batch_norm = batch_norm
        self.dropout = float(dropout)
        self.hidden_dim = int(hidden_dim)
        self.variant = "vgg16_bn_compact" if batch_norm else "vgg16_compact"

        self.features = torch_mod.nn.Sequential()
        prev_channels = self.in_channels
        for idx, (out_channels, num_convs) in enumerate(_VGG16_STAGE_CONFIG, start=1):
            self.features.add_module(
                f"block{idx}",
                VGGConvBlock(
                    in_channels=prev_channels,
                    out_channels=out_channels,
                    num_convs=num_convs,
                    batch_norm=self.batch_norm,
                ),
            )
            prev_channels = out_channels

        self.avgpool = torch_mod.nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = torch_mod.nn.Sequential(
            torch_mod.nn.Linear(prev_channels * 2 * 2, self.hidden_dim),
            torch_mod.nn.ReLU(inplace=True),
            torch_mod.nn.Dropout(p=self.dropout),
            torch_mod.nn.Linear(self.hidden_dim, self.num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        torch_mod = _require_torch()
        for module in self.modules():
            if isinstance(module, torch_mod.nn.Conv2d):
                torch_mod.nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
                if module.bias is not None:
                    torch_mod.nn.init.zeros_(module.bias)
            elif isinstance(module, torch_mod.nn.BatchNorm2d):
                torch_mod.nn.init.ones_(module.weight)
                torch_mod.nn.init.zeros_(module.bias)
            elif isinstance(module, torch_mod.nn.Linear):
                torch_mod.nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    torch_mod.nn.init.zeros_(module.bias)

    def forward(self, x: Any) -> Any:
        """Compute raw logits of shape (B, num_classes) from 4D BCHW input tensor."""
        if getattr(x, "ndim", None) != 4:
            shape = getattr(x, "shape", type(x).__name__)
            raise ValueError(f"Expected 4D BCHW tensor, got {shape!r}")
        if int(x.shape[1]) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {int(x.shape[1])}")
        if int(x.shape[2]) < 32 or int(x.shape[3]) < 32:
            raise ValueError(
                f"Expected spatial dimensions >= (32, 32) for 5 MaxPool2d stages, "
                f"got ({int(x.shape[2])}, {int(x.shape[3])})"
            )
        out = self.features(x)
        out = self.avgpool(out)
        out = out.flatten(1)
        return self.classifier(out)


def build_model(
    num_classes: int = 46,
    *,
    in_channels: int = 3,
    batch_norm: bool = True,
    dropout: float = 0.5,
    hidden_dim: int = 512,
) -> VGG16:
    """Build a randomly initialized VGG-16 model trained from scratch."""
    return VGG16(
        num_classes=num_classes,
        in_channels=in_channels,
        batch_norm=batch_norm,
        dropout=dropout,
        hidden_dim=hidden_dim,
    )


def count_parameters(model: Any) -> dict[str, int]:
    """Count total and trainable parameters of a PyTorch model."""
    _require_torch()
    params = list(model.parameters())
    total = sum(int(p.numel()) for p in params)
    trainable = sum(int(p.numel()) for p in params if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
    }
