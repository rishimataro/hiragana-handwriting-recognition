"""DenseNet-121 architecture built from scratch (DEN-01).

Reference: Huang et al. (2017), "Densely Connected Convolutional Networks" (arXiv:1608.06993).
Input contract: (B, 3, 64, 64) BCHW float32 tensor (also supports 224x224).
Output contract: (B, num_classes) raw logits (no output probability normalization).
Weights are strictly randomly initialized; no pretrained checkpoints or downloads are used.
"""

from __future__ import annotations

import importlib
import time
from typing import Any

from src.models.densenet121.blocks import DenseBlock, Transition

_DENSENET121_BLOCK_CONFIG: tuple[int, int, int, int] = (6, 12, 24, 16)


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _require_torch() -> Any:
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError("PyTorch is required to build DenseNet-121, but torch is not installed")
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def _validate_model_args(
    *,
    num_classes: int,
    growth_rate: int,
    block_config: tuple[int, ...],
    num_init_features: int,
    bn_size: int,
    drop_rate: float,
    in_channels: int,
) -> None:
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    if not isinstance(growth_rate, int) or isinstance(growth_rate, bool) or growth_rate < 1:
        raise ValueError(f"growth_rate must be an integer >= 1, got {growth_rate!r}")
    if (
        not isinstance(block_config, (tuple, list))
        or len(block_config) == 0
        or any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in block_config)
    ):
        raise ValueError(
            f"block_config must be a non-empty tuple of ints >= 1, got {block_config!r}"
        )
    if (
        not isinstance(num_init_features, int)
        or isinstance(num_init_features, bool)
        or num_init_features < 1
    ):
        raise ValueError(f"num_init_features must be an integer >= 1, got {num_init_features!r}")
    if not isinstance(bn_size, int) or isinstance(bn_size, bool) or bn_size < 1:
        raise ValueError(f"bn_size must be an integer >= 1, got {bn_size!r}")
    if (
        isinstance(drop_rate, bool)
        or not isinstance(drop_rate, (int, float))
        or not (0.0 <= drop_rate < 1.0)
    ):
        raise ValueError(f"drop_rate must be in [0.0, 1.0), got {drop_rate!r}")
    if not isinstance(in_channels, int) or isinstance(in_channels, bool) or in_channels < 1:
        raise ValueError(f"in_channels must be an integer >= 1, got {in_channels!r}")


def get_architecture_spec(
    *,
    num_classes: int = 46,
    growth_rate: int = 32,
    block_config: tuple[int, ...] = _DENSENET121_BLOCK_CONFIG,
    num_init_features: int = 64,
    bn_size: int = 4,
    in_channels: int = 3,
    input_size: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Return pure-Python DenseNet-121 stage specification and 64x64 spatial/channel schedule."""
    _validate_model_args(
        num_classes=num_classes,
        growth_rate=growth_rate,
        block_config=tuple(block_config),
        num_init_features=num_init_features,
        bn_size=bn_size,
        drop_rate=0.0,
        in_channels=in_channels,
    )

    h, w = input_size
    spatial_schedule: list[tuple[int, int]] = [(h, w)]
    # Stem Conv 7x7 s=2 -> MaxPool 3x3 s=2
    h, w = (h + 1) // 2, (w + 1) // 2
    spatial_schedule.append((h, w))
    h, w = (h + 1) // 2, (w + 1) // 2
    spatial_schedule.append((h, w))

    stages: list[dict[str, Any]] = []
    num_features = num_init_features
    for idx, num_layers in enumerate(block_config):
        out_features = num_features + num_layers * growth_rate
        stages.append(
            {
                "stage": f"denseblock{idx + 1}",
                "num_layers": num_layers,
                "in_channels": num_features,
                "out_channels": out_features,
                "spatial": (h, w),
            }
        )
        num_features = out_features
        if idx != len(block_config) - 1:
            compressed = num_features // 2
            h, w = max(1, h // 2), max(1, w // 2)
            spatial_schedule.append((h, w))
            stages.append(
                {
                    "stage": f"transition{idx + 1}",
                    "in_channels": num_features,
                    "out_channels": compressed,
                    "spatial": (h, w),
                }
            )
            num_features = compressed

    return {
        "name": "densenet121",
        "variant": "densenet121",
        "reference": "Huang et al. (2017), Densely Connected Convolutional Networks (CVPR 2017)",
        "weights": None,
        "has_softmax": False,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "growth_rate": growth_rate,
        "block_config": tuple(block_config),
        "num_init_features": num_init_features,
        "bn_size": bn_size,
        "final_features": num_features,
        "stages": stages,
        "spatial_schedule_64x64": spatial_schedule,
    }


class DenseNet121(_ModuleBase):
    """From-scratch DenseNet-121 classifier outputting raw logits (B, num_classes)."""

    def __init__(
        self,
        *,
        num_classes: int = 46,
        growth_rate: int = 32,
        block_config: tuple[int, ...] = _DENSENET121_BLOCK_CONFIG,
        num_init_features: int = 64,
        bn_size: int = 4,
        drop_rate: float = 0.0,
        in_channels: int = 3,
    ) -> None:
        torch_mod = _require_torch()
        _validate_model_args(
            num_classes=num_classes,
            growth_rate=growth_rate,
            block_config=tuple(block_config),
            num_init_features=num_init_features,
            bn_size=bn_size,
            drop_rate=drop_rate,
            in_channels=in_channels,
        )
        super().__init__()

        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.growth_rate = int(growth_rate)
        self.block_config = tuple(block_config)

        self.features = torch_mod.nn.Sequential()
        self.features.add_module(
            "conv0",
            torch_mod.nn.Conv2d(
                self.in_channels,
                num_init_features,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
        )
        self.features.add_module("norm0", torch_mod.nn.BatchNorm2d(num_init_features))
        self.features.add_module("relu0", torch_mod.nn.ReLU(inplace=True))
        self.features.add_module(
            "pool0", torch_mod.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        num_features = num_init_features
        for idx, num_layers in enumerate(self.block_config):
            block = DenseBlock(
                num_layers=num_layers,
                num_input_features=num_features,
                growth_rate=growth_rate,
                bn_size=bn_size,
                drop_rate=drop_rate,
            )
            self.features.add_module(f"denseblock{idx + 1}", block)
            num_features = block.out_channels
            if idx != len(self.block_config) - 1:
                trans = Transition(
                    num_input_features=num_features,
                    num_output_features=num_features // 2,
                )
                self.features.add_module(f"transition{idx + 1}", trans)
                num_features = trans.out_channels

        self.features.add_module("norm5", torch_mod.nn.BatchNorm2d(num_features))
        self.final_relu = torch_mod.nn.ReLU(inplace=True)
        self.avgpool = torch_mod.nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = torch_mod.nn.Linear(num_features, self.num_classes)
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
        features = self.features(x)
        out = self.final_relu(features)
        out = self.avgpool(out)
        out = out.flatten(1)
        return self.classifier(out)


def build_model(
    num_classes: int = 46,
    *,
    growth_rate: int = 32,
    block_config: tuple[int, ...] = _DENSENET121_BLOCK_CONFIG,
    num_init_features: int = 64,
    bn_size: int = 4,
    drop_rate: float = 0.0,
    in_channels: int = 3,
) -> DenseNet121:
    """Build a randomly initialized DenseNet-121 model trained from scratch."""
    _validate_model_args(
        num_classes=num_classes,
        growth_rate=growth_rate,
        block_config=tuple(block_config),
        num_init_features=num_init_features,
        bn_size=bn_size,
        drop_rate=drop_rate,
        in_channels=in_channels,
    )
    _require_torch()
    return DenseNet121(
        num_classes=num_classes,
        growth_rate=growth_rate,
        block_config=tuple(block_config),
        num_init_features=num_init_features,
        bn_size=bn_size,
        drop_rate=drop_rate,
        in_channels=in_channels,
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


def profile_smoke_step(
    model: Any,
    *,
    batch_size: int = 32,
    input_size: tuple[int, int] = (64, 64),
    in_channels: int = 3,
    num_classes: int = 46,
    device: str = "auto",
    steps: int = 5,
) -> dict[str, Any]:
    """Measure synthetic forward/backward step latency and peak CUDA memory (DEN-02)."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")

    torch_mod = _require_torch()
    if device == "auto":
        resolved_device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    else:
        resolved_device = torch_mod.device(device)

    model.to(resolved_device)
    model.train()
    criterion = torch_mod.nn.CrossEntropyLoss()
    optimizer = torch_mod.optim.Adam(model.parameters(), lr=1e-3)

    x = torch_mod.randn(
        batch_size, in_channels, input_size[0], input_size[1], device=resolved_device
    )
    y = torch_mod.randint(
        0, num_classes, (batch_size,), dtype=torch_mod.long, device=resolved_device
    )

    is_cuda = resolved_device.type == "cuda"
    if is_cuda:
        torch_mod.cuda.reset_peak_memory_stats(resolved_device)
        torch_mod.cuda.synchronize(resolved_device)

    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
    if is_cuda:
        torch_mod.cuda.synchronize(resolved_device)
    elapsed = time.perf_counter() - t0

    peak_mem_mb = (
        round(float(torch_mod.cuda.max_memory_allocated(resolved_device)) / (1024.0 * 1024.0), 3)
        if is_cuda
        else None
    )
    counts = count_parameters(model)
    return {
        "device": str(resolved_device),
        "batch_size": batch_size,
        "steps": steps,
        "total_parameters": counts["total_parameters"],
        "trainable_parameters": counts["trainable_parameters"],
        "total_seconds": round(elapsed, 6),
        "mean_step_seconds": round(elapsed / steps, 6),
        "peak_cuda_memory_mb": peak_mem_mb,
    }
