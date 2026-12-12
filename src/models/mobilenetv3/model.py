"""MobileNetV3-Small architecture built from scratch (MNV-01).

Reference: Howard et al. (2019), "Searching for MobileNetV3" (arXiv:1905.02244, Table 2).
Input contract: (B, 3, 64, 64) BCHW float32 tensor.
Output contract: (B, num_classes) raw logits (no output probability normalization).
Weights are strictly randomly initialized; no pretrained checkpoints or downloads are used.
"""

from __future__ import annotations

import importlib
import time
from typing import Any

from src.models.mobilenetv3.blocks import InvertedResidual, InvertedResidualConfig
from src.models.mobilenetv3.layers import ConvNormActivation, make_activation, make_divisible

# (input_channels, kernel, expanded_channels, out_channels, use_se, activation, stride)
_MOBILENETV3_SMALL_TABLE2: tuple[tuple[int, int, int, int, bool, str, int], ...] = (
    (16, 3, 16, 16, True, "relu", 2),
    (16, 3, 72, 24, False, "relu", 2),
    (24, 3, 88, 24, False, "relu", 1),
    (24, 5, 96, 40, True, "hard_swish", 2),
    (40, 5, 240, 40, True, "hard_swish", 1),
    (40, 5, 240, 40, True, "hard_swish", 1),
    (40, 5, 120, 48, True, "hard_swish", 1),
    (48, 5, 144, 48, True, "hard_swish", 1),
    (48, 5, 288, 96, True, "hard_swish", 2),
    (96, 5, 576, 96, True, "hard_swish", 1),
    (96, 5, 576, 96, True, "hard_swish", 1),
)


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _require_torch() -> Any:
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError(
            "PyTorch is required to build MobileNetV3-Small, but torch is not installed"
        )
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def _validate_model_args(
    *,
    num_classes: int,
    width_mult: float,
    dropout: float,
    in_channels: int,
) -> None:
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    if (
        isinstance(width_mult, bool)
        or not isinstance(width_mult, (int, float))
        or width_mult <= 0.0
    ):
        raise ValueError(f"width_mult must be > 0, got {width_mult!r}")
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not (0.0 <= dropout < 1.0)
    ):
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
    if not isinstance(in_channels, int) or isinstance(in_channels, bool) or in_channels < 1:
        raise ValueError(f"in_channels must be an integer >= 1, got {in_channels!r}")


def get_architecture_spec(
    *,
    num_classes: int = 46,
    width_mult: float = 1.0,
    in_channels: int = 3,
    input_size: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Return pure-Python stage specification and 64x64 spatial resolution schedule."""
    _validate_model_args(
        num_classes=num_classes,
        width_mult=width_mult,
        dropout=0.2,
        in_channels=in_channels,
    )
    h, w = input_size
    spatial_schedule: list[tuple[int, int]] = [(h, w)]
    # Stem stride 2
    h, w = (h + 1) // 2, (w + 1) // 2
    spatial_schedule.append((h, w))

    bneck_configs: list[InvertedResidualConfig] = []
    for in_c, kernel, exp_c, out_c, use_se, act, stride in _MOBILENETV3_SMALL_TABLE2:
        cfg = InvertedResidualConfig.adjusted(
            input_channels=in_c,
            kernel=kernel,
            expanded_channels=exp_c,
            out_channels=out_c,
            use_se=use_se,
            activation=act,
            stride=stride,
            width_mult=width_mult,
        )
        bneck_configs.append(cfg)
        if stride == 2:
            h, w = (h + 1) // 2, (w + 1) // 2
        spatial_schedule.append((h, w))

    stem_channels = make_divisible(16 * width_mult, 8)
    last_conv_in = bneck_configs[-1].out_channels
    last_conv_out = make_divisible(576 * width_mult, 8)
    head_hidden = make_divisible(1024 * max(1.0, width_mult), 8)

    return {
        "name": "mobilenetv3_small",
        "variant": "mobilenet_v3_small",
        "reference": "Howard et al. (2019), Searching for MobileNetV3 (arXiv:1905.02244, Table 2)",
        "weights": None,
        "has_softmax": False,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "width_mult": width_mult,
        "stem_channels": stem_channels,
        "bneck_configs": bneck_configs,
        "last_conv_channels": (last_conv_in, last_conv_out),
        "head_hidden_channels": head_hidden,
        "spatial_schedule_64x64": spatial_schedule,
    }


class MobileNetV3Small(_ModuleBase):
    """From-scratch MobileNetV3-Small classifier outputting raw logits (B, num_classes)."""

    def __init__(
        self,
        *,
        num_classes: int = 46,
        width_mult: float = 1.0,
        dropout: float = 0.2,
        in_channels: int = 3,
    ) -> None:
        torch_mod = _require_torch()
        _validate_model_args(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            in_channels=in_channels,
        )
        super().__init__()

        self.num_classes = num_classes
        self.width_mult = float(width_mult)
        self.in_channels = in_channels

        spec = get_architecture_spec(
            num_classes=num_classes,
            width_mult=width_mult,
            in_channels=in_channels,
        )
        stem_channels: int = spec["stem_channels"]
        bneck_configs: list[InvertedResidualConfig] = spec["bneck_configs"]
        last_in, last_out = spec["last_conv_channels"]
        head_hidden: int = spec["head_hidden_channels"]

        features: list[Any] = [
            ConvNormActivation(
                in_channels,
                stem_channels,
                kernel_size=3,
                stride=2,
                activation="hard_swish",
            )
        ]
        for bneck_cfg in bneck_configs:
            features.append(InvertedResidual(bneck_cfg))
        features.append(
            ConvNormActivation(
                last_in,
                last_out,
                kernel_size=1,
                stride=1,
                activation="hard_swish",
            )
        )

        self.features = torch_mod.nn.Sequential(*features)
        self.avgpool = torch_mod.nn.AdaptiveAvgPool2d(1)
        self.classifier = torch_mod.nn.Sequential(
            torch_mod.nn.Linear(last_out, head_hidden),
            make_activation("hard_swish", inplace=True),
            torch_mod.nn.Dropout(p=float(dropout), inplace=True),
            torch_mod.nn.Linear(head_hidden, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        torch_mod = _require_torch()
        for module in self.modules():
            if isinstance(module, torch_mod.nn.Conv2d):
                torch_mod.nn.init.kaiming_normal_(module.weight, mode="fan_out")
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
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)


def build_model(
    num_classes: int = 46,
    *,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    in_channels: int = 3,
) -> MobileNetV3Small:
    """Build a randomly initialized MobileNetV3-Small model trained from scratch."""
    _validate_model_args(
        num_classes=num_classes,
        width_mult=width_mult,
        dropout=dropout,
        in_channels=in_channels,
    )
    _require_torch()
    return MobileNetV3Small(
        num_classes=num_classes,
        width_mult=width_mult,
        dropout=dropout,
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
    """Measure synthetic forward/backward step latency and peak CUDA memory (MNV-02)."""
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
