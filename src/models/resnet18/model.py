"""ResNet-18 architecture built from scratch (RES-01).

Reference: He et al. (2015), "Deep Residual Learning for Image Recognition" (arXiv:1512.03385).
Input contract: (B, 3, H, W) BCHW float32 tensor (default 64x64, minimum spatial size 32x32).
Output contract: (B, num_classes) raw logits (no output probability normalization).
Weights are strictly randomly initialized; no pretrained checkpoints or downloads are used.
"""

from __future__ import annotations

import importlib
import time
from typing import Any

from src.models.resnet18.blocks import BasicBlock, make_projection_shortcut, validate_positive_int

_RESNET18_STAGE_CONFIG: tuple[tuple[int, int, int], ...] = (
    (64, 2, 1),
    (128, 2, 2),
    (256, 2, 2),
    (512, 2, 2),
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
            "PyTorch is required to instantiate ResNet-18, but torch is not installed"
        )
    return torch_mod


_TORCH = _optional_torch()
_ModuleBase: type[Any] = _TORCH.nn.Module if _TORCH is not None else object


def get_architecture_spec(
    num_classes: int = 46,
    in_channels: int = 3,
    input_size: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Return a pure-Python description of the ResNet-18 stage schedule and contract."""
    valid_classes = validate_positive_int("num_classes", num_classes)
    valid_channels = validate_positive_int("in_channels", in_channels)
    if (
        not isinstance(input_size, tuple)
        or len(input_size) != 2
        or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 32 for dim in input_size)
    ):
        raise ValueError(
            f"input_size must be a 2-tuple of integers >= 32, got {input_size!r}"
        )

    h, w = input_size
    spatial_schedule: list[tuple[int, int]] = [
        (h, w),
        (h // 2, w // 2),  # after conv1 (stride=2)
        (h // 4, w // 4),  # after maxpool (stride=2)
    ]
    stages: list[dict[str, Any]] = []
    cur_h, cur_w = h // 4, w // 4
    for idx, (channels, num_blocks, stride) in enumerate(_RESNET18_STAGE_CONFIG, start=1):
        cur_h = max(1, cur_h // stride)
        cur_w = max(1, cur_w // stride)
        stages.append(
            {
                "stage": f"layer{idx}",
                "out_channels": channels,
                "num_blocks": num_blocks,
                "stride": stride,
                "output_spatial": (cur_h, cur_w),
            }
        )
        spatial_schedule.append((cur_h, cur_w))

    return {
        "name": "resnet18",
        "variant": "resnet18",
        "weights": None,
        "has_softmax": False,
        "num_classes": valid_classes,
        "in_channels": valid_channels,
        "block_counts": [2, 2, 2, 2],
        "stages": stages,
        "spatial_schedule_64x64": spatial_schedule if input_size == (64, 64) else None,
        "classifier_in_features": 512 * BasicBlock.expansion,
    }


class ResNet18(_ModuleBase):
    """From-scratch ResNet-18 classifier returning raw logits of shape (B, num_classes)."""

    def __init__(
        self,
        num_classes: int = 46,
        in_channels: int = 3,
        *,
        zero_init_residual: bool = False,
    ) -> None:
        self.num_classes = validate_positive_int("num_classes", num_classes)
        self.in_channels = validate_positive_int("in_channels", in_channels)
        if not isinstance(zero_init_residual, bool):
            raise ValueError(
                f"zero_init_residual must be a bool, got {zero_init_residual!r}"
            )

        torch_mod = _require_torch()
        super().__init__()

        self._cur_channels = 64
        self.conv1 = torch_mod.nn.Conv2d(
            self.in_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = torch_mod.nn.BatchNorm2d(64)
        self.relu = torch_mod.nn.ReLU(inplace=True)
        self.maxpool = torch_mod.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)

        self.avgpool = torch_mod.nn.AdaptiveAvgPool2d((1, 1))
        self.fc = torch_mod.nn.Linear(512 * BasicBlock.expansion, self.num_classes)

        self._initialize_weights(zero_init_residual=zero_init_residual)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int) -> Any:
        torch_mod = _require_torch()
        downsample = None
        target_channels = out_channels * BasicBlock.expansion
        if stride != 1 or self._cur_channels != target_channels:
            downsample = make_projection_shortcut(
                self._cur_channels,
                target_channels,
                stride=stride,
            )

        blocks: list[Any] = [
            BasicBlock(
                in_channels=self._cur_channels,
                out_channels=out_channels,
                stride=stride,
                downsample=downsample,
            )
        ]
        self._cur_channels = target_channels
        for _ in range(1, num_blocks):
            blocks.append(
                BasicBlock(
                    in_channels=self._cur_channels,
                    out_channels=out_channels,
                    stride=1,
                    downsample=None,
                )
            )
        return torch_mod.nn.Sequential(*blocks)

    def _initialize_weights(self, *, zero_init_residual: bool = False) -> None:
        torch_mod = _require_torch()
        for module in self.modules():
            if isinstance(module, torch_mod.nn.Conv2d):
                torch_mod.nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, torch_mod.nn.BatchNorm2d):
                torch_mod.nn.init.ones_(module.weight)
                torch_mod.nn.init.zeros_(module.bias)
            elif isinstance(module, torch_mod.nn.Linear):
                torch_mod.nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    torch_mod.nn.init.zeros_(module.bias)

        if zero_init_residual:
            for module in self.modules():
                if isinstance(module, BasicBlock):
                    torch_mod.nn.init.zeros_(module.bn2.weight)

    def forward(self, x: Any) -> Any:
        """Compute raw logits of shape (B, num_classes) from 4D BCHW input tensor."""
        if getattr(x, "ndim", None) != 4:
            shape = getattr(x, "shape", type(x).__name__)
            raise ValueError(f"Expected 4D BCHW tensor, got {shape!r}")
        if int(x.shape[1]) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {int(x.shape[1])}"
            )
        if int(x.shape[2]) < 32 or int(x.shape[3]) < 32:
            raise ValueError(
                "Expected spatial dimensions >= (32, 32) for 5 downsampling stages, "
                f"got ({int(x.shape[2])}, {int(x.shape[3])})"
            )

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out)
        out = out.flatten(1)
        return self.fc(out)


def build_model(
    num_classes: int = 46,
    in_channels: int = 3,
    *,
    zero_init_residual: bool = False,
    **kwargs: Any,
) -> ResNet18:
    """Build a randomly initialized ResNet-18 model trained from scratch."""
    if kwargs:
        raise ValueError(f"Unsupported ResNet-18 build_model argument(s): {sorted(kwargs)}")
    return ResNet18(
        num_classes=num_classes,
        in_channels=in_channels,
        zero_init_residual=zero_init_residual,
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
    steps: int = 10,
) -> dict[str, Any]:
    """Measure synthetic forward/backward step latency and peak CUDA memory (RES-02)."""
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
