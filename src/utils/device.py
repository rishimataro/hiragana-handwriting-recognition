"""Device resolution and environment metadata collection (TRAIN-02)."""

from __future__ import annotations

import importlib
import platform
import re
import sys
from typing import Any

_DEVICE_SPEC_RE = re.compile(r"^(auto|cpu|cuda(?::(\d+))?)$")


def _optional_torch() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def validate_device_spec(device: str) -> str:
    """Validate requested device string ('auto', 'cpu', 'cuda', or 'cuda:<index>')."""
    if not isinstance(device, str):
        raise ValueError(f"device must be a string, got {type(device).__name__}")
    spec = device.strip().lower()
    if not _DEVICE_SPEC_RE.match(spec):
        raise ValueError(
            f"Unsupported device specification {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'"
        )
    return spec


def resolve_device(device: str = "auto") -> Any:
    """Resolve 'auto', 'cpu', or 'cuda[:idx]' into a torch.device with strict availability checks."""
    spec = validate_device_spec(device)
    torch_mod = _optional_torch()
    if torch_mod is None:
        raise RuntimeError(
            "PyTorch is required to resolve a torch.device, but torch is not installed"
        )

    cuda_available = bool(torch_mod.cuda.is_available())
    if spec == "auto":
        return torch_mod.device("cuda" if cuda_available else "cpu")
    if spec == "cpu":
        return torch_mod.device("cpu")

    if not cuda_available:
        raise RuntimeError(
            f"Device {spec!r} was explicitly requested, but CUDA is not available on this host"
        )
    if ":" in spec:
        idx = int(spec.split(":", 1)[1])
        device_count = int(torch_mod.cuda.device_count())
        if idx < 0 or idx >= device_count:
            raise ValueError(
                f"CUDA device index {idx} out of range (available device_count={device_count})"
            )
    return torch_mod.device(spec)


def collect_device_metadata(device: Any | None = None) -> dict[str, Any]:
    """Gather Python/PyTorch/CUDA hardware provenance without raising if Torch is absent."""
    torch_mod = _optional_torch()
    meta: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "device_count": 0,
        "selected_device": str(device) if device is not None else None,
        "gpu_name": None,
    }
    if torch_mod is None:
        return meta

    cuda_avail = bool(torch_mod.cuda.is_available())
    meta["torch_version"] = str(torch_mod.__version__)
    meta["cuda_available"] = cuda_avail
    meta["cuda_version"] = getattr(torch_mod.version, "cuda", None)
    if cuda_avail:
        meta["device_count"] = int(torch_mod.cuda.device_count())
        try:
            idx = (
                device.index
                if (
                    device is not None
                    and getattr(device, "type", None) == "cuda"
                    and device.index is not None
                )
                else 0
            )
            meta["gpu_name"] = torch_mod.cuda.get_device_name(idx)
        except Exception:
            meta["gpu_name"] = None
    return meta
