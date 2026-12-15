"""Shared lazy model registry and unified builder factory (INT-01).

Provides a single source of truth for resolving and instantiating the four
from-scratch Hiragana architectures without eager imports or pretrained weights:
- ``resnet18``
- ``vgg16``
- ``densenet121``
- ``mobilenetv3_small`` (also accessible via alias ``mobilenetv3``)
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

CANONICAL_MODELS: tuple[str, ...] = (
    "resnet18",
    "vgg16",
    "densenet121",
    "mobilenetv3_small",
)

_MODEL_ALIASES: dict[str, str] = {
    "resnet18": "resnet18",
    "resnet-18": "resnet18",
    "vgg16": "vgg16",
    "vgg-16": "vgg16",
    "densenet121": "densenet121",
    "densenet-121": "densenet121",
    "mobilenetv3_small": "mobilenetv3_small",
    "mobilenetv3-small": "mobilenetv3_small",
    "mobilenetv3": "mobilenetv3_small",
}

_MODEL_SPECS: dict[str, tuple[str, str]] = {
    "resnet18": ("src.models.resnet18.model", "build_model"),
    "vgg16": ("src.models.vgg16.model", "build_model"),
    "densenet121": ("src.models.densenet121.model", "build_model"),
    "mobilenetv3_small": ("src.models.mobilenetv3.model", "build_model"),
}

_CUSTOM_BUILDERS: dict[str, Callable[..., Any]] = {}


def _validate_num_classes(num_classes: int) -> int:
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    return int(num_classes)


def normalize_model_name(name: str) -> str:
    """Normalize a model name or supported alias into a canonical registry key."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Model name must be a non-empty string, got {name!r}")
    cleaned = name.strip().lower()
    if cleaned in _CUSTOM_BUILDERS:
        return cleaned
    canonical = _MODEL_ALIASES.get(cleaned)
    if canonical is None:
        supported = ", ".join(list_supported_models())
        aliases = ", ".join(sorted(k for k in _MODEL_ALIASES if k not in _MODEL_SPECS))
        raise ValueError(
            f"Unsupported model {name!r}; supported models: [{supported}] "
            f"(aliases: [{aliases}])"
        )
    return canonical


def list_supported_models(*, include_aliases: bool = False) -> tuple[str, ...]:
    """Return canonical supported model keys (plus custom registered keys and optional aliases)."""
    keys: list[str] = list(CANONICAL_MODELS)
    for custom_key in sorted(_CUSTOM_BUILDERS):
        if custom_key not in keys:
            keys.append(custom_key)
    if include_aliases:
        for alias in sorted(_MODEL_ALIASES):
            if alias not in keys:
                keys.append(alias)
    return tuple(keys)


def register_model(
    name: str,
    builder: Callable[..., Any],
    *,
    overwrite: bool = False,
) -> str:
    """Explicitly register a custom model builder callable without modifying shared trainers."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Model name must be a non-empty string, got {name!r}")
    if not callable(builder):
        raise TypeError(f"builder for {name!r} must be callable, got {type(builder).__name__}")

    key = name.strip().lower()
    if not overwrite and (key in _CUSTOM_BUILDERS or key in _MODEL_SPECS or key in _MODEL_ALIASES):
        raise ValueError(
            f"Model key {key!r} is already registered; pass overwrite=True to replace it explicitly"
        )
    _CUSTOM_BUILDERS[key] = builder
    return key


def resolve_model_builder(name: str) -> Callable[..., Any]:
    """Lazily resolve and return the ``build_model`` callable for a model name or alias."""
    key = normalize_model_name(name)
    if key in _CUSTOM_BUILDERS:
        return _CUSTOM_BUILDERS[key]

    module_path, attr_name = _MODEL_SPECS[key]
    module = importlib.import_module(module_path)
    builder = getattr(module, attr_name, None)
    if not callable(builder):
        raise RuntimeError(
            f"Model module {module_path!r} does not define callable {attr_name!r}"
        )
    return builder


get_model_builder = resolve_model_builder


def build_model(name: str, num_classes: int = 46, **kwargs: Any) -> Any:
    """Build a randomly initialized model by canonical name or alias without pretrained weights."""
    valid_classes = _validate_num_classes(num_classes)
    builder = resolve_model_builder(name)
    model = builder(num_classes=valid_classes, **kwargs)
    if model is None:
        raise TypeError(f"Builder for {name!r} returned None instead of a model instance")
    return model


__all__ = [
    "CANONICAL_MODELS",
    "build_model",
    "get_model_builder",
    "list_supported_models",
    "normalize_model_name",
    "register_model",
    "resolve_model_builder",
]
