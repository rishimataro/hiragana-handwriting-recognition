"""DenseNet-121 architecture package exports (DEN-01)."""

from src.models.densenet121.blocks import DenseBlock, DenseLayer, Transition
from src.models.densenet121.model import (
    DenseNet121,
    build_model,
    count_parameters,
    get_architecture_spec,
    profile_smoke_step,
)

__all__ = [
    "DenseBlock",
    "DenseLayer",
    "DenseNet121",
    "Transition",
    "build_model",
    "count_parameters",
    "get_architecture_spec",
    "profile_smoke_step",
]
