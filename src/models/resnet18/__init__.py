"""ResNet-18 from-scratch architecture package (RES-01)."""

from src.models.resnet18.blocks import BasicBlock, make_projection_shortcut
from src.models.resnet18.model import (
    ResNet18,
    build_model,
    count_parameters,
    get_architecture_spec,
    profile_smoke_step,
)

__all__ = [
    "BasicBlock",
    "ResNet18",
    "build_model",
    "count_parameters",
    "get_architecture_spec",
    "make_projection_shortcut",
    "profile_smoke_step",
]
