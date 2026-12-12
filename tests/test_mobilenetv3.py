"""Configuration, block-level, and smoke profiling tests for MobileNetV3-Small (MNV-02)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_mobilenetv3_base_and_experiment_configs_compose() -> None:
    """Model YAML and EXP-01..06 experiment overrides compose cleanly with scratch constraints."""
    from src.utils.config import compose_config

    base_resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        require_model=True,
    )
    assert base_resolved["model"]["name"] == "mobilenetv3_small"
    assert base_resolved["model"]["variant"] == "mobilenet_v3_small"
    assert base_resolved["model"]["weights"] is None
    assert base_resolved["data_contract"]["num_classes"] == 46
    assert base_resolved["data_contract"]["image_size"] == [64, 64]
    assert base_resolved["seed"] == 42

    exp1 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp01_baseline.yaml",
        require_model=True,
    )
    assert exp1["training"]["epochs"] == 30
    assert exp1["training"]["learning_rate"] == pytest.approx(0.001)
    assert exp1["dataset"]["augmentation"]["enabled"] is False

    exp2 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp02_lr0003.yaml",
        require_model=True,
    )
    assert exp2["training"]["learning_rate"] == pytest.approx(0.0003)
    assert exp2["dataset"]["augmentation"]["enabled"] is False

    exp3 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp03_aug.yaml",
        require_model=True,
    )
    assert exp3["training"]["learning_rate"] == pytest.approx(0.0003)
    assert exp3["dataset"]["augmentation"]["enabled"] is True
    assert exp3["dataset"]["augmentation"]["horizontal_flip"] is False

    exp4 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml",
        require_model=True,
    )
    assert exp4["model"]["weights"] is None
    assert exp4["training"]["learning_rate"] == pytest.approx(0.001)
    assert exp4["training"]["optimizer"]["name"] == "adamw"
    assert exp4["training"]["optimizer"]["weight_decay"] == pytest.approx(0.0005)
    assert exp4["training"]["scheduler"]["name"] == "cosine"
    assert exp4["training"]["scheduler"]["t_max"] == 30
    assert exp4["training"]["early_stopping"]["patience"] == 8
    assert exp4["dataset"]["augmentation"]["enabled"] is True

    exp5 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp05_aug_tuned.yaml",
        require_model=True,
    )
    assert exp5["model"]["weights"] is None
    assert exp5["training"]["optimizer"]["name"] == "adamw"
    assert exp5["training"]["scheduler"]["name"] == "cosine"
    assert exp5["dataset"]["augmentation"]["enabled"] is True
    assert exp5["dataset"]["augmentation"]["rotation_degrees"] == 8
    assert exp5["dataset"]["augmentation"]["translate_fraction"] == [0.08, 0.08]
    assert exp5["dataset"]["augmentation"]["scale_range"] == [0.92, 1.08]
    assert exp5["dataset"]["augmentation"]["horizontal_flip"] is False
    assert exp5["dataset"]["augmentation"]["vertical_flip"] is False

    exp6 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp06_label_smoothing.yaml",
        require_model=True,
    )
    assert exp6["model"]["weights"] is None
    assert exp6["training"]["batch_size"] == 32
    assert exp6["training"]["label_smoothing"] == pytest.approx(0.05)
    assert exp6["training"]["optimizer"]["name"] == "adamw"
    assert exp6["training"]["scheduler"]["name"] == "cosine"
    assert exp6["dataset"]["augmentation"]["enabled"] is True


def test_mobilenetv3_architecture_schedule_and_profile_validation() -> None:
    """Stage spec matches 11-block MobileNetV3-Small schedule; profiling validates inputs."""
    from src.models.mobilenetv3.model import (
        count_parameters,
        get_architecture_spec,
        profile_smoke_step,
    )

    spec = get_architecture_spec(num_classes=46, width_mult=1.0, in_channels=3)
    bnecks = spec["bneck_configs"]
    assert len(bnecks) == 11
    # Verify exact spatial downsampling schedule for 64x64 input
    assert spec["spatial_schedule_64x64"] == [
        (64, 64),
        (32, 32),  # stem s=2
        (16, 16),  # bneck 1 s=2
        (8, 8),  # bneck 2 s=2
        (8, 8),  # bneck 3 s=1
        (4, 4),  # bneck 4 s=2
        (4, 4),  # bneck 5 s=1
        (4, 4),  # bneck 6 s=1
        (4, 4),  # bneck 7 s=1
        (4, 4),  # bneck 8 s=1
        (2, 2),  # bneck 9 s=2
        (2, 2),  # bneck 10 s=1
        (2, 2),  # bneck 11 s=1
    ]
    # Verify shortcut expectation: only when stride == 1 and in == out
    expected_shortcuts = [
        (cfg.stride == 1 and cfg.input_channels == cfg.out_channels) for cfg in bnecks
    ]
    assert expected_shortcuts == [
        False,
        False,
        True,
        False,
        True,
        True,
        False,
        True,
        False,
        True,
        True,
    ]

    with pytest.raises(ValueError, match="batch_size"):
        profile_smoke_step(None, batch_size=0)

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            count_parameters(object())


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_mobilenetv3_batch_sizes_and_gradients(batch_size: int) -> None:
    """Forward and backward with CrossEntropyLoss work across batch sizes without NaNs."""
    import torch
    from torch import nn

    from src.models.mobilenetv3.model import build_model

    torch.manual_seed(42)
    model = build_model(num_classes=46)
    model.train()
    x = torch.randn(batch_size, 3, 64, 64)
    y = torch.randint(0, 46, (batch_size,), dtype=torch.long)

    # BatchNorm requires >1 sample in train mode; verify eval works for batch_size == 1
    if batch_size == 1:
        model.eval()
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (1, 46)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        return

    logits = model(x)
    assert logits.shape == (batch_size, 46)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()

    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_mobilenetv3_block_invariants_and_smoke_profile() -> None:
    """Verify depthwise groups, SE broadcast, shortcut rules, parameter counts, and smoke profile."""
    import torch

    from src.models.mobilenetv3.blocks import InvertedResidual, InvertedResidualConfig
    from src.models.mobilenetv3.layers import SqueezeExcitation
    from src.models.mobilenetv3.model import build_model, count_parameters, profile_smoke_step

    model = build_model(num_classes=46)
    bnecks = [m for m in model.features if isinstance(m, InvertedResidual)]
    assert len(bnecks) == 11

    for idx, block in enumerate(bnecks):
        # Depthwise conv is the conv inside block.block with groups > 1
        dw_convs = [
            mod for mod in block.modules() if isinstance(mod, torch.nn.Conv2d) and mod.groups > 1
        ]
        assert len(dw_convs) == 1, f"Block {idx} expected 1 depthwise conv"
        dw = dw_convs[0]
        assert dw.groups == dw.in_channels == dw.out_channels

    # Test SE gating broadcast explicitly
    se = SqueezeExcitation(40)
    se_in = torch.randn(3, 40, 4, 4)
    se_out = se(se_in)
    assert se_out.shape == se_in.shape
    assert torch.isfinite(se_out).all()

    # Test stride 1 vs stride 2 block shapes
    b_s1 = InvertedResidual(InvertedResidualConfig(24, 3, 88, 24, False, "relu", stride=1))
    b_s2 = InvertedResidual(InvertedResidualConfig(24, 5, 96, 40, True, "hard_swish", stride=2))
    assert b_s1.use_res_connect is True
    assert b_s2.use_res_connect is False
    probe = torch.randn(2, 24, 8, 8)
    assert b_s1(probe).shape == (2, 24, 8, 8)
    assert b_s2(probe).shape == (2, 40, 4, 4)

    counts = count_parameters(model)
    assert counts["total_parameters"] > 1_000_000
    assert counts["trainable_parameters"] == counts["total_parameters"]

    profile = profile_smoke_step(model, batch_size=4, device="cpu", steps=2)
    assert profile["device"] == "cpu"
    assert profile["batch_size"] == 4
    assert profile["total_parameters"] == counts["total_parameters"]
    assert profile["mean_step_seconds"] > 0.0
    assert Path("configs/models/mobilenetv3_small.yaml").is_file()
