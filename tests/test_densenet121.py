"""Unit, contract, config, and smoke profiling tests for DenseNet-121 (DEN-01, DEN-02)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_densenet121_base_and_experiment_configs_compose() -> None:
    """Model YAML and EXP-01..05 experiment overrides compose cleanly with scratch constraints."""
    from src.utils.config import compose_config

    base_resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        require_model=True,
    )
    assert base_resolved["model"]["name"] == "densenet121"
    assert base_resolved["model"]["variant"] == "densenet121"
    assert base_resolved["model"]["weights"] is None
    assert base_resolved["data_contract"]["num_classes"] == 46
    assert base_resolved["data_contract"]["image_size"] == [64, 64]
    assert base_resolved["seed"] == 42

    exp1 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        experiment_config_path="experiments/configs/densenet121_exp01_baseline.yaml",
        require_model=True,
    )
    assert exp1["training"]["epochs"] == 30
    assert exp1["training"]["learning_rate"] == pytest.approx(0.001)
    assert exp1["dataset"]["augmentation"]["enabled"] is False

    exp2 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        experiment_config_path="experiments/configs/densenet121_exp02_lr0003.yaml",
        require_model=True,
    )
    assert exp2["training"]["learning_rate"] == pytest.approx(0.0003)
    assert exp2["dataset"]["augmentation"]["enabled"] is False

    exp3 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        experiment_config_path="experiments/configs/densenet121_exp03_aug.yaml",
        require_model=True,
    )
    assert exp3["training"]["learning_rate"] == pytest.approx(0.001)
    assert exp3["dataset"]["augmentation"]["enabled"] is True
    assert exp3["dataset"]["augmentation"]["horizontal_flip"] is False
    assert exp3["dataset"]["augmentation"]["vertical_flip"] is False

    exp4 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        experiment_config_path="experiments/configs/densenet121_exp04_adamw_cosine.yaml",
        require_model=True,
    )
    assert exp4["model"]["weights"] is None
    assert exp4["training"]["optimizer"]["name"] == "adamw"
    assert exp4["training"]["optimizer"]["weight_decay"] == pytest.approx(0.0005)
    assert exp4["training"]["scheduler"]["name"] == "cosine"
    assert exp4["training"]["early_stopping"]["patience"] == 8
    assert exp4["dataset"]["augmentation"]["enabled"] is True

    exp5 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/densenet121.yaml",
        experiment_config_path="experiments/configs/densenet121_exp05_label_smoothing.yaml",
        require_model=True,
    )
    assert exp5["model"]["weights"] is None
    assert exp5["training"]["batch_size"] == 32
    assert exp5["training"]["label_smoothing"] == pytest.approx(0.05)


def test_densenet121_architecture_spec_and_validation() -> None:
    """Pure-Python stage spec matches DenseNet-121 [6, 12, 24, 16] and validates inputs."""
    from src.models.densenet121.model import (
        build_model,
        count_parameters,
        get_architecture_spec,
        profile_smoke_step,
    )

    spec = get_architecture_spec(num_classes=46, in_channels=3, input_size=(64, 64))
    assert spec["name"] == "densenet121"
    assert spec["weights"] is None
    assert spec["has_softmax"] is False
    assert spec["block_config"] == (6, 12, 24, 16)
    assert spec["final_features"] == 1024
    assert spec["spatial_schedule_64x64"] == [
        (64, 64),
        (32, 32),  # stem conv0 s=2
        (16, 16),  # stem pool0 s=2
        (8, 8),  # transition1
        (4, 4),  # transition2
        (2, 2),  # transition3
    ]
    assert [s["out_channels"] for s in spec["stages"]] == [
        256,
        128,
        512,
        256,
        1024,
        512,
        1024,
    ]

    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=0)
    with pytest.raises(ValueError, match="growth_rate"):
        build_model(num_classes=46, growth_rate=0)
    with pytest.raises(ValueError, match="drop_rate"):
        build_model(num_classes=46, drop_rate=1.0)
    with pytest.raises(ValueError, match="in_channels"):
        build_model(num_classes=46, in_channels=0)
    with pytest.raises(ValueError, match="batch_size"):
        profile_smoke_step(None, batch_size=0)

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            count_parameters(object())


def test_densenet121_source_has_no_pretrained_or_softmax() -> None:
    """Source files must not reference torchvision, pretrained weights, or Softmax."""
    root = Path("src/models/densenet121")
    for name in ("blocks.py", "model.py", "__init__.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "torchvision" not in text
        assert "load_state_dict_from_url" not in text
        assert "Softmax" not in text
        assert "softmax(" not in text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_densenet121_batch_sizes_and_gradients(batch_size: int) -> None:
    """Forward and backward with CrossEntropyLoss work across batch sizes without NaNs."""
    import torch
    from torch import nn

    from src.models.densenet121 import build_model

    torch.manual_seed(42)
    model = build_model(num_classes=46)
    x = torch.randn(batch_size, 3, 64, 64)
    y = torch.randint(0, 46, (batch_size,), dtype=torch.long)

    if batch_size == 1:
        model.eval()
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (1, 46)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        return

    model.train()
    logits = model(x)
    assert logits.shape == (batch_size, 46)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert not torch.allclose(logits.sum(dim=1), torch.ones(batch_size), atol=1e-3)

    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_densenet121_blocks_scratch_init_params_and_train_resolver() -> None:
    """Verify DenseLayer/DenseBlock/Transition shapes, scratch randomness, params, and CLI hook."""
    import torch

    from scripts.train import resolve_model_builder
    from src.models.densenet121 import (
        DenseBlock,
        DenseLayer,
        Transition,
        build_model,
        count_parameters,
        profile_smoke_step,
    )

    # Block channel growth & compression invariants
    layer = DenseLayer(num_input_features=64, growth_rate=32)
    assert layer(torch.randn(2, 64, 16, 16)).shape == (2, 96, 16, 16)

    block = DenseBlock(num_layers=6, num_input_features=64, growth_rate=32)
    assert block.out_channels == 256
    assert block(torch.randn(2, 64, 16, 16)).shape == (2, 256, 16, 16)

    trans = Transition(num_input_features=256, num_output_features=128)
    assert trans(torch.randn(2, 256, 16, 16)).shape == (2, 128, 8, 8)

    # Random scratch init differs across seeds
    torch.manual_seed(42)
    model_a = build_model(num_classes=46)
    torch.manual_seed(99)
    model_b = build_model(num_classes=46)
    assert any(not torch.equal(a, b) for a, b in zip(model_a.parameters(), model_b.parameters()))

    # Exact parameter count for standard DenseNet-121 with 46 classes
    counts = count_parameters(model_a)
    assert counts["total_parameters"] == 7_001_006
    assert counts["trainable_parameters"] == 7_001_006

    # Input validation
    with pytest.raises(ValueError, match="4D"):
        model_a(torch.randn(3, 64, 64))
    with pytest.raises(ValueError, match="channels"):
        model_a(torch.randn(2, 1, 64, 64))

    # Shared training CLI resolves densenet121 directly
    builder = resolve_model_builder("densenet121")
    built = builder(num_classes=46)
    assert count_parameters(built)["total_parameters"] == 7_001_006

    # Smoke profile step on CPU
    profile = profile_smoke_step(model_a, batch_size=2, device="cpu", steps=1)
    assert profile["device"] == "cpu"
    assert profile["batch_size"] == 2
    assert profile["total_parameters"] == 7_001_006
    assert profile["mean_step_seconds"] > 0.0
    assert Path("configs/models/densenet121.yaml").is_file()
