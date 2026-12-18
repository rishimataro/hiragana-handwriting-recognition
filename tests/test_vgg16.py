"""Unit and contract tests for VGG-16 architecture (VGG-01)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_vgg16_config_composes() -> None:
    """Model YAML composes cleanly with base/dataset configs and scratch constraints."""
    from src.utils.config import compose_config

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/vgg16.yaml",
        require_model=True,
    )
    assert resolved["model"]["name"] == "vgg16"
    assert resolved["model"]["variant"] == "vgg16_bn_compact"
    assert resolved["model"]["weights"] is None
    assert resolved["data_contract"]["num_classes"] == 46
    assert resolved["data_contract"]["image_size"] == [64, 64]


def test_vgg16_architecture_spec_and_validation() -> None:
    """Pure-Python stage spec matches VGG-16 [2, 2, 3, 3, 3] and validates inputs."""
    from src.models.vgg16.model import build_model, count_parameters, get_architecture_spec

    spec = get_architecture_spec(num_classes=46, in_channels=3, batch_norm=True)
    assert spec["name"] == "vgg16"
    assert spec["variant"] == "vgg16_bn_compact"
    assert spec["weights"] is None
    assert spec["has_softmax"] is False
    assert spec["conv_counts"] == [2, 2, 3, 3, 3]
    assert [s["out_channels"] for s in spec["stages"]] == [64, 128, 256, 512, 512]
    assert spec["spatial_schedule_64x64"] == [
        (64, 64),
        (32, 32),
        (16, 16),
        (8, 8),
        (4, 4),
        (2, 2),
    ]
    assert spec["classifier_in_features"] == 2048

    spec_no_bn = get_architecture_spec(num_classes=46, batch_norm=False)
    assert spec_no_bn["variant"] == "vgg16_compact"

    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=0)
    with pytest.raises(ValueError, match="in_channels"):
        build_model(num_classes=46, in_channels=0)
    with pytest.raises(ValueError, match="dropout"):
        build_model(num_classes=46, dropout=1.0)
    with pytest.raises(ValueError, match="hidden_dim"):
        build_model(num_classes=46, hidden_dim=0)
    with pytest.raises(ValueError, match="input_size"):
        get_architecture_spec(input_size=(0, 64))

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            count_parameters(object())


def test_vgg16_source_has_no_pretrained_or_softmax() -> None:
    """Source files must not reference torchvision, pretrained weights, or Softmax."""
    root = Path("src/models/vgg16")
    for name in ("blocks.py", "model.py", "__init__.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "torchvision" not in text
        assert "load_state_dict_from_url" not in text
        assert "Softmax" not in text
        assert "softmax(" not in text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_vgg16_batch_sizes_and_gradients(batch_size: int) -> None:
    """Forward and backward with CrossEntropyLoss work across batch sizes without NaNs."""
    import torch
    from torch import nn

    from src.models.vgg16 import build_model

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
def test_vgg16_blocks_scratch_init_and_input_validation() -> None:
    """Verify VGGConvBlock shapes, scratch randomness, parameter counts, and input checks."""
    import torch

    from src.models.vgg16 import VGGConvBlock, build_model, count_parameters

    block = VGGConvBlock(in_channels=3, out_channels=64, num_convs=2, batch_norm=True)
    assert block(torch.randn(2, 3, 64, 64)).shape == (2, 64, 32, 32)

    torch.manual_seed(42)
    model_a = build_model(num_classes=46, batch_norm=True)
    torch.manual_seed(99)
    model_b = build_model(num_classes=46, batch_norm=True)
    assert any(not torch.equal(a, b) for a, b in zip(model_a.parameters(), model_b.parameters()))

    counts = count_parameters(model_a)
    assert counts["total_parameters"] == counts["trainable_parameters"]
    assert counts["non_trainable_parameters"] == 0

    # Also supports batch_norm=False variant
    model_no_bn = build_model(num_classes=46, batch_norm=False)
    model_no_bn.eval()
    with torch.no_grad():
        out_no_bn = model_no_bn(torch.randn(2, 3, 64, 64))
    assert out_no_bn.shape == (2, 46)
    assert torch.isfinite(out_no_bn).all()

    with pytest.raises(ValueError, match="4D"):
        model_a(torch.randn(3, 64, 64))
    with pytest.raises(ValueError, match="channels"):
        model_a(torch.randn(2, 1, 64, 64))
    with pytest.raises(ValueError, match="spatial dimensions"):
        model_a(torch.randn(2, 3, 16, 16))


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_vgg16_five_pooling_stages_and_classifier_features() -> None:
    """Verify spatial downsampling 64->32->16->8->4->2 across 5 stages and 2048 classifier input."""
    import torch

    from src.models.vgg16 import build_model

    model = build_model(num_classes=46, batch_norm=True)
    x = torch.randn(2, 3, 64, 64)
    expected_shapes = [
        (2, 64, 32, 32),
        (2, 128, 16, 16),
        (2, 256, 8, 8),
        (2, 512, 4, 4),
        (2, 512, 2, 2),
    ]
    h = x
    for stage, expected_shape in zip(model.features, expected_shapes):
        h = stage(h)
        assert h.shape == expected_shape

    pooled = model.avgpool(h)
    assert pooled.shape == (2, 512, 2, 2)
    assert pooled.flatten(1).shape == (2, 2048)
