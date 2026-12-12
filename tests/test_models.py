"""Unit and contract tests for MobileNetV3-Small architecture (MNV-01)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_mobilenetv3_architecture_spec_and_input_validation() -> None:
    """Architecture spec records 64x64 stage schedule; invalid hyperparameters fail cleanly."""
    from src.models.mobilenetv3.model import build_model, get_architecture_spec

    spec = get_architecture_spec(num_classes=46, width_mult=1.0, in_channels=3)
    assert spec["variant"] == "mobilenet_v3_small"
    assert spec["num_classes"] == 46
    assert spec["in_channels"] == 3
    assert spec["weights"] is None
    assert spec["has_softmax"] is False
    assert len(spec["bneck_configs"]) == 11
    assert spec["spatial_schedule_64x64"][0] == (64, 64)
    assert spec["spatial_schedule_64x64"][-1] == (2, 2)

    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=0)
    with pytest.raises(ValueError, match="width_mult"):
        build_model(num_classes=46, width_mult=0.0)
    with pytest.raises(ValueError, match="dropout"):
        build_model(num_classes=46, dropout=1.0)
    with pytest.raises(ValueError, match="in_channels"):
        build_model(num_classes=46, in_channels=0)

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            build_model(num_classes=46)


def test_mobilenetv3_channel_divisibility_and_width_scaling() -> None:
    """make_divisible and InvertedResidualConfig.adjusted scale widths cleanly."""
    from src.models.mobilenetv3.blocks import InvertedResidualConfig
    from src.models.mobilenetv3.layers import make_divisible
    from src.models.mobilenetv3.model import get_architecture_spec

    assert make_divisible(15, 8) == 16
    assert make_divisible(10, 8) == 16  # prevents >10% channel drop (8 < 0.9 * 10)
    assert make_divisible(8, 8) == 8
    with pytest.raises(ValueError, match="divisor"):
        make_divisible(16, 0)

    cfg = InvertedResidualConfig.adjusted(
        input_channels=24,
        kernel=5,
        expanded_channels=96,
        out_channels=40,
        use_se=True,
        activation="hard_swish",
        stride=2,
        width_mult=0.5,
    )
    assert cfg.input_channels % 8 == 0
    assert cfg.expanded_channels % 8 == 0
    assert cfg.out_channels % 8 == 0

    spec_half = get_architecture_spec(num_classes=46, width_mult=0.5)
    assert spec_half["stem_channels"] == 8


def test_mobilenetv3_source_has_no_pretrained_or_softmax() -> None:
    """Source files must not reference torchvision.models, pretrained downloads, or Softmax."""
    root = Path("src/models/mobilenetv3")
    for name in ("layers.py", "blocks.py", "model.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "torchvision" not in text
        assert "load_state_dict_from_url" not in text
        assert "Softmax" not in text
        assert "softmax(" not in text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_mobilenetv3_forward_backward_scratch_contract() -> None:
    """MobileNetV3-Small produces finite (B, 46) raw logits and supports backward pass."""
    import torch
    from torch import nn

    from src.models.mobilenetv3 import build_model

    torch.manual_seed(42)
    model_a = build_model(num_classes=46)
    torch.manual_seed(99)
    model_b = build_model(num_classes=46)

    params_a = list(model_a.parameters())
    params_b = list(model_b.parameters())
    assert len(params_a) > 0
    assert all(p.requires_grad for p in params_a)
    assert any(not torch.equal(pa, pb) for pa, pb in zip(params_a, params_b))

    x = torch.randn(4, 3, 64, 64)
    logits = model_a(x)
    assert logits.shape == (4, 46)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    # Raw logits should not be normalized probabilities summing to 1.0
    assert not torch.allclose(logits.sum(dim=1), torch.ones(4), atol=1e-3)

    targets = torch.tensor([0, 15, 30, 45], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params_a)

    # Batch size 1 in eval mode + custom width_mult / num_classes
    model_small = build_model(num_classes=10, width_mult=0.75)
    model_small.eval()
    with torch.no_grad():
        out_eval = model_small(torch.randn(1, 3, 64, 64))
    assert out_eval.shape == (1, 10)
    assert torch.isfinite(out_eval).all()

    with pytest.raises(ValueError, match="4D"):
        model_a(torch.randn(3, 64, 64))
    with pytest.raises(ValueError, match="channels"):
        model_a(torch.randn(2, 1, 64, 64))
