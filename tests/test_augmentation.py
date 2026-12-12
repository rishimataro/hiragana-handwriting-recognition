"""Unit and visual-grid tests for DATA-06 train-only label-preserving augmentation."""

import random
from pathlib import Path

import pytest
import yaml
from PIL import Image, ImageDraw

from src.data import augmentation


def _make_asymmetric_glyph(size: tuple[int, int] = (64, 64)) -> Image.Image:
    """Create a bright-stroke-on-dark-bg asymmetric fixture with safe margins."""
    img = Image.new("RGB", size, (48, 48, 48))
    draw = ImageDraw.Draw(img)
    # Asymmetric multi-stroke shape inside [16..48] leaving >=16px margin
    draw.rectangle([18, 16, 23, 48], fill=(240, 240, 240))
    draw.rectangle([18, 16, 46, 21], fill=(240, 240, 240))
    draw.rectangle([30, 26, 46, 42], fill=(224, 224, 224))
    return img


def test_disabled_and_non_train_splits_are_strictly_deterministic() -> None:
    glyph = _make_asymmetric_glyph()
    raw_bytes = glyph.tobytes()

    # 1. Baseline EXP-01 (enabled=False) on train must never modify pixels
    off_cfg = augmentation.AugmentationConfig(enabled=False)
    out_off = augmentation.apply_augmentation(glyph, off_cfg, split="train")
    assert out_off is not glyph
    assert out_off.tobytes() == raw_bytes

    # 2. Enabled config MUST remain a no-op on validation, val, test, and inference
    on_cfg = augmentation.AugmentationConfig(enabled=True, seed=42)
    for split_name in ("validation", "val", "test", "inference"):
        out_eval = augmentation.apply_augmentation(
            glyph, on_cfg, split=split_name, rng=random.Random(123)
        )
        assert out_eval.tobytes() == raw_bytes

    with pytest.raises(ValueError, match="split"):
        augmentation.apply_augmentation(glyph, on_cfg, split="unknown")


def test_train_augmentation_is_seeded_conservative_and_preserves_bg() -> None:
    glyph = _make_asymmetric_glyph()
    cfg = augmentation.AugmentationConfig(
        enabled=True,
        rotation_degrees=5.0,
        translate_fraction=(0.05, 0.05),
        scale_range=(0.95, 1.05),
        seed=42,
    )

    out_a = augmentation.apply_augmentation(glyph, cfg, split="train", sample_index=7)
    out_b = augmentation.apply_augmentation(glyph, cfg, split="train", sample_index=7)
    out_diff = augmentation.apply_augmentation(glyph, cfg, split="train", sample_index=8)

    assert out_a.size == glyph.size and out_a.mode == glyph.mode
    assert out_a.tobytes() == out_b.tobytes()
    assert out_a.tobytes() != glyph.tobytes()
    assert out_a.tobytes() != out_diff.tobytes()

    # Background corners stay near 48 (no artificial 0-black border corners)
    for corner in ((0, 0), (63, 0), (0, 63), (63, 63)):
        assert 40 <= out_a.getpixel(corner)[0] <= 56

    # Strokes stay within frame (1-pixel border remains background, no stroke clipped off)
    border_max = max(max(out_a.getpixel((x, 0))[0], out_a.getpixel((x, 63))[0]) for x in range(64))
    assert border_max < 100


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"horizontal_flip": True}, "flip"),
        ({"vertical_flip": True}, "flip"),
        ({"scope": "all_splits"}, "train_only"),
        ({"rotation_degrees": -1.0}, "rotation"),
        ({"rotation_degrees": 45.0}, "rotation"),
        ({"translate_fraction": (0.4, 0.05)}, "translate"),
        ({"scale_range": (1.1, 0.9)}, "scale_range"),
        ({"scale_range": (0.5, 1.0)}, "scale_range"),
    ],
)
def test_augmentation_config_rejects_label_breaking_parameters(kwargs, match: str) -> None:
    cfg = augmentation.AugmentationConfig(**kwargs)
    with pytest.raises(ValueError, match=match):
        augmentation.validate_augmentation_config(cfg)


def test_yaml_loader_worker_seeding_and_visual_grid(tmp_path: Path) -> None:
    dataset_yaml = yaml.safe_load(Path("configs/dataset.yaml").read_text(encoding="utf-8"))
    snapshot_before = yaml.safe_load(Path("configs/dataset.yaml").read_text(encoding="utf-8"))

    cfg = augmentation.augmentation_config_from_dict(dataset_yaml, seed=42)
    assert dataset_yaml == snapshot_before, "Loader must never mutate input config dictionary"
    assert cfg.enabled is False
    assert cfg.scope == "train_only"
    assert cfg.horizontal_flip is False and cfg.vertical_flip is False

    # Worker seeding derives deterministic disjoint seeds per worker/epoch/sample
    s0 = augmentation.derive_sample_seed(42, epoch=0, sample_index=10)
    s1 = augmentation.derive_sample_seed(42, epoch=1, sample_index=10)
    assert s0 != s1
    init_fn = augmentation.make_worker_seed_fn(42)
    assert callable(init_fn)
    init_fn(2)

    # Render augmentation grid
    on_cfg = augmentation.AugmentationConfig(enabled=True, seed=42)
    grid_path = augmentation.render_augmentation_grid(
        [("nu_0xc7", _make_asymmetric_glyph()), ("wo_0xa6", _make_asymmetric_glyph())],
        on_cfg,
        tmp_path / "aug_grid.png",
        num_variants=3,
    )
    assert grid_path.is_file()
    with Image.open(grid_path) as im:
        assert im.width > 300 and im.height > 150
