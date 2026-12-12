"""Unit and integration tests for DATA-04 deterministic shared preprocessing."""

import importlib.util
import math
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.data import preprocessing


def _make_stroke_image(
    size: tuple[int, int] = (64, 63),
    *,
    mode: str = "L",
    bg: int | tuple[int, ...] = 48,
    fg: int | tuple[int, ...] = 240,
    rect: tuple[int, int, int, int] = (20, 14, 34, 52),
) -> Image.Image:
    """Create an asymmetric tall stroke fixture to verify aspect ratio and polarity."""
    image = Image.new(mode, size, bg)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = rect
    draw.rectangle([x0, y0, x1, y1], fill=fg)
    # Asymmetric top arm so any unintended flip or distortion is detectable
    draw.rectangle([x0, y0, min(size[0] - 1, x1 + 8), y0 + 5], fill=fg)
    return image


def test_default_contract_shape_finite_channels_and_determinism(tmp_path: Path) -> None:
    cfg = preprocessing.PreprocessingConfig()
    assert cfg.image_size == (64, 64)
    assert cfg.input_channels == 3
    assert cfg.mean == (0.5, 0.5, 0.5)
    assert cfg.std == (0.5, 0.5, 0.5)

    img_path = tmp_path / "etl_sample.png"
    _make_stroke_image((64, 63), bg=48, fg=240).save(img_path, format="PNG")

    chw_a = preprocessing.preprocess_to_chw(img_path, cfg)
    chw_b = preprocessing.preprocess_to_chw(Image.open(img_path), cfg)

    assert len(chw_a) == 3
    assert len(chw_a[0]) == 64
    assert len(chw_a[0][0]) == 64
    assert chw_a == chw_b

    # All 3 RGB channels must be identical and finite within [-1, 1] for [0.5, 0.5, 0.5]
    for y in range(64):
        for x in range(64):
            v0, v1, v2 = chw_a[0][y][x], chw_a[1][y][x], chw_a[2][y][x]
            assert math.isfinite(v0)
            assert v0 == v1 == v2
            assert -1.0 <= v0 <= 1.0

    # Configurable non-default output dimensions
    custom_cfg = preprocessing.PreprocessingConfig(image_size=(48, 80))
    chw_custom = preprocessing.preprocess_to_chw(img_path, custom_cfg)
    assert (len(chw_custom), len(chw_custom[0]), len(chw_custom[0][0])) == (3, 48, 80)


def test_polarity_inversion_rgb_color_small_and_offcenter_preserve_aspect() -> None:
    cfg = preprocessing.PreprocessingConfig()

    # 1. Dark ink on bright white color RGB paper (200x160), off-center in top-left corner
    inverted_rgb = _make_stroke_image(
        (200, 160),
        mode="RGB",
        bg=(245, 240, 235),
        fg=(20, 30, 140),
        rect=(12, 10, 28, 70),  # tall stroke: width 16, height 60 (1:3.75 ratio)
    )
    out_rgb = preprocessing.preprocess_to_rgb_image(inverted_rgb, cfg)
    assert out_rgb.size == (64, 64)
    assert out_rgb.mode == "RGB"

    # Border must now be dark (inverted from bright paper) and center bright (stroke)
    assert out_rgb.getpixel((0, 0))[0] < 60
    assert out_rgb.getpixel((32, 32))[0] > 180

    # Aspect ratio preservation: tall stroke must remain substantially taller than wide
    # Check bounding box of bright pixels in preprocessed 64x64 output
    gray = out_rgb.convert("L")
    xs, ys = [], []
    for y in range(64):
        for x in range(64):
            if gray.getpixel((x, y)) > 140:
                xs.append(x)
                ys.append(y)
    out_w = max(xs) - min(xs) + 1
    out_h = max(ys) - min(ys) + 1
    assert out_h > out_w * 1.8, f"Aspect ratio distorted: out_w={out_w}, out_h={out_h}"

    # 2. Small 24x24 input scales up cleanly without distortion
    small = _make_stroke_image((24, 24), mode="L", bg=16, fg=224, rect=(8, 4, 12, 19))
    out_small = preprocessing.preprocess_to_rgb_image(small, cfg)
    assert out_small.size == (64, 64)
    assert out_small.getpixel((0, 0))[0] < 40
    assert max(out_small.convert("L").tobytes()) > 180


def test_rgba_compositing_and_train_channel_stats_fit(tmp_path: Path) -> None:
    # RGBA stroke with transparent background should composite cleanly onto light paper then invert
    rgba = Image.new("RGBA", (80, 80), (255, 255, 255, 0))
    ImageDraw.Draw(rgba).rectangle([32, 16, 44, 64], fill=(10, 10, 10, 255))
    out = preprocessing.preprocess_to_rgb_image(rgba)
    assert out.size == (64, 64)
    assert out.getpixel((0, 0))[0] < 40
    assert out.getpixel((32, 32))[0] > 180

    # Fit normalization stats strictly from supplied train paths
    p1 = tmp_path / "t1.png"
    p2 = tmp_path / "t2.png"
    _make_stroke_image((64, 63), bg=32, fg=240, rect=(16, 16, 40, 48)).save(p1)
    _make_stroke_image((64, 63), bg=48, fg=224, rect=(20, 12, 44, 52)).save(p2)
    mean, std = preprocessing.fit_train_channel_stats([p1, p2])
    assert len(mean) == 3 and len(std) == 3
    assert mean[0] == mean[1] == mean[2]
    assert 0.0 < mean[0] < 1.0
    assert std[0] > 0.0


@pytest.mark.parametrize(
    "bad_kind,match",
    [
        ("blank_white", "blank|constant|contrast"),
        ("blank_black", "blank|constant|contrast"),
        ("low_contrast", "contrast|range"),
        ("too_small", "dimensions|size"),
        ("too_large", "dimensions|size"),
        ("corrupt_file", "corrupt|PNG|image"),
        ("missing_file", "exist|missing|No such"),
    ],
)
def test_invalid_blank_corrupt_and_abnormal_size_inputs_raise_clearly(
    tmp_path: Path, bad_kind: str, match: str
) -> None:
    if bad_kind == "blank_white":
        src = Image.new("L", (64, 63), 255)
    elif bad_kind == "blank_black":
        src = Image.new("L", (64, 63), 0)
    elif bad_kind == "low_contrast":
        src = Image.new("L", (64, 63), 100)
        src.putpixel((20, 20), 108)
    elif bad_kind == "too_small":
        src = _make_stroke_image((6, 6), rect=(1, 1, 4, 4))
    elif bad_kind == "too_large":
        src = Image.new("L", (4097, 64), 0)
    elif bad_kind == "corrupt_file":
        src = tmp_path / "broken.png"
        src.write_bytes(b"definitely-not-an-image")
    else:
        src = tmp_path / "does_not_exist.png"

    with pytest.raises((ValueError, FileNotFoundError), match=match):
        preprocessing.preprocess_to_chw(src)


def test_before_after_render_and_optional_torch_bridge(tmp_path: Path) -> None:
    samples = [
        ("small_24", _make_stroke_image((24, 24), bg=32, fg=224, rect=(6, 3, 12, 20))),
        (
            "inverted_rgb",
            _make_stroke_image((120, 90), mode="RGB", bg=(245, 245, 245), fg=(15, 25, 110)),
        ),
    ]
    sheet = preprocessing.render_before_after_examples(samples, tmp_path / "before_after.png")
    assert sheet.is_file()
    with Image.open(sheet) as rendered:
        assert rendered.width > 200 and rendered.height > 150

    if importlib.util.find_spec("torch") is None:
        with pytest.raises(RuntimeError, match="PyTorch"):
            preprocessing.preprocess_to_tensor(samples[0][1])
    else:
        import torch

        tensor = preprocessing.preprocess_to_tensor(samples[0][1])
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (3, 64, 64)
        assert tensor.dtype == torch.float32
        assert bool(torch.isfinite(tensor).all())


def test_config_validation_modes_and_dark_foreground_option(tmp_path: Path) -> None:
    # Invalid configs
    for bad_cfg in (
        preprocessing.PreprocessingConfig(image_size=(0, 64)),
        preprocessing.PreprocessingConfig(input_channels=1),
        preprocessing.PreprocessingConfig(target_polarity="invalid"),  # type: ignore[arg-type]
        preprocessing.PreprocessingConfig(interpolation="nearest"),  # type: ignore[arg-type]
        preprocessing.PreprocessingConfig(margin_ratio=0.5),
        preprocessing.PreprocessingConfig(min_dynamic_range=0),
        preprocessing.PreprocessingConfig(min_input_size=(100, 100), max_input_size=(50, 50)),
        preprocessing.PreprocessingConfig(mean=(0.5, 0.5)),
        preprocessing.PreprocessingConfig(mean=(float("nan"), 0.5, 0.5)),
        preprocessing.PreprocessingConfig(std=(0.5, 0.0, 0.5)),
    ):
        with pytest.raises(ValueError):
            preprocessing.validate_preprocessing_config(bad_cfg)

    # Dark-foreground option inverts bright-foreground input cleanly
    bright_fg = _make_stroke_image((64, 63), bg=32, fg=240, rect=(20, 12, 38, 50))
    dark_cfg = preprocessing.PreprocessingConfig(
        target_polarity="dark_foreground",
        crop_foreground=False,
        interpolation="bicubic",
    )
    out_dark = preprocessing.preprocess_to_rgb_image(bright_fg, dark_cfg)
    assert out_dark.getpixel((0, 0))[0] > 200
    assert min(out_dark.convert("L").tobytes()) < 40

    # 1-bit mode and non-crop path
    mono = bright_fg.convert("1")
    out_mono = preprocessing.preprocess_to_rgb_image(
        mono, preprocessing.PreprocessingConfig(crop_foreground=False)
    )
    assert out_mono.size == (64, 64)

    # Unsupported mode (e.g. CMYK) fails clearly
    cmyk = Image.new("CMYK", (64, 64), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="Unsupported image mode"):
        preprocessing.preprocess_to_rgb_image(cmyk)

    # Mismatched image passed directly to image_to_chw_floats fails clearly
    with pytest.raises(ValueError, match="Expected RGB image"):
        preprocessing.image_to_chw_floats(Image.new("L", (64, 64), 0))

    # Empty train list or empty examples fail clearly
    with pytest.raises(ValueError, match="nonempty"):
        preprocessing.fit_train_channel_stats([])
    with pytest.raises(ValueError, match="nonempty"):
        preprocessing.render_before_after_examples([], tmp_path / "empty.png")
