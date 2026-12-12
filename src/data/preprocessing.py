"""Deterministic shared image preprocessing for training, evaluation, and inference (DATA-04).

Standardizes grayscale/RGB/RGBA inputs into aligned-polarity, aspect-preserving,
stroke-centered RGB images and normalized (3, H, W) CHW float outputs (default 64x64).
Never applies random augmentation and never fits statistics on validation/test data.
"""

from __future__ import annotations

import math
import statistics
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

if TYPE_CHECKING:
    import torch

_SUPPORTED_POLARITIES = frozenset({"bright_foreground", "dark_foreground"})
_SUPPORTED_INTERPOLATIONS = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Immutable preprocessing contract shared across dataset loading and inference."""

    image_size: tuple[int, int] = (64, 64)
    input_channels: int = 3
    target_polarity: Literal["bright_foreground", "dark_foreground"] = "bright_foreground"
    auto_invert_polarity: bool = True
    crop_foreground: bool = True
    margin_ratio: float = 0.12
    min_dynamic_range: int = 16
    min_input_size: tuple[int, int] = (8, 8)
    max_input_size: tuple[int, int] = (4096, 4096)
    mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    std: tuple[float, ...] = (0.5, 0.5, 0.5)
    interpolation: Literal["bilinear", "bicubic"] = "bilinear"


def validate_preprocessing_config(config: PreprocessingConfig) -> PreprocessingConfig:
    """Validate preprocessing contract dimensions, channels, and normalization parameters."""
    if len(config.image_size) != 2 or any(dim <= 0 for dim in config.image_size):
        raise ValueError(f"image_size must be positive (height, width), got {config.image_size!r}")
    if config.input_channels != 3:
        raise ValueError(
            f"Shared model contract requires input_channels == 3, got {config.input_channels!r}"
        )
    if config.target_polarity not in _SUPPORTED_POLARITIES:
        raise ValueError(f"Unsupported target_polarity: {config.target_polarity!r}")
    if config.interpolation not in _SUPPORTED_INTERPOLATIONS:
        raise ValueError(f"Unsupported interpolation: {config.interpolation!r}")
    if not (0.0 <= config.margin_ratio < 0.45):
        raise ValueError(f"margin_ratio must be in [0.0, 0.45), got {config.margin_ratio!r}")
    if config.min_dynamic_range < 1:
        raise ValueError(f"min_dynamic_range must be >= 1, got {config.min_dynamic_range!r}")
    if (
        len(config.min_input_size) != 2
        or len(config.max_input_size) != 2
        or any(d < 1 for d in config.min_input_size)
        or config.min_input_size[0] > config.max_input_size[0]
        or config.min_input_size[1] > config.max_input_size[1]
    ):
        raise ValueError("Invalid min_input_size / max_input_size bounds")
    if len(config.mean) != config.input_channels or len(config.std) != config.input_channels:
        raise ValueError("mean and std lengths must match input_channels")
    if any(not math.isfinite(m) for m in config.mean):
        raise ValueError("mean values must be finite")
    if any(not math.isfinite(s) or s <= 0.0 for s in config.std):
        raise ValueError("std values must be finite and strictly positive")
    return config


def load_image_for_preprocessing(
    source: str | Path | Image.Image, config: PreprocessingConfig
) -> Image.Image:
    """Load and validate an image file or PIL Image, returning a clean grayscale ('L') copy."""
    if isinstance(source, Image.Image):
        raw_img = source.copy()
        source_name = "<PIL.Image>"
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        source_name = path.name
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as opened:
                    opened.load()
                    raw_img = opened.copy()
        except (
            OSError,
            ValueError,
            SyntaxError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as exc:
            raise ValueError(f"Corrupt or unreadable image {source_name!r}: {exc}") from exc

    width, height = raw_img.size
    min_h, min_w = config.min_input_size
    max_h, max_w = config.max_input_size
    if width < min_w or height < min_h or width > max_w or height > max_h:
        raise ValueError(
            f"Abnormal image dimensions ({width}x{height}) for {source_name!r}; "
            f"expected width in [{min_w}, {max_w}] and height in [{min_h}, {max_h}]"
        )

    if raw_img.mode == "L":
        return raw_img
    if raw_img.mode in {"RGBA", "LA"}:
        rgba = raw_img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("RGB")
        return composited.convert("L")
    if raw_img.mode in {"RGB", "1", "P"}:
        return raw_img.convert("L")
    raise ValueError(f"Unsupported image mode {raw_img.mode!r} for {source_name!r}")


def _border_median(gray: Image.Image) -> float:
    """Compute robust median intensity along the 1-pixel outer border frame."""
    w, h = gray.size
    px = gray.tobytes()
    border: list[int] = []
    # Top and bottom rows
    border.extend(px[:w])
    if h > 1:
        border.extend(px[(h - 1) * w :])
    # Left and right columns (excluding corners already counted)
    for y in range(1, h - 1):
        row_start = y * w
        border.append(px[row_start])
        if w > 1:
            border.append(px[row_start + w - 1])
    return float(statistics.median(border))


def normalize_polarity(
    gray: Image.Image, config: PreprocessingConfig
) -> tuple[Image.Image, bool, int]:
    """Ensure foreground strokes match target_polarity and reject blank/low-contrast inputs."""
    px = gray.tobytes()
    mn, mx = min(px), max(px)
    dyn_range = mx - mn
    if dyn_range == 0:
        raise ValueError(f"Blank or constant image (uniform intensity {mn})")
    if dyn_range < config.min_dynamic_range:
        raise ValueError(
            f"Low-contrast image: dynamic range {dyn_range} < {config.min_dynamic_range}"
        )

    border_med = _border_median(gray)
    midpoint = (mn + mx) / 2.0
    inverted = False

    if config.auto_invert_polarity:
        if config.target_polarity == "bright_foreground" and border_med > midpoint:
            gray = ImageOps.invert(gray)
            inverted = True
        elif config.target_polarity == "dark_foreground" and border_med < midpoint:
            gray = ImageOps.invert(gray)
            inverted = True

    bg_value = int(round(_border_median(gray)))
    return gray, inverted, bg_value


def _otsu_threshold(hist: Sequence[int], total: int) -> int:
    """Compute Otsu threshold on a 256-bin grayscale histogram."""
    total_mean = sum(i * h for i, h in enumerate(hist))
    sum_bg = 0
    weight_bg = 0
    best_var = -1.0
    best_thr = 127
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (total_mean - sum_bg) / weight_fg
        between_var = weight_bg * weight_fg * ((mean_bg - mean_fg) ** 2)
        if between_var > best_var:
            best_var = between_var
            best_thr = t
    return best_thr


def compute_foreground_bbox(
    gray: Image.Image,
    *,
    bg_value: int,
    target_polarity: Literal["bright_foreground", "dark_foreground"],
) -> tuple[int, int, int, int]:
    """Find tight foreground stroke bounding box (left, upper, right, lower)."""
    w, h = gray.size
    px = gray.tobytes()
    mn, mx = min(px), max(px)
    otsu = _otsu_threshold(gray.histogram(), w * h)

    if target_polarity == "bright_foreground":
        min_sep = bg_value + max(8, int(round(0.20 * max(1, mx - bg_value))))
        threshold = max(otsu, min_sep)
        if threshold >= mx:
            threshold = max(bg_value + 1, int(round((bg_value + mx) / 2.0)))
        is_fg = [val >= threshold for val in px]
    else:
        max_sep = bg_value - max(8, int(round(0.20 * max(1, bg_value - mn))))
        threshold = min(otsu, max_sep)
        if threshold <= mn:
            threshold = min(bg_value - 1, int(round((bg_value + mn) / 2.0)))
        is_fg = [val <= threshold for val in px]

    min_x, min_y = w, h
    max_x, max_y = -1, -1
    for y in range(h):
        row_off = y * w
        for x in range(w):
            if is_fg[row_off + x]:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    if max_x < min_x or max_y < min_y:
        raise ValueError("Blank image: no foreground stroke pixels detected above background")
    return min_x, min_y, max_x + 1, max_y + 1


def crop_and_pad_square_resize(
    gray: Image.Image,
    config: PreprocessingConfig,
    *,
    bg_value: int,
) -> Image.Image:
    """Crop foreground bbox with margin, center into a square canvas, and resize aspect-safely."""
    target_h, target_w = config.image_size
    resample = _SUPPORTED_INTERPOLATIONS[config.interpolation]

    if config.crop_foreground:
        x0, y0, x1, y1 = compute_foreground_bbox(
            gray, bg_value=bg_value, target_polarity=config.target_polarity
        )
        cropped = gray.crop((x0, y0, x1, y1))
    else:
        cropped = gray

    cw, ch = cropped.size
    longest = max(cw, ch)
    margin_px = max(1, int(round(longest * config.margin_ratio))) if config.margin_ratio > 0 else 0
    square_side = longest + 2 * margin_px

    square = Image.new("L", (square_side, square_side), bg_value)
    square.paste(cropped, ((square_side - cw) // 2, (square_side - ch) // 2))

    fit_side = min(target_w, target_h)
    resized_square = square.resize((fit_side, fit_side), resample=resample)
    if (target_w, target_h) == (fit_side, fit_side):
        return resized_square

    canvas = Image.new("L", (target_w, target_h), bg_value)
    canvas.paste(resized_square, ((target_w - fit_side) // 2, (target_h - fit_side) // 2))
    return canvas


def preprocess_to_rgb_image(
    source: str | Path | Image.Image,
    config: PreprocessingConfig | None = None,
) -> Image.Image:
    """Run deterministic preprocessing and return a standardized 3-channel RGB Pillow image."""
    cfg = validate_preprocessing_config(config or PreprocessingConfig())
    gray = load_image_for_preprocessing(source, cfg)
    aligned, _inverted, bg_value = normalize_polarity(gray, cfg)
    standardized = crop_and_pad_square_resize(aligned, cfg, bg_value=bg_value)
    return Image.merge("RGB", (standardized, standardized, standardized))


def image_to_chw_floats(
    rgb_image: Image.Image,
    config: PreprocessingConfig | None = None,
) -> list[list[list[float]]]:
    """Convert an RGB image into normalized finite (3, H, W) float lists."""
    cfg = validate_preprocessing_config(config or PreprocessingConfig())
    target_h, target_w = cfg.image_size
    if rgb_image.mode != "RGB" or rgb_image.size != (target_w, target_h):
        raise ValueError(
            f"Expected RGB image of size {(target_w, target_h)}, "
            f"got mode={rgb_image.mode!r}, size={rgb_image.size!r}"
        )

    raw_bytes = rgb_image.tobytes()
    # Precompute 256-entry lookup per channel for fast exact float32-compatible normalization
    channel_luts = tuple(
        tuple(((val / 255.0) - cfg.mean[c]) / cfg.std[c] for val in range(256))
        for c in range(cfg.input_channels)
    )

    chw: list[list[list[float]]] = [
        [[0.0] * target_w for _ in range(target_h)] for _ in range(cfg.input_channels)
    ]
    idx = 0
    lut0, lut1, lut2 = channel_luts
    c0, c1, c2 = chw
    for y in range(target_h):
        row0, row1, row2 = c0[y], c1[y], c2[y]
        for x in range(target_w):
            row0[x] = lut0[raw_bytes[idx]]
            row1[x] = lut1[raw_bytes[idx + 1]]
            row2[x] = lut2[raw_bytes[idx + 2]]
            idx += 3
    return chw


def preprocess_to_chw(
    source: str | Path | Image.Image,
    config: PreprocessingConfig | None = None,
) -> list[list[list[float]]]:
    """Preprocess an image end-to-end into finite CHW (3, H, W) normalized floats."""
    cfg = validate_preprocessing_config(config or PreprocessingConfig())
    rgb_image = preprocess_to_rgb_image(source, cfg)
    return image_to_chw_floats(rgb_image, cfg)


def preprocess_to_tensor(
    source: str | Path | Image.Image,
    config: PreprocessingConfig | None = None,
) -> "torch.Tensor":
    """Preprocess an image into a finite torch.float32 tensor of shape (3, H, W)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for preprocess_to_tensor; use preprocess_to_chw in non-Torch environments"
        ) from exc

    chw = preprocess_to_chw(source, config)
    tensor = torch.tensor(chw, dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError("Preprocessed tensor contains non-finite values")
    return tensor


def fit_train_channel_stats(
    train_image_paths: Sequence[str | Path],
    config: PreprocessingConfig | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute [0, 1] per-channel (mean, std) strictly from training-split images.

    Never call this helper on validation or test paths.
    """
    if not train_image_paths:
        raise ValueError("train_image_paths must be nonempty")
    cfg = validate_preprocessing_config(config or PreprocessingConfig())

    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    pixel_count = 0

    for path in train_image_paths:
        rgb_img = preprocess_to_rgb_image(path, cfg)
        # All 3 channels are identical repeats of the standardized grayscale channel
        gray_bytes = rgb_img.getchannel(0).tobytes()
        for val in gray_bytes:
            scaled = val / 255.0
            pixel_sum += scaled
            pixel_sq_sum += scaled * scaled
        pixel_count += len(gray_bytes)

    mean = pixel_sum / pixel_count
    variance = max(0.0, (pixel_sq_sum / pixel_count) - (mean * mean))
    std = math.sqrt(variance)
    if std <= 0.0:
        raise ValueError("Computed zero standard deviation across training images")
    m_rounded = round(mean, 6)
    s_rounded = round(std, 6)
    return (m_rounded, m_rounded, m_rounded), (s_rounded, s_rounded, s_rounded)


def render_before_after_examples(
    examples: Sequence[tuple[str, str | Path | Image.Image]],
    output_path: str | Path,
    config: PreprocessingConfig | None = None,
) -> Path:
    """Render side-by-side before/after RGB comparison sheet for visual inspection."""
    if not examples:
        raise ValueError("examples must be nonempty")
    cfg = validate_preprocessing_config(config or PreprocessingConfig())

    row_h = 112
    header_h = 54
    width = 620
    height = header_h + len(examples) * row_h + 16
    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (14, 12),
        "DATA-04: Shared Preprocessing Before -> After (64x64 RGB, Polarity & Aspect Preserved)",
        fill=(20, 28, 45),
    )
    draw.text(
        (14, 32),
        "Cases: small, off-center, color RGB/RGBA, inverted dark-on-light, and real ETL7 samples",
        fill=(75, 86, 106),
    )

    for idx, (label, src) in enumerate(examples):
        y0 = header_h + idx * row_h
        draw.rectangle(
            [12, y0, width - 12, y0 + row_h - 8], fill=(255, 255, 255), outline=(222, 228, 237)
        )
        if isinstance(src, Image.Image):
            orig_rgb = src.convert("RGB")
            orig_meta = f"{src.width}x{src.height} {src.mode}"
        else:
            with Image.open(src) as opened:
                orig_meta = f"{opened.width}x{opened.height} {opened.mode}"
                orig_rgb = opened.convert("RGB")

        after_rgb = preprocess_to_rgb_image(src, cfg)

        # Aspect-safe thumbnail of original into 84x84 preview box
        orig_thumb = ImageOps.contain(orig_rgb, (84, 84), method=Image.Resampling.BILINEAR)
        ox = 230 + (84 - orig_thumb.width) // 2
        oy = y0 + 10 + (84 - orig_thumb.height) // 2
        canvas.paste(orig_thumb, (ox, oy))

        draw.text((24, y0 + 24), label, fill=(22, 32, 50))
        draw.text((24, y0 + 44), f"in : {orig_meta}", fill=(85, 96, 116))
        draw.text(
            (24, y0 + 62),
            f"out: {after_rgb.width}x{after_rgb.height} {after_rgb.mode}",
            fill=(85, 96, 116),
        )

        draw.text((346, y0 + 42), "-->", fill=(43, 108, 176))
        canvas.paste(after_rgb, (410, y0 + 20))
        draw.rectangle(
            [409, y0 + 19, 410 + after_rgb.width, y0 + 20 + after_rgb.height],
            outline=(200, 210, 224),
        )

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG")
    return target
