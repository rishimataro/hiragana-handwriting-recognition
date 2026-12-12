"""Train-only label-preserving geometric augmentation for Hiragana images (DATA-06).

Applies conservative random rotation, translation, and zoom strictly on the 'train' split
when explicitly enabled. Never applies horizontal/vertical flips and never alters validation,
test, or inference inputs.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from PIL import Image, ImageDraw

_VALID_SPLITS = frozenset({"train", "validation", "val", "test", "inference"})


@dataclass(frozen=True)
class AugmentationConfig:
    """Validated train-only geometric augmentation contract."""

    scope: Literal["train_only"] = "train_only"
    enabled: bool = False
    rotation_degrees: float = 5.0
    translate_fraction: tuple[float, float] = (0.05, 0.05)
    scale_range: tuple[float, float] = (0.95, 1.05)
    horizontal_flip: bool = False
    vertical_flip: bool = False
    seed: int = 42


def validate_augmentation_config(config: AugmentationConfig) -> AugmentationConfig:
    """Enforce train-only scope, no-flip invariants, and conservative transform bounds."""
    if config.scope != "train_only":
        raise ValueError(f"Augmentation scope must be 'train_only', got {config.scope!r}")
    if config.horizontal_flip or config.vertical_flip:
        raise ValueError(
            "Horizontal and vertical flips are forbidden because Hiragana glyphs are asymmetric"
        )
    if not math.isfinite(config.rotation_degrees) or not (0.0 <= config.rotation_degrees <= 30.0):
        raise ValueError(
            f"rotation_degrees must be within [0.0, 30.0], got {config.rotation_degrees!r}"
        )
    if len(config.translate_fraction) != 2 or any(
        not math.isfinite(t) or not (0.0 <= t <= 0.25) for t in config.translate_fraction
    ):
        raise ValueError(
            f"translate_fraction values must be within [0.0, 0.25], got {config.translate_fraction!r}"
        )
    if (
        len(config.scale_range) != 2
        or any(not math.isfinite(s) for s in config.scale_range)
        or config.scale_range[0] < 0.7
        or config.scale_range[1] > 1.3
        or config.scale_range[0] > config.scale_range[1]
    ):
        raise ValueError(
            f"scale_range must satisfy 0.7 <= min <= max <= 1.3, got {config.scale_range!r}"
        )
    return config


def augmentation_config_from_dict(
    dataset_cfg: dict[str, Any], *, seed: int = 42
) -> AugmentationConfig:
    """Build AugmentationConfig from parsed configs/dataset.yaml without mutating input."""
    root = dataset_cfg.get("dataset", dataset_cfg)
    raw = root.get("augmentation", {})
    if not isinstance(raw, dict):
        raise ValueError("augmentation section must be a mapping")

    translate = raw.get("translate_fraction", (0.05, 0.05))
    scale = raw.get("scale_range", (0.95, 1.05))
    cfg = AugmentationConfig(
        scope=raw.get("scope", "train_only"),
        enabled=bool(raw.get("enabled", False)),
        rotation_degrees=float(raw.get("rotation_degrees", 5.0)),
        translate_fraction=(float(translate[0]), float(translate[1])),
        scale_range=(float(scale[0]), float(scale[1])),
        horizontal_flip=bool(raw.get("horizontal_flip", False)),
        vertical_flip=bool(raw.get("vertical_flip", False)),
        seed=int(seed),
    )
    return validate_augmentation_config(cfg)


def derive_sample_seed(base_seed: int, *, epoch: int, sample_index: int) -> int:
    """Derive a reproducible 64-bit integer seed from (base_seed, epoch, sample_index)."""
    payload = f"{base_seed}:{epoch}:{sample_index}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def make_worker_seed_fn(base_seed: int) -> Callable[[int], None]:
    """Return a DataLoader worker_init_fn that seeds stdlib random (and numpy/torch if present)."""

    def _init_worker(worker_id: int) -> None:
        worker_seed = derive_sample_seed(base_seed, epoch=0, sample_index=worker_id) % (2**32)
        random.seed(worker_seed)
        try:
            import numpy as np

            np.random.seed(worker_seed)
        except ImportError:
            pass
        try:
            import torch

            torch.manual_seed(worker_seed)
        except ImportError:
            pass

    return _init_worker


def _border_fill_value(image: Image.Image) -> int | tuple[int, ...]:
    """Compute border median fill value preserving background polarity without edge artifacts."""
    gray = image if image.mode == "L" else image.convert("L")
    w, h = gray.size
    px = gray.tobytes()
    border: list[int] = list(px[:w])
    if h > 1:
        border.extend(px[(h - 1) * w :])
    for y in range(1, h - 1):
        row = y * w
        border.append(px[row])
        if w > 1:
            border.append(px[row + w - 1])
    med = int(round(statistics.median(border)))
    if image.mode == "L":
        return med
    if image.mode == "RGB":
        return (med, med, med)
    if image.mode == "RGBA":
        return (med, med, med, 255)
    raise ValueError(f"Unsupported image mode for augmentation: {image.mode!r}")


def apply_augmentation(
    image: Image.Image,
    config: AugmentationConfig | None = None,
    *,
    split: str,
    rng: random.Random | None = None,
    epoch: int = 0,
    sample_index: int = 0,
) -> Image.Image:
    """Apply conservative affine augmentation on 'train' only; return copy otherwise."""
    if split not in _VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(_VALID_SPLITS)}")
    cfg = validate_augmentation_config(config or AugmentationConfig())

    if split != "train" or not cfg.enabled:
        return image.copy()

    local_rng = (
        rng
        if rng is not None
        else random.Random(derive_sample_seed(cfg.seed, epoch=epoch, sample_index=sample_index))
    )
    width, height = image.size
    angle_deg = local_rng.uniform(-cfg.rotation_degrees, cfg.rotation_degrees)
    tx_px = local_rng.uniform(-cfg.translate_fraction[0], cfg.translate_fraction[0]) * width
    ty_px = local_rng.uniform(-cfg.translate_fraction[1], cfg.translate_fraction[1]) * height
    scale = local_rng.uniform(cfg.scale_range[0], cfg.scale_range[1])

    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    inv_s = 1.0 / scale
    cx, cy = width / 2.0, height / 2.0

    # Single-pass inverse affine matrix for Pillow Image.Transform.AFFINE
    a = inv_s * cos_t
    b = inv_s * sin_t
    c = cx - a * (cx + tx_px) - b * (cy + ty_px)
    d = -inv_s * sin_t
    e = inv_s * cos_t
    f = cy - d * (cx + tx_px) - e * (cy + ty_px)

    fill = _border_fill_value(image)
    return image.transform(
        (width, height),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=fill,
    )


def render_augmentation_grid(
    samples: Sequence[tuple[str, str | Path | Image.Image]],
    config: AugmentationConfig,
    output_path: str | Path,
    *,
    num_variants: int = 4,
    seed: int | None = None,
) -> Path:
    """Render original vs augmented variants for multi-stroke character verification."""
    if not samples:
        raise ValueError("samples must be nonempty")
    if num_variants < 1:
        raise ValueError("num_variants must be >= 1")

    cfg = validate_augmentation_config(config)
    base_seed = cfg.seed if seed is None else seed
    col_w = 72
    label_w = 148
    row_h = 96
    header_h = 56
    width = label_w + (1 + num_variants) * col_w + 20
    height = header_h + len(samples) * row_h + 16

    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (14, 12),
        f"DATA-06: Train-Only Augmentation (rot=+/-{cfg.rotation_degrees}deg, "
        f"trans=+/-{cfg.translate_fraction}, zoom={cfg.scale_range}, flip=False)",
        fill=(20, 28, 45),
    )
    draw.text(
        (14, 32),
        "Columns: [Original] followed by deterministic seeded training variants",
        fill=(75, 86, 106),
    )

    for row_idx, (label, src) in enumerate(samples):
        y0 = header_h + row_idx * row_h
        draw.rectangle(
            [10, y0, width - 10, y0 + row_h - 6],
            fill=(255, 255, 255),
            outline=(222, 228, 237),
        )
        if isinstance(src, Image.Image):
            orig = src.copy()
        else:
            with Image.open(src) as opened:
                opened.load()
                orig = opened.copy()
        orig_rgb = orig.convert("RGB")
        draw.text((20, y0 + 38), label, fill=(22, 32, 50))
        canvas.paste(orig_rgb, (label_w, y0 + 22))
        draw.text((label_w + 8, y0 + 4), "orig", fill=(95, 106, 126))

        for var_idx in range(num_variants):
            aug_img = apply_augmentation(
                orig_rgb,
                cfg,
                split="train",
                epoch=var_idx,
                sample_index=row_idx * 100 + var_idx,
                rng=random.Random(
                    derive_sample_seed(
                        base_seed, epoch=var_idx, sample_index=row_idx * 100 + var_idx
                    )
                ),
            )
            x_pos = label_w + (var_idx + 1) * col_w
            canvas.paste(aug_img, (x_pos, y0 + 22))
            draw.text((x_pos + 8, y0 + 4), f"aug#{var_idx + 1}", fill=(43, 108, 176))

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, format="PNG")
    return target
