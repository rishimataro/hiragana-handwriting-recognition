"""Exploratory Data Analysis (DATA-03) on the verified 46-class clean manifest.

Reads only clean_manifest.csv, canonical label_mapping.json, and optional sibling
cleaning_report.json (never scanning raw folders or mutating clean data).
Uses only the Python standard library and Pillow so EDA and tests run deterministically
in lightweight CI as well as Google Colab runtimes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.data.cleaning import CONFUSABLE_HIRAGANA_GROUPS
from src.data.label_mapping import ClassEntry, LabelMapping, load_label_mapping

PER_CLASS_CSV_FIELDS = (
    "index",
    "character",
    "unicode",
    "romaji",
    "source_code",
    "count",
    "share_pct",
    "pixel_mean",
    "pixel_min_mean",
    "pixel_max_mean",
    "dynamic_range_mean",
    "corner_bg_mean",
    "fg_pixel_ratio_mean",
    "centroid_x",
    "centroid_y",
    "offset_dx",
    "offset_dy",
)


def _resolve_clean_image_path(clean_root: Path, relative_str: str) -> Path:
    """Reject path escapes or symlinks when opening clean manifest images."""
    candidate = clean_root / relative_str
    try:
        rel = candidate.relative_to(clean_root)
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(clean_root)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Clean image path escapes clean_dir or is missing: {relative_str!r}"
        ) from exc
    if any(part.is_symlink() for part in (candidate, *candidate.parents) if part != clean_root):
        raise ValueError(f"Symlink is not allowed in clean dataset: {rel.as_posix()}")
    return resolved


def _read_cleaning_audit(clean_root: Path) -> dict[str, Any]:
    """Read optional sibling cleaning_report.json from DATA-02 for exclusion provenance."""
    report_path = clean_root / "cleaning_report.json"
    if not report_path.is_file():
        return {"available": False}
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "available": True,
        "seen_in_raw": int(payload.get("seen", 0)),
        "retained_clean": int(payload.get("retained_clean", 0)),
        "excluded_out_of_scope": int(payload.get("excluded_out_of_scope", 0)),
        "excluded_by_code": dict(payload.get("excluded_by_code", {})),
        "unknown_source_label": int(payload.get("unknown_source_label", 0)),
        "corrupt_or_invalid": int(payload.get("corrupt_or_invalid", 0)),
        "blank_or_constant": int(payload.get("blank_or_constant", 0)),
        "low_contrast": int(payload.get("low_contrast", 0)),
        "same_class_pixel_duplicates_dropped": int(
            payload.get("same_class_pixel_duplicates_dropped", 0)
        ),
        "cross_class_pixel_conflicts_quarantined": int(
            payload.get("cross_class_pixel_conflicts_quarantined", 0)
        ),
    }


def _compute_mean_glyph_centroid(
    mean_pixels: list[float], width: int, height: int, bg_level: float
) -> tuple[float, float, float, float]:
    """Compute foreground-weighted center of mass (cx, cy) and offset from geometric center."""
    cx_center = (width - 1) / 2.0
    cy_center = (height - 1) / 2.0
    weight_sum = 0.0
    wx = 0.0
    wy = 0.0
    for idx, val in enumerate(mean_pixels):
        w = max(0.0, val - bg_level)
        if w > 0.0:
            x = idx % width
            y = idx // width
            weight_sum += w
            wx += w * x
            wy += w * y
    if weight_sum <= 1e-9:
        return round(cx_center, 3), round(cy_center, 3), 0.0, 0.0
    cx = wx / weight_sum
    cy = wy / weight_sum
    return (
        round(cx, 3),
        round(cy, 3),
        round(cx - cx_center, 3),
        round(cy - cy_center, 3),
    )


def _foreground_cosine_similarity(
    glyph_a: list[float], bg_a: float, glyph_b: list[float], bg_b: float
) -> float:
    """Cosine similarity between background-subtracted mean glyphs."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for va, vb in zip(glyph_a, glyph_b, strict=True):
        fa = max(0.0, va - bg_a)
        fb = max(0.0, vb - bg_b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    denom = math.sqrt(norm_a * norm_b)
    return 0.0 if denom <= 1e-12 else dot / denom


def _draw_class_distribution_bar(
    output_path: Path,
    mapping: LabelMapping,
    counts_by_idx: dict[int, int],
    manifest_rows: int,
) -> int:
    """Render 46-class sample distribution bar chart and return sum of plotted bars."""
    bar_counts = [counts_by_idx.get(entry.index, 0) for entry in mapping.classes]
    bar_total = sum(bar_counts)
    if bar_total != manifest_rows:
        raise RuntimeError(
            f"Bar chart sum ({bar_total}) does not match clean manifest row count ({manifest_rows})"
        )

    width, height = 1520, 560
    left, right, top, bottom = 78, 36, 86, 108
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max(max(bar_counts, default=1), 1)
    y_max = int(math.ceil(max_val * 1.15 / 10.0) * 10) if max_val >= 10 else max_val + 2

    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)

    min_c = min(bar_counts) if bar_counts else 0
    max_c = max(bar_counts) if bar_counts else 0
    ratio_str = f"{max_c / min_c:.3f}" if min_c > 0 else "inf"
    draw.text(
        (left, 18),
        "DATA-03: Clean Dataset Class Distribution (46 Basic Hiragana, Gojuon Order 0..45)",
        fill=(20, 28, 45),
    )
    draw.text(
        (left, 42),
        f"Total plotted samples = {bar_total:,} (clean_manifest.csv rows = {manifest_rows:,}) | "
        f"min = {min_c}, max = {max_c}, max-min = {max_c - min_c}, imbalance_ratio = {ratio_str}",
        fill=(70, 82, 104),
    )

    # Horizontal gridlines
    for step in range(6):
        tick_val = int(round(y_max * step / 5))
        y = top + plot_h - int(round((tick_val / y_max) * plot_h))
        draw.line([(left, y), (width - right, y)], fill=(224, 229, 238), width=1)
        draw.text((18, y - 6), f"{tick_val:>5}", fill=(85, 96, 115))

    slot_w = plot_w / len(mapping.classes)
    bar_w = max(10, int(slot_w * 0.68))
    for i, entry in enumerate(mapping.classes):
        c = bar_counts[i]
        bar_h = int(round((c / y_max) * plot_h)) if y_max > 0 else 0
        x0 = int(round(left + i * slot_w + (slot_w - bar_w) / 2))
        x1 = x0 + bar_w
        y1 = top + plot_h
        y0 = y1 - bar_h
        # Highlight index 44 ('wo' 0xa6) to document Gojuon placement vs hex order
        fill_color = (43, 108, 176) if entry.index != 44 else (217, 119, 6)
        draw.rectangle([x0, y0, x1, y1], fill=fill_color, outline=(28, 69, 118))
        draw.text((x0, max(top - 14, y0 - 14)), str(c), fill=(35, 45, 65))
        draw.text((x0, y1 + 8), f"{entry.index:02d}", fill=(30, 38, 54))
        draw.text((x0, y1 + 24), entry.romaji, fill=(65, 78, 98))
        draw.text((x0 - 2, y1 + 40), entry.source_code[2:], fill=(110, 120, 138))

    draw.line([(left, top), (left, top + plot_h)], fill=(60, 70, 88), width=2)
    draw.line(
        [(left, top + plot_h), (width - right, top + plot_h)],
        fill=(60, 70, 88),
        width=2,
    )
    draw.text(
        (left, height - 30),
        "X-axis: Gojuon class index (00..45) / romaji / JIS X 0201 hex byte (note idx 44 'wo' = 0xa6 highlighted in amber)",
        fill=(85, 96, 115),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return bar_total


def _draw_representative_samples_grid(
    output_path: Path,
    mapping: LabelMapping,
    sampled_records: dict[int, list[tuple[str, bytes, int, int]]],
    seed: int,
    samples_per_class: int,
) -> None:
    """Render deterministic seeded sample grid across all 46 classes."""
    cols_classes = 4
    rows_classes = (len(mapping.classes) + cols_classes - 1) // cols_classes
    tile_w = 132 + samples_per_class * 68
    tile_h = 84
    header_h = 58
    width = cols_classes * tile_w + 24
    height = header_h + rows_classes * tile_h + 16

    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 14),
        f"DATA-03: Seeded Representative Clean Samples (46 Classes, seed={seed}, k={samples_per_class}/class)",
        fill=(20, 28, 45),
    )
    draw.text(
        (16, 34),
        "Source: clean_manifest.csv + data/manifests/label_mapping.json (original 64x63 L pixels)",
        fill=(75, 86, 106),
    )

    for idx, entry in enumerate(mapping.classes):
        col = idx % cols_classes
        row = idx // cols_classes
        x0 = 12 + col * tile_w
        y0 = header_h + row * tile_h
        draw.rectangle(
            [x0, y0, x0 + tile_w - 8, y0 + tile_h - 6],
            fill=(255, 255, 255),
            outline=(222, 228, 237),
        )
        draw.text((x0 + 8, y0 + 10), f"#{entry.index:02d} ({entry.romaji})", fill=(22, 32, 50))
        draw.text((x0 + 8, y0 + 28), f"{entry.source_code}", fill=(68, 80, 102))
        draw.text((x0 + 8, y0 + 46), f"{entry.unicode}", fill=(102, 114, 134))

        for j, (_sid, px, w, h) in enumerate(sampled_records.get(entry.index, [])):
            glyph = Image.frombytes("L", (w, h), px).convert("RGB")
            canvas.paste(glyph, (x0 + 122 + j * 68, y0 + 8))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def _draw_mean_glyphs_grid(
    output_path: Path,
    mapping: LabelMapping,
    mean_glyphs: dict[int, tuple[list[float], int, int]],
    per_class_map: dict[int, dict[str, Any]],
) -> None:
    """Render pixel-wise average glyph and foreground centroid crosshair for all 46 classes."""
    cols = 8
    rows = (len(mapping.classes) + cols - 1) // cols
    cell_w, cell_h = 156, 118
    header_h = 58
    width = cols * cell_w + 24
    height = header_h + rows * cell_h + 16

    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 14),
        "DATA-03: Per-Class Mean Glyphs & Foreground Centroids (Red '+' = foreground center of mass)",
        fill=(20, 28, 45),
    )
    draw.text(
        (16, 34),
        "Verifies bright-stroke-on-dark-background polarity, stroke centering (dx, dy), and margin safety",
        fill=(75, 86, 106),
    )

    for idx, entry in enumerate(mapping.classes):
        col = idx % cols
        row = idx // cols
        x0 = 12 + col * cell_w
        y0 = header_h + row * cell_h
        draw.rectangle(
            [x0, y0, x0 + cell_w - 8, y0 + cell_h - 6],
            fill=(255, 255, 255),
            outline=(222, 228, 237),
        )
        stats = per_class_map[entry.index]
        draw.text(
            (x0 + 8, y0 + 6),
            f"#{entry.index:02d} {entry.romaji} ({entry.source_code})",
            fill=(22, 32, 50),
        )
        draw.text(
            (x0 + 8, y0 + 22),
            f"dx={stats['offset_dx']:+.1f} dy={stats['offset_dy']:+.1f}",
            fill=(85, 96, 116),
        )
        if entry.index in mean_glyphs:
            vals, w, h = mean_glyphs[entry.index]
            raw_bytes = bytes(min(255, max(0, int(round(v)))) for v in vals)
            glyph = Image.frombytes("L", (w, h), raw_bytes).convert("RGB")
            g_draw = ImageDraw.Draw(glyph)
            cx = int(round(stats["centroid_x"]))
            cy = int(round(stats["centroid_y"]))
            g_draw.line([(max(0, cx - 3), cy), (min(w - 1, cx + 3), cy)], fill=(220, 38, 38))
            g_draw.line([(cx, max(0, cy - 3)), (cx, min(h - 1, cy + 3))], fill=(220, 38, 38))
            canvas.paste(glyph, (x0 + 42, y0 + 42))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def _draw_confusable_pairs_grid(
    output_path: Path,
    mapping: LabelMapping,
    top_pairs: list[dict[str, Any]],
    mean_glyphs: dict[int, tuple[list[float], int, int]],
    sampled_records: dict[int, list[tuple[str, bytes, int, int]]],
) -> None:
    """Render top data-driven similar class pairs alongside seeded and mean glyphs."""
    shown = top_pairs[:10]
    cols = 2
    rows = max(1, (len(shown) + cols - 1) // cols)
    card_w, card_h = 620, 126
    header_h = 58
    width = cols * card_w + 24
    height = header_h + rows * card_h + 16

    canvas = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 14),
        "DATA-03: Top Visually Confusable Class Pairs (Mean-Glyph Foreground Cosine Similarity)",
        fill=(20, 28, 45),
    )
    draw.text(
        (16, 34),
        "Each card shows: Class A [mean | seeded sample]  vs  Class B [mean | seeded sample]",
        fill=(75, 86, 106),
    )

    for k, pair in enumerate(shown):
        col = k % cols
        row = k // cols
        x0 = 12 + col * card_w
        y0 = header_h + row * card_h
        draw.rectangle(
            [x0, y0, x0 + card_w - 10, y0 + card_h - 8],
            fill=(255, 255, 255),
            outline=(222, 228, 237),
        )
        idx_a, idx_b = int(pair["index_a"]), int(pair["index_b"])
        ea = mapping.classes[idx_a]
        eb = mapping.classes[idx_b]
        draw.text(
            (x0 + 10, y0 + 8),
            f"Rank #{k + 1}: #{ea.index:02d} {ea.romaji} ({ea.source_code} {ea.unicode})  "
            f"<->  #{eb.index:02d} {eb.romaji} ({eb.source_code} {eb.unicode})  |  cos_sim={pair['fg_cosine_similarity']:.3f}",
            fill=(22, 32, 50),
        )

        for side_idx, cls_idx in enumerate((idx_a, idx_b)):
            sx = x0 + 18 + side_idx * 295
            sy = y0 + 32
            if cls_idx in mean_glyphs:
                vals, w, h = mean_glyphs[cls_idx]
                mb = bytes(min(255, max(0, int(round(v)))) for v in vals)
                canvas.paste(Image.frombytes("L", (w, h), mb).convert("RGB"), (sx, sy))
                draw.text((sx, sy + 65), "mean", fill=(95, 106, 126))
            samples = sampled_records.get(cls_idx, [])
            if samples:
                _sid, px, w, h = samples[0]
                canvas.paste(Image.frombytes("L", (w, h), px).convert("RGB"), (sx + 74, sy))
                draw.text((sx + 74, sy + 65), "seed sample", fill=(95, 106, 126))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def run_clean_dataset_eda(
    *,
    clean_dir: str | Path,
    mapping_path: str | Path,
    metrics_dir: str | Path,
    figures_dir: str | Path,
    seed: int = 42,
    samples_per_class: int = 3,
) -> dict[str, Any]:
    """Run deterministic EDA exclusively from clean_manifest.csv and label_mapping.json."""
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be >= 1")

    mapping = load_label_mapping(mapping_path)
    clean_root = Path(clean_dir).resolve(strict=True)
    manifest_path = clean_root / "clean_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing clean_manifest.csv in {clean_root}")

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    mapping_sha256 = hashlib.sha256(Path(mapping_path).read_bytes()).hexdigest()

    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("clean_manifest.csv contains zero rows")

    seen_sample_ids: set[str] = set()
    rows_by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dimensions_counter: Counter[str] = Counter()
    modes_counter: Counter[str] = Counter()
    writers_nonempty = 0
    unique_writers: set[str] = set()

    global_hist = [0] * 256
    class_pixel_sums: dict[int, list[int]] = {}
    class_geometry: dict[int, tuple[int, int]] = {}
    class_min_sum: Counter[int] = Counter()
    class_max_sum: Counter[int] = Counter()
    class_range_sum: Counter[int] = Counter()
    class_corner_sum: defaultdict[int, float] = defaultdict(float)
    class_fg_ratio_sum: defaultdict[int, float] = defaultdict(float)
    class_mean_sum: defaultdict[int, float] = defaultdict(float)

    pixel_cache_by_id: dict[str, tuple[bytes, int, int]] = {}

    for row_num, row in enumerate(rows, start=1):
        sid = str(row.get("sample_id", "")).strip()
        if not sid or sid in seen_sample_ids:
            raise ValueError(f"Duplicate or empty sample_id at manifest row {row_num}: {sid!r}")
        seen_sample_ids.add(sid)

        try:
            label_idx = int(row["label"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer label at row {row_num}") from exc
        if not (0 <= label_idx < mapping.num_classes):
            raise ValueError(
                f"Label out of range 0..{mapping.num_classes - 1} at row {row_num}: {label_idx}"
            )

        entry: ClassEntry = mapping.classes[label_idx]
        if row.get("character") != entry.character or row.get("source_label") != entry.source_code:
            raise ValueError(
                f"Manifest mapping mismatch at row {row_num}: got "
                f"({label_idx}, {row.get('character')!r}, {row.get('source_label')!r}), "
                f"expected ({entry.index}, {entry.character!r}, {entry.source_code!r})"
            )

        writer_val = str(row.get("writer_id", "")).strip()
        if writer_val:
            writers_nonempty += 1
            unique_writers.add(writer_val)

        img_file = _resolve_clean_image_path(clean_root, str(row.get("image_path", "")))
        with Image.open(img_file) as im:
            w, h, mode = im.width, im.height, im.mode
            px = im.tobytes()

        if (w, h, mode) != (int(row["width"]), int(row["height"]), row["mode"]):
            raise ValueError(f"Image geometry/mode mismatch at row {row_num}: {img_file.name}")

        dimensions_counter[f"{w}x{h}"] += 1
        modes_counter[mode] += 1
        rows_by_class[label_idx].append(row)

        # Fast C-level byte statistics
        mn = min(px)
        mx = max(px)
        n_px = len(px)
        px_mean = sum(px) / n_px
        corner_bg = (px[0] + px[w - 1] + px[(h - 1) * w] + px[h * w - 1]) / 4.0
        mid_thr = (mn + mx) / 2.0
        fg_pixels = 0
        for val in range(256):
            cnt = px.count(val)
            if cnt:
                global_hist[val] += cnt
                if val > mid_thr:
                    fg_pixels += cnt

        class_min_sum[label_idx] += mn
        class_max_sum[label_idx] += mx
        class_range_sum[label_idx] += mx - mn
        class_corner_sum[label_idx] += corner_bg
        class_fg_ratio_sum[label_idx] += fg_pixels / n_px
        class_mean_sum[label_idx] += px_mean

        if label_idx not in class_pixel_sums:
            class_pixel_sums[label_idx] = [0] * n_px
            class_geometry[label_idx] = (w, h)
        acc = class_pixel_sums[label_idx]
        for p_idx, b_val in enumerate(px):
            acc[p_idx] += b_val

        pixel_cache_by_id[sid] = (px, w, h)

    # Seeded representative sampling per class
    rng = random.Random(seed)
    sampled_ids_by_class: dict[str, list[str]] = {}
    sampled_records: dict[int, list[tuple[str, bytes, int, int]]] = {}
    for entry in mapping.classes:
        cls_rows = sorted(rows_by_class.get(entry.index, []), key=lambda r: r["sample_id"])
        k = min(samples_per_class, len(cls_rows))
        chosen = rng.sample(cls_rows, k) if k > 0 else []
        key = f"{entry.index:02d}_{entry.source_code}"
        sampled_ids_by_class[key] = [r["sample_id"] for r in chosen]
        sampled_records[entry.index] = [
            (r["sample_id"], *pixel_cache_by_id[r["sample_id"]]) for r in chosen
        ]

    # Per-class statistics and mean glyphs
    manifest_total = len(rows)
    counts_by_idx: dict[int, int] = {}
    mean_glyphs: dict[int, tuple[list[float], int, int]] = {}
    per_class_stats: list[dict[str, Any]] = []
    per_class_map: dict[int, dict[str, Any]] = {}

    for entry in mapping.classes:
        idx = entry.index
        cnt = len(rows_by_class.get(idx, []))
        counts_by_idx[idx] = cnt
        if cnt > 0:
            w, h = class_geometry[idx]
            mean_px = [s / cnt for s in class_pixel_sums[idx]]
            mean_glyphs[idx] = (mean_px, w, h)
            bg_avg = class_corner_sum[idx] / cnt
            cx, cy, dx, dy = _compute_mean_glyph_centroid(mean_px, w, h, bg_avg)
            stat_row = {
                "index": idx,
                "character": entry.character,
                "unicode": entry.unicode,
                "romaji": entry.romaji,
                "source_code": entry.source_code,
                "count": cnt,
                "share_pct": round(100.0 * cnt / manifest_total, 4),
                "pixel_mean": round(class_mean_sum[idx] / cnt, 3),
                "pixel_min_mean": round(class_min_sum[idx] / cnt, 3),
                "pixel_max_mean": round(class_max_sum[idx] / cnt, 3),
                "dynamic_range_mean": round(class_range_sum[idx] / cnt, 3),
                "corner_bg_mean": round(bg_avg, 3),
                "fg_pixel_ratio_mean": round(class_fg_ratio_sum[idx] / cnt, 4),
                "centroid_x": cx,
                "centroid_y": cy,
                "offset_dx": dx,
                "offset_dy": dy,
            }
        else:
            stat_row = {
                "index": idx,
                "character": entry.character,
                "unicode": entry.unicode,
                "romaji": entry.romaji,
                "source_code": entry.source_code,
                "count": 0,
                "share_pct": 0.0,
                "pixel_mean": 0.0,
                "pixel_min_mean": 0.0,
                "pixel_max_mean": 0.0,
                "dynamic_range_mean": 0.0,
                "corner_bg_mean": 0.0,
                "fg_pixel_ratio_mean": 0.0,
                "centroid_x": 0.0,
                "centroid_y": 0.0,
                "offset_dx": 0.0,
                "offset_dy": 0.0,
            }
        per_class_stats.append(stat_row)
        per_class_map[idx] = stat_row

    # Global pixel statistics from exact 256-bin histogram
    total_pixels = sum(global_hist)
    global_px_mean = sum(val * cnt for val, cnt in enumerate(global_hist)) / total_pixels
    global_px_var = (
        sum(((val - global_px_mean) ** 2) * cnt for val, cnt in enumerate(global_hist))
        / total_pixels
    )
    global_px_std = math.sqrt(global_px_var)
    nonzero_levels = [val for val, cnt in enumerate(global_hist) if cnt > 0]

    global_corner_bg = (
        sum(s["corner_bg_mean"] * s["count"] for s in per_class_stats) / manifest_total
    )
    global_max_mean = (
        sum(s["pixel_max_mean"] * s["count"] for s in per_class_stats) / manifest_total
    )
    global_min_mean = (
        sum(s["pixel_min_mean"] * s["count"] for s in per_class_stats) / manifest_total
    )
    global_fg_ratio = (
        sum(s["fg_pixel_ratio_mean"] * s["count"] for s in per_class_stats) / manifest_total
    )
    max_abs_dx = max((abs(s["offset_dx"]) for s in per_class_stats), default=0.0)
    max_abs_dy = max((abs(s["offset_dy"]) for s in per_class_stats), default=0.0)

    polarity = (
        "bright_foreground_on_dark_background"
        if global_corner_bg < (global_min_mean + global_max_mean) / 2.0
        else "dark_foreground_on_bright_background"
    )

    # Pairwise mean-glyph cosine similarity for confusable analysis
    domain_pair_lookup: dict[tuple[str, str], str] = {}
    for g_name, codes in CONFUSABLE_HIRAGANA_GROUPS:
        for i in range(len(codes)):
            for j in range(i + 1, len(codes)):
                pair_key = tuple(sorted((codes[i], codes[j])))
                domain_pair_lookup[(pair_key[0], pair_key[1])] = g_name

    pair_scores: list[dict[str, Any]] = []
    present_indices = sorted(mean_glyphs.keys())
    for pos_a, idx_a in enumerate(present_indices):
        vals_a, wa, ha = mean_glyphs[idx_a]
        bg_a = per_class_map[idx_a]["corner_bg_mean"]
        ea = mapping.classes[idx_a]
        for idx_b in present_indices[pos_a + 1 :]:
            vals_b, wb, hb = mean_glyphs[idx_b]
            if (wa, ha) != (wb, hb):
                continue
            bg_b = per_class_map[idx_b]["corner_bg_mean"]
            eb = mapping.classes[idx_b]
            sim = _foreground_cosine_similarity(vals_a, bg_a, vals_b, bg_b)
            pkey = tuple(sorted((ea.source_code, eb.source_code)))
            pair_scores.append(
                {
                    "index_a": idx_a,
                    "character_a": ea.character,
                    "romaji_a": ea.romaji,
                    "source_code_a": ea.source_code,
                    "index_b": idx_b,
                    "character_b": eb.character,
                    "romaji_b": eb.romaji,
                    "source_code_b": eb.source_code,
                    "fg_cosine_similarity": round(sim, 4),
                    "domain_confusable_group": domain_pair_lookup.get((pkey[0], pkey[1])),
                }
            )
    pair_scores.sort(
        key=lambda item: (-item["fg_cosine_similarity"], item["index_a"], item["index_b"])
    )

    # Render figures
    fig_root = Path(figures_dir)
    bar_total = _draw_class_distribution_bar(
        fig_root / "class_distribution_bar.png",
        mapping,
        counts_by_idx,
        manifest_total,
    )
    _draw_representative_samples_grid(
        fig_root / "representative_samples_grid.png",
        mapping,
        sampled_records,
        seed=seed,
        samples_per_class=samples_per_class,
    )
    _draw_mean_glyphs_grid(
        fig_root / "class_mean_glyphs_grid.png",
        mapping,
        mean_glyphs,
        per_class_map,
    )
    _draw_confusable_pairs_grid(
        fig_root / "confusable_pairs_grid.png",
        mapping,
        pair_scores,
        mean_glyphs,
        sampled_records,
    )

    counts_list = [s["count"] for s in per_class_stats]
    min_c = min(counts_list)
    max_c = max(counts_list)

    metrics_root = Path(metrics_dir)
    metrics_root.mkdir(parents=True, exist_ok=True)
    with (metrics_root / "per_class_eda_stats.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_CLASS_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(per_class_stats)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "task_id": "DATA-03",
        "dataset_version": mapping.dataset_version,
        "source_version": mapping.source_version,
        "seed": seed,
        "samples_per_class": samples_per_class,
        "clean_manifest_sha256": manifest_sha256,
        "label_mapping_sha256": mapping_sha256,
        "manifest_row_count": manifest_total,
        "bar_chart_total_count": bar_total,
        "class_balance": {
            "num_classes": mapping.num_classes,
            "nonempty_classes": sum(1 for c in counts_list if c > 0),
            "min_count": min_c,
            "max_count": max_c,
            "max_minus_min": max_c - min_c,
            "imbalance_ratio": round(max_c / min_c, 4) if min_c > 0 else None,
            "is_exact_balanced": min_c == max_c and min_c > 0,
        },
        "image_geometry": {
            "dimensions": dict(sorted(dimensions_counter.items())),
            "modes": dict(sorted(modes_counter.items())),
        },
        "cleaning_audit": _read_cleaning_audit(clean_root),
        "writer_coverage": {
            "writer_metadata_available": writers_nonempty > 0,
            "rows_with_writer_id": writers_nonempty,
            "unique_writers": len(unique_writers),
            "note": (
                "No writer_id metadata in supplied PNG source; DATA-05 must use a team-approved "
                "stratified split protocol with explicit limitation notes rather than guessing writer IDs."
                if writers_nonempty == 0
                else "Writer metadata present; verify group disjointness in DATA-05."
            ),
        },
        "stroke_and_polarity": {
            "inferred_polarity": polarity,
            "unique_intensity_levels": nonzero_levels,
            "num_intensity_levels": len(nonzero_levels),
            "global_pixel_mean_0_255": round(global_px_mean, 4),
            "global_pixel_std_0_255": round(global_px_std, 4),
            "global_pixel_mean_0_1_eda_only": round(global_px_mean / 255.0, 4),
            "global_pixel_std_0_1_eda_only": round(global_px_std / 255.0, 4),
            "anti_leakage_note": (
                "Full-dataset pixel mean/std are descriptive EDA metrics only; any learned "
                "normalization statistics for training MUST be fit exclusively on the train split after DATA-05."
            ),
            "global_min_mean": round(global_min_mean, 3),
            "global_max_mean": round(global_max_mean, 3),
            "global_corner_bg_mean": round(global_corner_bg, 3),
            "global_fg_pixel_ratio_mean": round(global_fg_ratio, 4),
            "max_abs_centroid_offset_dx_px": round(max_abs_dx, 3),
            "max_abs_centroid_offset_dy_px": round(max_abs_dy, 3),
        },
        "top_confusable_mean_glyph_pairs": pair_scores[:15],
        "protocol_implications": {
            "preprocessing_data04": (
                "Images are 64x63 grayscale (L) with bright strokes (~208-240) on dark background (~55). "
                "Keep polarity consistent across train/val/test/inference, resize/pad 64x63 -> 64x64, "
                "repeat grayscale to 3 RGB channels, and never fit normalization on validation/test."
            ),
            "split_data05": (
                "Exact class balance (350/class) supports stratified 70/15/15 splitting with seed=42 once "
                "the team confirms the fallback for missing writer_id; never use the test split to choose "
                "preprocessing, augmentation, or hyperparameters."
            ),
            "augmentation_data06": (
                "Small rotation (+/-5 deg) and small translation (<=5%) preserve stroke margins; "
                "horizontal and vertical flips MUST remain disabled because Hiragana strokes are asymmetric."
            ),
            "evaluation_metrics": (
                "Because all 46 classes are balanced, accuracy and macro-F1 align globally, while per-class "
                "precision/recall/F1 and the 46x46 confusion matrix are essential to diagnose errors on "
                "visually confusable pairs (e.g., ke/ha/ho, ne/re/wa, nu/me, u/tsu/shi, ru/ro)."
            ),
        },
        "figures": {
            "class_distribution_bar": (fig_root / "class_distribution_bar.png").as_posix(),
            "representative_samples_grid": (
                fig_root / "representative_samples_grid.png"
            ).as_posix(),
            "class_mean_glyphs_grid": (fig_root / "class_mean_glyphs_grid.png").as_posix(),
            "confusable_pairs_grid": (fig_root / "confusable_pairs_grid.png").as_posix(),
        },
        "sampled_ids_by_class": sampled_ids_by_class,
        "per_class_stats": per_class_stats,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    (metrics_root / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
