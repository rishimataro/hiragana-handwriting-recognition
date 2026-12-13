"""Misclassified sample tracing, error summary tables, and Pillow error gallery (EVAL-03).

Preserves sample_id and image_path provenance from frozen split manifests. Display
confidence scores are computed with softmax strictly for visual inspection and are NOT
calibrated probabilities.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from src.data.label_mapping import LabelMapping
from src.evaluation.confusion_matrix import validate_confusion_matrix
from src.evaluation.metrics import validate_classification_inputs


def softmax_probabilities(logits_row: Sequence[float]) -> list[float]:
    """Compute numerically stable softmax scores for display-only confidence reporting."""
    values = [float(v) for v in logits_row]
    if not values:
        raise ValueError("Cannot compute softmax on an empty logits row")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Logits row contains NaN or Inf")
    max_val = max(values)
    exps = [math.exp(v - max_val) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def collect_misclassified_samples(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: int = 46,
    logits: Sequence[Sequence[float]] | None = None,
    sample_ids: Sequence[str] | None = None,
    image_paths: Sequence[str] | None = None,
    resolved_paths: Sequence[str | Path] | None = None,
    label_mapping: LabelMapping | None = None,
    sort_by_confidence: bool = True,
) -> list[dict[str, Any]]:
    """Extract all misclassified samples with manifest provenance and display-only confidence."""
    true_labels, pred_labels = validate_classification_inputs(
        y_true, y_pred, num_classes=num_classes
    )
    n_samples = len(true_labels)
    if label_mapping is not None and label_mapping.num_classes != num_classes:
        raise ValueError(
            f"label_mapping.num_classes ({label_mapping.num_classes}) != num_classes ({num_classes})"
        )

    for seq_name, seq in (
        ("logits", logits),
        ("sample_ids", sample_ids),
        ("image_paths", image_paths),
        ("resolved_paths", resolved_paths),
    ):
        if seq is not None and len(seq) != n_samples:
            raise ValueError(
                f"Length mismatch: {seq_name} has {len(seq)} entries, expected {n_samples}"
            )

    errors: list[dict[str, Any]] = []
    for idx, (t, p) in enumerate(zip(true_labels, pred_labels, strict=True)):
        if t == p:
            continue

        pred_conf: float | None = None
        true_conf: float | None = None
        if logits is not None:
            row = logits[idx]
            if len(row) != num_classes:
                raise ValueError(f"logits[{idx}] has {len(row)} values, expected {num_classes}")
            probs = softmax_probabilities(row)
            pred_conf = probs[p]
            true_conf = probs[t]

        errors.append(
            {
                "index": idx,
                "sample_id": str(sample_ids[idx]) if sample_ids is not None else f"idx_{idx:05d}",
                "image_path": str(image_paths[idx]) if image_paths is not None else None,
                "resolved_path": str(resolved_paths[idx]) if resolved_paths is not None else None,
                "true_label": t,
                "true_character": label_mapping.classes[t].character if label_mapping else None,
                "true_romaji": label_mapping.classes[t].romaji if label_mapping else None,
                "pred_label": p,
                "pred_character": label_mapping.classes[p].character if label_mapping else None,
                "pred_romaji": label_mapping.classes[p].romaji if label_mapping else None,
                "pred_confidence": pred_conf,
                "true_confidence": true_conf,
                "confidence_note": (
                    "uncalibrated_softmax_display_only" if pred_conf is not None else None
                ),
            }
        )

    if sort_by_confidence and logits is not None:
        errors.sort(
            key=lambda item: (
                -(float(item["pred_confidence"]) if item["pred_confidence"] is not None else -1.0),
                int(item["index"]),
            )
        )
    return errors


def summarize_errors_by_class(
    matrix: Sequence[Sequence[int]],
    *,
    label_mapping: LabelMapping | None = None,
) -> list[dict[str, Any]]:
    """Summarize per-class error counts and error rates sorted from highest error count."""
    num_classes = len(matrix)
    validated = validate_confusion_matrix(matrix, num_classes=num_classes)
    if label_mapping is not None and label_mapping.num_classes != num_classes:
        raise ValueError(
            f"label_mapping.num_classes ({label_mapping.num_classes}) != num_classes ({num_classes})"
        )

    rows: list[dict[str, Any]] = []
    for idx in range(num_classes):
        support = sum(validated[idx])
        correct = validated[idx][idx]
        errors = support - correct
        rows.append(
            {
                "class_index": idx,
                "character": label_mapping.classes[idx].character if label_mapping else None,
                "romaji": label_mapping.classes[idx].romaji if label_mapping else None,
                "support": support,
                "correct": correct,
                "errors": errors,
                "error_rate": errors / support if support > 0 else 0.0,
            }
        )
    rows.sort(
        key=lambda item: (
            -int(item["errors"]),
            -float(item["error_rate"]),
            int(item["class_index"]),
        )
    )
    return rows


def save_misclassified_csv(
    errors: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Export misclassified sample records with sample_id provenance to CSV."""
    fieldnames = (
        "index",
        "sample_id",
        "image_path",
        "true_label",
        "true_character",
        "true_romaji",
        "pred_label",
        "pred_character",
        "pred_romaji",
        "pred_confidence",
        "true_confidence",
        "confidence_note",
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in errors:
            pred_c = item.get("pred_confidence")
            true_c = item.get("true_confidence")
            writer.writerow(
                {
                    "index": item["index"],
                    "sample_id": item["sample_id"],
                    "image_path": item.get("image_path") or "",
                    "true_label": item["true_label"],
                    "true_character": item.get("true_character") or "",
                    "true_romaji": item.get("true_romaji") or "",
                    "pred_label": item["pred_label"],
                    "pred_character": item.get("pred_character") or "",
                    "pred_romaji": item.get("pred_romaji") or "",
                    "pred_confidence": f"{float(pred_c):.6f}" if pred_c is not None else "",
                    "true_confidence": f"{float(true_c):.6f}" if true_c is not None else "",
                    "confidence_note": item.get("confidence_note") or "",
                }
            )
    return target


def save_confused_pairs_csv(
    pairs: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Export off-diagonal confused class pairs table to CSV."""
    fieldnames = (
        "true_label",
        "true_character",
        "true_romaji",
        "pred_label",
        "pred_character",
        "pred_romaji",
        "count",
        "true_class_support",
        "rate_within_true_class",
        "share_of_total_errors",
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    "true_label": pair["true_label"],
                    "true_character": pair.get("true_character") or "",
                    "true_romaji": pair.get("true_romaji") or "",
                    "pred_label": pair["pred_label"],
                    "pred_character": pair.get("pred_character") or "",
                    "pred_romaji": pair.get("pred_romaji") or "",
                    "count": pair["count"],
                    "true_class_support": pair["true_class_support"],
                    "rate_within_true_class": f"{float(pair['rate_within_true_class']):.6f}",
                    "share_of_total_errors": f"{float(pair['share_of_total_errors']):.6f}",
                }
            )
    return target


def _resolve_error_image_path(
    error: Mapping[str, Any],
    *,
    data_root: Path | None,
) -> Path | None:
    resolved = error.get("resolved_path")
    if resolved:
        candidate = Path(str(resolved))
        if candidate.is_file():
            return candidate
    rel = error.get("image_path")
    if rel and data_root is not None:
        candidate = data_root / Path(str(rel))
        if candidate.is_file():
            return candidate
    return None


def render_error_gallery(
    errors: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    data_root: str | Path | None = None,
    max_samples: int = 24,
    columns: int = 6,
    thumb_size: int = 96,
    title: str = "Misclassified Samples (display-only softmax confidence)",
) -> Path:
    """Render a Pillow contact-sheet gallery of misclassified samples with true/pred labels."""
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples!r}")
    if columns < 1:
        raise ValueError(f"columns must be >= 1, got {columns!r}")

    root = Path(data_root) if data_root is not None else None
    selected = list(errors[:max_samples])
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    header_h = 34
    pad = 12
    caption_h = 46
    cell_w = max(thumb_size + 36, 136)
    cell_h = thumb_size + caption_h + 10

    if not selected:
        canvas = Image.new("RGB", (540, 96), color=(248, 249, 250))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 14), title, fill=(20, 20, 20))
        draw.text((16, 48), "0 misclassified samples.", fill=(40, 120, 60))
        canvas.save(target)
        return target

    cols = min(columns, len(selected))
    rows = math.ceil(len(selected) / cols)
    width = pad + cols * (cell_w + pad)
    height = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (width, height), color=(248, 249, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"{title} — showing {len(selected)}/{len(errors)}", fill=(20, 20, 20))

    for i, item in enumerate(selected):
        r = i // cols
        c = i % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        draw.rectangle(
            [x0, y0, x0 + cell_w - 1, y0 + cell_h - 1],
            fill=(255, 255, 255),
            outline=(210, 215, 220),
        )

        img_path = _resolve_error_image_path(item, data_root=root)
        img_x = x0 + (cell_w - thumb_size) // 2
        img_y = y0 + 6
        if img_path is not None:
            with Image.open(img_path) as raw_img:
                thumb = ImageOps.fit(raw_img.convert("RGB"), (thumb_size, thumb_size))
                canvas.paste(thumb, (img_x, img_y))
        else:
            draw.rectangle(
                [img_x, img_y, img_x + thumb_size - 1, img_y + thumb_size - 1],
                fill=(235, 238, 242),
                outline=(180, 185, 190),
            )
            draw.text((img_x + 12, img_y + thumb_size // 2 - 6), "missing img", fill=(120, 40, 40))

        t_rom = item.get("true_romaji") or str(item["true_label"])
        p_rom = item.get("pred_romaji") or str(item["pred_label"])
        sid = str(item.get("sample_id", ""))
        if len(sid) > 18:
            sid = sid[:15] + "..."
        conf = item.get("pred_confidence")
        conf_str = f"p={float(conf):.2f}" if conf is not None else "p=N/A"

        text_y = img_y + thumb_size + 4
        draw.text(
            (x0 + 6, text_y),
            f"T:{item['true_label']}({t_rom}) -> P:{item['pred_label']}({p_rom})",
            fill=(180, 30, 30),
        )
        draw.text((x0 + 6, text_y + 14), f"{sid}", fill=(50, 55, 60))
        draw.text((x0 + 6, text_y + 28), conf_str, fill=(70, 90, 120))

    canvas.save(target)
    return target
