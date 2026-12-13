"""46-class confusion matrix computation, serialization, and plotting (EVAL-03).

Rows represent true labels (0..num_classes-1) and columns represent predicted labels
(0..num_classes-1) in canonical Gojuon order. Core computation and CSV/JSON exports are
pure Python; matplotlib is imported lazily only when rendering figures.
"""

from __future__ import annotations

import csv
import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.data.label_mapping import LabelMapping
from src.evaluation.metrics import validate_classification_inputs


def compute_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: int = 46,
) -> list[list[int]]:
    """Compute a (num_classes x num_classes) confusion matrix with rows=true, cols=pred."""
    true_labels, pred_labels = validate_classification_inputs(
        y_true, y_pred, num_classes=num_classes
    )
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(true_labels, pred_labels, strict=True):
        matrix[t][p] += 1
    return matrix


def confusion_matrix_total(matrix: Sequence[Sequence[int]]) -> int:
    """Return total sample count across all cells of a confusion matrix."""
    return sum(sum(int(cell) for cell in row) for row in matrix)


def validate_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    *,
    num_classes: int = 46,
    expected_total: int | None = None,
) -> list[list[int]]:
    """Validate square shape, non-negative integer counts, and optional sample total."""
    if len(matrix) != num_classes:
        raise ValueError(f"Confusion matrix must have {num_classes} rows, got {len(matrix)}")
    validated: list[list[int]] = []
    total = 0
    for row_idx, row in enumerate(matrix):
        if len(row) != num_classes:
            raise ValueError(
                f"Confusion matrix row {row_idx} must have {num_classes} columns, got {len(row)}"
            )
        parsed_row: list[int] = []
        for col_idx, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"Confusion matrix cell [{row_idx}][{col_idx}] must be a non-negative int, "
                    f"got {value!r}"
                )
            parsed_row.append(value)
            total += value
        validated.append(parsed_row)
    if expected_total is not None and total != expected_total:
        raise ValueError(
            f"Confusion matrix total ({total}) does not match expected n_samples ({expected_total})"
        )
    return validated


def class_axis_labels(
    num_classes: int = 46,
    *,
    label_mapping: LabelMapping | None = None,
    include_romaji: bool = True,
) -> list[str]:
    """Build deterministic axis tick labels ordered strictly 0..num_classes-1."""
    if label_mapping is None:
        return [f"{idx:02d}" for idx in range(num_classes)]
    if label_mapping.num_classes != num_classes:
        raise ValueError(
            f"label_mapping.num_classes ({label_mapping.num_classes}) != num_classes ({num_classes})"
        )
    labels: list[str] = []
    for entry in label_mapping.classes:
        if include_romaji and entry.romaji:
            labels.append(f"{entry.index:02d}:{entry.character}({entry.romaji})")
        else:
            labels.append(f"{entry.index:02d}:{entry.character}")
    return labels


def extract_confused_pairs(
    matrix: Sequence[Sequence[int]],
    *,
    label_mapping: LabelMapping | None = None,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Return non-zero off-diagonal (true -> pred) confusion pairs sorted by frequency."""
    num_classes = len(matrix)
    validated = validate_confusion_matrix(matrix, num_classes=num_classes)
    if label_mapping is not None and label_mapping.num_classes != num_classes:
        raise ValueError(
            f"label_mapping.num_classes ({label_mapping.num_classes}) != num_classes ({num_classes})"
        )

    row_totals = [sum(row) for row in validated]
    total_errors = sum(
        validated[r][c] for r in range(num_classes) for c in range(num_classes) if r != c
    )

    pairs: list[dict[str, Any]] = []
    for true_idx in range(num_classes):
        row_sum = row_totals[true_idx]
        for pred_idx in range(num_classes):
            if true_idx == pred_idx:
                continue
            count = validated[true_idx][pred_idx]
            if count == 0:
                continue
            pairs.append(
                {
                    "true_label": true_idx,
                    "true_character": (
                        label_mapping.classes[true_idx].character if label_mapping else None
                    ),
                    "true_romaji": (
                        label_mapping.classes[true_idx].romaji if label_mapping else None
                    ),
                    "pred_label": pred_idx,
                    "pred_character": (
                        label_mapping.classes[pred_idx].character if label_mapping else None
                    ),
                    "pred_romaji": (
                        label_mapping.classes[pred_idx].romaji if label_mapping else None
                    ),
                    "count": count,
                    "true_class_support": row_sum,
                    "rate_within_true_class": count / row_sum if row_sum > 0 else 0.0,
                    "share_of_total_errors": count / total_errors if total_errors > 0 else 0.0,
                }
            )

    pairs.sort(
        key=lambda item: (
            -int(item["count"]),
            -float(item["rate_within_true_class"]),
            int(item["true_label"]),
            int(item["pred_label"]),
        )
    )
    if top_k is not None:
        if top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {top_k!r}")
        return pairs[:top_k]
    return pairs


def save_confusion_matrix_csv(
    matrix: Sequence[Sequence[int]],
    path: str | Path,
    *,
    label_mapping: LabelMapping | None = None,
) -> Path:
    """Save confusion matrix as raw integer counts CSV with rows=true, cols=pred."""
    num_classes = len(matrix)
    validated = validate_confusion_matrix(matrix, num_classes=num_classes)
    labels = class_axis_labels(num_classes, label_mapping=label_mapping, include_romaji=True)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *labels])
        for row_label, row in zip(labels, validated, strict=True):
            writer.writerow([row_label, *row])
    return target


def save_confusion_matrix_json(
    matrix: Sequence[Sequence[int]],
    path: str | Path,
    *,
    label_mapping: LabelMapping | None = None,
    model_key: str | None = None,
    run_id: str | None = None,
    split: str | None = None,
) -> Path:
    """Save confusion matrix with explicit axis labels and provenance metadata to JSON."""
    num_classes = len(matrix)
    validated = validate_confusion_matrix(matrix, num_classes=num_classes)
    labels = class_axis_labels(num_classes, label_mapping=label_mapping, include_romaji=True)
    payload = {
        "schema_version": 1,
        "model_key": model_key,
        "run_id": run_id,
        "split": split,
        "num_classes": num_classes,
        "n_samples": confusion_matrix_total(validated),
        "axis_convention": "rows=true_label, cols=predicted_label",
        "labels": labels,
        "matrix": validated,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def plot_confusion_matrix(
    matrix: Sequence[Sequence[int]],
    output_path: str | Path,
    *,
    label_mapping: LabelMapping | None = None,
    title: str = "46-Class Hiragana Confusion Matrix",
    normalize: bool = False,
    dpi: int = 180,
) -> Path:
    """Render confusion matrix heatmap to PNG (imports matplotlib lazily)."""
    try:
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg", force=True)
        plt = importlib.import_module("matplotlib.pyplot")
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to plot the confusion matrix figure, but is not installed"
        ) from exc

    num_classes = len(matrix)
    validated = validate_confusion_matrix(matrix, num_classes=num_classes)
    labels = class_axis_labels(num_classes, label_mapping=label_mapping, include_romaji=True)

    # Prefer CJK-capable sans-serif fonts when available so Hiragana glyphs render cleanly.
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK JP",
        "IPAexGothic",
        "Yu Gothic",
        "Meiryo",
        "MS Gothic",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    if normalize:
        plot_data = [
            [cell / sum(row) if sum(row) > 0 else 0.0 for cell in row] for row in validated
        ]
    else:
        plot_data = validated

    fig_size = max(8.0, num_classes * 0.28)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.9), dpi=dpi)
    im = ax.imshow(plot_data, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = list(range(num_classes))
    font_size = 6.5 if num_classes >= 30 else 8.5
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=font_size)
    ax.set_yticklabels(labels, fontsize=font_size)
    ax.set_xlabel("Predicted label", fontsize=10)
    ax.set_ylabel("True label", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")

    max_val = max((max(row) for row in plot_data), default=0)
    thresh = max_val * 0.5 if max_val > 0 else 0.5
    for r in range(num_classes):
        for c in range(num_classes):
            val = plot_data[r][c]
            if val == 0:
                continue
            text = f"{val:.2f}" if normalize else str(val)
            ax.text(
                c,
                r,
                text,
                ha="center",
                va="center",
                fontsize=max(4.5, font_size - 1.5),
                color="white" if val > thresh else "black",
            )

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return target
