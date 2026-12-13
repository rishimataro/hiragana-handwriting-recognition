"""Classification metrics and standardized evaluation schema for 46-class Hiragana (EVAL-02).

Pure-Python implementation with zero external ML dependencies so metric computation and
unit tests run identically in lightweight CI and full PyTorch/Colab environments.
All macro metrics are computed over the complete fixed label set ``0..num_classes-1``
(never dropping classes with zero predictions or zero support).
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.label_mapping import LabelMapping

METRICS_SCHEMA_VERSION = 1
METRIC_UNIT = "ratio_0_1"
VALID_ZERO_DIVISIONS = (0.0, 1.0)


def _validate_int_label(value: Any, *, name: str, index: int, num_classes: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{name}[{index}] must be an int in 0..{num_classes - 1}, got {value!r} ({type(value).__name__})"
        )
    if value < 0 or value >= num_classes:
        raise ValueError(f"{name}[{index}]={value} is out of valid range 0..{num_classes - 1}")
    return value


def validate_classification_inputs(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: int = 46,
) -> tuple[list[int], list[int]]:
    """Validate target/prediction label sequences against the fixed 0..num_classes-1 contract."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")

    true_list = list(y_true)
    pred_list = list(y_pred)
    if not true_list:
        raise ValueError("Cannot compute metrics on an empty sample sequence")
    if len(true_list) != len(pred_list):
        raise ValueError(
            f"Length mismatch between y_true ({len(true_list)}) and y_pred ({len(pred_list)})"
        )

    validated_true = [
        _validate_int_label(val, name="y_true", index=idx, num_classes=num_classes)
        for idx, val in enumerate(true_list)
    ]
    validated_pred = [
        _validate_int_label(val, name="y_pred", index=idx, num_classes=num_classes)
        for idx, val in enumerate(pred_list)
    ]
    return validated_true, validated_pred


def _safe_div(numerator: int, denominator: int, *, zero_division: float) -> float:
    if denominator == 0:
        return float(zero_division)
    return float(numerator) / float(denominator)


def _check_finite_unit_interval(value: float, *, name: str) -> float:
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(f"Metric {name} must be finite and in [0.0, 1.0], got {value!r}")
    return value


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: int = 46,
    zero_division: float = 0.0,
    label_mapping: LabelMapping | None = None,
) -> dict[str, Any]:
    """Compute accuracy and macro precision/recall/F1 across all fixed 0..num_classes-1 labels."""
    if isinstance(zero_division, bool) or float(zero_division) not in VALID_ZERO_DIVISIONS:
        raise ValueError(
            f"zero_division must be one of {VALID_ZERO_DIVISIONS}, got {zero_division!r}"
        )
    zd = float(zero_division)

    true_labels, pred_labels = validate_classification_inputs(
        y_true, y_pred, num_classes=num_classes
    )
    if label_mapping is not None and label_mapping.num_classes != num_classes:
        raise ValueError(
            f"label_mapping.num_classes ({label_mapping.num_classes}) != num_classes ({num_classes})"
        )

    n_samples = len(true_labels)
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    support = [0] * num_classes
    predicted_count = [0] * num_classes
    n_correct = 0

    for t, p in zip(true_labels, pred_labels, strict=True):
        support[t] += 1
        predicted_count[p] += 1
        if t == p:
            tp[t] += 1
            n_correct += 1
        else:
            fn[t] += 1
            fp[p] += 1

    per_class: list[dict[str, Any]] = []
    prec_sum = 0.0
    rec_sum = 0.0
    f1_sum = 0.0
    classes_without_predictions: list[int] = []
    classes_without_support: list[int] = []

    for cls_idx in range(num_classes):
        if predicted_count[cls_idx] == 0:
            classes_without_predictions.append(cls_idx)
        if support[cls_idx] == 0:
            classes_without_support.append(cls_idx)

        precision = _check_finite_unit_interval(
            _safe_div(tp[cls_idx], tp[cls_idx] + fp[cls_idx], zero_division=zd),
            name=f"precision[{cls_idx}]",
        )
        recall = _check_finite_unit_interval(
            _safe_div(tp[cls_idx], tp[cls_idx] + fn[cls_idx], zero_division=zd),
            name=f"recall[{cls_idx}]",
        )
        f1 = _check_finite_unit_interval(
            _safe_div(
                2 * tp[cls_idx], 2 * tp[cls_idx] + fp[cls_idx] + fn[cls_idx], zero_division=zd
            ),
            name=f"f1[{cls_idx}]",
        )

        prec_sum += precision
        rec_sum += recall
        f1_sum += f1

        entry: dict[str, Any] = {
            "class_index": cls_idx,
            "character": label_mapping.classes[cls_idx].character if label_mapping else None,
            "romaji": label_mapping.classes[cls_idx].romaji if label_mapping else None,
            "support": support[cls_idx],
            "predicted_count": predicted_count[cls_idx],
            "tp": tp[cls_idx],
            "fp": fp[cls_idx],
            "fn": fn[cls_idx],
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        per_class.append(entry)

    accuracy = _check_finite_unit_interval(n_correct / n_samples, name="accuracy")
    macro_precision = _check_finite_unit_interval(prec_sum / num_classes, name="macro_precision")
    macro_recall = _check_finite_unit_interval(rec_sum / num_classes, name="macro_recall")
    macro_f1 = _check_finite_unit_interval(f1_sum / num_classes, name="macro_f1")

    return {
        "unit": METRIC_UNIT,
        "num_classes": num_classes,
        "zero_division": zd,
        "n_samples": n_samples,
        "n_correct": n_correct,
        "n_errors": n_samples - n_correct,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "classes_without_predictions": classes_without_predictions,
        "classes_without_support": classes_without_support,
        "per_class": per_class,
    }


def build_metrics_payload(
    metrics_result: Mapping[str, Any],
    *,
    model_key: str,
    run_id: str,
    split: str,
    dataset_version: str,
    run_stage: str = "final",
    split_digest_sha256: str | None = None,
    mapping_ref: str | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_epoch: int | None = None,
    seed: int | None = None,
    source_commit: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap computed metrics in the standardized JSON schema shared by all four models."""
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported evaluation split {split!r}; expected train/validation/test")
    if run_stage not in {"baseline", "final", "experiment"}:
        raise ValueError(
            f"Unsupported run_stage {run_stage!r}; expected 'baseline', 'final', or 'experiment'"
        )
    clean_model = str(model_key).strip()
    clean_run_id = str(run_id).strip()
    clean_ds_version = str(dataset_version).strip()
    if not clean_model or not clean_run_id or not clean_ds_version:
        raise ValueError("model_key, run_id, and dataset_version must be non-empty strings")

    payload: dict[str, Any] = {
        "schema_version": METRICS_SCHEMA_VERSION,
        "unit": str(metrics_result["unit"]),
        "model_key": clean_model,
        "run_id": clean_run_id,
        "run_stage": run_stage,
        "split": split,
        "dataset_version": clean_ds_version,
        "split_digest_sha256": split_digest_sha256,
        "mapping_ref": mapping_ref,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_epoch": int(checkpoint_epoch) if checkpoint_epoch is not None else None,
        "seed": int(seed) if seed is not None else None,
        "source_commit": source_commit,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_classes": int(metrics_result["num_classes"]),
        "zero_division": float(metrics_result["zero_division"]),
        "n_samples": int(metrics_result["n_samples"]),
        "n_correct": int(metrics_result["n_correct"]),
        "n_errors": int(metrics_result["n_errors"]),
        "metrics": {
            "accuracy": float(metrics_result["accuracy"]),
            "macro_precision": float(metrics_result["macro_precision"]),
            "macro_recall": float(metrics_result["macro_recall"]),
            "macro_f1": float(metrics_result["macro_f1"]),
        },
        "classes_without_predictions": list(metrics_result.get("classes_without_predictions", [])),
        "classes_without_support": list(metrics_result.get("classes_without_support", [])),
        "per_class": list(metrics_result.get("per_class", [])),
    }
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)
    return validate_metrics_payload(payload)


def validate_metrics_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate standardized metrics.json schema and value bounds."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Metrics payload must be a mapping, got {type(payload).__name__}")
    if payload.get("schema_version") != METRICS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported metrics schema_version={payload.get('schema_version')!r}; "
            f"expected {METRICS_SCHEMA_VERSION}"
        )
    if payload.get("unit") != METRIC_UNIT:
        raise ValueError(
            f"Unsupported metric unit={payload.get('unit')!r}; expected {METRIC_UNIT!r}"
        )
    for key in ("model_key", "run_id", "split", "dataset_version"):
        if not str(payload.get(key, "")).strip():
            raise ValueError(f"Metrics payload is missing non-empty field {key!r}")

    metrics_block = payload.get("metrics")
    if not isinstance(metrics_block, Mapping):
        raise ValueError("Metrics payload must contain a 'metrics' mapping")
    for metric_name in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        if metric_name not in metrics_block:
            raise ValueError(f"Metrics payload is missing metric {metric_name!r}")
        _check_finite_unit_interval(float(metrics_block[metric_name]), name=metric_name)

    n_samples = int(payload.get("n_samples", 0))
    num_classes = int(payload.get("num_classes", 0))
    if n_samples < 1 or num_classes < 1:
        raise ValueError(
            f"Metrics payload requires n_samples >= 1 and num_classes >= 1, "
            f"got n_samples={n_samples}, num_classes={num_classes}"
        )
    return dict(payload)


def save_metrics_json(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Validate and serialize metrics payload to UTF-8 JSON."""
    validated = validate_metrics_payload(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_metrics_json(path: str | Path) -> dict[str, Any]:
    """Load and validate a standardized metrics.json file."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Metrics JSON file does not exist: {source}")
    raw = json.loads(source.read_text(encoding="utf-8"))
    return validate_metrics_payload(raw)


def save_per_class_metrics_csv(
    per_class: Sequence[Mapping[str, Any]],
    path: str | Path,
) -> Path:
    """Export per-class precision/recall/F1 and support counts to CSV."""
    fieldnames = (
        "class_index",
        "character",
        "romaji",
        "support",
        "predicted_count",
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_class:
            writer.writerow(
                {
                    "class_index": row["class_index"],
                    "character": row.get("character") or "",
                    "romaji": row.get("romaji") or "",
                    "support": row["support"],
                    "predicted_count": row["predicted_count"],
                    "tp": row["tp"],
                    "fp": row["fp"],
                    "fn": row["fn"],
                    "precision": f"{float(row['precision']):.6f}",
                    "recall": f"{float(row['recall']):.6f}",
                    "f1": f"{float(row['f1']):.6f}",
                }
            )
    return target
