"""Four-model metric aggregation and protocol comparability checks (EVAL-05).

Collects standardized metrics.json (and optional benchmark.json) artifacts for ResNet-18,
VGG-16, DenseNet-121, and MobileNetV3-Small; verifies shared test split/dataset/schema
provenance; explicitly marks missing or non-comparable models without fabricating values.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.benchmark import load_benchmark_json
from src.evaluation.metrics import METRIC_UNIT, METRICS_SCHEMA_VERSION, load_metrics_json

CANONICAL_MODELS: tuple[str, ...] = (
    "resnet18",
    "vgg16",
    "densenet121",
    "mobilenetv3_small",
)

_MODEL_ALIASES: dict[str, str] = {
    "resnet18": "resnet18",
    "resnet-18": "resnet18",
    "vgg16": "vgg16",
    "vgg-16": "vgg16",
    "densenet121": "densenet121",
    "densenet-121": "densenet121",
    "mobilenetv3": "mobilenetv3_small",
    "mobilenetv3_small": "mobilenetv3_small",
    "mobilenetv3-small": "mobilenetv3_small",
}


def normalize_model_key(model_key: str) -> str:
    """Normalize a model identifier into one of the canonical four model keys when recognized."""
    cleaned = str(model_key).strip().lower()
    return _MODEL_ALIASES.get(cleaned, cleaned)


def aggregate_model_results(
    metrics_sources: Sequence[str | Path | Mapping[str, Any]],
    *,
    benchmark_sources: Mapping[str, str | Path | Mapping[str, Any]] | None = None,
    expected_split: str = "test",
    expected_dataset_version: str | None = None,
    expected_split_digest: str | None = None,
    expected_num_classes: int = 46,
    expected_models: Sequence[str] = CANONICAL_MODELS,
) -> dict[str, Any]:
    """Aggregate evaluation artifacts across models with strict comparability checks."""
    if expected_split not in {"train", "validation", "test"}:
        raise ValueError(f"Unsupported expected_split={expected_split!r}")

    loaded_metrics: dict[str, tuple[dict[str, Any], str | None]] = {}
    duplicate_warnings: list[str] = []

    for item in metrics_sources:
        if isinstance(item, Mapping):
            payload = dict(item)
            source_ref: str | None = None
        else:
            path = Path(item)
            payload = load_metrics_json(path)
            source_ref = str(path)

        canonical = normalize_model_key(str(payload["model_key"]))
        if canonical in loaded_metrics:
            duplicate_warnings.append(
                f"Multiple metrics artifacts supplied for {canonical!r}; keeping latest entry "
                f"(run_id={payload.get('run_id')!r})."
            )
        loaded_metrics[canonical] = (payload, source_ref)

    loaded_benchmarks: dict[str, dict[str, Any]] = {}
    if benchmark_sources:
        for raw_key, b_item in benchmark_sources.items():
            canonical = normalize_model_key(raw_key)
            if isinstance(b_item, Mapping):
                loaded_benchmarks[canonical] = dict(b_item)
            else:
                loaded_benchmarks[canonical] = load_benchmark_json(b_item)

    # Establish reference dataset_version / split_digest / n_samples from first valid test artifact
    # when not explicitly pinned by caller.
    ref_dataset_version = expected_dataset_version
    ref_split_digest = expected_split_digest
    ref_n_samples: int | None = None

    for model_name in expected_models:
        if model_name not in loaded_metrics:
            continue
        payload, _ = loaded_metrics[model_name]
        if payload.get("split") != expected_split:
            continue
        if ref_dataset_version is None:
            ref_dataset_version = str(payload.get("dataset_version"))
        if ref_split_digest is None and payload.get("split_digest_sha256"):
            ref_split_digest = str(payload["split_digest_sha256"])
        if ref_n_samples is None:
            ref_n_samples = int(payload["n_samples"])
        break

    # Check whether latency benchmarks share one hardware/batch protocol.
    bench_signatures: set[tuple[Any, ...]] = set()
    for b_payload in loaded_benchmarks.values():
        dev = b_payload.get("device") or {}
        proto = b_payload.get("protocol") or {}
        bench_signatures.add(
            (
                dev.get("device"),
                dev.get("cuda_device_name"),
                proto.get("batch_size"),
                tuple(proto.get("input_shape") or ()),
                proto.get("dtype"),
            )
        )
    latency_comparable = len(bench_signatures) <= 1

    ordered_models = list(expected_models)
    for extra in sorted(loaded_metrics):
        if extra not in ordered_models:
            ordered_models.append(extra)

    rows: list[dict[str, Any]] = []
    discrepancies: list[str] = list(duplicate_warnings)

    for model_name in ordered_models:
        if model_name not in loaded_metrics:
            rows.append(
                {
                    "model_key": model_name,
                    "status": "missing",
                    "comparable": False,
                    "reasons": ["Missing metrics.json artifact for this model."],
                    "run_id": None,
                    "run_stage": None,
                    "split": None,
                    "dataset_version": None,
                    "split_digest_sha256": None,
                    "checkpoint_path": None,
                    "n_samples": None,
                    "accuracy": None,
                    "macro_precision": None,
                    "macro_recall": None,
                    "macro_f1": None,
                    "total_parameters": None,
                    "weights_only_mb": None,
                    "checkpoint_file_mb": None,
                    "median_latency_ms": None,
                    "latency_device": None,
                    "latency_comparable": None,
                    "metrics_source": None,
                }
            )
            discrepancies.append(f"{model_name}: missing metrics.json artifact.")
            continue

        payload, source_ref = loaded_metrics[model_name]
        reasons: list[str] = []

        if payload.get("schema_version") != METRICS_SCHEMA_VERSION:
            reasons.append(
                f"schema_version={payload.get('schema_version')!r} != {METRICS_SCHEMA_VERSION}"
            )
        if payload.get("unit") != METRIC_UNIT:
            reasons.append(f"unit={payload.get('unit')!r} != {METRIC_UNIT!r}")
        if payload.get("split") != expected_split:
            reasons.append(
                f"split={payload.get('split')!r} != expected {expected_split!r} "
                "(do not mix validation metrics into final test comparison)"
            )
        if int(payload.get("num_classes", -1)) != expected_num_classes:
            reasons.append(f"num_classes={payload.get('num_classes')!r} != {expected_num_classes}")
        if (
            ref_dataset_version is not None
            and payload.get("dataset_version") != ref_dataset_version
        ):
            reasons.append(
                f"dataset_version={payload.get('dataset_version')!r} != reference {ref_dataset_version!r}"
            )
        if (
            ref_split_digest is not None
            and payload.get("split_digest_sha256") is not None
            and payload.get("split_digest_sha256") != ref_split_digest
        ):
            reasons.append(
                f"split_digest_sha256 mismatch ({payload.get('split_digest_sha256')!r} "
                f"!= {ref_split_digest!r})"
            )
        if ref_n_samples is not None and int(payload.get("n_samples", -1)) != ref_n_samples:
            reasons.append(f"n_samples={payload.get('n_samples')!r} != reference {ref_n_samples}")

        comparable = len(reasons) == 0
        status = "ok" if comparable else "not_comparable"
        if not comparable:
            discrepancies.append(f"{model_name} ({payload.get('run_id')}): " + "; ".join(reasons))

        bench = loaded_benchmarks.get(model_name)
        b_params = (bench or {}).get("parameters") or {}
        b_sizes = (bench or {}).get("artifact_sizes") or {}
        b_lat = (bench or {}).get("latency") or {}
        b_dev = (bench or {}).get("device") or {}
        lat_dev_label = (
            b_dev.get("cuda_device_name") or b_dev.get("device") if bench is not None else None
        )

        metrics_block = payload["metrics"]
        rows.append(
            {
                "model_key": model_name,
                "status": status,
                "comparable": comparable,
                "reasons": reasons,
                "run_id": payload.get("run_id"),
                "run_stage": payload.get("run_stage"),
                "split": payload.get("split"),
                "dataset_version": payload.get("dataset_version"),
                "split_digest_sha256": payload.get("split_digest_sha256"),
                "checkpoint_path": payload.get("checkpoint_path"),
                "n_samples": int(payload["n_samples"]),
                "accuracy": float(metrics_block["accuracy"]),
                "macro_precision": float(metrics_block["macro_precision"]),
                "macro_recall": float(metrics_block["macro_recall"]),
                "macro_f1": float(metrics_block["macro_f1"]),
                "total_parameters": b_params.get("total_parameters"),
                "weights_only_mb": b_sizes.get("weights_only_mb"),
                "checkpoint_file_mb": b_sizes.get("checkpoint_file_mb"),
                "median_latency_ms": b_lat.get("median_ms"),
                "latency_device": lat_dev_label,
                "latency_comparable": latency_comparable if bench is not None else None,
                "metrics_source": source_ref,
            }
        )

    if not latency_comparable:
        discrepancies.append(
            "Benchmark hardware/batch protocols differ across models; latency values are NOT directly comparable."
        )

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unit": METRIC_UNIT,
        "reference_protocol": {
            "expected_split": expected_split,
            "dataset_version": ref_dataset_version,
            "split_digest_sha256": ref_split_digest,
            "num_classes": expected_num_classes,
            "n_samples": ref_n_samples,
            "latency_comparable": latency_comparable,
        },
        "models": rows,
        "discrepancies": discrepancies,
    }


def save_comparison_json(report: Mapping[str, Any], path: str | Path) -> Path:
    """Save aggregated 4-model comparison report to UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return target


def save_comparison_csv(report: Mapping[str, Any], path: str | Path) -> Path:
    """Save aggregated 4-model comparison table to CSV."""
    fieldnames = (
        "model_key",
        "status",
        "comparable",
        "run_stage",
        "run_id",
        "split",
        "dataset_version",
        "n_samples",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "total_parameters",
        "weights_only_mb",
        "median_latency_ms",
        "latency_device",
        "reasons",
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["models"]:
            writer.writerow(
                {
                    "model_key": row["model_key"],
                    "status": row["status"],
                    "comparable": row["comparable"],
                    "run_stage": row.get("run_stage") or "",
                    "run_id": row.get("run_id") or "",
                    "split": row.get("split") or "",
                    "dataset_version": row.get("dataset_version") or "",
                    "n_samples": row["n_samples"] if row["n_samples"] is not None else "",
                    "accuracy": f"{row['accuracy']:.6f}" if row["accuracy"] is not None else "",
                    "macro_precision": (
                        f"{row['macro_precision']:.6f}"
                        if row["macro_precision"] is not None
                        else ""
                    ),
                    "macro_recall": (
                        f"{row['macro_recall']:.6f}" if row["macro_recall"] is not None else ""
                    ),
                    "macro_f1": f"{row['macro_f1']:.6f}" if row["macro_f1"] is not None else "",
                    "total_parameters": (
                        row["total_parameters"] if row["total_parameters"] is not None else ""
                    ),
                    "weights_only_mb": (
                        row["weights_only_mb"] if row["weights_only_mb"] is not None else ""
                    ),
                    "median_latency_ms": (
                        row["median_latency_ms"] if row["median_latency_ms"] is not None else ""
                    ),
                    "latency_device": row.get("latency_device") or "",
                    "reasons": "; ".join(row.get("reasons") or ()),
                }
            )
    return target


def render_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Format aggregated 4-model comparison table and discrepancy notes as Markdown."""
    ref = report["reference_protocol"]
    lines = [
        "# Model Comparison Summary (EVAL-05)",
        "",
        f"- **Expected split:** `{ref['expected_split']}`",
        f"- **Dataset version:** `{ref['dataset_version'] or 'N/A'}`",
        f"- **Split digest SHA-256:** `{ref['split_digest_sha256'] or 'N/A'}`",
        f"- **Metric unit:** `{report['unit']}` (0.0–1.0)",
        "",
        "| Model | Status | Stage | Split | N | Accuracy | Macro P | Macro R | Macro F1 | Params | Weights (MB) | Median Latency (ms) | Run ID / Note |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["models"]:
        acc = f"{row['accuracy'] * 100:.2f}%" if row["accuracy"] is not None else "N/A"
        mp = f"{row['macro_precision'] * 100:.2f}%" if row["macro_precision"] is not None else "N/A"
        mr = f"{row['macro_recall'] * 100:.2f}%" if row["macro_recall"] is not None else "N/A"
        mf1 = f"{row['macro_f1'] * 100:.2f}%" if row["macro_f1"] is not None else "N/A"
        params = f"{row['total_parameters']:,}" if row["total_parameters"] is not None else "N/A"
        w_mb = f"{row['weights_only_mb']:.2f}" if row["weights_only_mb"] is not None else "N/A"
        lat = (
            f"{row['median_latency_ms']:.2f} ({row['latency_device']})"
            if row["median_latency_ms"] is not None
            else "N/A"
        )
        note = row["run_id"] or "; ".join(row.get("reasons") or ()) or "N/A"
        if row["status"] == "not_comparable":
            note = f"{row['run_id']} — {'; '.join(row['reasons'])}"
        lines.append(
            f"| `{row['model_key']}` | `{row['status']}` | `{row.get('run_stage') or 'N/A'}` "
            f"| `{row.get('split') or 'N/A'}` | {row['n_samples'] if row['n_samples'] is not None else 'N/A'} "
            f"| {acc} | {mp} | {mr} | {mf1} | {params} | {w_mb} | {lat} | {note} |"
        )

    if report.get("discrepancies"):
        lines.extend(["", "## Discrepancies & Missing Artifacts", ""])
        for item in report["discrepancies"]:
            lines.append(f"- {item}")

    return "\n".join(lines) + "\n"
