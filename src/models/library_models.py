"""Shared TorchVision library model builders for custom-vs-library comparison.

Supports all four canonical project architectures (``resnet18``, ``vgg16``, ``densenet121``,
``mobilenetv3_small``) via ``torchvision.models`` without modifying the scratch-only custom
implementations under ``src/models/{resnet18,vgg16,densenet121,mobilenetv3}/``.

Two explicit weight modes are supported:
- ``weights_mode="none"`` (default): random initialization (``weights=None``), adhering to the
  shared from-scratch team contract for apples-to-apples custom-vs-library comparison.
- ``weights_mode="pretrained"`` (optional): ImageNet ``weights="DEFAULT"`` transfer learning
  with a fresh 46-class linear head, strictly separated by variant/run_id naming so pretrained
  ablations are never mixed into from-scratch comparison tables.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.evaluation.benchmark import load_benchmark_json
from src.evaluation.metrics import load_metrics_json
from src.models.registry import CANONICAL_MODELS, normalize_model_name

SUPPORTED_WEIGHTS_MODES: tuple[str, ...] = ("none", "pretrained")

_LIBRARY_SPECS: dict[str, dict[str, Any]] = {
    "resnet18": {
        "torchvision_fn": "resnet18",
        "head_attr": "fc",
        "custom_counterpart": "src.models.resnet18.model.build_model",
        "notes": "Standard ImageNet ResNet-18 (Conv7x7 stem + MaxPool + 4 BasicBlock stages).",
    },
    "vgg16": {
        "torchvision_fn": "vgg16_bn",
        "head_attr": "classifier.6",
        "custom_counterpart": "src.models.vgg16.model.build_model",
        "notes": (
            "TorchVision vgg16_bn (BatchNorm enabled like custom vgg16_bn_compact, "
            "but retains standard 7x7 -> 4096 -> 4096 classifier head)."
        ),
    },
    "densenet121": {
        "torchvision_fn": "densenet121",
        "head_attr": "classifier",
        "custom_counterpart": "src.models.densenet121.model.build_model",
        "notes": "Standard DenseNet-121 (k=32, blocks 6-12-24-16, theta=0.5, 1024 -> num_classes).",
    },
    "mobilenetv3_small": {
        "torchvision_fn": "mobilenet_v3_small",
        "head_attr": "classifier.3",
        "custom_counterpart": "src.models.mobilenetv3.model.build_model",
        "notes": "Standard MobileNetV3-Small (width_mult=1.0, 576 -> 1024 -> num_classes).",
    },
}


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to build TorchVision library models, but torch is not installed"
        ) from exc


def _require_torchvision_models() -> Any:
    try:
        return importlib.import_module("torchvision.models")
    except ImportError as exc:
        raise RuntimeError(
            "torchvision is required to build library comparison models, "
            "but torchvision is not installed"
        ) from exc


def validate_weights_mode(weights_mode: str) -> str:
    """Validate weights_mode strictly as 'none' (from-scratch) or 'pretrained' (ImageNet)."""
    if not isinstance(weights_mode, str):
        raise ValueError(
            f"weights_mode must be a string in {SUPPORTED_WEIGHTS_MODES}, got {weights_mode!r}"
        )
    normalized = weights_mode.strip().lower()
    if normalized not in SUPPORTED_WEIGHTS_MODES:
        raise ValueError(
            f"Unsupported weights_mode={weights_mode!r}; expected one of {SUPPORTED_WEIGHTS_MODES}"
        )
    return normalized


def list_library_models() -> tuple[str, ...]:
    """Return canonical model keys supported by the TorchVision comparison builder."""
    return CANONICAL_MODELS


def make_library_variant(variant: str = "exp04", *, weights_mode: str = "none") -> str:
    """Prefix experiment variant so library runs never collide with custom scratch run IDs."""
    mode = validate_weights_mode(weights_mode)
    prefix = "tv-scratch" if mode == "none" else "tv-pretrained"
    clean_variant = str(variant).strip() or "baseline"
    if clean_variant.startswith(f"{prefix}-") or clean_variant == prefix:
        return clean_variant
    return f"{prefix}-{clean_variant}"


def get_library_model_spec(
    model_name: str,
    *,
    num_classes: int = 46,
    weights_mode: str = "none",
) -> dict[str, Any]:
    """Return pure-Python metadata describing a TorchVision library counterpart."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise ValueError(f"num_classes must be an integer >= 1, got {num_classes!r}")
    canonical = normalize_model_name(model_name)
    if canonical not in _LIBRARY_SPECS:
        raise ValueError(
            f"No TorchVision library counterpart registered for {model_name!r}; "
            f"expected one of {list_library_models()}"
        )
    mode = validate_weights_mode(weights_mode)
    spec = _LIBRARY_SPECS[canonical]
    return {
        "model_key": canonical,
        "backend": "torchvision",
        "torchvision_fn": spec["torchvision_fn"],
        "head_attr": spec["head_attr"],
        "custom_counterpart": spec["custom_counterpart"],
        "num_classes": int(num_classes),
        "weights_mode": mode,
        "weights_arg": None if mode == "none" else "DEFAULT",
        "scratch_contract_compliant": mode == "none",
        "has_softmax": False,
        "notes": spec["notes"],
    }


def _replace_classification_head(model: Any, *, canonical_name: str, num_classes: int) -> Any:
    torch_mod = _require_torch()
    if canonical_name == "resnet18":
        in_features = int(model.fc.in_features)
        model.fc = torch_mod.nn.Linear(in_features, num_classes)
        return model
    if canonical_name == "densenet121":
        in_features = int(model.classifier.in_features)
        model.classifier = torch_mod.nn.Linear(in_features, num_classes)
        return model
    if canonical_name == "vgg16":
        in_features = int(model.classifier[6].in_features)
        model.classifier[6] = torch_mod.nn.Linear(in_features, num_classes)
        return model
    if canonical_name == "mobilenetv3_small":
        in_features = int(model.classifier[3].in_features)
        model.classifier[3] = torch_mod.nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported canonical library model: {canonical_name!r}")


def build_library_model(
    model_name: str,
    *,
    num_classes: int = 46,
    weights_mode: str = "none",
) -> Any:
    """Instantiate a TorchVision model returning raw logits (B, num_classes)."""
    spec = get_library_model_spec(model_name, num_classes=num_classes, weights_mode=weights_mode)
    _require_torch()
    tv_models = _require_torchvision_models()

    builder_fn = getattr(tv_models, spec["torchvision_fn"], None)
    if not callable(builder_fn):
        raise RuntimeError(
            f"torchvision.models does not expose callable {spec['torchvision_fn']!r}"
        )

    model = builder_fn(weights=spec["weights_arg"])
    return _replace_classification_head(
        model,
        canonical_name=spec["model_key"],
        num_classes=int(num_classes),
    )


def compare_custom_vs_library(
    custom_metrics_path: str | Path,
    library_metrics_path: str | Path,
    *,
    custom_benchmark_path: str | Path | None = None,
    library_benchmark_path: str | Path | None = None,
    library_weights_mode: str = "none",
) -> dict[str, Any]:
    """Build a structured side-by-side comparison between custom and TorchVision runs."""
    mode = validate_weights_mode(library_weights_mode)
    custom_m = load_metrics_json(custom_metrics_path)
    library_m = load_metrics_json(library_metrics_path)

    custom_b = load_benchmark_json(custom_benchmark_path) if custom_benchmark_path else None
    library_b = load_benchmark_json(library_benchmark_path) if library_benchmark_path else None

    warnings: list[str] = []
    if custom_m["model_key"] != library_m["model_key"]:
        warnings.append(
            f"Different model keys: custom={custom_m['model_key']!r} vs "
            f"library={library_m['model_key']!r}"
        )
    if custom_m["split"] != library_m["split"]:
        warnings.append(
            f"Different evaluation splits: custom={custom_m['split']!r} vs "
            f"library={library_m['split']!r}"
        )
    if custom_m["dataset_version"] != library_m["dataset_version"]:
        warnings.append(
            f"Different dataset versions: custom={custom_m['dataset_version']!r} vs "
            f"library={library_m['dataset_version']!r}"
        )
    if int(custom_m["n_samples"]) != int(library_m["n_samples"]):
        warnings.append(
            f"Different n_samples: custom={custom_m['n_samples']} vs library={library_m['n_samples']}"
        )
    if mode == "pretrained":
        warnings.append(
            "Library run uses ImageNet pretrained weights (transfer learning); "
            "report as a separate ablation and do not mix into scratch-only model rankings."
        )

    def _entry(
        label: str,
        m_doc: Mapping[str, Any],
        b_doc: Mapping[str, Any] | None,
        weights_tag: str,
    ) -> dict[str, Any]:
        params = (b_doc or {}).get("parameters") or {}
        sizes = (b_doc or {}).get("artifact_sizes") or {}
        lat = (b_doc or {}).get("latency") or {}
        dev = (b_doc or {}).get("device") or {}
        return {
            "implementation": label,
            "weights_mode": weights_tag,
            "model_key": m_doc["model_key"],
            "run_id": m_doc["run_id"],
            "split": m_doc["split"],
            "n_samples": int(m_doc["n_samples"]),
            "n_errors": int(m_doc["n_errors"]),
            "accuracy": float(m_doc["metrics"]["accuracy"]),
            "macro_precision": float(m_doc["metrics"]["macro_precision"]),
            "macro_recall": float(m_doc["metrics"]["macro_recall"]),
            "macro_f1": float(m_doc["metrics"]["macro_f1"]),
            "total_parameters": params.get("total_parameters"),
            "weights_only_mb": sizes.get("weights_only_mb"),
            "median_latency_ms": lat.get("median_ms"),
            "peak_cuda_memory_mb": lat.get("peak_cuda_memory_mb"),
            "device": dev.get("gpu_name") or dev.get("cuda_device_name") or dev.get("device"),
        }

    custom_row = _entry("custom_from_scratch", custom_m, custom_b, "none")
    library_row = _entry(
        "torchvision_scratch" if mode == "none" else "torchvision_pretrained",
        library_m,
        library_b,
        mode,
    )

    deltas = {
        "accuracy_diff_pct_points": round(
            (library_row["accuracy"] - custom_row["accuracy"]) * 100.0, 4
        ),
        "macro_f1_diff_pct_points": round(
            (library_row["macro_f1"] - custom_row["macro_f1"]) * 100.0, 4
        ),
        "error_count_diff": library_row["n_errors"] - custom_row["n_errors"],
    }
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_type": (
            "scratch_custom_vs_library"
            if mode == "none"
            else "scratch_custom_vs_pretrained_library"
        ),
        "strictly_comparable_under_scratch_contract": len(warnings) == 0 and mode == "none",
        "warnings": warnings,
        "custom": custom_row,
        "library": library_row,
        "deltas_library_minus_custom": deltas,
    }


def render_custom_vs_library_markdown(report: Mapping[str, Any]) -> str:
    """Format a custom-vs-TorchVision comparison report as a Markdown table."""
    lines = [
        f"# Custom vs TorchVision Comparison (`{report['custom']['model_key']}`)",
        "",
        f"- **Comparison type:** `{report['comparison_type']}`",
        f"- **Strictly comparable under scratch contract:** `{report['strictly_comparable_under_scratch_contract']}`",
        "",
        "| Implementation | Weights | Split | N | Errors | Accuracy | Macro F1 | Params | Weights (MB) | Latency (ms) | Run ID |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in (report["custom"], report["library"]):
        params = f"{row['total_parameters']:,}" if row["total_parameters"] is not None else "N/A"
        w_mb = f"{row['weights_only_mb']:.2f}" if row["weights_only_mb"] is not None else "N/A"
        lat = f"{row['median_latency_ms']:.2f}" if row["median_latency_ms"] is not None else "N/A"
        lines.append(
            f"| `{row['implementation']}` | `{row['weights_mode']}` | `{row['split']}` "
            f"| {row['n_samples']} | {row['n_errors']} "
            f"| {row['accuracy'] * 100:.2f}% | {row['macro_f1'] * 100:.2f}% "
            f"| {params} | {w_mb} | {lat} | `{row['run_id']}` |"
        )
    d = report["deltas_library_minus_custom"]
    lines.extend(
        [
            "",
            f"- **Delta (Library − Custom):** Accuracy `{d['accuracy_diff_pct_points']:+.2f}` pp, "
            f"Macro F1 `{d['macro_f1_diff_pct_points']:+.2f}` pp, Errors `{d['error_count_diff']:+d}`.",
        ]
    )
    if report.get("warnings"):
        lines.extend(["", "## Notes & Warnings", ""])
        for note in report["warnings"]:
            lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def save_custom_vs_library_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write custom_vs_library.json and custom_vs_library.md to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "custom_vs_library.json"
    md_path = out / "custom_vs_library.md"
    json_path.write_text(
        json.dumps(dict(report), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_custom_vs_library_markdown(report), encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
