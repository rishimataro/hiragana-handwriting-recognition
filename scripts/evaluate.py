"""Shared evaluation CLI entry point for frozen Hiragana checkpoints (EVAL-01..04).

Loads a trusted checkpoint into its matching scratch architecture, evaluates deterministically
on a frozen split (default: ``test``) without shuffling or augmentation, and exports
standardized ``metrics.json``, per-class metrics, 46x46 confusion matrix, error analysis
tables/gallery, and optional forward-pass latency benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.train import _git_head_sha, _read_split_digest, resolve_model_builder
from src.data.dataloader import DataLoaderConfig, build_dataloader
from src.data.dataset import DatasetConfig, HiraganaManifestDataset
from src.data.label_mapping import load_label_mapping
from src.data.preprocessing import PreprocessingConfig
from src.evaluation.benchmark import benchmark_inference_latency, save_benchmark_json
from src.evaluation.confusion_matrix import (
    compute_confusion_matrix,
    extract_confused_pairs,
    plot_confusion_matrix,
    save_confusion_matrix_csv,
    save_confusion_matrix_json,
    validate_confusion_matrix,
)
from src.evaluation.error_analysis import (
    collect_misclassified_samples,
    render_error_gallery,
    save_confused_pairs_csv,
    save_misclassified_csv,
)
from src.evaluation.evaluator import evaluate_model
from src.evaluation.metrics import (
    build_metrics_payload,
    compute_classification_metrics,
    save_metrics_json,
    save_per_class_metrics_csv,
)
from src.utils.config import compose_config


def _build_eval_loader(
    resolved_cfg: Mapping[str, Any],
    *,
    split: str,
    data_root: str | Path | None = None,
    label_mapping: str | Path | None = None,
) -> Any:
    dataset_cfg = resolved_cfg["dataset"]
    contract = resolved_cfg["data_contract"]
    image_size = (int(contract["image_size"][0]), int(contract["image_size"][1]))
    input_channels = int(contract["input_channels"])
    num_classes = int(contract["num_classes"])

    norm = dataset_cfg["preprocessing"]["normalization"]
    prep_cfg = PreprocessingConfig(
        image_size=image_size,
        input_channels=input_channels,
        mean=tuple(float(v) for v in norm["mean"]),
        std=tuple(float(v) for v in norm["std"]),
    )

    resolved_root = Path(data_root) if data_root is not None else Path(dataset_cfg["directory"])
    manifest_path = dataset_cfg["manifests"][split]
    ds = HiraganaManifestDataset(
        manifest_path,
        resolved_root,
        split=split,  # type: ignore[arg-type]
        config=DatasetConfig(
            split=split,  # type: ignore[arg-type]
            num_classes=num_classes,
            preprocessing=prep_cfg,
            return_metadata=True,
            as_torch=True,
            cache_preprocessed=False,
        ),
        label_mapping=label_mapping,
        image_transform=None,
    )
    loader_cfg = DataLoaderConfig(
        batch_size=int(resolved_cfg["training"]["batch_size"]),
        num_workers=int(resolved_cfg["runtime"]["num_workers"]),
        seed=int(resolved_cfg["seed"]),
        shuffle_train=False,
        drop_last_train=False,
        pin_memory=bool(resolved_cfg["runtime"].get("pin_memory", False)),
        persistent_workers=False,
    )
    return build_dataloader(ds, config=loader_cfg, backend="torch", epoch=0)


def run_evaluation(
    *,
    checkpoint_path: str | Path,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    model_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_overrides: Sequence[str] = (),
    split: str = "test",
    run_stage: str = "final",
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    output_root: str | Path = "artifacts",
    max_batches: int | None = None,
    max_gallery_samples: int = 24,
    run_benchmark: bool = False,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    skip_plot: bool = False,
    model_builder: Callable[..., Any] | None = None,
    strict_provenance: bool = True,
) -> dict[str, Any]:
    """Run full deterministic evaluation on a frozen checkpoint and export all artifacts."""
    if split not in {"validation", "test"}:
        raise ValueError(f"Evaluation split must be 'validation' or 'test', got {split!r}")

    resolved = compose_config(
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        overrides=overrides,
        cli_overrides=cli_overrides,
        require_model=True,
    )

    model_name = str(resolved["model"]["name"])
    num_classes = int(resolved["data_contract"]["num_classes"])
    dataset_cfg = resolved["dataset"]
    dataset_version = str(dataset_cfg["version"])
    mapping_ref = str(dataset_cfg.get("label_mapping") or "data/manifests/label_mapping.json")
    split_digest = _read_split_digest(dataset_cfg)
    label_mapping = (
        load_label_mapping(mapping_ref, expected_num_classes=num_classes)
        if Path(mapping_ref).is_file()
        else None
    )

    eval_loader = _build_eval_loader(
        resolved,
        split=split,
        data_root=data_root,
        label_mapping=label_mapping,
    )
    builder = model_builder if model_builder is not None else resolve_model_builder(model_name)
    model = builder(num_classes=num_classes)

    eval_result = evaluate_model(
        model,
        eval_loader,
        device=str(resolved["runtime"].get("device", "auto")),
        num_classes=num_classes,
        checkpoint_path=checkpoint_path,
        trusted_checkpoint=True,
        expected_model_key=model_name if strict_provenance else None,
        expected_dataset_version=dataset_version if strict_provenance else None,
        expected_split_digest=split_digest if strict_provenance else None,
        expected_mapping_ref=mapping_ref if strict_provenance else None,
        max_batches=max_batches,
    )

    ckpt_meta = eval_result["checkpoint_metadata"] or {}
    run_id = str(ckpt_meta.get("run_id") or Path(checkpoint_path).parent.name)
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(output_root) / "metrics" / f"{run_id}_{split}"
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    metrics_raw = compute_classification_metrics(
        eval_result["targets"],
        eval_result["predictions"],
        num_classes=num_classes,
        zero_division=0.0,
        label_mapping=label_mapping,
    )
    metrics_payload = build_metrics_payload(
        metrics_raw,
        model_key=model_name,
        run_id=run_id,
        run_stage=run_stage,
        split=split,
        dataset_version=dataset_version,
        split_digest_sha256=split_digest or ckpt_meta.get("split_digest_sha256"),
        mapping_ref=mapping_ref,
        checkpoint_path=checkpoint_path,
        checkpoint_epoch=ckpt_meta.get("epoch"),
        seed=ckpt_meta.get("seed", resolved["seed"]),
        source_commit=_git_head_sha() or ckpt_meta.get("source_commit"),
        extra_metadata={
            "device": eval_result["device"],
            "checkpoint_val_loss": ckpt_meta.get("val_loss"),
            "checkpoint_val_accuracy": ckpt_meta.get("val_accuracy"),
        },
    )

    metrics_json_path = save_metrics_json(metrics_payload, target_dir / "metrics.json")
    per_class_csv_path = save_per_class_metrics_csv(
        metrics_payload["per_class"], target_dir / "per_class_metrics.csv"
    )

    cm = compute_confusion_matrix(
        eval_result["targets"], eval_result["predictions"], num_classes=num_classes
    )
    validate_confusion_matrix(cm, num_classes=num_classes, expected_total=eval_result["n_samples"])
    cm_csv_path = save_confusion_matrix_csv(
        cm, target_dir / "confusion_matrix.csv", label_mapping=label_mapping
    )
    cm_json_path = save_confusion_matrix_json(
        cm,
        target_dir / "confusion_matrix.json",
        label_mapping=label_mapping,
        model_key=model_name,
        run_id=run_id,
        split=split,
    )

    cm_png_path: Path | None = None
    if not skip_plot:
        try:
            cm_png_path = plot_confusion_matrix(
                cm,
                target_dir / "confusion_matrix.png",
                label_mapping=label_mapping,
                title=f"{model_name} ({split}) — 46-Class Confusion Matrix",
            )
        except RuntimeError:
            cm_png_path = None

    confused_pairs = extract_confused_pairs(cm, label_mapping=label_mapping)
    pairs_csv_path = save_confused_pairs_csv(confused_pairs, target_dir / "confused_pairs.csv")

    misclassified = collect_misclassified_samples(
        eval_result["targets"],
        eval_result["predictions"],
        num_classes=num_classes,
        logits=eval_result["logits"],
        sample_ids=eval_result["sample_ids"],
        image_paths=[p or "" for p in eval_result["image_paths"]],
        resolved_paths=[p or "" for p in eval_result["resolved_paths"]],
        label_mapping=label_mapping,
        sort_by_confidence=True,
    )
    errors_csv_path = save_misclassified_csv(
        misclassified, target_dir / "misclassified_samples.csv"
    )
    gallery_png_path = render_error_gallery(
        misclassified,
        target_dir / "error_gallery.png",
        data_root=data_root or dataset_cfg["directory"],
        max_samples=max_gallery_samples,
        title=f"{model_name} ({split}) — Misclassified Samples",
    )

    benchmark_path: Path | None = None
    benchmark_payload: dict[str, Any] | None = None
    if run_benchmark:
        contract = resolved["data_contract"]
        benchmark_payload = benchmark_inference_latency(
            model,
            model_key=model_name,
            run_id=run_id,
            checkpoint_path=checkpoint_path,
            device=str(resolved["runtime"].get("device", "auto")),
            batch_size=int(resolved["training"]["batch_size"]),
            input_size=(int(contract["image_size"][0]), int(contract["image_size"][1])),
            in_channels=int(contract["input_channels"]),
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        benchmark_path = save_benchmark_json(benchmark_payload, target_dir / "benchmark.json")

    return {
        "model_key": model_name,
        "run_id": run_id,
        "split": split,
        "n_samples": eval_result["n_samples"],
        "metrics": metrics_payload["metrics"],
        "n_errors": len(misclassified),
        "top_confused_pairs": confused_pairs[:10],
        "output_dir": str(target_dir),
        "artifacts": {
            "metrics_json": str(metrics_json_path),
            "per_class_metrics_csv": str(per_class_csv_path),
            "confusion_matrix_csv": str(cm_csv_path),
            "confusion_matrix_json": str(cm_json_path),
            "confusion_matrix_png": str(cm_png_path) if cm_png_path else None,
            "confused_pairs_csv": str(pairs_csv_path),
            "misclassified_samples_csv": str(errors_csv_path),
            "error_gallery_png": str(gallery_png_path),
            "benchmark_json": str(benchmark_path) if benchmark_path else None,
        },
        "benchmark": benchmark_payload,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct argument parser for the shared evaluation CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen Hiragana checkpoint on validation or test split (EVAL-01..04)."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to frozen best.pt checkpoint")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--model-config", default=None, help="Path to configs/models/<model>.yaml")
    parser.add_argument("--model", default=None, help="Optional model key override")
    parser.add_argument("--data-root", default=None, help="Override dataset.directory")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--run-stage", choices=("baseline", "final", "experiment"), default="final")
    parser.add_argument("--output-dir", default=None, help="Explicit directory for eval outputs")
    parser.add_argument("--output-root", default="artifacts", help="Fallback root for metrics/")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None, help="Device spec: auto, cpu, cuda, cuda:0")
    parser.add_argument(
        "--max-batches", type=int, default=None, help="Limit batches for smoke runs"
    )
    parser.add_argument("--max-gallery-samples", type=int, default=24)
    parser.add_argument(
        "--run-benchmark", action="store_true", help="Also run EVAL-04 latency benchmark"
    )
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--timed-runs", type=int, default=50)
    parser.add_argument(
        "--skip-plot", action="store_true", help="Skip matplotlib confusion matrix PNG"
    )
    parser.add_argument("--override", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute evaluation CLI and return 0 on success or 2 on validation/runtime error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cli_overrides = list(args.override)
    if args.model is not None:
        cli_overrides.append(f"model.name={args.model}")
        cli_overrides.append(f"model.variant={args.model}")
        cli_overrides.append("model.weights=null")
    if args.batch_size is not None:
        cli_overrides.append(f"training.batch_size={args.batch_size}")
    if args.device is not None:
        cli_overrides.append(f"runtime.device={args.device}")

    try:
        summary = run_evaluation(
            checkpoint_path=args.checkpoint,
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            model_config_path=args.model_config,
            cli_overrides=cli_overrides,
            split=args.split,
            run_stage=args.run_stage,
            data_root=args.data_root,
            output_dir=args.output_dir,
            output_root=args.output_root,
            max_batches=args.max_batches,
            max_gallery_samples=args.max_gallery_samples,
            run_benchmark=args.run_benchmark,
            warmup_runs=args.warmup_runs,
            timed_runs=args.timed_runs,
            skip_plot=args.skip_plot,
        )
    except (FileNotFoundError, ValueError, RuntimeError, NotImplementedError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

    printable = {k: v for k, v in summary.items() if k != "benchmark"}
    if summary.get("benchmark") is not None:
        printable["benchmark_summary"] = {
            "total_parameters": summary["benchmark"]["parameters"]["total_parameters"],
            "weights_only_mb": summary["benchmark"]["artifact_sizes"]["weights_only_mb"],
            "checkpoint_file_mb": summary["benchmark"]["artifact_sizes"]["checkpoint_file_mb"],
            "median_ms": summary["benchmark"]["latency"]["median_ms"],
            "device": summary["benchmark"]["device"].get("cuda_device_name")
            or summary["benchmark"]["device"].get("device"),
        }
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
