"""Shared TorchVision library evaluation & custom-vs-library comparison CLI.

Reuses ``scripts.evaluate.run_evaluation`` identically (same frozen split, 46-class metrics,
confusion matrix, error gallery, and T4 latency benchmark) while instantiating the matching
``torchvision.models`` architecture skeleton (with ``weights_mode="none"`` so no ImageNet
download is needed to reload a saved checkpoint) and optionally emitting a side-by-side
Custom vs. TorchVision comparison table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.evaluate import run_evaluation
from src.models.library_models import (
    SUPPORTED_WEIGHTS_MODES,
    build_library_model,
    compare_custom_vs_library,
    render_custom_vs_library_markdown,
    save_custom_vs_library_report,
    validate_weights_mode,
)
from src.utils.config import compose_config


def run_library_evaluation(
    *,
    checkpoint_path: str | Path,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    model_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_overrides: Sequence[str] = (),
    weights_mode: str = "none",
    split: str = "test",
    run_stage: str = "experiment",
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    output_root: str | Path = "artifacts/torchvision",
    compare_with_dir: str | Path | None = None,
    max_batches: int | None = None,
    max_gallery_samples: int = 24,
    run_benchmark: bool = False,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    skip_plot: bool = False,
    strict_provenance: bool = True,
) -> dict[str, Any]:
    """Evaluate a trained TorchVision checkpoint and optionally compare with custom model metrics."""
    mode = validate_weights_mode(weights_mode)
    preview_cfg = compose_config(
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        overrides=overrides,
        cli_overrides=cli_overrides,
        require_model=True,
    )
    model_name = str(preview_cfg["model"]["name"])
    num_classes = int(preview_cfg["data_contract"]["num_classes"])

    # Always construct the architecture skeleton with weights_mode="none" (offline, fast);
    # actual trained weights are restored strictly from checkpoint_path.
    def _skeleton_builder(num_classes: int = num_classes) -> Any:
        return build_library_model(model_name, num_classes=num_classes, weights_mode="none")

    summary = run_evaluation(
        checkpoint_path=checkpoint_path,
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        overrides=overrides,
        cli_overrides=cli_overrides,
        split=split,
        run_stage=run_stage,
        data_root=data_root,
        output_dir=output_dir,
        output_root=output_root,
        max_batches=max_batches,
        max_gallery_samples=max_gallery_samples,
        run_benchmark=run_benchmark,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        skip_plot=skip_plot,
        model_builder=_skeleton_builder,
        strict_provenance=strict_provenance,
    )
    summary["backend"] = "torchvision"
    summary["weights_mode"] = mode

    if compare_with_dir is not None:
        custom_dir = Path(compare_with_dir)
        custom_metrics = custom_dir / "metrics.json"
        custom_bench = custom_dir / "benchmark.json"
        lib_out = Path(summary["output_dir"])
        lib_metrics = lib_out / "metrics.json"
        lib_bench = lib_out / "benchmark.json"

        comparison = compare_custom_vs_library(
            custom_metrics,
            lib_metrics,
            custom_benchmark_path=custom_bench if custom_bench.is_file() else None,
            library_benchmark_path=lib_bench if lib_bench.is_file() else None,
            library_weights_mode=mode,
        )
        saved = save_custom_vs_library_report(comparison, lib_out)
        summary["comparison"] = comparison
        summary["comparison_markdown"] = render_custom_vs_library_markdown(comparison)
        summary["artifacts"]["custom_vs_library_json"] = str(saved["json"])
        summary["artifacts"]["custom_vs_library_md"] = str(saved["markdown"])

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct argument parser for TorchVision evaluation & custom comparison CLI."""
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen TorchVision checkpoint and compare against custom implementation."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to frozen TorchVision best.pt")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--model-config", default=None, help="Path to configs/models/<model>.yaml")
    parser.add_argument("--model", default=None, help="Optional model name override")
    parser.add_argument(
        "--weights-mode",
        choices=SUPPORTED_WEIGHTS_MODES,
        default="none",
        help="Record whether checkpoint was trained with 'none' (scratch) or 'pretrained' weights",
    )
    parser.add_argument("--data-root", default=None, help="Override dataset.directory")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument(
        "--run-stage", choices=("baseline", "final", "experiment"), default="experiment"
    )
    parser.add_argument("--output-dir", default=None, help="Explicit output directory")
    parser.add_argument("--output-root", default="artifacts/torchvision")
    parser.add_argument(
        "--compare-with",
        default=None,
        help="Optional directory of the custom model's evaluation outputs (containing metrics.json) for side-by-side comparison",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-gallery-samples", type=int, default=24)
    parser.add_argument("--run-benchmark", action="store_true")
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--timed-runs", type=int, default=50)
    parser.add_argument("--skip-plot", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run TorchVision evaluation CLI and return 0 on success or 2 on error."""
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
        summary = run_library_evaluation(
            checkpoint_path=args.checkpoint,
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            model_config_path=args.model_config,
            cli_overrides=cli_overrides,
            weights_mode=args.weights_mode,
            split=args.split,
            run_stage=args.run_stage,
            data_root=args.data_root,
            output_dir=args.output_dir,
            output_root=args.output_root,
            compare_with_dir=args.compare_with,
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

    printable = {
        k: v
        for k, v in summary.items()
        if k not in {"benchmark", "comparison", "comparison_markdown"}
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    if summary.get("comparison_markdown"):
        print("\n" + summary["comparison_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
