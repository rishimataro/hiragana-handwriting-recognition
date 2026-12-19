"""Shared TorchVision library training CLI for all four Hiragana architectures.

Reuses ``scripts.train.run_training`` (identical dataset V1 manifests, preprocessing,
train-only augmentation, seed=42, and checkpoint schema; never touches test.csv) while
swapping only the model builder to ``src.models.library_models.build_library_model``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.train import run_training
from src.models.library_models import (
    SUPPORTED_WEIGHTS_MODES,
    build_library_model,
    get_library_model_spec,
    make_library_variant,
    validate_weights_mode,
)
from src.utils.config import compose_config


def run_library_training(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    model_config_path: str | Path | None = None,
    experiment_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_overrides: Sequence[str] = (),
    weights_mode: str = "none",
    data_root: str | Path | None = None,
    output_root: str | Path = "artifacts/torchvision",
    run_id: str | None = None,
    variant: str = "exp04",
    resume_from: str | Path | None = None,
    max_batches: int | None = None,
    cache_preprocessed: bool = True,
    label_mapping: str | Path | None = "__default__",
) -> dict[str, Any]:
    """Compose shared config and train a TorchVision counterpart via the shared trainer."""
    mode = validate_weights_mode(weights_mode)
    preview_cfg = compose_config(
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        experiment_config_path=experiment_config_path,
        overrides=overrides,
        cli_overrides=cli_overrides,
        require_model=True,
    )
    model_name = str(preview_cfg["model"]["name"])
    num_classes = int(preview_cfg["data_contract"]["num_classes"])
    lib_spec = get_library_model_spec(model_name, num_classes=num_classes, weights_mode=mode)
    tagged_variant = make_library_variant(variant, weights_mode=mode)

    def _builder(num_classes: int = num_classes) -> Any:
        return build_library_model(model_name, num_classes=num_classes, weights_mode=mode)

    summary = run_training(
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        experiment_config_path=experiment_config_path,
        overrides=overrides,
        cli_overrides=cli_overrides,
        data_root=data_root,
        output_root=output_root,
        run_id=run_id,
        variant=tagged_variant,
        resume_from=resume_from,
        max_batches=max_batches,
        cache_preprocessed=cache_preprocessed,
        model_builder=_builder,
        label_mapping=label_mapping,
    )
    summary["library_spec"] = lib_spec
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct argument parser for the TorchVision library comparison training CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Train a TorchVision library counterpart (resnet18/vgg16/densenet121/mobilenetv3_small) "
            "using the shared Hiragana training pipeline for custom-vs-library comparison."
        )
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--model-config", default=None, help="Path to configs/models/<model>.yaml")
    parser.add_argument(
        "--experiment-config",
        default=None,
        help="Path to experiments/configs/<exp>.yaml (e.g. densenet121_exp04_adamw_cosine.yaml)",
    )
    parser.add_argument("--model", default=None, help="Optional model name override")
    parser.add_argument(
        "--weights-mode",
        choices=SUPPORTED_WEIGHTS_MODES,
        default="none",
        help="'none' (default: train from scratch, contract-compliant) or 'pretrained' (ImageNet transfer learning)",
    )
    parser.add_argument("--data-root", default=None, help="Override dataset.directory")
    parser.add_argument(
        "--output-root",
        default="artifacts/torchvision",
        help="Separate output root for TorchVision checkpoints and logs",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier")
    parser.add_argument(
        "--variant",
        default="exp04",
        help="Base experiment label (auto-prefixed with tv-scratch- or tv-pretrained-)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="Device spec: auto, cpu, cuda, cuda:0")
    parser.add_argument("--resume", default=None, help="Path to last.pt checkpoint to resume from")
    parser.add_argument(
        "--max-batches", type=int, default=None, help="Limit batches for smoke runs"
    )
    parser.add_argument("--no-cache-preprocessed", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run TorchVision training CLI and return 0 on success or 2 on error."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cli_overrides = list(args.override)
    if args.model is not None:
        cli_overrides.append(f"model.name={args.model}")
        cli_overrides.append(f"model.variant={args.model}")
        cli_overrides.append("model.weights=null")
    if args.epochs is not None:
        cli_overrides.append(f"training.epochs={args.epochs}")
    if args.batch_size is not None:
        cli_overrides.append(f"training.batch_size={args.batch_size}")
    if args.lr is not None:
        cli_overrides.append(f"training.learning_rate={args.lr}")
    if args.seed is not None:
        cli_overrides.append(f"seed={args.seed}")
    if args.device is not None:
        cli_overrides.append(f"runtime.device={args.device}")

    try:
        summary = run_library_training(
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            model_config_path=args.model_config,
            experiment_config_path=args.experiment_config,
            cli_overrides=cli_overrides,
            weights_mode=args.weights_mode,
            data_root=args.data_root,
            output_root=args.output_root,
            run_id=args.run_id,
            variant=args.variant,
            resume_from=args.resume,
            max_batches=args.max_batches,
            cache_preprocessed=not args.no_cache_preprocessed,
        )
    except (FileNotFoundError, ValueError, RuntimeError, NotImplementedError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

    printable = {
        "backend": "torchvision",
        "weights_mode": summary["library_spec"]["weights_mode"],
        "torchvision_fn": summary["library_spec"]["torchvision_fn"],
        "run_id": summary["run_id"],
        "status": summary["status"],
        "stop_reason": summary["stop_reason"],
        "last_epoch": summary["last_epoch"],
        "best_epoch": summary["best_epoch"],
        "best_metric": summary["best_metric"],
        "checkpoint_dir": str(summary["checkpoint_dir"]),
        "log_dir": str(summary["log_dir"]),
    }
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
