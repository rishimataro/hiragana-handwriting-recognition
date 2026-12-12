"""Shared training CLI entry point (TRAIN-06).

Composes configuration, builds train/validation DataLoaders (never touching the test split),
instantiates the requested scratch model, and delegates to ``src.training.trainer.fit``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.augmentation import apply_augmentation, augmentation_config_from_dict
from src.data.dataloader import DataLoaderConfig, build_dataloader
from src.data.dataset import DatasetConfig, HiraganaManifestDataset
from src.data.preprocessing import PreprocessingConfig
from src.training.trainer import fit
from src.utils.config import compose_config
from src.utils.logger import generate_run_id

_MODEL_MODULE_MAP = {
    "resnet18": "src.models.resnet18.model",
    "vgg16": "src.models.vgg16.model",
    "densenet121": "src.models.densenet121.model",
    "mobilenetv3_small": "src.models.mobilenetv3.model",
    "mobilenetv3": "src.models.mobilenetv3.model",
}


def _git_head_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except OSError:
        return None
    return None


def resolve_model_builder(model_name: str) -> Callable[..., Any]:
    """Resolve model build_model callable via registry (when available) or model module."""
    normalized = str(model_name).strip().lower()
    if normalized not in _MODEL_MODULE_MAP:
        raise ValueError(
            f"Unsupported model {model_name!r}; expected one of {sorted(_MODEL_MODULE_MAP)}"
        )

    try:
        registry_mod = importlib.import_module("src.models.registry")
    except ImportError:
        registry_mod = None

    if registry_mod is not None:
        for attr in ("get_model_builder", "resolve_model_builder"):
            fn = getattr(registry_mod, attr, None)
            if callable(fn):
                return fn(normalized)

    module = importlib.import_module(_MODEL_MODULE_MAP[normalized])
    builder = getattr(module, "build_model", None)
    if not callable(builder):
        raise RuntimeError(f"Model module {_MODEL_MODULE_MAP[normalized]} has no build_model()")
    return builder


def _read_split_digest(dataset_cfg: Mapping[str, Any]) -> str | None:
    meta_path_raw = dataset_cfg.get("release_metadata")
    if not meta_path_raw:
        return None
    meta_path = Path(str(meta_path_raw))
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        digest = payload.get("split_digest_sha256")
        return str(digest) if digest else None
    except (OSError, ValueError):
        return None


def _build_train_val_loaders(
    resolved_cfg: Mapping[str, Any],
    *,
    data_root: str | Path | None = None,
    label_mapping: str | Path | None = None,
    cache_preprocessed: bool = True,
) -> tuple[Any, Any]:
    dataset_cfg = resolved_cfg.get("dataset")
    if not isinstance(dataset_cfg, Mapping):
        raise ValueError("Resolved configuration must contain a 'dataset' section")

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

    seed = int(resolved_cfg["seed"])
    aug_cfg = augmentation_config_from_dict({"dataset": dataset_cfg}, seed=seed)
    train_transform = (
        (lambda img: apply_augmentation(img, aug_cfg, split="train")) if aug_cfg.enabled else None
    )

    resolved_root = Path(data_root) if data_root is not None else Path(dataset_cfg["directory"])
    manifests = dataset_cfg["manifests"]
    loader_cfg = DataLoaderConfig(
        batch_size=int(resolved_cfg["training"]["batch_size"]),
        num_workers=int(resolved_cfg["runtime"]["num_workers"]),
        seed=seed,
        shuffle_train=True,
        drop_last_train=False,
        pin_memory=bool(resolved_cfg["runtime"].get("pin_memory", False)),
        persistent_workers=bool(resolved_cfg["runtime"].get("persistent_workers", False)),
    )

    # Strictly load ONLY train and validation splits; never open test.csv during training.
    train_ds = HiraganaManifestDataset(
        manifests["train"],
        resolved_root,
        split="train",
        config=DatasetConfig(
            split="train",
            num_classes=num_classes,
            preprocessing=prep_cfg,
            as_torch=True,
            cache_preprocessed=cache_preprocessed,
        ),
        label_mapping=label_mapping,
        image_transform=train_transform,
    )
    val_ds = HiraganaManifestDataset(
        manifests["validation"],
        resolved_root,
        split="validation",
        config=DatasetConfig(
            split="validation",
            num_classes=num_classes,
            preprocessing=prep_cfg,
            as_torch=True,
            cache_preprocessed=cache_preprocessed,
        ),
        label_mapping=label_mapping,
        image_transform=None,
    )
    train_loader = build_dataloader(train_ds, config=loader_cfg, backend="torch", epoch=0)
    val_loader = build_dataloader(val_ds, config=loader_cfg, backend="torch", epoch=0)
    return train_loader, val_loader


def run_training(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    model_config_path: str | Path | None = None,
    experiment_config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cli_overrides: Sequence[str] = (),
    data_root: str | Path | None = None,
    output_root: str | Path = "artifacts",
    run_id: str | None = None,
    variant: str = "baseline",
    resume_from: str | Path | None = None,
    max_batches: int | None = None,
    cache_preprocessed: bool = True,
    model_builder: Callable[..., Any] | None = None,
    label_mapping: str | Path | None = "__default__",
) -> dict[str, Any]:
    """Compose config, construct DataLoaders and model, and execute shared training loop."""
    out_root = Path(output_root)
    merged_overrides: dict[str, Any] = dict(overrides) if overrides else {}
    ckpt_override = dict(merged_overrides.get("checkpoint", {}))
    ckpt_override.setdefault("directory", str(out_root / "checkpoints"))
    merged_overrides["checkpoint"] = ckpt_override

    resolved = compose_config(
        base_config_path=base_config_path,
        dataset_config_path=dataset_config_path,
        model_config_path=model_config_path,
        experiment_config_path=experiment_config_path,
        overrides=merged_overrides,
        cli_overrides=cli_overrides,
        require_model=True,
    )

    model_name = str(resolved["model"]["name"])
    dataset_version = str(resolved["dataset"]["version"])
    seed = int(resolved["seed"])
    effective_run_id = run_id or generate_run_id(
        model_name,
        dataset_version,
        variant=variant,
        seed=seed,
        existing_roots=[out_root / "checkpoints", out_root / "logs"],
    )

    resolved_mapping = (
        resolved["dataset"].get("label_mapping")
        if label_mapping == "__default__"
        else label_mapping
    )
    train_loader, val_loader = _build_train_val_loaders(
        resolved,
        data_root=data_root,
        label_mapping=resolved_mapping,
        cache_preprocessed=cache_preprocessed,
    )
    builder = model_builder if model_builder is not None else resolve_model_builder(model_name)
    model = builder(num_classes=int(resolved["data_contract"]["num_classes"]))

    return fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=resolved,
        run_id=effective_run_id,
        output_root=out_root,
        resume_from=resume_from,
        max_batches=max_batches,
        source_commit=_git_head_sha(),
        split_digest_sha256=_read_split_digest(resolved["dataset"]),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct argument parser for shared training CLI."""
    parser = argparse.ArgumentParser(
        description="Shared Hiragana from-scratch training CLI (train/validation only)."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--model-config", default=None)
    parser.add_argument("--experiment-config", default=None)
    parser.add_argument(
        "--model", default=None, help="Model name override (e.g. mobilenetv3_small)"
    )
    parser.add_argument("--data-root", default=None, help="Override dataset.directory")
    parser.add_argument("--output-root", default="artifacts", help="Root for checkpoints and logs")
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier")
    parser.add_argument("--variant", default="baseline", help="Experiment variant label for run_id")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="Device spec: auto, cpu, cuda, cuda:0")
    parser.add_argument("--resume", default=None, help="Path to last.pt checkpoint to resume from")
    parser.add_argument(
        "--max-batches", type=int, default=None, help="Limit batches per epoch for smoke tests"
    )
    parser.add_argument(
        "--no-cache-preprocessed",
        action="store_true",
        help="Disable in-memory caching of preprocessed 64x64 RGB images across epochs",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted YAML override, e.g. training.early_stopping.enabled=false",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run training CLI and return 0 on success or non-zero exit code on validation/runtime error."""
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
        summary = run_training(
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            model_config_path=args.model_config,
            experiment_config_path=args.experiment_config,
            cli_overrides=cli_overrides,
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
