"""Deterministic DataLoader factory and batch inspection helpers (DATA-07).

Provides PyTorch ``DataLoader`` construction when Torch is installed and a matching
pure-Python ``DeterministicDataLoader`` fallback so contract tests and data checks
execute in lightweight environments without PyTorch. Enforces train-only shuffling,
full deterministic evaluation ordering on validation/test splits, and worker seeding.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from PIL import Image

from src.data.dataset import DatasetConfig, HiraganaManifestDataset, SplitName
from src.data.preprocessing import PreprocessingConfig
from src.data.split import SPLIT_NAMES

BackendName = Literal["auto", "python", "torch"]


def _optional_torch() -> Any | None:
    """Import PyTorch lazily when installed."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


@dataclass(frozen=True)
class DataLoaderConfig:
    """Shared DataLoader parameters with evaluation leakage safeguards."""

    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    shuffle_train: bool = True
    drop_last_train: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False


def validate_dataloader_config(config: DataLoaderConfig) -> DataLoaderConfig:
    """Validate batch size, worker count, and persistent_workers constraints."""
    if config.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {config.batch_size!r}")
    if config.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {config.num_workers!r}")
    if config.persistent_workers and config.num_workers == 0:
        raise ValueError("persistent_workers=True requires num_workers > 0")
    return config


def seed_worker_rng(worker_id: int, *, base_seed: int = 42, epoch: int = 0) -> int:
    """Derive a deterministic 32-bit worker seed and seed Python's RNG."""
    if worker_id < 0:
        raise ValueError(f"worker_id must be >= 0, got {worker_id!r}")
    worker_seed = ((base_seed + epoch * 1_000_003 + worker_id * 1009) & 0xFFFFFFFF) or 1
    random.seed(worker_seed)
    return worker_seed


def make_worker_init_fn(base_seed: int = 42, *, epoch: int = 0) -> Callable[[int], None]:
    """Create a DataLoader worker_init_fn seeding random, numpy (if present), and torch."""

    def _init_worker(worker_id: int) -> None:
        worker_seed = seed_worker_rng(worker_id, base_seed=base_seed, epoch=epoch)
        torch_mod = _optional_torch()
        if torch_mod is not None:
            torch_mod.manual_seed(worker_seed)
        try:
            np_mod = importlib.import_module("numpy")
        except ImportError:
            np_mod = None
        if np_mod is not None:
            np_mod.random.seed(worker_seed)

    return _init_worker


def _collate_items(batch: Sequence[tuple[Any, ...]]) -> tuple[Any, ...]:
    """Collate (image, label[, metadata]) items into BCHW batches for Torch or Python."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    has_meta = len(batch[0]) == 3
    first_img = batch[0][0]
    torch_mod = _optional_torch()

    if torch_mod is not None and isinstance(first_img, torch_mod.Tensor):
        images: Any = torch_mod.stack([item[0] for item in batch], dim=0)
        labels: Any = torch_mod.stack([item[1] for item in batch], dim=0)
    else:
        images = [item[0] for item in batch]
        labels = [int(item[1]) for item in batch]

    if has_meta:
        metas = [item[2] for item in batch]
        return images, labels, metas
    return images, labels


class DeterministicDataLoader:
    """Pure-Python deterministic DataLoader mirroring PyTorch's batching contract."""

    def __init__(
        self,
        dataset: HiraganaManifestDataset,
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 42,
        num_workers: int = 0,
        epoch: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers!r}")
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch!r}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.num_workers = num_workers
        self.epoch = epoch

    def set_epoch(self, epoch: int) -> None:
        """Update epoch so train shuffling advances deterministically per epoch."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch!r}")
        self.epoch = epoch
        self.dataset.set_epoch(epoch)

    def __len__(self) -> int:
        total = len(self.dataset)
        if self.drop_last:
            return total // self.batch_size
        return math.ceil(total / self.batch_size)

    def __iter__(self) -> Iterator[tuple[Any, ...]]:
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)

        limit = len(indices)
        if self.drop_last:
            limit = (limit // self.batch_size) * self.batch_size

        for start in range(0, limit, self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            items = [self.dataset[idx] for idx in batch_indices]
            yield _collate_items(items)


def build_dataloader(
    dataset: HiraganaManifestDataset,
    *,
    config: DataLoaderConfig | None = None,
    backend: BackendName = "auto",
    epoch: int = 0,
) -> Any:
    """Build a train or deterministic evaluation DataLoader for a HiraganaManifestDataset."""
    cfg = validate_dataloader_config(config or DataLoaderConfig())
    if backend not in {"auto", "python", "torch"}:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'python', or 'torch'")

    is_train = dataset.split == "train"
    shuffle = is_train and cfg.shuffle_train
    drop_last = is_train and cfg.drop_last_train

    torch_mod = _optional_torch()
    if backend == "torch" and torch_mod is None:
        raise RuntimeError("PyTorch backend requested, but torch is not installed")

    use_torch = backend == "torch" or (backend == "auto" and torch_mod is not None)
    if not use_torch:
        return DeterministicDataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=cfg.seed,
            num_workers=cfg.num_workers,
            epoch=epoch,
        )

    assert torch_mod is not None
    generator = torch_mod.Generator()
    generator.manual_seed(cfg.seed + epoch)
    return torch_mod.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers and cfg.num_workers > 0,
        worker_init_fn=make_worker_init_fn(cfg.seed, epoch=epoch),
        generator=generator if shuffle else None,
        collate_fn=_collate_items,
    )


def build_dataloaders(
    manifest_paths: Mapping[SplitName, str | Path],
    data_root: str | Path,
    *,
    label_mapping: str | Path | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    loader_config: DataLoaderConfig | None = None,
    train_image_transform: Callable[[Image.Image], Image.Image] | None = None,
    return_metadata: bool = False,
    num_classes: int = 46,
    backend: BackendName = "auto",
) -> dict[SplitName, Any]:
    """Build train, validation, and test datasets and DataLoaders with shared preprocessing."""
    missing = [split for split in SPLIT_NAMES if split not in manifest_paths]
    if missing:
        raise ValueError(f"Missing manifest paths for split(s): {missing}")

    cfg = validate_dataloader_config(loader_config or DataLoaderConfig())
    prep_cfg = preprocessing_config or PreprocessingConfig()
    as_torch: bool | None = None if backend == "auto" else (backend == "torch")

    loaders: dict[SplitName, Any] = {}
    for split in SPLIT_NAMES:
        split_name: SplitName = split  # type: ignore[assignment]
        ds_cfg = DatasetConfig(
            split=split_name,
            num_classes=num_classes,
            preprocessing=prep_cfg,
            return_metadata=return_metadata,
            as_torch=as_torch,
        )
        dataset = HiraganaManifestDataset(
            manifest_paths[split_name],
            data_root,
            split=split_name,
            config=ds_cfg,
            label_mapping=label_mapping,
            image_transform=train_image_transform if split_name == "train" else None,
        )
        loaders[split_name] = build_dataloader(dataset, config=cfg, backend=backend)
    return loaders


def build_dataloaders_from_configs(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    data_root: str | Path | None = None,
    train_image_transform: Callable[[Image.Image], Image.Image] | None = None,
    return_metadata: bool = False,
    backend: BackendName = "auto",
) -> dict[SplitName, Any]:
    """Construct split DataLoaders directly from repository YAML configuration files."""
    base_cfg = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8"))
    dataset_doc = yaml.safe_load(Path(dataset_config_path).read_text(encoding="utf-8"))

    contract = base_cfg["data_contract"]
    image_size = (int(contract["image_size"][0]), int(contract["image_size"][1]))
    input_channels = int(contract["input_channels"])
    num_classes = int(contract["num_classes"])

    ds_section = dataset_doc["dataset"]
    norm = ds_section["preprocessing"]["normalization"]
    prep_cfg = PreprocessingConfig(
        image_size=image_size,
        input_channels=input_channels,
        mean=tuple(float(v) for v in norm["mean"]),
        std=tuple(float(v) for v in norm["std"]),
    )
    loader_cfg = DataLoaderConfig(
        batch_size=int(base_cfg["training"]["batch_size"]),
        num_workers=int(base_cfg["runtime"]["num_workers"]),
        seed=int(base_cfg["seed"]),
        shuffle_train=True,
        drop_last_train=False,
    )
    resolved_root = Path(data_root) if data_root is not None else Path(ds_section["directory"])
    manifests_raw = ds_section["manifests"]
    manifest_paths: dict[SplitName, str | Path] = {
        "train": manifests_raw["train"],
        "validation": manifests_raw["validation"],
        "test": manifests_raw["test"],
    }
    return build_dataloaders(
        manifest_paths,
        resolved_root,
        label_mapping=ds_section.get("label_mapping"),
        preprocessing_config=prep_cfg,
        loader_config=loader_cfg,
        train_image_transform=train_image_transform,
        return_metadata=return_metadata,
        num_classes=num_classes,
        backend=backend,
    )


def _tensor_or_nested_stats(images: Any) -> tuple[list[int], float, float, bool]:
    """Extract batch shape, min, max, and NaN flag without requiring Torch or NumPy."""
    torch_mod = _optional_torch()
    if torch_mod is not None and isinstance(images, torch_mod.Tensor):
        return (
            list(images.shape),
            float(images.min().item()),
            float(images.max().item()),
            bool(torch_mod.isnan(images).any().item() or torch_mod.isinf(images).any().item()),
        )

    batch_size = len(images)
    channels = len(images[0])
    height = len(images[0][0])
    width = len(images[0][0][0])
    val_min = math.inf
    val_max = -math.inf
    has_nan = False
    for sample in images:
        for channel in sample:
            for row in channel:
                for value in row:
                    if not math.isfinite(value):
                        has_nan = True
                    if value < val_min:
                        val_min = value
                    if value > val_max:
                        val_max = value
    return [batch_size, channels, height, width], float(val_min), float(val_max), has_nan


def inspect_loader_batch(loader: Any) -> dict[str, Any]:
    """Pull one batch from a DataLoader and return contract verification statistics."""
    batch = next(iter(loader))
    images, labels = batch[0], batch[1]
    batch_shape, val_min, val_max, has_nan = _tensor_or_nested_stats(images)

    torch_mod = _optional_torch()
    if torch_mod is not None and isinstance(labels, torch_mod.Tensor):
        label_list = [int(v) for v in labels.tolist()]
        label_dtype = str(labels.dtype)
    else:
        label_list = [int(v) for v in labels]
        label_dtype = "int"

    if isinstance(loader, DeterministicDataLoader):
        shuffle = loader.shuffle
        drop_last = loader.drop_last
    else:
        sampler = getattr(loader, "sampler", None)
        shuffle = sampler.__class__.__name__ == "RandomSampler"
        drop_last = bool(getattr(loader, "drop_last", False))

    return {
        "dataset_size": len(loader.dataset),
        "expected_num_batches": len(loader),
        "batch_shape": batch_shape,
        "label_count": len(label_list),
        "label_dtype": label_dtype,
        "label_min": min(label_list),
        "label_max": max(label_list),
        "value_min": round(val_min, 6),
        "value_max": round(val_max, 6),
        "has_nan": has_nan,
        "shuffle": shuffle,
        "drop_last": drop_last,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Verify one batch from train, validation, and test loaders and print JSON summary."""
    parser = argparse.ArgumentParser(
        description="Build train/validation/test DataLoaders and inspect one batch per split."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument(
        "--data-root",
        default="data/processed/etl7_hiragana46_clean_v1",
        help="Root directory referenced by split manifest image_path entries",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "torch"),
        default="auto",
    )
    args = parser.parse_args(argv)

    try:
        loaders = build_dataloaders_from_configs(
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            data_root=args.data_root,
            backend=args.backend,
        )
        report = {split: inspect_loader_batch(loaders[split]) for split in SPLIT_NAMES}
    except (FileNotFoundError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
