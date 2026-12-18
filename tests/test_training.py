"""Unit and integration tests for shared training pipeline (TRAIN-01, TRAIN-02, TRAIN-04, TRAIN-06)."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeSplitDataset:
    def __init__(self, split: str, size: int = 8) -> None:
        self.split = split
        self._size = size

    def __len__(self) -> int:
        return self._size


class _FakeSplitLoader:
    def __init__(self, split: str, batches: list[tuple[object, object]]) -> None:
        self.dataset = _FakeSplitDataset(split)
        self._batches = batches

    def __iter__(self):
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def test_compose_config_merges_without_mutating_inputs(tmp_path: Path) -> None:
    """Config loader merges base/dataset/model/overrides into a new validated dict."""
    from src.utils.config import compose_config, load_yaml_config, save_resolved_config

    base = load_yaml_config("configs/base.yaml")
    base_snapshot = copy.deepcopy(base)
    overrides = {"training": {"epochs": 3, "learning_rate": 0.0005}}
    overrides_snapshot = copy.deepcopy(overrides)

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides=overrides,
    )

    assert base == base_snapshot
    assert overrides == overrides_snapshot
    assert resolved["training"]["epochs"] == 3
    assert resolved["training"]["learning_rate"] == 0.0005
    assert resolved["training"]["batch_size"] == 32
    assert resolved["model"]["name"] == "mobilenetv3_small"
    assert resolved["model"]["weights"] is None
    assert resolved["dataset"]["version"] == "etl7-hiragana46-clean-v1"

    out_path = tmp_path / "resolved_config.yaml"
    save_resolved_config(resolved, out_path)
    reloaded = yaml.safe_load(out_path.read_text(encoding="utf-8"))
    assert reloaded == resolved


@pytest.mark.parametrize(
    ("patch", "expected_fragment"),
    [
        ({"unknown_top_level": 1}, "unknown_top_level"),
        ({"model": {"name": "unknown_net", "variant": "x", "weights": None}}, "model.name"),
        (
            {
                "model": {
                    "name": "mobilenetv3_small",
                    "variant": "mobilenet_v3_small",
                    "weights": "imagenet",
                }
            },
            "weights",
        ),
        ({"training": {"learning_rate": 0.0}}, "learning_rate"),
        ({"training": {"epochs": 0}}, "epochs"),
        ({"training": {"batch_size": -1}}, "batch_size"),
        ({"training": {"optimizer": {"name": "rmsprop", "weight_decay": 0.0}}}, "optimizer"),
        ({"training": {"loss": "mse"}}, "loss"),
        ({"training": {"label_smoothing": -0.01}}, "label_smoothing"),
        ({"training": {"label_smoothing": 1.0}}, "label_smoothing"),
        ({"training": {"label_smoothing": True}}, "label_smoothing"),
        ({"runtime": {"device": "tpu"}}, "device"),
        ({"runtime": {"num_workers": -1}}, "num_workers"),
        ({"runtime": {"deterministic": "yes"}}, "deterministic"),
        ({"data_contract": {"num_classes": 0}}, "num_classes"),
        ({"data_contract": {"image_size": [64]}}, "image_size"),
        ({"data_contract": {"input_channels": 2}}, "input_channels"),
        ({"data_contract": {"tensor_layout": "NHWC"}}, "tensor_layout"),
        ({"data_contract": {"label_dtype": "float32"}}, "label_dtype"),
        ({"training": {"scheduler": {"name": "exponential"}}}, "scheduler"),
        ({"training": {"early_stopping": {"mode": "median"}}}, "mode"),
        ({"training": {"early_stopping": {"patience": 0}}}, "patience"),
        ({"checkpoint": {"every_n_epochs": 0}}, "every_n_epochs"),
        ({"checkpoint": {"mode": "invalid"}}, "checkpoint.mode"),
        ({"dataset": {"augmentation": {"horizontal_flip": True}}}, "horizontal_flip"),
        ({"dataset": {"augmentation": {"vertical_flip": True}}}, "vertical_flip"),
        ({"dataset": {"augmentation": {"scope": "all"}}}, "scope"),
        ({"seed": -5}, "seed"),
    ],
)
def test_compose_config_rejects_invalid_values(patch: dict, expected_fragment: str) -> None:
    """Invalid model names, pretrained weights, hyperparameters, or unknown keys fail early."""
    from src.utils.config import compose_config

    with pytest.raises(ValueError) as exc_info:
        compose_config(
            base_config_path="configs/base.yaml",
            dataset_config_path="configs/dataset.yaml",
            model_config_path="configs/models/mobilenetv3_small.yaml",
            overrides=patch,
        )
    assert expected_fragment.lower() in str(exc_info.value).lower()


def test_apply_override_supports_dotted_paths_without_mutation() -> None:
    """Dot-path overrides parse typed YAML scalars cleanly without mutating source config."""
    from src.utils.config import apply_cli_overrides, load_yaml_config

    base = load_yaml_config("configs/base.yaml")
    before = copy.deepcopy(base)
    updated = apply_cli_overrides(
        base,
        ["training.epochs=4", "training.learning_rate=0.002", "runtime.num_workers=2"],
    )
    assert base == before
    assert updated["training"]["epochs"] == 4
    assert updated["training"]["learning_rate"] == 0.002
    assert updated["runtime"]["num_workers"] == 2


def test_set_seed_and_device_validation() -> None:
    """Seed utility validates bounds and sets reproducible Python RNG; device spec validates."""
    import random

    from src.utils.device import validate_device_spec
    from src.utils.seed import set_seed

    meta1 = set_seed(42, deterministic=True)
    seq1 = [random.randint(0, 1000) for _ in range(5)]
    meta2 = set_seed(42, deterministic=True)
    seq2 = [random.randint(0, 1000) for _ in range(5)]

    assert seq1 == seq2
    assert meta1["seed"] == 42
    assert meta2["deterministic"] is True
    assert "limitations" in meta1

    with pytest.raises(ValueError):
        set_seed(-1)
    with pytest.raises(ValueError):
        set_seed(True)  # type: ignore[arg-type]

    assert validate_device_spec("auto") == "auto"
    assert validate_device_spec("cpu") == "cpu"
    assert validate_device_spec("cuda:0") == "cuda:0"
    with pytest.raises(ValueError):
        validate_device_spec("cuda:-1")
    with pytest.raises(ValueError):
        validate_device_spec("mps")


def test_early_stopping_min_max_patience_and_state_dict() -> None:
    """EarlyStopping respects min_delta, patience, mode='min'/'max', and finite checks."""
    from src.training.early_stopping import EarlyStopping, EarlyStoppingConfig

    es = EarlyStopping(
        EarlyStoppingConfig(
            enabled=True, monitor="val_loss", mode="min", patience=2, min_delta=0.05
        )
    )
    d1 = es.step(1.0, epoch=1)
    assert d1.improved is True
    assert d1.should_stop is False

    # Improvement smaller than min_delta does not reset patience
    d2 = es.step(0.97, epoch=2)
    assert d2.improved is False
    assert d2.should_stop is False
    assert d2.bad_epochs == 1

    d3 = es.step(0.99, epoch=3)
    assert d3.improved is False
    assert d3.should_stop is True
    assert es.stop_reason == "early_stop"

    # State round-trip
    saved_state = es.state_dict()
    es_restored = EarlyStopping(
        EarlyStoppingConfig(
            enabled=True, monitor="val_loss", mode="min", patience=2, min_delta=0.05
        )
    )
    es_restored.load_state_dict(saved_state)
    assert es_restored.best_value == pytest.approx(1.0)
    assert es_restored.best_epoch == 1
    assert es_restored.num_bad_epochs == 2

    # Mode max
    es_acc = EarlyStopping(
        EarlyStoppingConfig(
            enabled=True, monitor="val_accuracy", mode="max", patience=1, min_delta=0.01
        )
    )
    assert es_acc.step(0.50, epoch=1).improved is True
    assert es_acc.step(0.55, epoch=2).improved is True
    assert es_acc.step(0.55, epoch=3).should_stop is True

    with pytest.raises(ValueError):
        es.step(math.nan, epoch=4)


def test_history_csv_writer_and_run_logger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """HistoryCSVWriter writes schema rows and RunLogger records run metadata without duplicates."""
    from src.utils.logger import (
        HISTORY_COLUMNS,
        HistoryCSVWriter,
        RunLogger,
        generate_run_id,
    )

    run_id_1 = generate_run_id(
        "mobilenetv3_small", "etl7-v1", variant="baseline", seed=42, existing_roots=[tmp_path]
    )
    (tmp_path / run_id_1).mkdir(parents=True)
    run_id_2 = generate_run_id(
        "mobilenetv3_small", "etl7-v1", variant="baseline", seed=42, existing_roots=[tmp_path]
    )
    assert run_id_2 == f"{run_id_1}-r02"

    history_path = tmp_path / "history.csv"
    writer = HistoryCSVWriter(history_path)
    writer.append_epoch(
        epoch=1,
        train_loss=1.5,
        train_accuracy=0.2,
        val_loss=1.3,
        val_accuracy=0.3,
        learning_rate=0.001,
        epoch_seconds=0.5,
    )
    writer.append_epoch(
        epoch=2,
        train_loss=1.1,
        train_accuracy=0.4,
        val_loss=1.0,
        val_accuracy=0.5,
        learning_rate=0.001,
        epoch_seconds=0.4,
    )

    with history_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0].keys()) == HISTORY_COLUMNS
    assert [int(r["epoch"]) for r in rows] == [1, 2]

    writer.validate_existing_history(expected_last_epoch=2)
    with pytest.raises(ValueError):
        writer.validate_existing_history(expected_last_epoch=3)

    logger = RunLogger(run_id="test_run", log_dir=tmp_path / "logs")
    logger.info("hello-live-colab-log")
    captured = capsys.readouterr()
    assert "hello-live-colab-log" in captured.out
    assert "hello-live-colab-log" in logger.log_file.read_text(encoding="utf-8")
    meta_path = logger.write_metadata(
        {"run_id": "test_run", "status": "completed", "stop_reason": "max_epochs"}
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["stop_reason"] == "max_epochs"
    logger.close()


def test_train_cli_help_and_error_exit(tmp_path: Path) -> None:
    """scripts/train.py exposes --help and exits non-zero on invalid arguments/configs."""
    help_proc = subprocess.run(
        [sys.executable, "-m", "scripts.train", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--model" in help_proc.stdout

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.train",
            "--model",
            "nonexistent_model",
            "--output-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0


def test_optimizer_scheduler_validation_and_model_resolution() -> None:
    """Optimizer/scheduler validators and model builder resolution reject invalid inputs."""
    from scripts.train import resolve_model_builder
    from src.training.optimizer import validate_loss_config, validate_optimizer_config
    from src.training.scheduler import validate_scheduler_config

    loss_cfg = validate_loss_config("cross_entropy", label_smoothing=0.05)
    assert loss_cfg == {"name": "cross_entropy", "label_smoothing": pytest.approx(0.05)}
    with pytest.raises(ValueError, match="label_smoothing"):
        validate_loss_config("cross_entropy", label_smoothing=1.0)
    with pytest.raises(ValueError, match="label_smoothing"):
        validate_loss_config("cross_entropy", label_smoothing=-0.1)

    opt = validate_optimizer_config({"name": "adam", "weight_decay": 1e-4}, learning_rate=1e-3)
    assert opt["name"] == "adam"
    assert opt["learning_rate"] == pytest.approx(1e-3)

    with pytest.raises(ValueError, match="optimizer"):
        validate_optimizer_config({"name": "adagrad"}, learning_rate=1e-3)
    with pytest.raises(ValueError, match="learning_rate"):
        validate_optimizer_config({"name": "adam"}, learning_rate=-0.1)

    sched = validate_scheduler_config({"name": "cosine", "eta_min": 1e-6}, epochs=15)
    assert sched == {"name": "cosine", "t_max": 15, "eta_min": 1e-6}
    with pytest.raises(ValueError, match="scheduler"):
        validate_scheduler_config({"name": "invalid_sched"})

    with pytest.raises(ValueError, match="Unsupported model"):
        resolve_model_builder("unknown_arch")

    # Implemented model (resnet18) resolves its build_model function and returns an nn.Module
    resnet_builder = resolve_model_builder("resnet18")
    if HAS_TORCH:
        import torch

        model = resnet_builder(num_classes=46)
        assert isinstance(model, torch.nn.Module)
    else:
        with pytest.raises(RuntimeError, match="PyTorch"):
            resnet_builder(num_classes=46)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_trainer_epoch_and_validation_loop_with_torch() -> None:
    """train_one_epoch updates weights; validate preserves weights, uses no_grad, and weights samples."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from src.training.optimizer import build_loss, build_optimizer
    from src.training.trainer import train_one_epoch, validate
    from src.utils.device import resolve_device

    torch.manual_seed(42)
    device = resolve_device("cpu")
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 6))
    criterion = build_loss("cross_entropy")
    criterion_ls = build_loss("cross_entropy", label_smoothing=0.05)
    assert criterion_ls.label_smoothing == pytest.approx(0.05)
    optimizer = build_optimizer(model, {"name": "adam", "weight_decay": 0.0}, learning_rate=0.01)

    # 10 samples with batch_size=4 -> batches of 4, 4, 2 (tests uneven final batch weighting)
    x_train = torch.randn(10, 3, 8, 8)
    y_train = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1, 2, 3], dtype=torch.long)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=4, shuffle=False)

    x_val = torch.randn(6, 3, 8, 8)
    y_val = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=4, shuffle=False)

    before_params = [p.detach().clone() for p in model.parameters()]
    train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, device, num_classes=6
    )
    after_train_params = [p.detach().clone() for p in model.parameters()]

    assert math.isfinite(train_metrics["loss"])
    assert 0.0 <= train_metrics["accuracy"] <= 1.0
    assert train_metrics["num_samples"] == 10
    assert any(not torch.equal(a, b) for a, b in zip(before_params, after_train_params))

    val_metrics = validate(model, val_loader, criterion, device, num_classes=6)
    after_val_params = [p.detach().clone() for p in model.parameters()]
    assert model.training is False
    assert val_metrics["num_samples"] == 6
    assert math.isfinite(val_metrics["loss"])
    assert all(torch.equal(a, b) for a, b in zip(after_train_params, after_val_params))

    # Reject test loader in train_one_epoch and default validate
    bad_test_loader = _FakeSplitLoader("test", [(x_val[:2], y_val[:2])])
    with pytest.raises(ValueError, match="test"):
        train_one_epoch(model, bad_test_loader, criterion, optimizer, device, num_classes=6)
    with pytest.raises(ValueError, match="test"):
        validate(model, bad_test_loader, criterion, device, num_classes=6)

    # Reject out-of-range labels
    bad_labels_loader = DataLoader(
        TensorDataset(torch.randn(2, 3, 8, 8), torch.tensor([0, 99], dtype=torch.long)),
        batch_size=2,
    )
    with pytest.raises(ValueError, match="label"):
        train_one_epoch(model, bad_labels_loader, criterion, optimizer, device, num_classes=6)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_fit_and_smoke_cli_with_synthetic_data(tmp_path: Path) -> None:
    """End-to-end 1-epoch smoke training via run_training produces checkpoints, history, and metadata."""
    from PIL import Image, ImageDraw
    from torch import nn

    from scripts.train import run_training

    data_root = tmp_path / "clean_data"
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)

    # Create tiny synthetic dataset with 2 classes (0 and 1) and 4 train / 2 val / 2 test images
    for split_name, counts in (("train", 4), ("validation", 2), ("test", 2)):
        rows = []
        for idx in range(counts):
            label = idx % 2
            rel_path = f"cls_{label}/{split_name}_{idx}.png"
            img_path = data_root / rel_path
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("L", (64, 64), color=0)
            draw = ImageDraw.Draw(img)
            if label == 0:
                draw.rectangle([12, 26, 52, 38], fill=255)
            else:
                draw.rectangle([26, 12, 38, 52], fill=255)
            img.save(img_path)
            rows.append(
                {
                    "sample_id": f"{split_name}_{idx}",
                    "image_path": rel_path,
                    "label": str(label),
                    "writer_id": "",
                    "source_record_id": rel_path,
                }
            )
        with (manifests_dir / f"{split_name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["sample_id", "image_path", "label", "writer_id", "source_record_id"],
            )
            writer.writeheader()
            writer.writerows(rows)

    dataset_cfg_path = tmp_path / "dataset.yaml"
    dataset_cfg_path.write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "name": "synthetic",
                    "version": "synth-v1",
                    "subset": "synth",
                    "directory": str(data_root),
                    "raw_directory": str(data_root),
                    "manifests": {
                        "train": str(manifests_dir / "train.csv"),
                        "validation": str(manifests_dir / "validation.csv"),
                        "test": str(manifests_dir / "test.csv"),
                    },
                    "label_mapping": "data/manifests/label_mapping.json",
                    "release_metadata": "data/manifests/dataset_v1_release.json",
                    "split": {
                        "status": "confirmed",
                        "method": "stratified",
                        "train": 0.5,
                        "validation": 0.25,
                        "test": 0.25,
                    },
                    "preprocessing": {
                        "grayscale_to_rgb": "repeat_channels",
                        "polarity": "bright_foreground",
                        "normalization": {
                            "status": "confirmed",
                            "mean": [0.5, 0.5, 0.5],
                            "std": [0.5, 0.5, 0.5],
                        },
                    },
                    "augmentation": {
                        "scope": "train_only",
                        "enabled": False,
                        "rotation_degrees": 5,
                        "translate_fraction": [0.05, 0.05],
                        "scale_range": [0.95, 1.05],
                        "horizontal_flip": False,
                        "vertical_flip": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    output_root = tmp_path / "artifacts"
    result = run_training(
        base_config_path="configs/base.yaml",
        dataset_config_path=dataset_cfg_path,
        model_config_path="configs/models/mobilenetv3_small.yaml",
        data_root=data_root,
        output_root=output_root,
        run_id="smoke_run_01",
        overrides={"training": {"epochs": 1, "batch_size": 2}, "runtime": {"device": "cpu"}},
        model_builder=lambda num_classes: nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, num_classes)
        ),
        label_mapping=None,
    )

    assert result["status"] in {"completed", "max_epochs"}
    assert (output_root / "checkpoints" / "smoke_run_01" / "best.pt").is_file()
    assert (output_root / "checkpoints" / "smoke_run_01" / "last.pt").is_file()
    assert (output_root / "logs" / "smoke_run_01" / "history.csv").is_file()
    assert (output_root / "logs" / "smoke_run_01" / "resolved_config.yaml").is_file()
    assert (output_root / "logs" / "smoke_run_01" / "run_metadata.json").is_file()
