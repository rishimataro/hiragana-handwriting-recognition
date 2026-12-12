"""Unit and integration tests for checkpoint management and resume (TRAIN-03, TRAIN-05)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_checkpoint_paths_isolated_per_run_and_trust_checks(tmp_path: Path) -> None:
    """Two runs resolve distinct checkpoint paths; untrusted or missing loads fail clearly."""
    from src.training.checkpoint import (
        CHECKPOINT_SCHEMA_VERSION,
        checkpoint_paths,
        load_checkpoint,
        validate_checkpoint_payload,
    )

    p1 = checkpoint_paths(tmp_path, "run_a")
    p2 = checkpoint_paths(tmp_path, "run_b")
    assert p1["best"] != p2["best"]
    assert p1["last"] != p2["last"]
    assert p1["dir"] == tmp_path / "run_a"

    with pytest.raises(ValueError, match="trusted"):
        load_checkpoint(p1["best"], trusted=False)

    with pytest.raises(FileNotFoundError):
        load_checkpoint(p1["best"], trusted=True)

    valid_payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_id": "run_a",
        "model_key": "mobilenetv3_small",
        "model_config": {"name": "mobilenetv3_small", "weights": None},
        "resolved_config": {"seed": 42},
        "model_state_dict": {},
        "optimizer_state_dict": {},
        "scheduler_state_dict": None,
        "early_stopping_state": None,
        "rng_state": None,
        "epoch": 1,
        "val_loss": 0.42,
        "val_accuracy": 0.85,
        "best_metric": 0.42,
        "dataset_version": "etl7-hiragana46-clean-v1",
        "split_digest_sha256": "abc123",
        "mapping_ref": "data/manifests/label_mapping.json",
        "seed": 42,
        "source_commit": "deadbeef",
        "saved_at": "2026-12-12T00:00:00Z",
    }
    validate_checkpoint_payload(
        valid_payload,
        expected_model_key="mobilenetv3_small",
        expected_dataset_version="etl7-hiragana46-clean-v1",
        expected_seed=42,
    )

    with pytest.raises(ValueError, match="model_key"):
        validate_checkpoint_payload(valid_payload, expected_model_key="vgg16")

    with pytest.raises(ValueError, match="dataset_version"):
        validate_checkpoint_payload(valid_payload, expected_dataset_version="other-v2")

    incomplete = dict(valid_payload)
    del incomplete["model_state_dict"]
    with pytest.raises(ValueError, match="model_state_dict"):
        validate_checkpoint_payload(incomplete)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_checkpoint_save_load_roundtrip_and_best_vs_last(tmp_path: Path) -> None:
    """Save/load preserves eval logits; best checkpoint is not overwritten when val_loss worsens."""
    import torch
    from torch import nn

    from src.training.checkpoint import (
        load_checkpoint,
        restore_checkpoint_into,
        save_checkpoint,
    )

    torch.manual_seed(42)
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 46))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x_probe = torch.randn(2, 3, 8, 8)
    model.eval()
    with torch.no_grad():
        logits_epoch1 = model(x_probe).clone()

    # Epoch 1: val_loss = 0.5 -> both best and last saved
    save_checkpoint(
        checkpoint_root=tmp_path,
        run_id="run_roundtrip",
        model=model,
        optimizer=optimizer,
        scheduler=None,
        early_stopping_state={"best_value": 0.5, "best_epoch": 1, "num_bad_epochs": 0},
        epoch=1,
        val_loss=0.5,
        val_accuracy=0.8,
        best_metric=0.5,
        is_best=True,
        model_key="mobilenetv3_small",
        model_config={"name": "mobilenetv3_small", "weights": None},
        resolved_config={"seed": 42},
        dataset_version="etl7-hiragana46-clean-v1",
        split_digest_sha256="digest1",
        mapping_ref="data/manifests/label_mapping.json",
        seed=42,
    )

    # Mutate weights for epoch 2 where val_loss worsens (0.9 > 0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
        logits_epoch2 = model(x_probe).clone()

    save_checkpoint(
        checkpoint_root=tmp_path,
        run_id="run_roundtrip",
        model=model,
        optimizer=optimizer,
        scheduler=None,
        early_stopping_state={"best_value": 0.5, "best_epoch": 1, "num_bad_epochs": 1},
        epoch=2,
        val_loss=0.9,
        val_accuracy=0.6,
        best_metric=0.5,
        is_best=False,
        model_key="mobilenetv3_small",
        model_config={"name": "mobilenetv3_small", "weights": None},
        resolved_config={"seed": 42},
        dataset_version="etl7-hiragana46-clean-v1",
        split_digest_sha256="digest1",
        mapping_ref="data/manifests/label_mapping.json",
        seed=42,
    )

    best_ckpt = load_checkpoint(
        tmp_path / "run_roundtrip" / "best.pt",
        map_location="cpu",
        trusted=True,
        expected_model_key="mobilenetv3_small",
        expected_dataset_version="etl7-hiragana46-clean-v1",
    )
    last_ckpt = load_checkpoint(
        tmp_path / "run_roundtrip" / "last.pt",
        map_location="cpu",
        trusted=True,
        expected_model_key="mobilenetv3_small",
        expected_dataset_version="etl7-hiragana46-clean-v1",
    )

    assert best_ckpt["epoch"] == 1
    assert best_ckpt["val_loss"] == pytest.approx(0.5)
    assert last_ckpt["epoch"] == 2
    assert last_ckpt["val_loss"] == pytest.approx(0.9)

    reloaded_model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 46))
    reloaded_opt = torch.optim.Adam(reloaded_model.parameters(), lr=1e-3)
    restore_checkpoint_into(best_ckpt, model=reloaded_model, optimizer=reloaded_opt)
    reloaded_model.eval()
    with torch.no_grad():
        assert torch.allclose(reloaded_model(x_probe), logits_epoch1, atol=1e-6)

    restore_checkpoint_into(last_ckpt, model=reloaded_model, optimizer=reloaded_opt)
    reloaded_model.eval()
    with torch.no_grad():
        assert torch.allclose(reloaded_model(x_probe), logits_epoch2, atol=1e-6)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resume_training_matches_uninterrupted_run_without_duplicate_history(
    tmp_path: Path,
) -> None:
    """Resuming from last.pt after epoch 1 continues cleanly at epoch 2 with no duplicate history rows."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from src.training.trainer import fit
    from src.utils.config import compose_config
    from src.utils.seed import set_seed

    torch.manual_seed(42)
    x_tr = torch.randn(8, 3, 8, 8)
    y_tr = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    x_va = torch.randn(4, 3, 8, 8)
    y_va = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    def make_loaders():
        return (
            DataLoader(TensorDataset(x_tr, y_tr), batch_size=4, shuffle=False),
            DataLoader(TensorDataset(x_va, y_va), batch_size=4, shuffle=False),
        )

    def make_model():
        set_seed(42, deterministic=True)
        return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 4))

    cfg_full = compose_config(
        base_config_path="configs/base.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides={
            "data_contract": {"num_classes": 4, "image_size": [8, 8]},
            "training": {"epochs": 3, "early_stopping": {"enabled": False}},
            "checkpoint": {"directory": str(tmp_path / "full_ckpt")},
            "runtime": {"device": "cpu"},
        },
    )
    tr_full, va_full = make_loaders()
    res_full = fit(
        model=make_model(),
        train_loader=tr_full,
        val_loader=va_full,
        config=cfg_full,
        run_id="full_run",
        output_root=tmp_path / "full_out",
    )

    # Interrupted after 1 epoch, then resumed to 3 epochs
    cfg_part1 = compose_config(
        base_config_path="configs/base.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides={
            "data_contract": {"num_classes": 4, "image_size": [8, 8]},
            "training": {"epochs": 1, "early_stopping": {"enabled": False}},
            "checkpoint": {"directory": str(tmp_path / "resumed_ckpt")},
            "runtime": {"device": "cpu"},
        },
    )
    tr_p1, va_p1 = make_loaders()
    fit(
        model=make_model(),
        train_loader=tr_p1,
        val_loader=va_p1,
        config=cfg_part1,
        run_id="resumed_run",
        output_root=tmp_path / "resumed_out",
    )

    cfg_part2 = compose_config(
        base_config_path="configs/base.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides={
            "data_contract": {"num_classes": 4, "image_size": [8, 8]},
            "training": {"epochs": 3, "early_stopping": {"enabled": False}},
            "checkpoint": {"directory": str(tmp_path / "resumed_ckpt")},
            "runtime": {"device": "cpu"},
        },
    )
    tr_p2, va_p2 = make_loaders()
    res_resumed = fit(
        model=make_model(),
        train_loader=tr_p2,
        val_loader=va_p2,
        config=cfg_part2,
        run_id="resumed_run",
        output_root=tmp_path / "resumed_out",
        resume_from=tmp_path / "resumed_ckpt" / "resumed_run" / "last.pt",
    )

    history_file = tmp_path / "resumed_out" / "logs" / "resumed_run" / "history.csv"
    with history_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    assert res_resumed["last_epoch"] == 3
    assert res_resumed["history"][-1]["val_loss"] == pytest.approx(
        res_full["history"][-1]["val_loss"], rel=1e-5
    )
