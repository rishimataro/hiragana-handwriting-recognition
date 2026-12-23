"""Unit and contract tests for ResNet-18 architecture (RES-01)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None


def test_resnet18_config_composes() -> None:
    """Model YAML composes cleanly with base/dataset configs and scratch constraints."""
    from src.utils.config import compose_config

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        require_model=True,
    )
    assert resolved["model"]["name"] == "resnet18"
    assert resolved["model"]["variant"] == "resnet18"
    assert resolved["model"]["weights"] is None
    assert resolved["data_contract"]["num_classes"] == 46
    assert resolved["data_contract"]["image_size"] == [64, 64]
    assert resolved["data_contract"]["input_channels"] == 3

    exp02 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp02_lr0003.yaml",
        require_model=True,
    )
    assert exp02["seed"] == 42
    assert exp02["training"]["epochs"] == 30
    assert exp02["training"]["learning_rate"] == pytest.approx(0.0003)
    assert exp02["training"]["optimizer"]["name"] == "adam"
    assert exp02["dataset"]["augmentation"]["enabled"] is False

    exp03 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp03_aug.yaml",
        require_model=True,
    )
    assert exp03["seed"] == 42
    assert exp03["training"]["epochs"] == 30
    assert exp03["dataset"]["augmentation"]["enabled"] is True


def test_resnet18_architecture_spec_and_validation() -> None:
    """Pure-Python stage spec matches ResNet-18 [2, 2, 2, 2] and validates inputs."""
    from src.models.resnet18.model import (
        build_model,
        count_parameters,
        get_architecture_spec,
        profile_smoke_step,
    )

    spec = get_architecture_spec(num_classes=46, in_channels=3, input_size=(64, 64))
    assert spec["name"] == "resnet18"
    assert spec["variant"] == "resnet18"
    assert spec["weights"] is None
    assert spec["has_softmax"] is False
    assert spec["block_counts"] == [2, 2, 2, 2]
    assert [s["out_channels"] for s in spec["stages"]] == [64, 128, 256, 512]
    assert spec["spatial_schedule_64x64"] == [
        (64, 64),
        (32, 32),
        (16, 16),
        (16, 16),
        (8, 8),
        (4, 4),
        (2, 2),
    ]
    assert spec["classifier_in_features"] == 512

    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=0)
    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=-5)
    with pytest.raises(ValueError, match="num_classes"):
        build_model(num_classes=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="in_channels"):
        build_model(num_classes=46, in_channels=0)
    with pytest.raises(ValueError, match="in_channels"):
        build_model(num_classes=46, in_channels=-1)
    with pytest.raises(ValueError, match="Unsupported"):
        build_model(num_classes=46, unknown_arg=123)
    with pytest.raises(ValueError, match="input_size"):
        get_architecture_spec(input_size=(16, 16))
    with pytest.raises(ValueError, match="batch_size"):
        profile_smoke_step(None, batch_size=0)
    with pytest.raises(ValueError, match="steps"):
        profile_smoke_step(None, steps=0)

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            build_model(num_classes=46)
        with pytest.raises(RuntimeError, match="PyTorch"):
            count_parameters(object())


def test_resnet18_source_has_no_pretrained_or_softmax() -> None:
    """Source files must not reference torchvision, pretrained weights, or Softmax."""
    root = Path("src/models/resnet18")
    for name in ("blocks.py", "model.py", "__init__.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "torchvision" not in text
        assert "load_state_dict_from_url" not in text
        assert "Softmax" not in text
        assert "softmax(" not in text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_resnet18_batch_sizes_and_gradients(batch_size: int) -> None:
    """Forward and backward with CrossEntropyLoss work across batch sizes without NaNs."""
    import torch
    from torch import nn

    from src.models.resnet18 import build_model

    torch.manual_seed(42)
    model = build_model(num_classes=46)
    x = torch.randn(batch_size, 3, 64, 64)
    y = torch.randint(0, 46, (batch_size,), dtype=torch.long)

    if batch_size == 1:
        model.eval()
        with torch.no_grad():
            logits = model(x)
        assert logits.shape == (1, 46)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()
        return

    model.train()
    logits = model(x)
    assert logits.shape == (batch_size, 46)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert not torch.allclose(logits.sum(dim=1), torch.ones(batch_size), atol=1e-3)

    loss = nn.CrossEntropyLoss()(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resnet18_blocks_scratch_init_and_input_validation() -> None:
    """Verify BasicBlock shapes, scratch randomness, parameter counts, and input checks."""
    import torch

    from src.models.resnet18 import BasicBlock, build_model, count_parameters, profile_smoke_step

    identity_block = BasicBlock(in_channels=64, out_channels=64, stride=1)
    x_id = torch.randn(2, 64, 16, 16, requires_grad=True)
    out_id = identity_block(x_id)
    assert out_id.shape == (2, 64, 16, 16)
    assert torch.isfinite(out_id).all()
    out_id.sum().backward()
    assert x_id.grad is not None and torch.isfinite(x_id.grad).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in identity_block.parameters()
    )

    proj_block = BasicBlock(in_channels=64, out_channels=128, stride=2)
    x_proj = torch.randn(2, 64, 16, 16, requires_grad=True)
    out_proj = proj_block(x_proj)
    assert out_proj.shape == (2, 128, 8, 8)
    assert torch.isfinite(out_proj).all()
    out_proj.sum().backward()
    assert x_proj.grad is not None and torch.isfinite(x_proj.grad).all()
    assert proj_block.downsample is not None
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in proj_block.downsample.parameters()
    )
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in proj_block.parameters()
    )

    torch.manual_seed(42)
    model_a = build_model(num_classes=46)
    torch.manual_seed(99)
    model_b = build_model(num_classes=46)
    assert any(not torch.equal(a, b) for a, b in zip(model_a.parameters(), model_b.parameters()))

    counts = count_parameters(model_a)
    assert counts["total_parameters"] == 11_200_110
    assert counts["trainable_parameters"] == 11_200_110
    assert counts["non_trainable_parameters"] == 0
    assert isinstance(model_a, torch.nn.Module)
    assert all(p.requires_grad for p in model_a.parameters())

    with pytest.raises(ValueError, match="4D"):
        model_a(torch.randn(3, 64, 64))
    with pytest.raises(ValueError, match="channels"):
        model_a(torch.randn(2, 1, 64, 64))
    with pytest.raises(ValueError, match="spatial dimensions"):
        model_a(torch.randn(2, 3, 16, 16))

    profile = profile_smoke_step(model_a, batch_size=2, device="cpu", steps=1)
    assert profile["device"] == "cpu"
    assert profile["batch_size"] == 2
    assert profile["steps"] == 1
    assert profile["total_parameters"] == 11_200_110
    assert profile["trainable_parameters"] == 11_200_110
    assert profile["total_seconds"] > 0.0
    assert profile["mean_step_seconds"] > 0.0
    assert profile["peak_cuda_memory_mb"] is None


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resnet18_stage_shapes_and_structure() -> None:
    """Verify standard stem, [2, 2, 2, 2] stages, and exact 64x64 intermediate tensor shapes."""
    import torch

    from src.models.resnet18 import BasicBlock, build_model

    model = build_model(num_classes=46)
    model.eval()
    assert model.conv1.kernel_size == (7, 7)
    assert model.conv1.stride == (2, 2)
    assert isinstance(model.maxpool, torch.nn.MaxPool2d)
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        assert len(layer) == 2
        assert all(isinstance(block, BasicBlock) for block in layer)
    assert model.fc.in_features == 512
    assert model.fc.out_features == 46

    observed: dict[str, tuple[int, ...]] = {}
    hooks = []
    for name in ("conv1", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"):
        mod = getattr(model, name)
        hooks.append(
            mod.register_forward_hook(
                lambda _m, _inp, out, key=name: observed.__setitem__(key, tuple(out.shape))
            )
        )
    try:
        with torch.no_grad():
            logits = model(torch.randn(2, 3, 64, 64))
    finally:
        for h in hooks:
            h.remove()

    assert observed == {
        "conv1": (2, 64, 32, 32),
        "maxpool": (2, 64, 16, 16),
        "layer1": (2, 64, 16, 16),
        "layer2": (2, 128, 8, 8),
        "layer3": (2, 256, 4, 4),
        "layer4": (2, 512, 2, 2),
        "avgpool": (2, 512, 1, 1),
        "fc": (2, 46),
    }
    assert logits.shape == (2, 46)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resnet18_reproducibility_optimizer_step_and_roundtrip(tmp_path: Path) -> None:
    """Verify seeded init reproducibility, optimizer step updates, and state_dict round-trip."""
    import torch
    from torch import nn

    from src.models.resnet18 import build_model

    # Same seed produces identical state_dict
    torch.manual_seed(42)
    m1 = build_model(num_classes=46)
    torch.manual_seed(42)
    m2 = build_model(num_classes=46)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])

    # Optimizer step updates weights and keeps parameters finite
    m1.train()
    opt = torch.optim.Adam(m1.parameters(), lr=1e-3)
    before_fc = m1.fc.weight.detach().clone()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 15, 30, 45], dtype=torch.long)
    loss = nn.CrossEntropyLoss()(m1(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    assert not torch.equal(before_fc, m1.fc.weight.detach())
    assert all(torch.isfinite(p).all() for p in m1.parameters())

    # Save/load state_dict round-trip in eval mode
    m1.eval()
    eval_x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected_out = m1(eval_x)
    ckpt_file = tmp_path / "resnet18_roundtrip.pt"
    torch.save(m1.state_dict(), ckpt_file)

    reloaded = build_model(num_classes=46)
    loaded_state = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    incompatible = reloaded.load_state_dict(loaded_state, strict=True)
    assert incompatible.missing_keys == []
    assert incompatible.unexpected_keys == []
    reloaded.eval()
    with torch.no_grad():
        actual_out = reloaded(eval_x)
    torch.testing.assert_close(actual_out, expected_out)


def test_resnet18_exp03_config_finalized() -> None:
    """Verify EXP-03 augmentation config is finalized with lr=0.0003 selected from EXP-02."""
    import yaml

    exp03_path = Path("experiments/configs/resnet18_exp03_aug.yaml")
    raw = exp03_path.read_text(encoding="utf-8")
    assert "PENDING_EXP02_SELECTION" not in raw
    cfg = yaml.safe_load(raw)
    assert cfg["experiment"]["name"] == "exp03_aug"
    assert cfg["experiment"]["variant"] == "lr-0p0003-aug"
    assert cfg["training"]["epochs"] == 30
    assert cfg["training"]["learning_rate"] == pytest.approx(0.0003)
    assert cfg["dataset"]["augmentation"]["enabled"] is True


def test_resnet18_run_guard_and_final_eval_guards(tmp_path: Path) -> None:
    """Verify duplicate-run guards and RES-06 preflight/read-results validation on synthetic fixtures."""
    import json

    import yaml

    from notebooks.resnet18_final import (
        DATASET_VERSION,
        FROZEN_BEST_EPOCH,
        N_TEST_SAMPLES,
        NUM_CLASSES,
        RUN_ID,
        SPLIT_DIGEST,
        file_sha256,
        find_matching_resnet18_run,
        read_final_results,
        reserve_final_run,
        verify_frozen_checkpoint,
    )

    logs_root = tmp_path / "logs"
    ckpts_root = tmp_path / "checkpoints"
    state, info = find_matching_resnet18_run(
        logs_root, expected_lr=0.0003, expected_aug=True, checkpoints_root=ckpts_root
    )
    assert state == "not_found" and info is None

    # Checkpoint-only directory without metadata must halt as incomplete
    orphan_ckpt = ckpts_root / "resnet18_orphan_run"
    orphan_ckpt.mkdir(parents=True)
    state, info = find_matching_resnet18_run(
        logs_root, expected_lr=0.0003, expected_aug=True, checkpoints_root=ckpts_root
    )
    assert state == "incomplete" and info is not None
    assert "resnet18_orphan_run" in info["incomplete_runs"]
    orphan_ckpt.rmdir()

    # Completed run match
    run1 = logs_root / RUN_ID
    run1.mkdir(parents=True)
    (run1 / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "completed"}), encoding="utf-8"
    )
    (run1 / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "training": {"learning_rate": 0.0003, "epochs": 30},
                "dataset": {"augmentation": {"enabled": True}},
            }
        ),
        encoding="utf-8",
    )
    state, info = find_matching_resnet18_run(
        logs_root, expected_lr=0.0003, expected_aug=True, checkpoints_root=ckpts_root
    )
    assert state == "completed" and info is not None and info["run_id"] == RUN_ID

    # Duplicate matching runs must raise
    run2 = logs_root / f"{RUN_ID}_dup"
    run2.mkdir(parents=True)
    (run2 / "run_metadata.json").write_text((run1 / "run_metadata.json").read_text(), encoding="utf-8")
    (run2 / "resolved_config.yaml").write_text((run1 / "resolved_config.yaml").read_text(), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Multiple matching"):
        find_matching_resnet18_run(
            logs_root, expected_lr=0.0003, expected_aug=True, checkpoints_root=ckpts_root
        )

    # Reserve final output directory once and verify checkpoint SHA256
    fake_ckpt = tmp_path / "best.pt"
    fake_ckpt.write_bytes(b"synthetic-checkpoint-bytes")
    out_dir = tmp_path / "resnet18_final_test"
    frozen_plan = {
        "run_id": RUN_ID,
        "checkpoint_path": str(fake_ckpt),
        "checkpoint_sha256": file_sha256(fake_ckpt),
        "checkpoint_epoch": FROZEN_BEST_EPOCH,
        "dataset_version": DATASET_VERSION,
        "split_digest_sha256": SPLIT_DIGEST,
        "seed": 42,
    }
    reserve_final_run(out_dir, frozen_plan)
    verify_frozen_checkpoint(out_dir, fake_ckpt)
    with pytest.raises(FileExistsError, match="Refusing another test evaluation"):
        reserve_final_run(out_dir, frozen_plan)

    fake_ckpt.write_bytes(b"tampered-checkpoint-bytes")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        verify_frozen_checkpoint(out_dir, fake_ckpt)

    # Read and validate synthetic final results
    matrix = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    per_class = N_TEST_SAMPLES // NUM_CLASSES
    remainder = N_TEST_SAMPLES % NUM_CLASSES
    for idx in range(NUM_CLASSES):
        matrix[idx][idx] = per_class + (1 if idx < remainder else 0)
    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "unit": "ratio_0_1",
                "model_key": "resnet18",
                "run_id": RUN_ID,
                "checkpoint_path": str(fake_ckpt),
                "split": "test",
                "run_stage": "final",
                "dataset_version": DATASET_VERSION,
                "split_digest_sha256": SPLIT_DIGEST,
                "seed": 42,
                "checkpoint_epoch": FROZEN_BEST_EPOCH,
                "num_classes": NUM_CLASSES,
                "n_samples": N_TEST_SAMPLES,
                "n_correct": N_TEST_SAMPLES,
                "n_errors": 0,
                "metrics": {
                    "accuracy": 1.0,
                    "macro_precision": 1.0,
                    "macro_recall": 1.0,
                    "macro_f1": 1.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "model_key": "resnet18",
                "run_id": RUN_ID,
                "split": "test",
                "num_classes": NUM_CLASSES,
                "n_samples": N_TEST_SAMPLES,
                "matrix": matrix,
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "benchmark.json").write_text(
        json.dumps(
            {
                "model_key": "resnet18",
                "run_id": RUN_ID,
                "device": {"gpu_name": "Tesla T4"},
                "protocol": {
                    "batch_size": 32,
                    "input_shape": [32, 3, 64, 64],
                    "dtype": "float32",
                    "warmup_runs": 10,
                    "timed_runs": 50,
                },
            }
        ),
        encoding="utf-8",
    )
    parsed = read_final_results(out_dir)
    assert parsed["metrics"]["n_samples"] == N_TEST_SAMPLES
    assert parsed["benchmark"]["device"]["gpu_name"] == "Tesla T4"


def test_resnet18_handoff_idempotency_and_notebook_run_all_guards(tmp_path: Path) -> None:
    """Verify idempotent RES-07 handoff bundle, figure reuse, and locked notebook Run-All flags."""
    import json

    from notebooks.resnet18_final import (
        export_resnet18_handoff,
        render_hiragana_figures_from_saved,
    )

    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"frozen-weights")
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    for fname, content in (
        ("history.csv", "epoch,val_loss\n18,0.019498\n"),
        ("resolved_config.yaml", "seed: 42\n"),
        ("run_metadata.json", '{"status": "completed"}\n'),
    ):
        (logs_dir / fname).write_text(content, encoding="utf-8")
    mapping_file = tmp_path / "label_mapping.json"
    mapping_file.write_text('{"num_classes": 46}\n', encoding="utf-8")
    final_dir = tmp_path / "resnet18_final_test"
    final_dir.mkdir()
    for fname in ("frozen_run.json", "metrics.json", "benchmark.json"):
        (final_dir / fname).write_text("{}\n", encoding="utf-8")

    bundle_path = final_dir / "handoff_bundle.json"
    status1, bundle1 = export_resnet18_handoff(
        bundle_path,
        checkpoint_path=ckpt,
        logs_dir=logs_dir,
        final_output_dir=final_dir,
        mapping_path=mapping_file,
        reload_check_summary={"output_shape": [1, 46], "logits_finite": True},
        source_commit="80b2498",
    )
    assert status1 == "created"
    assert set(bundle1["artifacts"]) == {
        "checkpoint",
        "history",
        "resolved_config",
        "run_metadata",
        "mapping",
        "frozen_run",
        "metrics",
        "benchmark",
    }

    status2, bundle2 = export_resnet18_handoff(
        bundle_path,
        checkpoint_path=ckpt,
        logs_dir=logs_dir,
        final_output_dir=final_dir,
        mapping_path=mapping_file,
        reload_check_summary={"output_shape": [1, 46], "logits_finite": True},
        source_commit="80b2498",
    )
    assert status2 == "reused"
    assert bundle2 == bundle1

    ckpt.write_bytes(b"corrupted-weights")
    with pytest.raises(ValueError, match="Handoff checksum mismatch"):
        export_resnet18_handoff(
            bundle_path,
            checkpoint_path=ckpt,
            logs_dir=logs_dir,
            final_output_dir=final_dir,
            mapping_path=mapping_file,
            reload_check_summary={"output_shape": [1, 46], "logits_finite": True},
        )

    # Pre-existing presentation figures must be reused without overwriting
    cm_fig = final_dir / "confusion_matrix_hiragana.png"
    gal_fig = final_dir / "error_gallery_hiragana.png"
    cm_fig.write_bytes(b"cm-png")
    gal_fig.write_bytes(b"gal-png")
    reused = render_hiragana_figures_from_saved(
        final_dir, data_root=tmp_path, label_mapping_path=mapping_file
    )
    assert reused == {"confusion_matrix": cm_fig, "error_gallery": gal_fig}
    assert cm_fig.read_bytes() == b"cm-png"

    # Notebook Run-All safety: all RUN_* / REFRESH_* flags must default to False
    nb = json.loads(Path("notebooks/models/03_resnet18.ipynb").read_text(encoding="utf-8"))
    sources = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    for cell_id, flag in (
        ("res-verify-env-source", "RUN_PERSISTENCE_PROBE = False"),
        ("res02-profile", "RUN_GPU_PROFILING = False"),
        ("res-exp00-train", "RUN_EXP00 = False"),
        ("res-exp01-baseline", "RUN_EXP01 = False"),
        ("res-exp02-lr0003", "RUN_EXP02 = False"),
        ("res-exp03-aug", "RUN_EXP03 = False"),
        ("res-exp04-train", "RUN_EXP04 = False"),
        ("res-exp04b-train", "RUN_EXP04B = False"),
        ("res-exp04b-eval-run-once", "RUN_EXP04B_FINAL_TEST_ONCE = False"),
        ("res-exp04b-eval-hiragana-figures", "REFRESH_EXP04B_FIGURES = False"),
    ):
        assert flag in sources[cell_id], f"Missing Run-All guard {flag!r} in {cell_id}"
    assert "20261217-1844" not in Path("notebooks/models/03_resnet18.ipynb").read_text(encoding="utf-8")
    assert "20261217-1842" in sources["res-exp02-lr0003"]
    for cid in (
        "res-exp00-train",
        "res-exp01-baseline",
        "res-exp02-lr0003",
        "res-exp03-aug",
        "res-exp04-train",
        "res-exp04b-train",
    ):
        assert "    !python -u -m scripts.train \\" in sources[cid], f"Missing direct !python CLI in {cid}"


def test_resnet18_should_run_train_guard(tmp_path: Path) -> None:
    """Verify should_run_resnet18_train blocks duplicates and allows only clean new runs."""
    import json

    import yaml

    from notebooks.resnet18_final import should_run_resnet18_train

    paths = {"clean_dir": tmp_path / "clean", "model_artifacts": tmp_path / "artifacts"}
    logs_root = paths["model_artifacts"] / "logs"

    # Locked mode returns False
    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-02",
            run_flag=False,
            expected_lr=0.0003,
            expected_aug=False,
        )
        is False
    )

    # Active mode with no prior run returns True
    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-02",
            run_flag=True,
            expected_lr=0.0003,
            expected_aug=False,
        )
        is True
    )

    # Completed run blocks second launch even when run_flag=True
    run_dir = logs_root / "resnet18_etl7-hiragana46-clean-v1_lr-0p0003_s42_20261217-1842"
    run_dir.mkdir(parents=True)
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "completed"}), encoding="utf-8"
    )
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "training": {"learning_rate": 0.0003, "epochs": 30},
                "dataset": {"augmentation": {"enabled": False}},
            }
        ),
        encoding="utf-8",
    )
    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-02",
            run_flag=True,
            expected_lr=0.0003,
            expected_aug=False,
        )
        is False
    )


def test_resnet18_torchvision_notebook_guards_and_config() -> None:
    """Verify 03b_resnet18_torchvision.ipynb matches EXP-03 fair comparison and Run-All guards."""
    import json

    nb_path = Path("notebooks/models/03b_resnet18_torchvision.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in nb["cells"]]
    assert len(cell_ids) == 14
    assert cell_ids == [
        "overview",
        "tv-config",
        "tv-env-setup",
        "tv-parity-header",
        "tv-parity-check",
        "tv-train-scratch-header",
        "tv-train-scratch",
        "tv-val-summary-header",
        "tv-val-summary",
        "tv-test-eval-header",
        "tv-test-eval",
        "tv-read-results-header",
        "tv-read-results",
        "tv-verified-summary",
    ]
    sources = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}

    assert 'MODEL_NAME = "resnet18"' in sources["tv-config"]
    assert 'MODEL_CONFIG = "configs/models/resnet18.yaml"' in sources["tv-config"]
    assert 'EXPERIMENT_CONFIG = "experiments/configs/resnet18_exp04b_adamw_cosine_lr0003.yaml"' in sources["tv-config"]
    assert 'CUSTOM_FINAL_METRICS_DIR = "resnet18_exp04b_final_test"' in sources["tv-config"]
    assert 'VARIANT_LABEL = "exp04b"' in sources["tv-config"]

    assert "RUN_TV_EXP04B = False" in sources["tv-train-scratch"]
    assert "    !python -u -m scripts.train_library \\" in sources["tv-train-scratch"]
    assert "--weights-mode none" in sources["tv-train-scratch"]
    assert "RUN_TV_EXP04B_EVAL_ONCE = False" in sources["tv-test-eval"]
    assert "resnet18_*tv-scratch-exp04b*" in sources["tv-test-eval"]
    assert "scripts.evaluate_library" in sources["tv-test-eval"]

    full_text = "\n".join(sources.values())
    assert "--weights-mode pretrained" not in full_text


def test_resnet18_exp04_config_composes() -> None:
    """EXP-04 config composes cleanly with AdamW, CosineAnnealingLR, patience=8, and aug=True."""
    from src.utils.config import compose_config

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp04_adamw_cosine.yaml",
        require_model=True,
    )
    assert resolved["seed"] == 42
    assert resolved["model"]["name"] == "resnet18"
    assert resolved["model"]["weights"] is None
    assert resolved["experiment"]["name"] == "exp04_adamw_cosine"
    assert resolved["experiment"]["variant"] == "adamw-cosine"
    assert resolved["training"]["batch_size"] == 32
    assert resolved["training"]["epochs"] == 30
    assert resolved["training"]["learning_rate"] == pytest.approx(0.001)
    assert resolved["training"]["optimizer"]["name"] == "adamw"
    assert resolved["training"]["optimizer"]["weight_decay"] == pytest.approx(0.0005)
    assert resolved["training"]["scheduler"]["name"] == "cosine"
    assert resolved["training"]["scheduler"]["t_max"] == 30
    assert resolved["training"]["scheduler"]["eta_min"] == pytest.approx(0.00001)
    assert resolved["training"]["early_stopping"]["patience"] == 8
    assert resolved["training"]["early_stopping"]["monitor"] == "val_loss"
    assert resolved["training"]["early_stopping"]["mode"] == "min"
    assert resolved["dataset"]["augmentation"]["enabled"] is True


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resnet18_exp04_optimizer_and_cosine_scheduler_step() -> None:
    """EXP-04 builds AdamW + CosineAnnealingLR and decays learning rate across epochs."""
    import torch

    from src.models.resnet18.model import build_model, count_parameters
    from src.training.optimizer import build_optimizer
    from src.training.scheduler import build_scheduler
    from src.utils.config import compose_config

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp04_adamw_cosine.yaml",
        require_model=True,
    )
    model = build_model(num_classes=46, in_channels=3)
    assert count_parameters(model)["total_parameters"] == 11_200_110

    optimizer = build_optimizer(
        model,
        resolved["training"]["optimizer"],
        learning_rate=resolved["training"]["learning_rate"],
    )
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0005)

    scheduler = build_scheduler(
        optimizer,
        resolved["training"]["scheduler"],
        epochs=resolved["training"]["epochs"],
    )
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert scheduler.T_max == 30
    assert scheduler.eta_min == pytest.approx(0.00001)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(30):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert lrs[0] == pytest.approx(0.001)
    assert lrs[15] < lrs[0]
    assert lrs[30] == pytest.approx(0.00001)


def test_resnet18_exp04_notebook_guard_and_preserved_cells(tmp_path: Path) -> None:
    """03_resnet18.ipynb preserves all original cell IDs, orders EXP-04 cleanly, and guards duplicates."""
    import json

    import yaml

    from notebooks.resnet18_final import should_run_resnet18_train

    nb_path = Path("notebooks/models/03_resnet18.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in nb["cells"]]

    expected_all_ids = [
        "overview",
        "res-env-setup",
        "res-verify-env-source",
        "res02-header",
        "res02-pytest",
        "res02-profile",
        "res-exp00-header",
        "res-exp00-train",
        "res-exp01-header",
        "res-exp01-baseline",
        "res-exp02-exp03-header",
        "res-exp02-lr0003",
        "res-exp03-aug",
        "res-exp04-header",
        "res-exp04-train",
        "res-exp04b-train",
        "res-summary-header",
        "res-all-runs-summary",
        "res06-header",
        "res-exp04b-eval-preflight",
        "res-exp04b-eval-run-once",
        "res-exp04b-eval-read-results",
        "res-exp04b-eval-hiragana-figures",
        "res-exp04b-eval-compare",
        "res07-header",
        "res-exp04b-export-reload",
        "res-final-verified-summary",
        "res-runtime-recovery",
    ]
    assert cell_ids == expected_all_ids

    sources = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert 'TARGET_COMMIT = "origin/feature/resnet18-exp04-adamw-cosine"' in sources["res-env-setup"]
    assert "RUN_EXP04 = False" in sources["res-exp04-train"]
    assert "!python -u -m scripts.train" in sources["res-exp04-train"]
    assert "resnet18_exp04_adamw_cosine.yaml" in sources["res-exp04-train"]
    assert "exp04_validation" in sources["res-exp04-train"]
    assert "summarize_resnet18_validation_runs" in sources["res-all-runs-summary"]
    assert "scripts.evaluate" not in sources["res-exp04-train"]

    exp04_root = tmp_path / "artifacts" / "exp04_validation"
    paths = {"clean_dir": tmp_path / "clean", "model_artifacts": tmp_path / "artifacts"}

    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-04",
            run_flag=False,
            expected_lr=0.001,
            expected_aug=True,
            expected_optimizer="adamw",
            expected_scheduler="cosine",
            expected_weight_decay=0.0005,
            expected_variant="adamw-cosine",
            output_root=exp04_root,
        )
        is False
    )
    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-04",
            run_flag=True,
            expected_lr=0.001,
            expected_aug=True,
            expected_optimizer="adamw",
            expected_scheduler="cosine",
            expected_weight_decay=0.0005,
            expected_variant="adamw-cosine",
            output_root=exp04_root,
        )
        is True
    )

    run_dir = exp04_root / "logs" / "resnet18_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-1600"
    run_dir.mkdir(parents=True)
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "completed", "variant": "adamw-cosine"}),
        encoding="utf-8",
    )
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "experiment": {"variant": "adamw-cosine"},
                "training": {
                    "learning_rate": 0.001,
                    "epochs": 30,
                    "optimizer": {"name": "adamw", "weight_decay": 0.0005},
                    "scheduler": {"name": "cosine", "t_max": 30, "eta_min": 0.00001},
                },
                "dataset": {"augmentation": {"enabled": True}},
            }
        ),
        encoding="utf-8",
    )
    assert (
        should_run_resnet18_train(
            paths,
            label="EXP-04",
            run_flag=True,
            expected_lr=0.001,
            expected_aug=True,
            expected_optimizer="adamw",
            expected_scheduler="cosine",
            expected_weight_decay=0.0005,
            expected_variant="adamw-cosine",
            output_root=exp04_root,
        )
        is False
    )


def test_resnet18_exp04b_config_only_changes_learning_rate() -> None:
    """EXP-04b config differs from EXP-04 only by learning_rate (0.001 -> 0.0003) and metadata."""
    from src.utils.config import compose_config

    exp04 = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp04_adamw_cosine.yaml",
        require_model=True,
    )
    exp04b = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp04b_adamw_cosine_lr0003.yaml",
        require_model=True,
    )

    assert exp04b["seed"] == 42
    assert exp04b["dataset"]["name"] == "ETL Character Database"
    assert exp04b["dataset"]["version"] == "etl7-hiragana46-clean-v1"
    assert exp04b["model"] == exp04["model"]
    assert exp04b["experiment"]["name"] == "exp04b_adamw_cosine_lr0003"
    assert exp04b["experiment"]["variant"] == "adamw-cosine-lr0p0003"
    assert exp04b["training"]["learning_rate"] == pytest.approx(0.0003)
    assert exp04b["training"]["optimizer"] == exp04["training"]["optimizer"]
    assert exp04b["training"]["scheduler"] == exp04["training"]["scheduler"]
    assert exp04b["training"]["early_stopping"] == exp04["training"]["early_stopping"]
    assert exp04b["training"]["epochs"] == exp04["training"]["epochs"]
    assert exp04b["training"]["batch_size"] == exp04["training"]["batch_size"]
    assert exp04b["training"]["loss"] == exp04["training"]["loss"]
    assert exp04b["dataset"]["augmentation"] == exp04["dataset"]["augmentation"]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_resnet18_exp04b_optimizer_and_cosine_scheduler_step() -> None:
    """EXP-04b builds AdamW (lr=0.0003, wd=0.0005) + CosineAnnealingLR and decays LR."""
    import torch

    from src.models.resnet18.model import build_model
    from src.training.optimizer import build_optimizer
    from src.training.scheduler import build_scheduler
    from src.utils.config import compose_config

    resolved = compose_config(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/resnet18.yaml",
        experiment_config_path="experiments/configs/resnet18_exp04b_adamw_cosine_lr0003.yaml",
        require_model=True,
    )
    model = build_model(num_classes=46, in_channels=3)
    optimizer = build_optimizer(
        model,
        resolved["training"]["optimizer"],
        learning_rate=resolved["training"]["learning_rate"],
    )
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0003)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0005)

    scheduler = build_scheduler(
        optimizer,
        resolved["training"]["scheduler"],
        epochs=resolved["training"]["epochs"],
    )
    assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
    assert scheduler.T_max == 30
    assert scheduler.eta_min == pytest.approx(0.00001)

    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(30):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])

    assert lrs[0] == pytest.approx(0.0003)
    assert lrs[15] < lrs[0]
    assert lrs[30] == pytest.approx(0.00001)


def test_resnet18_exp04b_notebook_guard_and_preserved_cells(tmp_path: Path) -> None:
    """03_resnet18.ipynb preserves EXP-00..EXP-04 cells, adds EXP-04b safely, and guards duplicates."""
    import json

    import yaml

    from notebooks.resnet18_final import should_run_resnet18_train

    nb_path = Path("notebooks/models/03_resnet18.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in nb["cells"]]

    assert len(cell_ids) == 28
    for cid in ("res-exp04-header", "res-exp04-train", "res-exp04b-train", "res-all-runs-summary"):
        assert cid in cell_ids

    sources = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert "RUN_EXP04B = False" in sources["res-exp04b-train"]
    assert "!python -u -m scripts.train" in sources["res-exp04b-train"]
    assert "resnet18_exp04b_adamw_cosine_lr0003.yaml" in sources["res-exp04b-train"]
    assert "additional_roots" in sources["res-exp04b-train"]
    assert "verify_t4_and_config" in sources["res-exp04b-train"]
    assert "scripts.evaluate" not in sources["res-exp04b-train"]

    exp04b_root = tmp_path / "artifacts" / "exp04b_validation"
    paths = {"clean_dir": tmp_path / "clean", "model_artifacts": tmp_path / "artifacts"}
    guard_kwargs = dict(
        expected_lr=0.0003,
        expected_aug=True,
        expected_epochs=30,
        expected_seed=42,
        expected_optimizer="adamw",
        expected_scheduler="cosine",
        expected_weight_decay=0.0005,
        expected_variant="adamw-cosine-lr0p0003",
        expected_t_max=30,
        expected_eta_min=0.00001,
        expected_batch_size=32,
        expected_patience=8,
        output_root=exp04b_root,
    )

    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=False, **guard_kwargs) is False
    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_kwargs) is True

    run_dir = exp04b_root / "logs" / "resnet18_etl7-hiragana46-clean-v1_adamw-cosine-lr0p0003_s42_20261222-1700"
    run_dir.mkdir(parents=True)
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "interrupted", "variant": "adamw-cosine-lr0p0003"}),
        encoding="utf-8",
    )
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "experiment": {"variant": "adamw-cosine-lr0p0003"},
                "training": {
                    "batch_size": 32,
                    "learning_rate": 0.0003,
                    "epochs": 30,
                    "optimizer": {"name": "adamw", "weight_decay": 0.0005},
                    "scheduler": {"name": "cosine", "t_max": 30, "eta_min": 0.00001},
                    "early_stopping": {"patience": 8},
                },
                "dataset": {"augmentation": {"enabled": True}},
            }
        ),
        encoding="utf-8",
    )
    # Interrupted run must block launching a fresh duplicate run
    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_kwargs) is False

    # Completed run must also block launching a duplicate run
    (run_dir / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "completed", "variant": "adamw-cosine-lr0p0003"}),
        encoding="utf-8",
    )
    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_kwargs) is False


def test_resnet18_exp04b_eval_notebook_and_guards(tmp_path: Path) -> None:
    """Verify EXP-04b supplementary evaluation cells, isolated output dir, and duplicate guard."""
    import json

    from notebooks.resnet18_final import (
        EXP04B_BEST_EPOCH,
        EXP04B_RUN_ID,
        FROZEN_BEST_EPOCH,
        RUN_ID,
        build_eval_comparison_summary,
        check_final_eval_dir,
        read_final_results,
    )

    nb_path = Path("notebooks/models/03_resnet18.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_ids = [c.get("id") for c in nb["cells"]]

    assert len(cell_ids) == 28
    assert "res-exp04b-eval-hiragana-figures" in cell_ids
    assert "res-exp04b-export-reload" in cell_ids
    sources = {c.get("id"): "".join(c.get("source", [])) for c in nb["cells"]}
    assert "resnet18_exp04b_final_test" in sources["res-exp04b-eval-preflight"]
    assert "RUN_EXP04B_FINAL_TEST_ONCE = False" in sources["res-exp04b-eval-run-once"]
    assert "scripts.evaluate" in sources["res-exp04b-eval-run-once"]
    assert "--run-benchmark" in sources["res-exp04b-eval-run-once"]
    assert "EXP04B_RUN_ID" in sources["res-exp04b-eval-read-results"]
    assert "EXP04B_BEST_EPOCH" in sources["res-exp04b-eval-read-results"]
    assert "REFRESH_EXP04B_FIGURES = False" in sources["res-exp04b-eval-hiragana-figures"]
    assert "render_hiragana_figures_from_saved" in sources["res-exp04b-eval-hiragana-figures"]
    assert "build_eval_comparison_summary" in sources["res-exp04b-eval-compare"]
    assert "latency_ms" not in sources["res-exp04b-eval-compare"]

    def _write_eval_bundle(
        target_dir: Path,
        *,
        run_id: str,
        epoch: int,
        accuracy: float,
        n_correct: int,
        median_ms: float,
    ) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in (
            "per_class_metrics.csv",
            "confused_pairs.csv",
            "misclassified_samples.csv",
            "confusion_matrix.csv",
            "confusion_matrix.png",
            "error_gallery.png",
        ):
            (target_dir / name).write_text("ok\n", encoding="utf-8")
        ckpt_path = str(target_dir / "best.pt")
        (target_dir / "frozen_run.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "checkpoint_path": ckpt_path,
                    "dataset_version": "etl7-hiragana46-clean-v1",
                    "seed": 42,
                    "split_digest_sha256": "e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2",
                    "checkpoint_epoch": epoch,
                }
            ),
            encoding="utf-8",
        )
        (target_dir / "metrics.json").write_text(
            json.dumps(
                {
                    "model_key": "resnet18",
                    "run_id": run_id,
                    "checkpoint_path": ckpt_path,
                    "schema_version": 1,
                    "unit": "ratio_0_1",
                    "split": "test",
                    "run_stage": "final",
                    "dataset_version": "etl7-hiragana46-clean-v1",
                    "split_digest_sha256": "e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2",
                    "seed": 42,
                    "checkpoint_epoch": epoch,
                    "num_classes": 46,
                    "n_samples": 2415,
                    "n_correct": n_correct,
                    "n_errors": 2415 - n_correct,
                    "metrics": {
                        "accuracy": accuracy,
                        "macro_precision": accuracy,
                        "macro_recall": accuracy,
                        "macro_f1": accuracy,
                    },
                }
            ),
            encoding="utf-8",
        )
        matrix = [[0] * 46 for _ in range(46)]
        matrix[0][0] = n_correct
        matrix[0][1] = 2415 - n_correct
        (target_dir / "confusion_matrix.json").write_text(
            json.dumps(
                {
                    "model_key": "resnet18",
                    "run_id": run_id,
                    "split": "test",
                    "num_classes": 46,
                    "n_samples": 2415,
                    "matrix": matrix,
                }
            ),
            encoding="utf-8",
        )
        (target_dir / "benchmark.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "model_key": "resnet18",
                    "run_id": run_id,
                    "protocol": {
                        "batch_size": 32,
                        "input_shape": [32, 3, 64, 64],
                        "dtype": "float32",
                        "warmup_runs": 10,
                        "timed_runs": 50,
                    },
                    "device": {"gpu_name": "Tesla T4"},
                    "parameters": {
                        "total_parameters": 11200110,
                        "trainable_parameters": 11200110,
                        "non_trainable_parameters": 0,
                    },
                    "artifact_sizes": {
                        "checkpoint_file_bytes": 134549843,
                        "checkpoint_file_mb": 128.3167,
                        "weights_only_bytes": 44879115,
                        "weights_only_mb": 42.8001,
                    },
                    "latency": {
                        "unit": "ms_per_batch",
                        "median_ms": median_ms,
                        "mean_ms": median_ms + 0.5,
                        "min_ms": median_ms - 0.2,
                        "p95_ms": median_ms + 2.0,
                        "median_ms_per_sample": round(median_ms / 32.0, 4),
                        "throughput_samples_per_sec": round(32000.0 / median_ms, 2),
                        "peak_cuda_memory_mb": 70.7769,
                    },
                }
            ),
            encoding="utf-8",
        )

    eval_dir = tmp_path / "resnet18_exp04b_final_test"
    assert check_final_eval_dir(eval_dir) == "not_found"

    # Incomplete / interrupted dir (including missing confusion_matrix.png) must raise FileExistsError
    eval_dir.mkdir(parents=True)
    (eval_dir / "frozen_run.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="thiếu/gián đoạn"):
        check_final_eval_dir(eval_dir)

    exp03_dir = tmp_path / "resnet18_final_test"
    _write_eval_bundle(
        exp03_dir,
        run_id=RUN_ID,
        epoch=FROZEN_BEST_EPOCH,
        accuracy=2398 / 2415,
        n_correct=2398,
        median_ms=3.4659,
    )
    _write_eval_bundle(
        eval_dir,
        run_id=EXP04B_RUN_ID,
        epoch=EXP04B_BEST_EPOCH,
        accuracy=2405 / 2415,
        n_correct=2405,
        median_ms=3.5,
    )
    # Missing confusion_matrix.png alone must fail check_final_eval_dir
    cm_png = eval_dir / "confusion_matrix.png"
    cm_png.unlink()
    with pytest.raises(FileExistsError, match="confusion_matrix.png"):
        check_final_eval_dir(eval_dir)
    cm_png.write_text("ok\n", encoding="utf-8")

    assert check_final_eval_dir(eval_dir) == "completed"
    loaded = read_final_results(eval_dir, run_id=EXP04B_RUN_ID, best_epoch=EXP04B_BEST_EPOCH)
    assert loaded["metrics"]["checkpoint_epoch"] == 27

    summary = build_eval_comparison_summary(exp03_dir, eval_dir)
    assert summary["EXP-03 (chính thức)"]["parameters"] == 11200110
    assert summary["EXP-03 (chính thức)"]["checkpoint_file_mb"] == pytest.approx(128.3167)
    assert summary["EXP-03 (chính thức)"]["weights_only_mb"] == pytest.approx(42.8001)
    assert summary["EXP-03 (chính thức)"]["median_ms"] == pytest.approx(3.4659)
    assert summary["EXP-03 (chính thức)"]["error_count"] == 17
    assert summary["EXP-04b (bổ sung)"]["error_count"] == 10
    assert summary["EXP-04b (bổ sung)"]["peak_cuda_memory_mb"] == pytest.approx(70.7769)


def test_resnet18_drive_migration_plan_apply_and_collision(tmp_path: Path) -> None:
    """Test pre/post-migration guards, allowlist, SHA256 frozen verification, stale handoff, and rollback."""
    import json

    import yaml

    from notebooks.resnet18_final import (
        EXP04_RUN_ID,
        EXP04B_BEST_EPOCH,
        EXP04B_RUN_ID,
        apply_resnet18_drive_migration,
        export_resnet18_handoff,
        file_sha256,
        resolve_resnet18_run_dirs,
        should_run_resnet18_train,
        summarize_resnet18_validation_runs,
        verify_frozen_checkpoint,
    )

    artifacts = tmp_path / "artifacts" / "resnet18"

    def _populate_legacy_run(subdir: str, run_id: str, lr: float, variant: str) -> tuple[Path, Path]:
        ckpt_dir = artifacts / subdir / "checkpoints" / run_id
        log_dir = artifacts / subdir / "logs" / run_id
        ckpt_dir.mkdir(parents=True)
        log_dir.mkdir(parents=True)
        (ckpt_dir / "best.pt").write_bytes(f"best-{run_id}".encode())
        (ckpt_dir / "last.pt").write_bytes(f"last-{run_id}".encode())
        (log_dir / "history.csv").write_text("epoch,val_loss,val_accuracy\n27,0.016266,0.994617\n", encoding="utf-8")
        (log_dir / "run_metadata.json").write_text(
            json.dumps({"model_key": "resnet18", "status": "completed", "variant": variant}),
            encoding="utf-8",
        )
        (log_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(
                {
                    "seed": 42,
                    "experiment": {"variant": variant},
                    "training": {
                        "batch_size": 32,
                        "learning_rate": lr,
                        "epochs": 30,
                        "optimizer": {"name": "adamw", "weight_decay": 0.0005},
                        "scheduler": {"name": "cosine", "t_max": 30, "eta_min": 0.00001},
                        "early_stopping": {"patience": 8},
                    },
                    "dataset": {"augmentation": {"enabled": True}},
                }
            ),
            encoding="utf-8",
        )
        return ckpt_dir, log_dir

    c04_dir, l04_dir = _populate_legacy_run("exp04_validation", EXP04_RUN_ID, 0.001, "adamw-cosine")
    c04b_dir, l04b_dir = _populate_legacy_run("exp04b_validation", EXP04B_RUN_ID, 0.0003, "adamw-cosine-lr0p0003")

    # Unrelated resnet18_* directory must NOT be picked up by allowlisted migration
    unrelated = artifacts / "exp04_validation" / "logs" / "resnet18_unrelated_tmp"
    unrelated.mkdir(parents=True)
    (unrelated / "note.txt").write_text("keep", encoding="utf-8")

    # Pre-migration guard blocks re-training when run is in legacy root
    paths = {"clean_dir": tmp_path / "clean", "model_artifacts": artifacts}
    guard_04b = dict(
        expected_lr=0.0003,
        expected_aug=True,
        expected_epochs=30,
        expected_seed=42,
        expected_optimizer="adamw",
        expected_scheduler="cosine",
        expected_weight_decay=0.0005,
        expected_variant="adamw-cosine-lr0p0003",
        expected_t_max=30,
        expected_eta_min=0.00001,
        expected_batch_size=32,
        expected_patience=8,
        output_root=artifacts,
        additional_roots=[artifacts / "exp04b_validation"],
    )
    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_04b) is False

    # Frozen receipt created before migration points to legacy best.pt
    eval_out = tmp_path / "metrics" / "resnet18_exp04b_final_test"
    eval_out.mkdir(parents=True)
    legacy_best = c04b_dir / "best.pt"
    best_sha = file_sha256(legacy_best)
    (eval_out / "frozen_run.json").write_text(
        json.dumps(
            {
                "run_id": EXP04B_RUN_ID,
                "checkpoint_path": str(legacy_best),
                "checkpoint_sha256": best_sha,
                "checkpoint_epoch": EXP04B_BEST_EPOCH,
            }
        ),
        encoding="utf-8",
    )
    verify_frozen_checkpoint(eval_out, legacy_best, model_artifacts=artifacts)

    # Before migration, resolve_resnet18_run_dirs falls back to legacy subdir
    cdir, ldir = resolve_resnet18_run_dirs(artifacts, EXP04B_RUN_ID, legacy_subdir="exp04b_validation")
    assert cdir == c04b_dir
    assert ldir == l04b_dir

    # Dry-run must list all 4 dirs (2 runs x 2 kinds) and not move any files
    dry = apply_resnet18_drive_migration(artifacts, apply=False)
    assert dry["status"] == "dry_run"
    assert dry["entry_count"] == 4
    assert legacy_best.is_file()

    # Apply moves only allowlisted 4 dirs, verifies SHA256, and writes drive_migration_manifest.json
    res = apply_resnet18_drive_migration(artifacts, apply=True)
    assert res["status"] == "migrated"
    assert not legacy_best.exists()
    assert unrelated.is_dir()  # untouched
    migrated_best = artifacts / "checkpoints" / EXP04B_RUN_ID / "best.pt"
    migrated_log = artifacts / "logs" / EXP04B_RUN_ID
    assert migrated_best.is_file()
    assert (migrated_log / "history.csv").is_file()

    # Post-migration: re-running apply returns already_migrated (no duplicates)
    again = apply_resnet18_drive_migration(artifacts, apply=False)
    assert again["status"] == "already_migrated"

    # Post-migration: guard still blocks re-training
    assert should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_04b) is False

    # Post-migration: summarize_resnet18_validation_runs classifies EXP-04 and EXP-04b cleanly without duplicates
    summaries = summarize_resnet18_validation_runs(artifacts, plot=False)
    assert {(s["tag"], s["run_id"]) for s in summaries} == {
        ("EXP-04", EXP04_RUN_ID),
        ("EXP-04b", EXP04B_RUN_ID),
    }

    # Post-migration: verify_frozen_checkpoint accepts migrated path via manifest + SHA256
    verify_frozen_checkpoint(eval_out, migrated_best, model_artifacts=artifacts)

    # Wrong SHA256 or missing manifest must be rejected
    bad_ckpt = tmp_path / "wrong_best.pt"
    bad_ckpt.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        verify_frozen_checkpoint(eval_out, bad_ckpt, model_artifacts=artifacts)

    manifest_file = artifacts / "drive_migration_manifest.json"
    manifest_backup = manifest_file.read_text(encoding="utf-8")
    manifest_file.unlink()
    with pytest.raises(ValueError, match="no drive_migration_manifest.json"):
        verify_frozen_checkpoint(eval_out, migrated_best, model_artifacts=artifacts)
    manifest_file.write_text(manifest_backup, encoding="utf-8")

    # Handoff creation at unified path succeeds; stale path in handoff is rejected
    mapping_p = tmp_path / "label_mapping.json"
    mapping_p.write_text("{}", encoding="utf-8")
    (eval_out / "metrics.json").write_text("{}", encoding="utf-8")
    (eval_out / "benchmark.json").write_text("{}", encoding="utf-8")
    bundle_p = eval_out / "handoff_bundle.json"
    status, bundle = export_resnet18_handoff(
        bundle_p,
        checkpoint_path=migrated_best,
        logs_dir=migrated_log,
        final_output_dir=eval_out,
        mapping_path=mapping_p,
        reload_check_summary={"logits_finite": True},
        run_id=EXP04B_RUN_ID,
        best_epoch=EXP04B_BEST_EPOCH,
    )
    assert status == "created"
    assert bundle["artifacts"]["checkpoint"]["path"] == str(migrated_best)

    # Simulate stale bundle pointing to old legacy path
    stale_bundle = dict(bundle)
    stale_bundle["artifacts"] = dict(bundle["artifacts"])
    stale_bundle["artifacts"]["checkpoint"] = {"path": str(legacy_best), "sha256": best_sha}
    bundle_p.write_text(json.dumps(stale_bundle), encoding="utf-8")
    with pytest.raises(ValueError, match="missing/migrated path"):
        export_resnet18_handoff(
            bundle_p,
            checkpoint_path=migrated_best,
            logs_dir=migrated_log,
            final_output_dir=eval_out,
            mapping_path=mapping_p,
            reload_check_summary={"logits_finite": True},
            run_id=EXP04B_RUN_ID,
            best_epoch=EXP04B_BEST_EPOCH,
        )

    # Duplicate run in both legacy and unified triggers conflict in both migration and guard
    c04b_dir.mkdir(parents=True)
    l04b_dir.mkdir(parents=True)
    (c04b_dir / "best.pt").write_bytes(b"dup")
    (c04b_dir / "last.pt").write_bytes(b"dup")
    (l04b_dir / "history.csv").write_text("epoch,val_loss\n1,0.1\n", encoding="utf-8")
    (l04b_dir / "run_metadata.json").write_text(
        json.dumps({"model_key": "resnet18", "status": "completed"}), encoding="utf-8"
    )
    (l04b_dir / "resolved_config.yaml").write_text(
        (migrated_log / "resolved_config.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(FileExistsError, match="Migration conflicts"):
        apply_resnet18_drive_migration(artifacts, apply=False)
    with pytest.raises(RuntimeError, match="Multiple matching ResNet-18 runs"):
        should_run_resnet18_train(paths, label="EXP-04b", run_flag=True, **guard_04b)


def test_resnet18_select_display_figures_priority_and_fallback(tmp_path: Path) -> None:
    """Verify select_display_figures prefers Hiragana figures and falls back without duplicates."""
    from notebooks.resnet18_final import select_display_figures

    final_dir = tmp_path / "resnet18_torchvision_exp04b_test"
    final_dir.mkdir(parents=True)
    raw_cm = final_dir / "confusion_matrix.png"
    raw_gal = final_dir / "error_gallery.png"
    raw_cm.write_bytes(b"raw-cm")
    raw_gal.write_bytes(b"raw-gal")

    assert select_display_figures(final_dir) == {
        "confusion_matrix": raw_cm,
        "error_gallery": raw_gal,
    }

    cm_h = final_dir / "confusion_matrix_hiragana.png"
    gal_h = final_dir / "error_gallery_hiragana.png"
    cm_h.write_bytes(b"h-cm")
    gal_h.write_bytes(b"h-gal")

    assert select_display_figures(final_dir) == {
        "confusion_matrix": cm_h,
        "error_gallery": gal_h,
    }


def test_resnet18_hiragana_figure_titles_refresh_and_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify EXP-04b figure titles, refresh_figures behavior, fallback selection, and raw preservation."""
    import csv
    import importlib.util
    import json

    from notebooks.resnet18_final import (
        find_japanese_font_path,
        render_hiragana_figures_from_saved,
        select_display_figures,
    )

    if find_japanese_font_path() is None:
        pytest.skip("No CJK/Japanese font installed in local environment")
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed in this environment")

    final_dir = tmp_path / "resnet18_torchvision_exp04b_test"
    final_dir.mkdir(parents=True)
    raw_cm = final_dir / "confusion_matrix.png"
    raw_gal = final_dir / "error_gallery.png"
    raw_cm.write_bytes(b"raw-cm")
    raw_gal.write_bytes(b"raw-gal")

    # Fallback to raw figures when Hiragana versions do not exist
    assert select_display_figures(final_dir) == {
        "confusion_matrix": raw_cm,
        "error_gallery": raw_gal,
    }

    matrix = [[0] * 46 for _ in range(46)]
    matrix[0][0] = 2401
    matrix[0][1] = 14
    (final_dir / "confusion_matrix.json").write_text(
        json.dumps({"matrix": matrix}), encoding="utf-8"
    )
    with (final_dir / "misclassified_samples.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "true_character",
                "true_romaji",
                "pred_character",
                "pred_romaji",
                "pred_confidence",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "s_0001",
                "true_character": "あ",
                "true_romaji": "a",
                "pred_character": "お",
                "pred_romaji": "o",
                "pred_confidence": "0.85",
            }
        )

    captured_titles: list[str] = []
    import src.evaluation.confusion_matrix as cm_mod

    orig_plot = cm_mod.plot_confusion_matrix

    def _spy_plot(matrix_arg, out_path, *, label_mapping=None, title="", **kwargs):  # type: ignore[no-untyped-def]
        captured_titles.append(title)
        return orig_plot(matrix_arg, out_path, label_mapping=label_mapping, title=title, **kwargs)

    monkeypatch.setattr(cm_mod, "plot_confusion_matrix", _spy_plot)

    # Render with TorchVision EXP-04b labels
    out = render_hiragana_figures_from_saved(
        final_dir,
        data_root=tmp_path,
        label_mapping_path=Path("data/manifests/label_mapping.json"),
        model_label="ResNet-18 TorchVision",
        experiment_label="EXP-04b",
        refresh_figures=False,
    )
    cm_h = final_dir / "confusion_matrix_hiragana.png"
    gal_h = final_dir / "error_gallery_hiragana.png"
    assert out == {"confusion_matrix": cm_h, "error_gallery": gal_h}
    assert cm_h.is_file() and gal_h.is_file()
    assert captured_titles == ["ResNet-18 TorchVision (EXP-04b) — 46-Class Hiragana Confusion Matrix"]
    # Raw figures untouched
    assert raw_cm.read_bytes() == b"raw-cm"
    assert raw_gal.read_bytes() == b"raw-gal"

    # Prefer Hiragana figures over raw figures (no duplicates)
    assert select_display_figures(final_dir) == {
        "confusion_matrix": cm_h,
        "error_gallery": gal_h,
    }

    # With refresh_figures=False, existing Hiragana files are reused without re-plotting
    captured_titles.clear()
    render_hiragana_figures_from_saved(
        final_dir,
        data_root=tmp_path,
        label_mapping_path=Path("data/manifests/label_mapping.json"),
        model_label="ResNet-18 Custom",
        experiment_label="EXP-04b",
        refresh_figures=False,
    )
    assert captured_titles == []

    # With refresh_figures=True, both fixed Hiragana files are re-rendered with new title
    render_hiragana_figures_from_saved(
        final_dir,
        data_root=tmp_path,
        label_mapping_path=Path("data/manifests/label_mapping.json"),
        model_label="ResNet-18 Custom",
        experiment_label="EXP-04b",
        refresh_figures=True,
    )
    assert captured_titles == ["ResNet-18 Custom (EXP-04b) — 46-Class Hiragana Confusion Matrix"]
    # No extra files created
    png_names = sorted(p.name for p in final_dir.glob("*.png"))
    assert png_names == [
        "confusion_matrix.png",
        "confusion_matrix_hiragana.png",
        "error_gallery.png",
        "error_gallery_hiragana.png",
    ]
