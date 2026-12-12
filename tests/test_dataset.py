"""Unit and integration tests for DATA-07 Dataset and DataLoader contracts."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.data.dataloader import (
    DataLoaderConfig,
    DeterministicDataLoader,
    build_dataloader,
    build_dataloaders,
    build_dataloaders_from_configs,
    inspect_loader_batch,
    seed_worker_rng,
    validate_dataloader_config,
)
from src.data.dataloader import main as dataloader_cli_main
from src.data.dataset import (
    DatasetConfig,
    HiraganaManifestDataset,
    load_split_manifest,
)
from src.data.label_mapping import build_etl7_hiragana_mapping, write_label_mapping
from src.data.preprocessing import PreprocessingConfig

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _draw_char(path: Path, *, offset: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", (64, 63), 0)
    draw = ImageDraw.Draw(img)
    draw.rectangle((18 + offset, 14, 42 + offset, 48), outline=220, width=4)
    img.save(path, format="PNG")


def _write_manifest(
    path: Path,
    rows: list[tuple[str, str, int | str, str, str]],
    *,
    fieldnames: tuple[str, ...] = (
        "sample_id",
        "image_path",
        "label",
        "writer_id",
        "source_record_id",
    ),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        for row in rows:
            writer.writerow(row)


def _create_synthetic_splits(root: Path) -> tuple[Path, dict[str, Path], Path]:
    data_root = root / "clean"
    manifests_dir = root / "manifests"
    mapping = build_etl7_hiragana_mapping(
        dataset_version="synthetic-test",
        source_version="synthetic-src",
    )
    mapping_path = manifests_dir / "label_mapping.json"
    write_label_mapping(mapping, mapping_path, overwrite=True)

    train_rows: list[tuple[str, str, int, str, str]] = []
    val_rows: list[tuple[str, str, int, str, str]] = []
    test_rows: list[tuple[str, str, int, str, str]] = []

    for idx in range(7):
        rel = f"images/train_{idx}.png"
        _draw_char(data_root / rel, offset=idx % 5)
        train_rows.append((f"tr_{idx}", rel, idx % 46, "", f"0xb1/{idx:06d}.png"))

    for idx in range(5):
        rel = f"images/val_{idx}.png"
        _draw_char(data_root / rel, offset=(idx + 1) % 5)
        val_rows.append((f"va_{idx}", rel, (idx * 7) % 46, "", f"0xb2/{idx:06d}.png"))

    for idx in range(4):
        rel = f"images/test_{idx}.png"
        _draw_char(data_root / rel, offset=(idx + 2) % 5)
        test_rows.append((f"te_{idx}", rel, (idx * 11 + 1) % 46, "", f"0xb3/{idx:06d}.png"))

    manifest_paths = {
        "train": manifests_dir / "train.csv",
        "validation": manifests_dir / "validation.csv",
        "test": manifests_dir / "test.csv",
    }
    _write_manifest(manifest_paths["train"], train_rows)
    _write_manifest(manifest_paths["validation"], val_rows)
    _write_manifest(manifest_paths["test"], test_rows)
    return data_root, manifest_paths, mapping_path


def test_load_split_manifest_validates_columns_labels_and_paths(tmp_path: Path) -> None:
    data_root = tmp_path / "clean"
    _draw_char(data_root / "images/ok.png")

    bad_cols = tmp_path / "bad_cols.csv"
    _write_manifest(
        bad_cols,
        [("s1", "images/ok.png", 0, "", "0xb1/000001.png")],
        fieldnames=("sample_id", "image_path", "label", "writer_id", "wrong_col"),
    )
    with pytest.raises(ValueError, match="columns"):
        load_split_manifest(bad_cols, data_root)

    empty_manifest = tmp_path / "empty.csv"
    _write_manifest(empty_manifest, [])
    with pytest.raises(ValueError, match="empty"):
        load_split_manifest(empty_manifest, data_root)

    dup_manifest = tmp_path / "dup.csv"
    _write_manifest(
        dup_manifest,
        [
            ("dup_id", "images/ok.png", 0, "", "0xb1/000001.png"),
            ("dup_id", "images/ok.png", 1, "", "0xb2/000002.png"),
        ],
    )
    with pytest.raises(ValueError, match="dup_id"):
        load_split_manifest(dup_manifest, data_root)

    out_of_range_manifest = tmp_path / "bad_label.csv"
    _write_manifest(
        out_of_range_manifest,
        [("s_bad_lbl", "images/ok.png", 46, "", "0xb1/000001.png")],
    )
    with pytest.raises(ValueError, match="s_bad_lbl"):
        load_split_manifest(out_of_range_manifest, data_root)

    non_int_label = tmp_path / "str_label.csv"
    _write_manifest(
        non_int_label,
        [("s_str_lbl", "images/ok.png", "hiragana", "", "0xb1/000001.png")],
    )
    with pytest.raises(ValueError, match="s_str_lbl"):
        load_split_manifest(non_int_label, data_root)

    escape_manifest = tmp_path / "escape.csv"
    _write_manifest(
        escape_manifest,
        [("s_escape", "../secret.png", 0, "", "0xb1/000001.png")],
    )
    with pytest.raises(ValueError, match="s_escape"):
        load_split_manifest(escape_manifest, data_root)


def test_dataset_missing_or_corrupt_image_raises_contextual_error(tmp_path: Path) -> None:
    data_root = tmp_path / "clean"
    data_root.mkdir(parents=True)
    corrupt_path = data_root / "images/corrupt.png"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_bytes(b"not-a-valid-png")

    missing_manifest = tmp_path / "missing.csv"
    _write_manifest(
        missing_manifest,
        [("sample_missing_42", "images/does_not_exist.png", 3, "", "0xb1/000001.png")],
    )
    ds_missing = HiraganaManifestDataset(
        missing_manifest,
        data_root,
        split="validation",
        config=DatasetConfig(split="validation", as_torch=False),
    )
    with pytest.raises(FileNotFoundError, match="sample_missing_42") as missing_exc:
        _ = ds_missing[0]
    assert "images/does_not_exist.png" in str(missing_exc.value)

    corrupt_manifest = tmp_path / "corrupt.csv"
    _write_manifest(
        corrupt_manifest,
        [("sample_corrupt_99", "images/corrupt.png", 5, "", "0xb1/000002.png")],
    )
    ds_corrupt = HiraganaManifestDataset(
        corrupt_manifest,
        data_root,
        split="test",
        config=DatasetConfig(split="test", as_torch=False),
    )
    with pytest.raises(ValueError, match="sample_corrupt_99") as corrupt_exc:
        _ = ds_corrupt[0]
    assert "images/corrupt.png" in str(corrupt_exc.value)


def test_dataset_forbids_transform_on_validation_and_test(tmp_path: Path) -> None:
    data_root, manifests, _ = _create_synthetic_splits(tmp_path)

    def identity(img: Image.Image) -> Image.Image:
        return img

    train_ds = HiraganaManifestDataset(
        manifests["train"],
        data_root,
        split="train",
        config=DatasetConfig(split="train", as_torch=False),
        image_transform=identity,
    )
    chw, label = train_ds[0]
    assert len(chw) == 3
    assert len(chw[0]) == 64
    assert len(chw[0][0]) == 64
    assert 0 <= label < 46

    for eval_split in ("validation", "test"):
        with pytest.raises(ValueError, match="train"):
            HiraganaManifestDataset(
                manifests[eval_split],
                data_root,
                split=eval_split,  # type: ignore[arg-type]
                config=DatasetConfig(split=eval_split, as_torch=False),  # type: ignore[arg-type]
                image_transform=identity,
            )


def test_dataset_returns_metadata_when_requested_and_validates_torch_absence(
    tmp_path: Path,
) -> None:
    data_root, manifests, mapping_path = _create_synthetic_splits(tmp_path)
    ds = HiraganaManifestDataset(
        manifests["validation"],
        data_root,
        split="validation",
        label_mapping=mapping_path,
        config=DatasetConfig(split="validation", return_metadata=True, as_torch=False),
    )
    assert len(ds) == 5
    chw, label, meta = ds[2]
    assert (len(chw), len(chw[0]), len(chw[0][0])) == (3, 64, 64)
    assert label == (2 * 7) % 46
    assert meta["sample_id"] == "va_2"
    assert meta["image_path"] == "images/val_2.png"
    assert meta["split"] == "validation"

    with pytest.raises(IndexError):
        _ = ds[99]

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            HiraganaManifestDataset(
                manifests["train"],
                data_root,
                split="train",
                config=DatasetConfig(split="train", as_torch=True),
            )


def test_dataloader_deterministic_shuffle_eval_order_and_partial_batches(tmp_path: Path) -> None:
    data_root, manifests, mapping_path = _create_synthetic_splits(tmp_path)
    loader_cfg = DataLoaderConfig(
        batch_size=3,
        num_workers=0,
        seed=42,
        shuffle_train=True,
        drop_last_train=False,
    )
    validate_dataloader_config(loader_cfg)

    loaders_a = build_dataloaders(
        manifests,
        data_root,
        label_mapping=mapping_path,
        loader_config=loader_cfg,
        return_metadata=True,
        backend="python",
    )
    loaders_b = build_dataloaders(
        manifests,
        data_root,
        label_mapping=mapping_path,
        loader_config=loader_cfg,
        return_metadata=True,
        backend="python",
    )

    train_a = loaders_a["train"]
    train_b = loaders_b["train"]
    assert isinstance(train_a, DeterministicDataLoader)
    assert len(train_a) == 3  # 7 samples with batch_size=3 -> 3, 3, 1

    batches_a = list(train_a)
    batches_b = list(train_b)
    ids_a = [sid for _imgs, _lbls, metas in batches_a for sid in [m["sample_id"] for m in metas]]
    ids_b = [sid for _imgs, _lbls, metas in batches_b for sid in [m["sample_id"] for m in metas]]
    assert ids_a == ids_b
    assert sorted(ids_a) == [f"tr_{i}" for i in range(7)]
    assert [len(lbls) for _imgs, lbls, _metas in batches_a] == [3, 3, 1]

    # Epoch changes shuffle order deterministically
    train_a.set_epoch(1)
    ids_epoch1 = [
        sid for _imgs, _lbls, metas in list(train_a) for sid in [m["sample_id"] for m in metas]
    ]
    assert sorted(ids_epoch1) == sorted(ids_a)
    assert ids_epoch1 != ids_a

    # Evaluation splits MUST NEVER shuffle and MUST NEVER drop_last
    drop_cfg = DataLoaderConfig(
        batch_size=3, num_workers=0, seed=42, shuffle_train=True, drop_last_train=True
    )
    loaders_drop = build_dataloaders(
        manifests,
        data_root,
        label_mapping=mapping_path,
        loader_config=drop_cfg,
        return_metadata=True,
        backend="python",
    )
    assert [len(lbls) for _imgs, lbls, _metas in list(loaders_drop["train"])] == [3, 3]
    val_batches = list(loaders_drop["validation"])
    test_batches = list(loaders_drop["test"])
    assert [len(lbls) for _imgs, lbls, _metas in val_batches] == [3, 2]
    assert [len(lbls) for _imgs, lbls, _metas in test_batches] == [3, 1]
    assert [m["sample_id"] for _imgs, _lbls, metas in val_batches for m in metas] == [
        f"va_{i}" for i in range(5)
    ]
    assert [m["sample_id"] for _imgs, _lbls, metas in test_batches for m in metas] == [
        f"te_{i}" for i in range(4)
    ]


def test_dataloader_config_validation_and_worker_seeding() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        validate_dataloader_config(DataLoaderConfig(batch_size=0))
    with pytest.raises(ValueError, match="num_workers"):
        validate_dataloader_config(DataLoaderConfig(num_workers=-1))
    with pytest.raises(ValueError, match="persistent_workers"):
        validate_dataloader_config(DataLoaderConfig(num_workers=0, persistent_workers=True))

    s0 = seed_worker_rng(0, base_seed=42, epoch=0)
    s1 = seed_worker_rng(1, base_seed=42, epoch=0)
    s0_e1 = seed_worker_rng(0, base_seed=42, epoch=1)
    assert s0 != s1
    assert s0 != s0_e1
    assert seed_worker_rng(0, base_seed=42, epoch=0) == s0


def test_build_dataloaders_from_configs_and_inspect_batch(tmp_path: Path) -> None:
    data_root, manifests, mapping_path = _create_synthetic_splits(tmp_path)
    base_cfg = tmp_path / "base.yaml"
    dataset_cfg = tmp_path / "dataset.yaml"

    base_cfg.write_text(
        "\n".join(
            [
                "schema_version: 1",
                "seed: 42",
                "data_contract:",
                "  num_classes: 46",
                "  image_size: [64, 64]",
                "  input_channels: 3",
                "  tensor_layout: BCHW",
                "  label_dtype: torch.long",
                "training:",
                "  batch_size: 4",
                "runtime:",
                "  num_workers: 0",
            ]
        ),
        encoding="utf-8",
    )
    dataset_cfg.write_text(
        "\n".join(
            [
                "dataset:",
                f"  directory: {data_root.as_posix()}",
                "  manifests:",
                f"    train: {manifests['train'].as_posix()}",
                f"    validation: {manifests['validation'].as_posix()}",
                f"    test: {manifests['test'].as_posix()}",
                f"  label_mapping: {mapping_path.as_posix()}",
                "  preprocessing:",
                "    normalization:",
                "      mean: [0.5, 0.5, 0.5]",
                "      std: [0.5, 0.5, 0.5]",
            ]
        ),
        encoding="utf-8",
    )

    loaders = build_dataloaders_from_configs(
        base_config_path=base_cfg,
        dataset_config_path=dataset_cfg,
        data_root=data_root,
        backend="python",
    )
    for split, expected_len in (("train", 7), ("validation", 5), ("test", 4)):
        summary = inspect_loader_batch(loaders[split])
        assert summary["dataset_size"] == expected_len
        assert summary["has_nan"] is False
        assert summary["batch_shape"][1:] == [3, 64, 64]
        assert 0 <= summary["label_min"] <= summary["label_max"] < 46
        if split == "train":
            assert summary["shuffle"] is True
        else:
            assert summary["shuffle"] is False
            assert summary["drop_last"] is False

    rc = dataloader_cli_main(
        [
            "--base-config",
            str(base_cfg),
            "--dataset-config",
            str(dataset_cfg),
            "--data-root",
            str(data_root),
            "--backend",
            "python",
        ]
    )
    assert rc == 0


def test_build_dataloader_guards_invalid_split_and_config(tmp_path: Path) -> None:
    data_root, manifests, _ = _create_synthetic_splits(tmp_path)
    ds = HiraganaManifestDataset(
        manifests["validation"],
        data_root,
        split="validation",
        config=DatasetConfig(
            split="validation",
            preprocessing=PreprocessingConfig(),
            as_torch=False,
        ),
    )
    loader = build_dataloader(
        ds,
        config=DataLoaderConfig(batch_size=2, shuffle_train=True, drop_last_train=True),
        backend="python",
    )
    assert loader.shuffle is False
    assert loader.drop_last is False

    with pytest.raises(ValueError, match="backend"):
        build_dataloader(ds, backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="epoch"):
        loader.set_epoch(-1)
    with pytest.raises(ValueError, match="Missing manifest"):
        build_dataloaders({"train": manifests["train"]}, data_root, backend="python")
    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            build_dataloader(ds, backend="torch")

    assert dataloader_cli_main(["--base-config", str(tmp_path / "nope.yaml")]) == 2


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not installed in this environment")
def test_torch_dataset_and_dataloader_contract(tmp_path: Path) -> None:
    import torch

    data_root, manifests, mapping_path = _create_synthetic_splits(tmp_path)
    loaders = build_dataloaders(
        manifests,
        data_root,
        label_mapping=mapping_path,
        loader_config=DataLoaderConfig(batch_size=3, num_workers=0, seed=42),
        backend="torch",
    )
    assert isinstance(loaders["train"].dataset, torch.utils.data.Dataset)
    assert isinstance(loaders["train"], torch.utils.data.DataLoader)
    for split in ("train", "validation", "test"):
        images, labels = next(iter(loaders[split]))
        assert images.dtype == torch.float32
        assert images.ndim == 4 and images.shape[1:] == (3, 64, 64)
        assert torch.isfinite(images).all()
        assert labels.dtype == torch.long
        assert labels.ndim == 1 and labels.shape[0] == images.shape[0]
        assert int(labels.min()) >= 0 and int(labels.max()) < 46
