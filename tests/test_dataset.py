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
from src.data.release_validation import (
    build_dataset_v1_release_metadata,
    validate_dataset_v1_release,
    write_dataset_v1_release_metadata,
)
from src.data.release_validation import main as release_cli_main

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


def test_data08_release_validation_and_tracked_manifests(tmp_path: Path) -> None:
    import hashlib
    import json

    from src.data.augmentation import AugmentationConfig, apply_augmentation
    from src.data.split import SplitConfig, create_dataset_splits

    # Create synthetic clean dataset covering all 46 classes (3 samples/class = 138 PNGs)
    clean_root = tmp_path / "clean_v1"
    manifests_dir = tmp_path / "manifests"
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1",
        source_version="synthetic-src",
    )
    mapping_path = manifests_dir / "label_mapping.json"
    write_label_mapping(mapping, mapping_path, overwrite=True)

    clean_manifest = clean_root / "clean_manifest.csv"
    clean_manifest.parent.mkdir(parents=True, exist_ok=True)
    clean_rows: list[tuple[str, ...]] = []
    for entry in mapping.classes:
        for idx in range(3):
            rel = f"images/{entry.source_code}/sample_{entry.index:02d}_{idx}.png"
            img_path = clean_root / rel
            _draw_char(img_path, offset=idx % 4)
            raw_bytes = img_path.read_bytes()
            px_hash = hashlib.sha256(raw_bytes).hexdigest()
            sid = f"s_{entry.index:02d}_{idx}"
            clean_rows.append(
                (
                    sid,
                    rel,
                    str(entry.index),
                    entry.character,
                    entry.source_code,
                    f"{entry.source_code}/{idx:06d}.png",
                    "",
                    "64",
                    "63",
                    "L",
                    px_hash,
                    px_hash,
                    hashlib.sha256(f"{entry.index}:{idx}".encode()).hexdigest(),
                )
            )
    _write_manifest(
        clean_manifest,
        clean_rows,  # type: ignore[arg-type]
        fieldnames=(
            "sample_id",
            "image_path",
            "label",
            "character",
            "source_label",
            "source_record_id",
            "writer_id",
            "width",
            "height",
            "mode",
            "sha256",
            "source_sha256",
            "pixel_sha256",
        ),
    )

    create_dataset_splits(
        clean_dir=clean_root,
        mapping_path=mapping_path,
        output_dir=manifests_dir,
        config=SplitConfig(method="stratified", seed=42, overwrite=True),
    )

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
                "  batch_size: 8",
                "runtime:",
                "  num_workers: 0",
            ]
        ),
        encoding="utf-8",
    )
    release_meta_path = manifests_dir / "dataset_v1_release.json"
    dataset_cfg.write_text(
        "\n".join(
            [
                "dataset:",
                "  name: ETL Character Database",
                "  version: etl7-hiragana46-clean-v1",
                "  subset: etl7-hiragana46",
                f"  directory: {clean_root.as_posix()}",
                "  manifests:",
                f"    train: {(manifests_dir / 'train.csv').as_posix()}",
                f"    validation: {(manifests_dir / 'validation.csv').as_posix()}",
                f"    test: {(manifests_dir / 'test.csv').as_posix()}",
                f"  label_mapping: {mapping_path.as_posix()}",
                f"  release_metadata: {release_meta_path.as_posix()}",
                "  split:",
                "    status: confirmed",
                "    method: stratified",
                "    train: 0.7",
                "    validation: 0.15",
                "    test: 0.15",
                "  preprocessing:",
                "    grayscale_to_rgb: repeat_channels",
                "    polarity: bright_foreground",
                "    normalization:",
                "      status: confirmed",
                "      mean: [0.5, 0.5, 0.5]",
                "      std: [0.5, 0.5, 0.5]",
                "  augmentation:",
                "    scope: train_only",
                "    enabled: true",
                "    rotation_degrees: 5",
                "    translate_fraction: [0.05, 0.05]",
                "    scale_range: [0.95, 1.05]",
                "    horizontal_flip: false",
                "    vertical_flip: false",
            ]
        ),
        encoding="utf-8",
    )

    meta = build_dataset_v1_release_metadata(
        base_config_path=base_cfg,
        dataset_config_path=dataset_cfg,
        split_report_path=manifests_dir / "split_report.json",
    )
    write_dataset_v1_release_metadata(meta, release_meta_path, overwrite=True)

    # Verify DATA-06 + DATA-07 integration + all 138 images decoded
    report = validate_dataset_v1_release(
        base_config_path=base_cfg,
        dataset_config_path=dataset_cfg,
        release_metadata_path=release_meta_path,
        data_root=clean_root,
        verify_all_images=True,
        backend="python",
    )
    assert report["dataset_version"] == "etl7-hiragana46-clean-v1"
    assert report["total_samples"] == 138
    assert report["verified_image_count"] == 138
    assert report["cross_split_overlap"] == {"sample_id": 0, "source_record_id": 0}
    assert report["all_classes_present_in_all_splits"] is True
    assert report["batches"]["train"]["batch_shape"] == [8, 3, 64, 64]

    # Exercise DATA-06 train-only augmentation wired into DATA-07 train dataset
    aug_cfg = AugmentationConfig(enabled=True, seed=42)
    loaders = build_dataloaders_from_configs(
        base_config_path=base_cfg,
        dataset_config_path=dataset_cfg,
        data_root=clean_root,
        train_image_transform=lambda img: apply_augmentation(img, aug_cfg, split="train"),
        backend="python",
    )
    assert inspect_loader_batch(loaders["train"])["has_nan"] is False

    # Detect checksum tamper in release metadata
    tampered = json.loads(release_meta_path.read_text(encoding="utf-8"))
    tampered["hashes"]["train_csv_sha256"] = "0" * 64
    tampered_path = tmp_path / "tampered_release.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_dataset_v1_release(
            base_config_path=base_cfg,
            dataset_config_path=dataset_cfg,
            release_metadata_path=tampered_path,
            data_root=clean_root,
            sample_batches=False,
        )

    assert (
        release_cli_main(
            [
                "--base-config",
                str(base_cfg),
                "--dataset-config",
                str(dataset_cfg),
                "--release-metadata",
                str(release_meta_path),
                "--data-root",
                str(clean_root),
                "--verify-all-images",
                "--backend",
                "python",
            ]
        )
        == 0
    )

    # Validate the repository's frozen tracked manifests & release metadata (without requiring PNGs in CI)
    repo_report = validate_dataset_v1_release(
        base_config_path="configs/base.yaml",
        dataset_config_path="configs/dataset.yaml",
        release_metadata_path="data/manifests/dataset_v1_release.json",
        data_root="data/manifests",
        verify_all_images=False,
        sample_batches=False,
    )
    assert repo_report["dataset_version"] == "etl7-hiragana46-clean-v1"
    assert repo_report["total_samples"] == 16100
    assert repo_report["split_counts"] == {"train": 11270, "validation": 2415, "test": 2415}
    assert repo_report["cross_split_overlap"] == {"sample_id": 0, "source_record_id": 0}
    assert repo_report["all_classes_present_in_all_splits"] is True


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


def test_dataset_cache_preprocessed_returns_identical_items(tmp_path: Path) -> None:
    """cache_preprocessed=True caches deterministic RGB preprocessing across repeated reads."""
    data_root, manifests, mapping_path = _create_synthetic_splits(tmp_path)
    ds_uncached = HiraganaManifestDataset(
        manifests["train"],
        data_root,
        split="train",
        config=DatasetConfig(split="train", as_torch=False, cache_preprocessed=False),
        label_mapping=mapping_path,
    )
    ds_cached = HiraganaManifestDataset(
        manifests["train"],
        data_root,
        split="train",
        config=DatasetConfig(split="train", as_torch=False, cache_preprocessed=True),
        label_mapping=mapping_path,
    )
    first_img, first_label = ds_cached[0]
    second_img, second_label = ds_cached[0]
    ref_img, ref_label = ds_uncached[0]
    assert first_label == second_label == ref_label
    assert first_img == second_img == ref_img
    assert 0 in ds_cached._rgb_cache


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
