"""Unit, anti-leakage, and CLI tests for DATA-05 stratified dataset splitting."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.data import cleaning, label_mapping, split


def _write_clean_fixture(tmp_path: Path, *, samples_per_class: int = 10) -> tuple[Path, Path]:
    """Create a synthetic 46-class clean snapshot via DATA-02 clean_png_dataset."""
    raw = tmp_path / "raw"
    mapping = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="split-fixture-v1",
        source_version="raw-fixture-v1",
    )
    for entry in mapping.classes:
        for k in range(samples_per_class):
            path = raw / entry.source_code / f"{k:06d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("L", (64, 63), 48)
            # Encode (entry.index, k) uniquely so synthetic classes never collide on pixel_sha256
            draw = ImageDraw.Draw(img)
            draw.rectangle([4, 4, 14, 14], fill=240)
            img.putpixel((2 + entry.index, 20 + k), 224)
            img.save(path, format="PNG")

    clean_dir = tmp_path / "clean_v1"
    map_path = tmp_path / "manifests/label_mapping.json"
    cleaning.clean_png_dataset(
        raw,
        clean_dir,
        mapping_output=map_path,
        dataset_version="split-fixture-v1",
        source_version="raw-fixture-v1",
    )
    return clean_dir, map_path


def test_stratified_70_15_15_split_coverage_disjointness_and_determinism(tmp_path: Path) -> None:
    clean_dir, map_path = _write_clean_fixture(tmp_path, samples_per_class=10)
    out_a = tmp_path / "manifests_a"
    out_b = tmp_path / "manifests_b"
    out_seed99 = tmp_path / "manifests_s99"

    cfg = split.SplitConfig(
        method="stratified", seed=42, train_ratio=0.7, validation_ratio=0.15, test_ratio=0.15
    )
    report_a = split.create_dataset_splits(
        clean_dir=clean_dir,
        mapping_path=map_path,
        output_dir=out_a,
        config=cfg,
    )
    report_b = split.create_dataset_splits(
        clean_dir=clean_dir,
        mapping_path=map_path,
        output_dir=out_b,
        config=cfg,
    )
    report_s99 = split.create_dataset_splits(
        clean_dir=clean_dir,
        mapping_path=map_path,
        output_dir=out_seed99,
        config=split.SplitConfig(method="stratified", seed=99),
    )

    assert report_a["total_rows"] == 460
    assert report_a["counts"] == {"train": 322, "validation": 69, "test": 69}
    assert report_a["all_46_classes_in_every_split"] is True
    assert report_a["leakage_checks"] == {
        "sample_id_overlap": 0,
        "source_record_id_overlap": 0,
        "pixel_sha256_overlap": 0,
        "writer_id_overlap": 0,
    }
    assert report_a["split_digest_sha256"] == report_b["split_digest_sha256"]
    assert report_a["split_digest_sha256"] != report_s99["split_digest_sha256"]

    for name in ("train.csv", "validation.csv", "test.csv"):
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()

    split_sets: dict[str, set[str]] = {}
    for name in ("train", "validation", "test"):
        with (out_a / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert list(rows[0].keys()) == list(split.SPLIT_FIELDS)
        assert {int(r["label"]) for r in rows} == set(range(46))
        assert all(
            not r["image_path"].startswith("/") and ".." not in r["image_path"] for r in rows
        )
        assert all(r["writer_id"] == "" for r in rows)
        split_sets[name] = {r["sample_id"] for r in rows}

    assert split_sets["train"].isdisjoint(split_sets["validation"])
    assert split_sets["train"].isdisjoint(split_sets["test"])
    assert split_sets["validation"].isdisjoint(split_sets["test"])


def test_split_keeps_same_pixel_hash_group_together_and_supports_writer_group(
    tmp_path: Path,
) -> None:
    clean_dir, map_path = _write_clean_fixture(tmp_path, samples_per_class=6)
    manifest_path = clean_dir / "clean_manifest.csv"
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    # Case 1: Inject two rows in same class sharing identical pixel_sha256
    dup_pixel_hash = rows[0]["pixel_sha256"]
    rows[1]["pixel_sha256"] = dup_pixel_hash
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    out_dup = tmp_path / "manifests_dup"
    report_dup = split.create_dataset_splits(
        clean_dir=clean_dir,
        mapping_path=map_path,
        output_dir=out_dup,
        config=split.SplitConfig(seed=42),
    )
    assert report_dup["leakage_checks"]["pixel_sha256_overlap"] == 0

    # Case 2: writer_group rejects missing writer_id
    with pytest.raises(ValueError, match="writer_id"):
        split.create_dataset_splits(
            clean_dir=clean_dir,
            mapping_path=map_path,
            output_dir=tmp_path / "manifests_writer_fail",
            config=split.SplitConfig(method="writer_group"),
        )

    # Case 3: writer_group rejects identical pixel_sha256 spanning two writers
    for idx, r in enumerate(rows):
        r["writer_id"] = f"writer_{idx % 6:02d}"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError, match="multiple writer_ids"):
        split.create_dataset_splits(
            clean_dir=clean_dir,
            mapping_path=map_path,
            output_dir=tmp_path / "manifests_writer_dup_conflict",
            config=split.SplitConfig(method="writer_group"),
        )

    # Case 4: Clean writer_group split with 6 distinct writers succeeds with 0 writer overlap
    clean_wg_dir, map_wg_path = _write_clean_fixture(tmp_path / "wg_case", samples_per_class=6)
    wg_manifest = clean_wg_dir / "clean_manifest.csv"
    with wg_manifest.open(encoding="utf-8", newline="") as handle:
        wg_rows = list(csv.DictReader(handle))
    for idx, r in enumerate(wg_rows):
        r["writer_id"] = f"writer_{idx % 6:02d}"
    with wg_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(wg_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(wg_rows)

    out_wg = tmp_path / "manifests_wg"
    report_wg = split.create_dataset_splits(
        clean_dir=clean_wg_dir,
        mapping_path=map_wg_path,
        output_dir=out_wg,
        config=split.SplitConfig(method="writer_group", seed=42),
    )
    assert report_wg["method"] == "writer_group"
    assert report_wg["leakage_checks"]["writer_id_overlap"] == 0
    assert report_wg["all_46_classes_in_every_split"] is True


def test_split_validation_overwrite_guards_and_cli_mode(tmp_path: Path) -> None:
    clean_dir, map_path = _write_clean_fixture(tmp_path, samples_per_class=8)

    with pytest.raises(ValueError, match="sum to 1.0"):
        split.validate_split_config(
            split.SplitConfig(train_ratio=0.8, validation_ratio=0.2, test_ratio=0.2)
        )
    with pytest.raises(ValueError, match="positive"):
        split.validate_split_config(
            split.SplitConfig(train_ratio=0.0, validation_ratio=0.5, test_ratio=0.5)
        )

    out_dir = tmp_path / "manifests_cli"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.prepare_dataset",
            "--mode",
            "split",
            "--source",
            str(clean_dir),
            "--mapping-output",
            str(map_path),
            "--output",
            str(out_dir),
            "--source-version",
            "raw-fixture-v1",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    cli_report = json.loads(completed.stdout)
    assert (
        cli_report["counts"] == {"train": 258, "validation": 55, "test": 55}
        or sum(cli_report["counts"].values()) == 368
    )
    assert (
        hashlib.sha256((out_dir / "train.csv").read_bytes()).hexdigest()
        == cli_report["hashes"]["train_csv_sha256"]
    )

    # Overwrite guard rejects writing twice unless overwrite=True
    with pytest.raises(FileExistsError):
        split.create_dataset_splits(
            clean_dir=clean_dir,
            mapping_path=map_path,
            output_dir=out_dir,
            config=split.SplitConfig(overwrite=False),
        )

    # Explicit overwrite=True succeeds
    overwritten = split.create_dataset_splits(
        clean_dir=clean_dir,
        mapping_path=map_path,
        output_dir=out_dir,
        config=split.SplitConfig(overwrite=True),
    )
    assert overwritten["split_digest_sha256"] == cli_report["split_digest_sha256"]

    # Invalid method and path-escape boundary checks
    with pytest.raises(ValueError, match="Unsupported split method"):
        split.validate_split_config(split.SplitConfig(method="random"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="relative image_path"):
        split._validate_relative_posix_path("../outside/1.png")
