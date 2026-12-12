"""Integration and CLI tests for DATA-02 dataset cleaning and pixel deduplication.

All fixtures are tiny synthetic 64x63 grayscale PNGs created in tmp_path.
"""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from src.data import cleaning, label_mapping


def _write_synthetic_png(
    path: Path,
    *,
    fg_pos: tuple[int, int] = (10, 10),
    bg_val: int = 48,
    fg_val: int = 240,
    compress_level: int = 6,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (64, 63), bg_val)
    image.putpixel(fg_pos, fg_val)
    image.save(path, format="PNG", compress_level=compress_level)
    return path


def _populate_all_46_classes(raw_root: Path) -> None:
    """Create 1 distinct valid synthetic 64x63 grayscale PNG for each of the 46 basic classes."""
    mapping = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="fixture-v1",
        source_version="raw-fixture-v1",
    )
    for entry in mapping.classes:
        x = entry.index % 64
        y = (entry.index // 64) + 1
        _write_synthetic_png(raw_root / entry.source_code / "000001.png", fg_pos=(x, y))


def test_cleaning_filters_diacritics_preserves_raw_and_null_writer(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_all_46_classes(raw)
    # Add 2 out-of-scope diacritics (0xde, 0xdf)
    _write_synthetic_png(raw / "0xde/009200.png", fg_pos=(60, 60))
    _write_synthetic_png(raw / "0xdf/009400.png", fg_pos=(61, 60))

    before_raw = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*.png")}
    out_dir = tmp_path / "processed/clean_v1"
    map_path = tmp_path / "manifests/label_mapping.json"

    report = cleaning.clean_png_dataset(
        raw,
        out_dir,
        mapping_output=map_path,
        dataset_version="synthetic-hiragana46-v1",
        source_version="synthetic-raw-v1",
    )

    assert report["release_ready"] is True
    assert report["seen"] == 48
    assert report["retained_clean"] == 46
    assert report["excluded_out_of_scope"] == 2
    assert report["excluded_by_code"] == {"0xde": 1, "0xdf": 1}
    assert report["unknown_source_label"] == 0
    assert report["corrupt_or_invalid"] == 0
    assert report["blank_or_constant"] == 0
    assert report["low_contrast"] == 0
    assert report["same_class_pixel_duplicates_dropped"] == 0
    assert report["cross_class_pixel_conflicts_quarantined"] == 0
    assert report["missing_classes"] == []

    # Raw immutability check
    after_raw = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*.png")}
    assert before_raw == after_raw

    # Clean manifest check
    with (out_dir / "clean_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 46
    assert {int(r["label"]) for r in rows} == set(range(46))
    assert all(r["writer_id"] == "" for r in rows)
    assert len({r["sample_id"] for r in rows}) == 46
    assert len({r["pixel_sha256"] for r in rows}) == 46

    wo_rows = [r for r in rows if r["source_label"] == "0xa6"]
    assert len(wo_rows) == 1
    assert int(wo_rows[0]["label"]) == 44
    assert wo_rows[0]["character"] == "を"

    assert map_path.is_file()
    assert (out_dir / "spotcheck_confusable.png").is_file()
    assert (out_dir / "isolated_conflicts.csv").is_file()


def test_same_class_pixel_duplicate_detected_across_different_png_compressions(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    first = _write_synthetic_png(raw / "0xb1/000001.png", fg_pos=(12, 34), compress_level=0)
    second = _write_synthetic_png(raw / "0xb1/000002.png", fg_pos=(12, 34), compress_level=9)
    assert (
        hashlib.sha256(first.read_bytes()).hexdigest()
        != hashlib.sha256(second.read_bytes()).hexdigest()
    ), "Fixture must differ in PNG container bytes while sharing identical pixels"

    out_dir = tmp_path / "clean"
    map_path = tmp_path / "manifests/label_mapping.json"
    report = cleaning.clean_png_dataset(
        raw,
        out_dir,
        mapping_output=map_path,
        dataset_version="dup-test-v1",
        source_version="raw-v1",
        require_complete_classes=False,
    )

    assert report["seen"] == 2
    assert report["retained_clean"] == 1
    assert report["same_class_pixel_duplicates_dropped"] == 1
    assert report["same_class_duplicate_group_count"] == 1

    with (out_dir / "clean_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["source_record_id"] == "0xb1/000001.png"

    rejected = [
        json.loads(line)
        for line in (out_dir / "rejected_records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rejected) == 1
    assert rejected[0]["reason"] == "same_class_pixel_duplicate"
    assert rejected[0]["source_record_id"] == "0xb1/000002.png"
    assert rejected[0]["kept_source_record_id"] == "0xb1/000001.png"


def test_cross_class_pixel_conflict_quarantines_all_conflicting_samples(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    # Identical pixels placed under two different Hiragana folders (0xb1 'あ' and 0xb5 'お')
    _write_synthetic_png(raw / "0xb1/000001.png", fg_pos=(20, 20), compress_level=1)
    _write_synthetic_png(raw / "0xb5/000800.png", fg_pos=(20, 20), compress_level=9)
    # Plus one non-conflicting sample
    _write_synthetic_png(raw / "0xa6/008800.png", fg_pos=(30, 30))

    out_dir = tmp_path / "clean"
    map_path = tmp_path / "manifests/label_mapping.json"
    report = cleaning.clean_png_dataset(
        raw,
        out_dir,
        mapping_output=map_path,
        dataset_version="conflict-test-v1",
        source_version="raw-v1",
        require_complete_classes=False,
    )

    assert report["seen"] == 3
    assert report["retained_clean"] == 1
    assert report["cross_class_pixel_conflicts_quarantined"] == 2
    assert report["conflict_group_count"] == 1
    assert report["release_ready"] is False

    with (out_dir / "clean_manifest.csv").open(encoding="utf-8", newline="") as handle:
        clean_rows = list(csv.DictReader(handle))
    assert [r["source_record_id"] for r in clean_rows] == ["0xa6/008800.png"]

    with (out_dir / "isolated_conflicts.csv").open(encoding="utf-8", newline="") as handle:
        conflicts = list(csv.DictReader(handle))
    assert len(conflicts) == 2
    assert {c["source_record_id"] for c in conflicts} == {
        "0xb1/000001.png",
        "0xb5/000800.png",
    }
    assert all(c["conflicting_source_labels"] == "0xb1,0xb5" for c in conflicts)


def test_blank_low_contrast_unknown_and_corrupt_accounting(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    # 1 valid
    _write_synthetic_png(raw / "0xb1/good.png", fg_pos=(5, 5), bg_val=48, fg_val=240)
    # 1 constant blank (all 240)
    _write_synthetic_png(raw / "0xb1/blank.png", fg_pos=(5, 5), bg_val=240, fg_val=240)
    # 1 low contrast (range 8 < default 16)
    _write_synthetic_png(raw / "0xb1/faint.png", fg_pos=(5, 5), bg_val=100, fg_val=108)
    # 1 corrupt PNG
    corrupt_path = raw / "0xb1/corrupt.png"
    corrupt_path.write_bytes(b"not-a-valid-png")
    # 1 unknown hex folder outside ETL7 codebook
    _write_synthetic_png(raw / "0xaa/mystery.png", fg_pos=(7, 7))
    # 1 excluded diacritic
    _write_synthetic_png(raw / "0xde/dakuten.png", fg_pos=(8, 8))

    out_dir = tmp_path / "clean"
    map_path = tmp_path / "manifests/label_mapping.json"
    report = cleaning.clean_png_dataset(
        raw,
        out_dir,
        mapping_output=map_path,
        dataset_version="accounting-v1",
        source_version="raw-v1",
        require_complete_classes=False,
    )

    assert report["seen"] == 6
    assert report["retained_clean"] == 1
    assert report["blank_or_constant"] == 1
    assert report["low_contrast"] == 1
    assert report["corrupt_or_invalid"] == 1
    assert report["unknown_source_label"] == 1
    assert report["excluded_out_of_scope"] == 1
    total_accounted = (
        report["retained_clean"]
        + report["excluded_out_of_scope"]
        + report["unknown_source_label"]
        + report["corrupt_or_invalid"]
        + report["blank_or_constant"]
        + report["low_contrast"]
        + report["same_class_pixel_duplicates_dropped"]
        + report["cross_class_pixel_conflicts_quarantined"]
    )
    assert total_accounted == report["seen"]
    assert report["release_ready"] is False


def test_reproducibility_path_guards_and_cli_clean_mode(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _populate_all_46_classes(raw)
    _write_synthetic_png(raw / "0xde/009200.png", fg_pos=(60, 60))

    # Output overlap guard
    with pytest.raises(ValueError, match="overlap|source"):
        cleaning.clean_png_dataset(
            raw,
            raw / "nested_clean",
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="v1",
            source_version="s1",
        )

    # First run via CLI --mode clean
    out_a = tmp_path / "clean_a"
    map_a = tmp_path / "manifests_a/label_mapping.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.prepare_dataset",
            "--mode",
            "clean",
            "--source",
            str(raw),
            "--output",
            str(out_a),
            "--mapping-output",
            str(map_a),
            "--dataset-version",
            "synthetic-hiragana46-v1",
            "--source-version",
            "synthetic-raw-v1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    cli_report = json.loads(completed.stdout)
    assert cli_report["release_ready"] is True
    assert cli_report["retained_clean"] == 46

    # Second run via API to compare deterministic artifacts
    out_b = tmp_path / "clean_b"
    map_b = tmp_path / "manifests_b/label_mapping.json"
    api_report = cleaning.clean_png_dataset(
        raw,
        out_b,
        mapping_output=map_b,
        dataset_version="synthetic-hiragana46-v1",
        source_version="synthetic-raw-v1",
    )
    assert (out_a / "clean_manifest.csv").read_bytes() == (
        out_b / "clean_manifest.csv"
    ).read_bytes()
    assert map_a.read_bytes() == map_b.read_bytes()
    assert cli_report["clean_manifest_sha256"] == api_report["clean_manifest_sha256"]
    assert cli_report["label_mapping_sha256"] == api_report["label_mapping_sha256"]

    # Incomplete classes via CLI exits with code 1 (auditable non-release)
    partial_raw = tmp_path / "partial_raw"
    _write_synthetic_png(partial_raw / "0xb1/000001.png", fg_pos=(3, 3))
    incomplete = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.prepare_dataset",
            "--mode",
            "clean",
            "--source",
            str(partial_raw),
            "--output",
            str(tmp_path / "clean_partial"),
            "--mapping-output",
            str(tmp_path / "manifests_partial/label_mapping.json"),
            "--dataset-version",
            "partial-v1",
            "--source-version",
            "raw-v1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert incomplete.returncode == 1
    assert json.loads(incomplete.stdout)["release_ready"] is False


def test_boundary_guards_and_multi_sample_spotcheck(tmp_path: Path) -> None:
    # Missing source
    with pytest.raises(ValueError, match="Source directory"):
        cleaning.clean_png_dataset(
            tmp_path / "missing",
            tmp_path / "out",
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="v1",
            source_version="s1",
        )

    # Empty source
    empty_raw = tmp_path / "empty_raw"
    empty_raw.mkdir()
    with pytest.raises(ValueError, match="no PNG"):
        cleaning.clean_png_dataset(
            empty_raw,
            tmp_path / "out",
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="v1",
            source_version="s1",
        )
    assert not (tmp_path / "out").exists()

    # Invalid parameters
    raw = tmp_path / "raw"
    for idx in range(3):
        _write_synthetic_png(raw / f"0xb1/00000{idx}.png", fg_pos=(idx + 1, 10))

    with pytest.raises(ValueError, match="dataset_version"):
        cleaning.clean_png_dataset(
            raw,
            tmp_path / "out",
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="   ",
            source_version="s1",
        )
    with pytest.raises(ValueError, match="min_dynamic_range"):
        cleaning.clean_png_dataset(
            raw,
            tmp_path / "out",
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="v1",
            source_version="s1",
            min_dynamic_range=0,
        )

    # Mapping output overlap with source
    with pytest.raises(ValueError, match="Mapping output"):
        cleaning.clean_png_dataset(
            raw,
            tmp_path / "out",
            mapping_output=raw / "label_mapping.json",
            dataset_version="v1",
            source_version="s1",
        )

    # Existing output and existing mapping guards leave clean state untouched
    existing_out = tmp_path / "existing_out"
    existing_out.mkdir()
    (existing_out / "keep.txt").write_text("safe", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cleaning.clean_png_dataset(
            raw,
            existing_out,
            mapping_output=tmp_path / "m/label_mapping.json",
            dataset_version="v1",
            source_version="s1",
        )
    assert (existing_out / "keep.txt").read_text(encoding="utf-8") == "safe"

    existing_map = tmp_path / "m/label_mapping.json"
    existing_map.parent.mkdir(parents=True, exist_ok=True)
    existing_map.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        cleaning.clean_png_dataset(
            raw,
            tmp_path / "never_created_out",
            mapping_output=existing_map,
            dataset_version="v1",
            source_version="s1",
            overwrite_mapping=False,
        )
    assert not (tmp_path / "never_created_out").exists()

    # 3 samples in confusable class 0xb1 exercises first/middle/last spotcheck rendering
    report = cleaning.clean_png_dataset(
        raw,
        tmp_path / "spot3_out",
        mapping_output=existing_map,
        dataset_version="v1",
        source_version="s1",
        overwrite_mapping=True,
        require_complete_classes=False,
    )
    assert report["retained_clean"] == 3
    spot_manifest = json.loads(
        (tmp_path / "spot3_out/spotcheck_manifest.json").read_text(encoding="utf-8")
    )
    assert len(spot_manifest[0]["sample_source_record_ids"]) == 3

    # CLI missing --dataset-version in clean mode returns exit code 2 without traceback
    bad_cli = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.prepare_dataset",
            "--mode",
            "clean",
            "--source",
            str(raw),
            "--output",
            str(tmp_path / "cli_bad"),
            "--source-version",
            "s1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 2
    assert "Traceback" not in bad_cli.stderr
