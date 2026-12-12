"""Acquisition integration/CLI tests use only small synthetic PNG fixtures."""

import csv
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image


def raw_fixture(root: Path) -> None:
    """Make two source classes with known asymmetric pixels."""
    for label, pixel in (("0xa6", 16), ("0xb1", 128)):
        path = root / label / "1.png"
        path.parent.mkdir(parents=True)
        image = Image.new("L", (64, 63), 240)
        image.putpixel((1, 2), pixel)
        image.save(path)


def acquire(source, output, **kwargs):
    """Exercise the production acquisition API, never a mock pipeline."""
    module = importlib.import_module("src.data.acquisition")
    return module.acquire_png_dataset(
        source,
        output,
        source_url="https://example.com/team-source",
        source_version="synthetic-v1",
        usage_note="Synthetic test fixtures, not ETL data.",
        **kwargs,
    )


def test_export_preserves_pixels_raw_labels_and_missing_writer(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    raw_fixture(source)
    original = {p.relative_to(source): p.read_bytes() for p in source.rglob("*.png")}
    summary = acquire(source, output)
    assert (summary["seen"], summary["decoded"], summary["errors"]) == (2, 2, 0)
    with (output / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["source_label"] for row in rows] == ["0xa6", "0xb1"]
    assert all(row["writer_id"] == "" for row in rows)
    assert "label" not in rows[0], "DATA-01 must not invent training class indices"
    for row, expected in zip(rows, [16, 128], strict=True):
        image_path = output / row["image_path"]
        with Image.open(image_path) as image:
            assert image.size == (64, 63)
            assert image.mode == "L"
            assert image.getpixel((1, 2)) == expected
            assert image.getpixel((0, 0)) == 240
        assert row["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
        raw_path = Path(row["source_record_id"])
        assert row["source_sha256"] == hashlib.sha256(original[raw_path]).hexdigest()
    assert original == {p.relative_to(source): p.read_bytes() for p in source.rglob("*.png")}
    assert (output / "errors.jsonl").read_text() == ""
    assert (output / "preview.png").is_file()
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["source_kind"] == "decoded_png_directory"
    assert provenance["source_url"] == "https://example.com/team-source"
    assert provenance["writer_metadata"] == "not_provided"
    assert provenance["source_version"] == "synthetic-v1"


def test_manifest_and_source_fingerprint_are_reproducible(tmp_path):
    source = tmp_path / "raw"
    raw_fixture(source)
    a, b = tmp_path / "first", tmp_path / "second"
    first = acquire(source, a)
    second = acquire(source, b)
    assert (a / "manifest.csv").read_bytes() == (b / "manifest.csv").read_bytes()
    assert first["source_snapshot_sha256"] == second["source_snapshot_sha256"]
    assert first["manifest_sha256"] == second["manifest_sha256"]


def test_corrupt_record_is_accounted_for_and_logged(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    raw_fixture(source)
    (source / "0xa6/broken.png").write_bytes(b"corrupted")
    summary = acquire(source, output)
    assert (summary["seen"], summary["decoded"], summary["errors"]) == (3, 2, 1)
    errors = [json.loads(line) for line in (output / "errors.jsonl").read_text().splitlines()]
    assert errors[0]["source_record_id"] == "0xa6/broken.png"
    assert "broken.png" in errors[0]["error"]
    assert summary["fingerprint_complete"] is False


def test_all_bad_records_still_produce_auditable_error_counts(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    (source / "broken.png").write_bytes(b"broken")
    summary = acquire(source, tmp_path / "output")
    assert (summary["seen"], summary["decoded"], summary["errors"]) == (1, 0, 1)
    assert not (tmp_path / "output/preview.png").exists()


@pytest.mark.parametrize("relative", [".", "new-output", "0xa6/new-output"])
def test_output_cannot_be_within_source_tree(tmp_path, relative):
    source = tmp_path / "raw"
    raw_fixture(source)
    with pytest.raises(ValueError, match="overlap|source"):
        acquire(source, source / relative)
    assert len(list(source.rglob("*.png"))) == 2


def test_output_parent_cannot_contain_source(tmp_path):
    source = tmp_path / "output/raw"
    raw_fixture(source)
    with pytest.raises(ValueError, match="overlap|source"):
        acquire(source, tmp_path / "output")


def test_existing_output_is_never_overwritten(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    raw_fixture(source)
    output.mkdir()
    sentinel = output / "notes.txt"
    sentinel.write_text("keep me")
    with pytest.raises(FileExistsError):
        acquire(source, output)
    assert sentinel.read_text() == "keep me"


def test_empty_source_fails_before_creating_output(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    source.mkdir()
    with pytest.raises(ValueError, match="PNG|empty"):
        acquire(source, output)
    assert not output.exists()


def test_missing_source_fails_before_creating_output(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError), match="source|raw"):
        acquire(tmp_path / "raw", tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_source_credentials_are_not_saved_in_provenance(tmp_path):
    source = tmp_path / "raw"
    raw_fixture(source)
    module = importlib.import_module("src.data.acquisition")
    with pytest.raises(ValueError, match="URL|credentials"):
        module.acquire_png_dataset(
            source,
            tmp_path / "output",
            source_url="https://user:secret@example.com/raw",
            source_version="fixture",
            usage_note="fixture",
        )


def run_cli(source, output):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.prepare_dataset",
            "--source",
            str(source),
            "--output",
            str(output),
            "--source-url",
            "https://example.com/source",
            "--source-version",
            "synthetic-v1",
            "--usage-note",
            "Synthetic test images.",
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_end_to_end_exports_real_fixture_images(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    raw_fixture(source)
    completed = run_cli(source, output)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["decoded"] == 2
    assert (output / "manifest.csv").is_file()


def test_cli_exits_nonzero_for_corrupt_records(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "output"
    raw_fixture(source)
    (source / "0xa6/broken.png").write_bytes(b"broken")
    completed = run_cli(source, output)
    assert completed.returncode == 1
    assert json.loads(completed.stdout)["errors"] == 1


def test_cli_reports_invalid_input_without_traceback(tmp_path):
    completed = run_cli(tmp_path / "missing", tmp_path / "output")
    assert completed.returncode == 2
    assert "Traceback" not in completed.stderr
    assert "source" in completed.stderr.lower()


def test_source_alias_cannot_bypass_output_overlap_guard(tmp_path):
    source = tmp_path / "raw"
    raw_fixture(source)
    (tmp_path / "alias").mkdir()
    alias = tmp_path / "alias/../raw"
    with pytest.raises(ValueError, match="overlap|source"):
        acquire(alias, source / "accidental-output")
    assert not (source / "accidental-output").exists()
