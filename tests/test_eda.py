"""Unit and integration tests for DATA-03 clean-manifest Exploratory Data Analysis."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from src.data import cleaning, eda, label_mapping


def _write_glyph_png(
    path: Path,
    *,
    box: tuple[int, int, int, int] = (20, 18, 44, 45),
    bg_val: int = 48,
    fg_val: int = 240,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("L", (64, 63), bg_val)
    x0, y0, x1, y1 = box
    ImageDraw.Draw(image).rectangle([x0, y0, x1 - 1, y1 - 1], fill=fg_val)
    image.save(path, format="PNG")
    return path


def _build_clean_fixture(tmp_path: Path, *, extra_in_class0: int = 0) -> tuple[Path, Path]:
    """Build a real 46-class clean snapshot fixture via DATA-02 clean_png_dataset."""
    raw = tmp_path / "raw"
    mapping = label_mapping.build_etl7_hiragana_mapping(
        dataset_version="eda-fixture-v1",
        source_version="raw-fixture-v1",
    )
    for entry in mapping.classes:
        count = 3 + (extra_in_class0 if entry.index == 0 else 0)
        for k in range(count):
            x0 = 10 + (entry.index % 20) + k
            y0 = 10 + ((entry.index // 20) * 6) + k
            _write_glyph_png(
                raw / entry.source_code / f"{k:06d}.png",
                box=(x0, y0, x0 + 10, y0 + 12),
            )
    # Also include 1 excluded diacritic so cleaning_report records exclusions
    _write_glyph_png(raw / "0xde/009200.png", box=(25, 10, 32, 20))

    clean_dir = tmp_path / "clean_v1"
    map_path = tmp_path / "manifests/label_mapping.json"
    cleaning.clean_png_dataset(
        raw,
        clean_dir,
        mapping_output=map_path,
        dataset_version="eda-fixture-v1",
        source_version="raw-fixture-v1",
    )
    return clean_dir, map_path


def test_eda_reads_clean_manifest_and_bar_sum_equals_manifest_rows(tmp_path: Path) -> None:
    clean_dir, map_path = _build_clean_fixture(tmp_path, extra_in_class0=2)
    out_metrics = tmp_path / "artifacts/metrics/data03"
    out_figures = tmp_path / "artifacts/figures/data03"

    summary = eda.run_clean_dataset_eda(
        clean_dir=clean_dir,
        mapping_path=map_path,
        metrics_dir=out_metrics,
        figures_dir=out_figures,
        seed=42,
        samples_per_class=2,
    )

    expected_rows = 46 * 3 + 2
    assert summary["manifest_row_count"] == expected_rows
    assert summary["bar_chart_total_count"] == expected_rows
    assert sum(item["count"] for item in summary["per_class_stats"]) == expected_rows
    assert len(summary["per_class_stats"]) == 46

    assert summary["class_balance"]["min_count"] == 3
    assert summary["class_balance"]["max_count"] == 5
    assert summary["class_balance"]["max_minus_min"] == 2
    assert summary["class_balance"]["is_exact_balanced"] is False
    assert summary["image_geometry"]["dimensions"] == {"64x63": expected_rows}
    assert summary["image_geometry"]["modes"] == {"L": expected_rows}

    # Exclusions read from sibling cleaning_report.json
    assert summary["cleaning_audit"]["available"] is True
    assert summary["cleaning_audit"]["excluded_out_of_scope"] == 1
    assert summary["cleaning_audit"]["corrupt_or_invalid"] == 0
    assert summary["cleaning_audit"]["blank_or_constant"] == 0

    # Writer coverage accurately reflects missing writer IDs
    assert summary["writer_coverage"]["writer_metadata_available"] is False
    assert summary["writer_coverage"]["rows_with_writer_id"] == 0
    assert summary["writer_coverage"]["unique_writers"] == 0

    # Polarity & stroke quality checks
    assert (
        summary["stroke_and_polarity"]["inferred_polarity"]
        == "bright_foreground_on_dark_background"
    )
    assert (
        summary["stroke_and_polarity"]["global_corner_bg_mean"]
        < summary["stroke_and_polarity"]["global_max_mean"]
    )
    assert len(summary["top_confusable_mean_glyph_pairs"]) >= 5

    # Output files exist and are non-empty
    assert (out_metrics / "eda_summary.json").is_file()
    assert (out_metrics / "per_class_eda_stats.csv").is_file()
    for fig_name in (
        "class_distribution_bar.png",
        "representative_samples_grid.png",
        "class_mean_glyphs_grid.png",
        "confusable_pairs_grid.png",
    ):
        fig_path = out_figures / fig_name
        assert fig_path.is_file()
        with Image.open(fig_path) as img:
            assert img.width > 200 and img.height > 200


def test_seeded_sampling_is_reproducible_and_varies_across_seeds(tmp_path: Path) -> None:
    clean_dir, map_path = _build_clean_fixture(tmp_path, extra_in_class0=3)

    run_a = eda.run_clean_dataset_eda(
        clean_dir=clean_dir,
        mapping_path=map_path,
        metrics_dir=tmp_path / "m_a",
        figures_dir=tmp_path / "f_a",
        seed=42,
        samples_per_class=2,
    )
    run_b = eda.run_clean_dataset_eda(
        clean_dir=clean_dir,
        mapping_path=map_path,
        metrics_dir=tmp_path / "m_b",
        figures_dir=tmp_path / "f_b",
        seed=42,
        samples_per_class=2,
    )
    run_c = eda.run_clean_dataset_eda(
        clean_dir=clean_dir,
        mapping_path=map_path,
        metrics_dir=tmp_path / "m_c",
        figures_dir=tmp_path / "f_c",
        seed=99,
        samples_per_class=2,
    )

    assert run_a["sampled_ids_by_class"] == run_b["sampled_ids_by_class"]
    assert run_a["sampled_ids_by_class"] != run_c["sampled_ids_by_class"]


def test_eda_rejects_corrupt_manifest_label_mismatch_and_path_escape(tmp_path: Path) -> None:
    clean_dir, map_path = _build_clean_fixture(tmp_path)
    manifest_path = clean_dir / "clean_manifest.csv"
    original_text = manifest_path.read_text(encoding="utf-8")

    # Tamper character in row 1 (which starts with 0xa6 'を') so it mismatches label_mapping.json
    lines = original_text.splitlines()
    cols = lines[1].split(",")
    cols[3] = "あ" if cols[3] != "あ" else "ん"
    tampered_row = ",".join(cols)
    manifest_path.write_text(
        "\n".join([lines[0], tampered_row, *lines[2:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="character|mapping|mismatch"):
        eda.run_clean_dataset_eda(
            clean_dir=clean_dir,
            mapping_path=map_path,
            metrics_dir=tmp_path / "m_bad1",
            figures_dir=tmp_path / "f_bad1",
        )

    # Tamper image_path to attempt '../' escape
    escaped_row = lines[1].replace("images/", "../outside/")
    manifest_path.write_text(
        "\n".join([lines[0], escaped_row, *lines[2:]]) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="outside|escape|path"):
        eda.run_clean_dataset_eda(
            clean_dir=clean_dir,
            mapping_path=map_path,
            metrics_dir=tmp_path / "m_bad2",
            figures_dir=tmp_path / "f_bad2",
        )
