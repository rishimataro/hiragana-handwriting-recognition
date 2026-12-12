"""Acquire an auditable snapshot from the team's local decoded-PNG dataset.

Exports original-resolution pixels, source-label manifest, provenance and errors.
No download, class filtering, character mapping, writer inference, split or training.
"""

import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
from PIL import __version__ as pillow_version

from src.data.etl_parser import PNGRecord, read_png_record

FIELDS = (
    "sample_id",
    "image_path",
    "source_label",
    "source_record_id",
    "writer_id",
    "width",
    "height",
    "mode",
    "sha256",
    "source_sha256",
)


def _validate_inputs(source: Path, output: Path, source_url: str) -> list[Path]:
    """Reject ambiguous/overlapping paths and credentials before creating output."""
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source.name}")
    if source.is_symlink():
        raise ValueError("Source root cannot be a symlink")
    resolved_source = source.resolve()
    if (
        resolved_source == output
        or resolved_source in output.parents
        or output in resolved_source.parents
    ):
        raise ValueError("Output and source trees must not overlap")
    if output.exists():
        raise FileExistsError("Output already exists; choose a new snapshot directory")
    url = urlsplit(source_url)
    if url.scheme not in {"https", "http"} or not url.netloc or url.username or url.password:
        raise ValueError("Source URL must be HTTP(S) without credentials")
    files = sorted(
        (p for p in resolved_source.rglob("*") if p.suffix.lower() == ".png"),
        key=lambda p: p.relative_to(resolved_source).as_posix(),
    )
    if not files:
        raise ValueError("Source contains no PNG records")
    return files


def _export_record(record: PNGRecord, output: Path) -> dict:
    """Save a new PNG with the exact decoded pixels, plus a new manifest row."""
    relative = Path("images") / record.source_label / f"{record.sample_id}.png"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        Image.frombytes(record.mode, (record.width, record.height), record.pixels).save(
            handle, format="PNG"
        )
    return {
        "sample_id": record.sample_id,
        "image_path": relative.as_posix(),
        "source_label": record.source_label,
        "source_record_id": record.source_record_id,
        "writer_id": record.writer_id,
        "width": record.width,
        "height": record.height,
        "mode": record.mode,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "source_sha256": record.sha256,
    }


def _write_preview(output: Path, samples: dict[str, PNGRecord]) -> None:
    """Write a labelled contact sheet; preview resizing never touches dataset pixels."""
    if not samples:
        return
    columns, cell_width, cell_height = 8, 128, 150
    rows = (len(samples) + columns - 1) // columns
    canvas = Image.new("L", (columns * cell_width, rows * cell_height), 255)
    draw = ImageDraw.Draw(canvas)
    for index, (label, record) in enumerate(sorted(samples.items())):
        x, y = (index % columns) * cell_width, (index // columns) * cell_height
        image = Image.frombytes("L", (record.width, record.height), record.pixels)
        canvas.paste(image.resize((128, 126), Image.Resampling.NEAREST), (x, y + 20))
        draw.text((x + 4, y + 3), label, fill=0)
    canvas.save(output / "preview.png")


def _write_json(path: Path, value: dict) -> None:
    """Serialize metadata deterministically apart from explicitly recorded run time."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_metadata(output: Path, rows: list[dict], errors: list[dict], metadata: dict) -> dict:
    """Write manifest, error accounting, content fingerprint and provenance."""
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "errors.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in errors),
        encoding="utf-8",
    )
    inventory = [[row["source_record_id"], row["source_sha256"]] for row in rows]
    fingerprint = hashlib.sha256(
        json.dumps(inventory, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    summary = {
        "seen": len(rows) + len(errors),
        "decoded": len(rows),
        "errors": len(errors),
        "class_counts": dict(sorted(Counter(row["source_label"] for row in rows).items())),
        "source_snapshot_sha256": fingerprint,
        "fingerprint_complete": not errors,
        "fingerprint_scope": "successfully decoded source files, sorted by relative path",
        "manifest_sha256": hashlib.sha256((output / "manifest.csv").read_bytes()).hexdigest(),
    }
    _write_json(output / "summary.json", summary)
    _write_json(output / "provenance.json", {**metadata, **summary})
    return summary


def acquire_png_dataset(
    source: str | Path,
    output: str | Path,
    *,
    source_url: str,
    source_version: str,
    usage_note: str,
) -> dict:
    """Export one new snapshot, logging invalid records without altering source files.

    Input: local PNG class folders and explicit provenance, not an ETL binary file.
    Output: summary; nonzero errors means the snapshot is incomplete, not a release.
    """
    if not source_version.strip() or not usage_note.strip():
        raise ValueError("Source version and usage note must be nonempty")
    source_path = Path(source).absolute()
    output_path = Path(output).resolve()
    files = _validate_inputs(source_path, output_path, source_url)
    source_path = source_path.resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    rows, errors, preview = [], [], {}
    for path in files:
        try:
            record = read_png_record(path, source_path)
        except ValueError as exc:
            errors.append(
                {"source_record_id": path.relative_to(source_path).as_posix(), "error": str(exc)}
            )
            continue
        rows.append(_export_record(record, output_path))
        preview.setdefault(record.source_label, record)
    metadata = {
        "schema_version": 1,
        "source_kind": "decoded_png_directory",
        "source_url": source_url,
        "source_version": source_version,
        "usage_note": usage_note,
        "writer_metadata": "not_provided",
        "original_binary_metadata": "not_provided",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pillow_version": pillow_version,
        "source_dimensions": [64, 63],
        "source_mode": "L",
        "upstream_reference": "https://etlcdb.db.aist.go.jp/the-etl-character-database/",
        "mapping_status": "source folder labels preserved; no training label mapping",
    }
    _write_preview(output_path, preview)
    return _write_metadata(output_path, rows, errors, metadata)
