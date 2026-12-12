"""Clean the ETL7 PNG dataset to 46 basic Hiragana classes with pixel-level auditing.

Responsibilities:
- Keep raw data immutable; verify every candidate PNG via src.data.etl_parser.read_png_record.
- Exclude out-of-scope diacritic folders (0xde, 0xdf) and reject unknown source labels.
- Reject corrupt PNGs, constant/blank images, and below-threshold contrast images.
- Deduplicate exact decoded-pixel duplicates within the same class deterministically.
- Quarantine all members of any cross-class decoded-pixel conflict into isolated_conflicts.csv.
- Preserve writer_id as empty/null (never inferred from sequential filenames).
- Export clean 64x63 grayscale PNGs, clean_manifest.csv, label_mapping.json,
  cleaning_report.json, rejected_records.jsonl, and spotcheck_confusable.png.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw
from PIL import __version__ as pillow_version

from src.data.etl_parser import PNGRecord, read_png_record
from src.data.label_mapping import (
    ClassEntry,
    LabelMapping,
    build_etl7_hiragana_mapping,
    write_label_mapping,
)

CLEAN_MANIFEST_FIELDS = (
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
)

CONFLICT_FIELDS = (
    "conflict_group_id",
    "pixel_sha256",
    "sample_id",
    "source_record_id",
    "source_label",
    "mapped_label",
    "mapped_character",
    "source_sha256",
    "conflicting_source_labels",
)

CONFUSABLE_HIRAGANA_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("a_vs_o", ("0xb1", "0xb5")),
    ("i_vs_ri", ("0xb2", "0xd8")),
    ("u_vs_tsu_vs_shi", ("0xb3", "0xc2", "0xbc")),
    ("ki_vs_sa", ("0xb7", "0xbb")),
    ("ku_vs_he", ("0xb8", "0xcd")),
    ("ke_vs_ha_vs_ho", ("0xb9", "0xca", "0xce")),
    ("chi_vs_ra", ("0xc1", "0xd7")),
    ("nu_vs_me", ("0xc7", "0xd2")),
    ("ne_vs_re_vs_wa", ("0xc8", "0xda", "0xdc")),
    ("ru_vs_ro", ("0xd9", "0xdb")),
    ("wo_vs_n", ("0xa6", "0xdd")),
)

_HEX_FOLDER_RE = re.compile(r"^0x[0-9a-fA-F]{2}$")


def compute_pixel_sha256(record: PNGRecord) -> str:
    """Compute SHA256 over image geometry/mode and raw decoded pixels (container-independent)."""
    header = f"{record.width}x{record.height}:{record.mode}\0".encode("ascii")
    return hashlib.sha256(header + record.pixels).hexdigest()


def _trees_overlap(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def _validate_clean_paths(
    source: Path,
    output: Path,
    mapping_output: Path,
    *,
    overwrite_mapping: bool,
) -> list[Path]:
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source.name}")
    if source.is_symlink():
        raise ValueError("Source root cannot be a symlink")
    resolved_source = source.resolve()
    if _trees_overlap(resolved_source, output):
        raise ValueError("Clean output and source trees must not overlap")
    if _trees_overlap(resolved_source, mapping_output):
        raise ValueError("Mapping output must not lie inside or overlap source tree")
    if output.exists():
        raise FileExistsError("Clean output already exists; choose a new directory")
    if mapping_output.exists() and not overwrite_mapping:
        raise FileExistsError(
            f"Label mapping already exists: {mapping_output}; pass overwrite_mapping=True to replace"
        )
    files = sorted(
        (p for p in resolved_source.rglob("*") if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.relative_to(resolved_source).as_posix(),
    )
    if not files:
        raise ValueError("Source contains no PNG records")
    return files


def _export_clean_record(
    record: PNGRecord,
    entry: ClassEntry,
    pixel_digest: str,
    output: Path,
) -> dict[str, Any]:
    relative = Path("images") / entry.source_code / f"{record.sample_id}.png"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        Image.frombytes(record.mode, (record.width, record.height), record.pixels).save(
            handle, format="PNG"
        )
    return {
        "sample_id": record.sample_id,
        "image_path": relative.as_posix(),
        "label": entry.index,
        "character": entry.character,
        "source_label": entry.source_code,
        "source_record_id": record.source_record_id,
        "writer_id": "" if record.writer_id is None else record.writer_id,
        "width": record.width,
        "height": record.height,
        "mode": record.mode,
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "source_sha256": record.sha256,
        "pixel_sha256": pixel_digest,
    }


def _write_spotcheck(
    output: Path,
    mapping: LabelMapping,
    retained_by_code: dict[str, list[PNGRecord]],
) -> list[dict[str, Any]]:
    """Render a visual verification sheet for confusable Hiragana groups."""
    rows_spec: list[tuple[str, ClassEntry, list[PNGRecord]]] = []
    manifest_entries: list[dict[str, Any]] = []
    for group_name, codes in CONFUSABLE_HIRAGANA_GROUPS:
        for code in codes:
            samples = retained_by_code.get(code, [])
            if not samples:
                continue
            entry = mapping.source_to_entry(code)
            picks = [samples[0]]
            if len(samples) >= 3:
                picks.append(samples[len(samples) // 2])
            if len(samples) >= 2:
                picks.append(samples[-1])
            rows_spec.append((group_name, entry, picks))
            manifest_entries.append(
                {
                    "group": group_name,
                    "label": entry.index,
                    "character": entry.character,
                    "unicode": entry.unicode,
                    "romaji": entry.romaji,
                    "source_code": entry.source_code,
                    "sample_source_record_ids": [rec.source_record_id for rec in picks],
                }
            )

    if not rows_spec:
        return []

    cols = 3
    cols_per_row = 2
    tile_w = 180 + cols * 68
    tile_h = 92
    grid_rows = (len(rows_spec) + cols_per_row - 1) // cols_per_row
    canvas = Image.new("L", (cols_per_row * tile_w, grid_rows * tile_h), 255)
    draw = ImageDraw.Draw(canvas)

    for idx, (group_name, entry, picks) in enumerate(rows_spec):
        gx = (idx % cols_per_row) * tile_w
        gy = (idx // cols_per_row) * tile_h
        header_top = f"[{group_name}]"
        header_mid = f"label={entry.index:02d} ({entry.romaji})"
        header_bot = f"{entry.source_code} {entry.unicode}"
        draw.text((gx + 6, gy + 10), header_top, fill=0)
        draw.text((gx + 6, gy + 28), header_mid, fill=0)
        draw.text((gx + 6, gy + 46), header_bot, fill=0)
        for j, rec in enumerate(picks):
            glyph = Image.frombytes("L", (rec.width, rec.height), rec.pixels)
            canvas.paste(glyph, (gx + 172 + j * 68, gy + 14))

    canvas.save(output / "spotcheck_confusable.png", format="PNG")
    (output / "spotcheck_manifest.json").write_text(
        json.dumps(manifest_entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_entries


def clean_png_dataset(
    source: str | Path,
    output: str | Path,
    *,
    mapping_output: str | Path,
    dataset_version: str,
    source_version: str,
    min_dynamic_range: int = 16,
    overwrite_mapping: bool = False,
    require_complete_classes: bool = True,
) -> dict[str, Any]:
    """Filter ETL7 PNGs to 46 basic Hiragana classes, deduplicate by pixels, and isolate conflicts."""
    if not dataset_version.strip() or not source_version.strip():
        raise ValueError("dataset_version and source_version must be nonempty")
    if min_dynamic_range < 1:
        raise ValueError("min_dynamic_range must be >= 1")

    source_path = Path(source).absolute()
    output_path = Path(output).resolve()
    mapping_path = Path(mapping_output).resolve()
    files = _validate_clean_paths(
        source_path,
        output_path,
        mapping_path,
        overwrite_mapping=overwrite_mapping,
    )
    resolved_source = source_path.resolve()
    mapping = build_etl7_hiragana_mapping(
        dataset_version=dataset_version.strip(),
        source_version=source_version.strip(),
    )

    excluded_by_code: Counter[str] = Counter()
    unknown_count = 0
    corrupt_count = 0
    blank_count = 0
    low_contrast_count = 0
    rejected_logs: list[dict[str, Any]] = []
    pixel_groups: dict[str, list[tuple[PNGRecord, ClassEntry]]] = defaultdict(list)
    decoded_inventory: list[list[str]] = []

    for file_path in files:
        rel_posix = file_path.relative_to(resolved_source).as_posix()
        rel_parts = file_path.relative_to(resolved_source).parts
        if len(rel_parts) == 2 and _HEX_FOLDER_RE.fullmatch(rel_parts[0]):
            folder_code = rel_parts[0].lower()
            if mapping.is_excluded_source_code(folder_code):
                excluded_by_code[folder_code] += 1
                rejected_logs.append(
                    {
                        "source_record_id": rel_posix,
                        "source_label": folder_code,
                        "reason": "out_of_scope",
                        "detail": mapping.excluded_reason(folder_code),
                    }
                )
                continue
            try:
                entry = mapping.source_to_entry(folder_code)
            except KeyError:
                unknown_count += 1
                rejected_logs.append(
                    {
                        "source_record_id": rel_posix,
                        "source_label": folder_code,
                        "reason": "unknown_source_label",
                        "detail": f"Hex folder {folder_code} is not in the ETL7 48-code specification",
                    }
                )
                continue
        else:
            entry = None

        try:
            record = read_png_record(file_path, resolved_source)
        except ValueError as exc:
            corrupt_count += 1
            rejected_logs.append(
                {
                    "source_record_id": rel_posix,
                    "reason": "corrupt_or_invalid",
                    "detail": str(exc),
                }
            )
            continue

        assert entry is not None
        decoded_inventory.append([record.source_record_id, record.sha256])
        mn, mx = min(record.pixels), max(record.pixels)
        dyn_range = mx - mn
        if dyn_range == 0:
            blank_count += 1
            rejected_logs.append(
                {
                    "source_record_id": record.source_record_id,
                    "source_label": entry.source_code,
                    "reason": "blank_or_constant",
                    "detail": f"Constant pixel intensity {mn}",
                }
            )
            continue
        if dyn_range < min_dynamic_range:
            low_contrast_count += 1
            rejected_logs.append(
                {
                    "source_record_id": record.source_record_id,
                    "source_label": entry.source_code,
                    "reason": "low_contrast",
                    "detail": f"Dynamic range {dyn_range} < {min_dynamic_range}",
                }
            )
            continue

        digest = compute_pixel_sha256(record)
        pixel_groups[digest].append((record, entry))

    # Deduplicate same-class exact pixel matches and quarantine cross-class conflicts
    retained_items: list[tuple[PNGRecord, ClassEntry, str]] = []
    conflict_rows: list[dict[str, Any]] = []
    same_class_dups_dropped = 0
    same_class_dup_groups = 0
    cross_class_quarantined = 0
    conflict_group_count = 0

    for pixel_digest, members in sorted(
        pixel_groups.items(), key=lambda kv: kv[1][0][0].source_record_id
    ):
        distinct_codes = sorted({entry.source_code for _, entry in members})
        if len(distinct_codes) > 1:
            conflict_group_count += 1
            group_id = f"conflict_{conflict_group_count:04d}"
            joined_codes = ",".join(distinct_codes)
            for rec, entry in members:
                cross_class_quarantined += 1
                conflict_rows.append(
                    {
                        "conflict_group_id": group_id,
                        "pixel_sha256": pixel_digest,
                        "sample_id": rec.sample_id,
                        "source_record_id": rec.source_record_id,
                        "source_label": entry.source_code,
                        "mapped_label": entry.index,
                        "mapped_character": entry.character,
                        "source_sha256": rec.sha256,
                        "conflicting_source_labels": joined_codes,
                    }
                )
                rejected_logs.append(
                    {
                        "source_record_id": rec.source_record_id,
                        "source_label": entry.source_code,
                        "reason": "cross_class_pixel_conflict",
                        "pixel_sha256": pixel_digest,
                        "conflicting_source_labels": distinct_codes,
                    }
                )
            continue

        canonical_rec, canonical_entry = members[0]
        retained_items.append((canonical_rec, canonical_entry, pixel_digest))
        if len(members) > 1:
            same_class_dup_groups += 1
            for dup_rec, dup_entry in members[1:]:
                same_class_dups_dropped += 1
                rejected_logs.append(
                    {
                        "source_record_id": dup_rec.source_record_id,
                        "source_label": dup_entry.source_code,
                        "reason": "same_class_pixel_duplicate",
                        "pixel_sha256": pixel_digest,
                        "kept_sample_id": canonical_rec.sample_id,
                        "kept_source_record_id": canonical_rec.source_record_id,
                    }
                )

    retained_items.sort(key=lambda item: item[0].source_record_id)
    output_path.mkdir(parents=True, exist_ok=False)

    mapping_sha256 = write_label_mapping(
        mapping,
        mapping_path,
        overwrite=overwrite_mapping,
    )
    snapshot_mapping_copy = output_path / "label_mapping.json"
    if snapshot_mapping_copy.resolve() != mapping_path:
        write_label_mapping(mapping, snapshot_mapping_copy, overwrite=False)

    manifest_rows: list[dict[str, Any]] = []
    retained_by_code: dict[str, list[PNGRecord]] = defaultdict(list)
    per_class_counter: Counter[int] = Counter()

    for rec, entry, pixel_digest in retained_items:
        manifest_rows.append(_export_clean_record(rec, entry, pixel_digest, output_path))
        retained_by_code[entry.source_code].append(rec)
        per_class_counter[entry.index] += 1

    clean_manifest_path = output_path / "clean_manifest.csv"
    with clean_manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLEAN_MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_rows)

    conflicts_path = output_path / "isolated_conflicts.csv"
    with conflicts_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CONFLICT_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(conflict_rows)

    rejected_logs.sort(key=lambda item: str(item.get("source_record_id", "")))
    (output_path / "rejected_records.jsonl").write_text(
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in rejected_logs
        ),
        encoding="utf-8",
    )

    spotcheck_entries = _write_spotcheck(output_path, mapping, retained_by_code)

    missing_classes = [
        {
            "index": entry.index,
            "character": entry.character,
            "source_code": entry.source_code,
        }
        for entry in mapping.classes
        if per_class_counter[entry.index] == 0
    ]
    per_class_counts = {
        f"{entry.index:02d}_{entry.character}_{entry.source_code}": per_class_counter[entry.index]
        for entry in mapping.classes
    }

    in_scope_fingerprint = hashlib.sha256(
        json.dumps(decoded_inventory, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    clean_manifest_sha256 = hashlib.sha256(clean_manifest_path.read_bytes()).hexdigest()

    excluded_total = sum(excluded_by_code.values())
    seen_total = len(files)
    accounted_total = (
        len(manifest_rows)
        + excluded_total
        + unknown_count
        + corrupt_count
        + blank_count
        + low_contrast_count
        + same_class_dups_dropped
        + cross_class_quarantined
    )
    if accounted_total != seen_total:
        raise RuntimeError(
            f"Cleaning accounting mismatch: seen={seen_total}, accounted={accounted_total}"
        )

    classes_ok = (not missing_classes) if require_complete_classes else True
    release_ready = (
        classes_ok
        and len(manifest_rows) > 0
        and unknown_count == 0
        and corrupt_count == 0
        and cross_class_quarantined == 0
    )

    report: dict[str, Any] = {
        "schema_version": 1,
        "dataset_version": mapping.dataset_version,
        "source_version": mapping.source_version,
        "encoding_standard": mapping.encoding_standard,
        "class_order": mapping.class_order,
        "num_classes": mapping.num_classes,
        "min_dynamic_range": min_dynamic_range,
        "seen": seen_total,
        "retained_clean": len(manifest_rows),
        "excluded_out_of_scope": excluded_total,
        "excluded_by_code": dict(sorted(excluded_by_code.items())),
        "unknown_source_label": unknown_count,
        "corrupt_or_invalid": corrupt_count,
        "blank_or_constant": blank_count,
        "low_contrast": low_contrast_count,
        "same_class_pixel_duplicates_dropped": same_class_dups_dropped,
        "same_class_duplicate_group_count": same_class_dup_groups,
        "cross_class_pixel_conflicts_quarantined": cross_class_quarantined,
        "conflict_group_count": conflict_group_count,
        "missing_classes": missing_classes,
        "all_46_classes_present": not missing_classes,
        "release_ready": release_ready,
        "writer_metadata": "not_provided",
        "per_class_counts": per_class_counts,
        "spotcheck_groups_rendered": len(spotcheck_entries),
        "in_scope_decoded_source_sha256": in_scope_fingerprint,
        "label_mapping_path": Path(mapping_output).as_posix(),
        "label_mapping_sha256": mapping_sha256,
        "clean_manifest_sha256": clean_manifest_sha256,
        "python_version": platform.python_version(),
        "pillow_version": pillow_version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_path / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
