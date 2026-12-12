"""Deterministic train/validation/test manifest splitting with leakage checks (DATA-05).

Reads clean_manifest.csv (DATA-02) and canonical label_mapping.json, splits records into
disjoint train.csv, validation.csv, and test.csv manifests, and outputs split_report.json.
Supports stratified class-balanced splitting (70/15/15, seed=42) and optional writer_group
splitting when writer_id metadata is present.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from src.data.label_mapping import load_label_mapping

SPLIT_FIELDS = ("sample_id", "image_path", "label", "writer_id", "source_record_id")
SPLIT_NAMES = ("train", "validation", "test")
_SUPPORTED_METHODS = frozenset({"stratified", "writer_group"})


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for deterministic reproducible dataset splitting."""

    method: Literal["stratified", "writer_group"] = "stratified"
    seed: int = 42
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    require_all_classes_in_each_split: bool = True
    overwrite: bool = False


def validate_split_config(config: SplitConfig) -> SplitConfig:
    """Validate split method, ratios, and seed contract."""
    if config.method not in _SUPPORTED_METHODS:
        raise ValueError(f"Unsupported split method: {config.method!r}")
    ratios = (config.train_ratio, config.validation_ratio, config.test_ratio)
    if any(not math.isfinite(r) or r <= 0.0 for r in ratios):
        raise ValueError(f"Split ratios must be strictly positive, got {ratios!r}")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios)!r}")
    return config


def _allocate_counts_for_group(
    total: int,
    ratios: tuple[float, float, float],
    *,
    class_index: int,
) -> tuple[int, int, int]:
    """Allocate integer counts for (train, val, test) using largest remainder + alternating val/test tie-break."""
    if total < 3:
        raise ValueError(
            f"Class {class_index} has only {total} sample group(s), cannot populate all 3 splits"
        )
    exact = [total * r for r in ratios]
    counts = [int(math.floor(x)) for x in exact]
    remainders = [x - c for x, c in zip(exact, counts, strict=True)]
    leftover = total - sum(counts)

    # Alternate tie-break priority between validation (1) and test (2) across classes
    # so 50/50 half-remainders (e.g., 52.5 / 52.5 on 350 samples) balance globally across 46 classes.
    if class_index % 2 == 0:
        priority = (0, 1, 2)
    else:
        priority = (0, 2, 1)

    order = sorted(range(3), key=lambda i: (-round(remainders[i], 12), priority[i]))
    for idx in order[:leftover]:
        counts[idx] += 1

    # Ensure every split gets at least 1 unit when total >= 3
    for idx in range(3):
        if counts[idx] == 0:
            donor = max(range(3), key=lambda i: counts[i])
            counts[donor] -= 1
            counts[idx] += 1

    return counts[0], counts[1], counts[2]


def _validate_relative_posix_path(raw_path: str) -> str:
    posix = raw_path.strip()
    pure = PurePosixPath(posix)
    if not posix or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Invalid relative image_path in manifest: {raw_path!r}")
    return posix


def _load_and_validate_clean_rows(
    clean_root: Path, mapping_path: Path
) -> tuple[Any, list[dict[str, Any]], str, str]:
    mapping = load_label_mapping(mapping_path)
    manifest_path = clean_root / "clean_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing clean_manifest.csv in {clean_root}")

    clean_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    mapping_sha256 = hashlib.sha256(mapping_path.read_bytes()).hexdigest()

    with manifest_path.open(encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError("clean_manifest.csv contains zero rows")

    seen_sample_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for row_num, row in enumerate(raw_rows, start=1):
        sid = str(row.get("sample_id", "")).strip()
        src_rec = str(row.get("source_record_id", "")).strip()
        if not sid or sid in seen_sample_ids:
            raise ValueError(f"Empty or duplicate sample_id at row {row_num}: {sid!r}")
        if not src_rec or src_rec in seen_source_ids:
            raise ValueError(f"Empty or duplicate source_record_id at row {row_num}: {src_rec!r}")
        seen_sample_ids.add(sid)
        seen_source_ids.add(src_rec)

        try:
            label_idx = int(row["label"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer label at row {row_num}") from exc
        if not (0 <= label_idx < mapping.num_classes):
            raise ValueError(f"Label out of range at row {row_num}: {label_idx}")

        entry = mapping.classes[label_idx]
        if row.get("character") != entry.character or row.get("source_label") != entry.source_code:
            raise ValueError(f"Mapping mismatch at row {row_num}: {row!r}")

        image_rel = _validate_relative_posix_path(str(row.get("image_path", "")))
        pixel_hash = str(row.get("pixel_sha256", "")).strip() or str(row.get("sha256", "")).strip()
        if not pixel_hash:
            raise ValueError(f"Missing pixel_sha256/sha256 at row {row_num}")

        validated.append(
            {
                "sample_id": sid,
                "image_path": image_rel,
                "label": label_idx,
                "writer_id": str(row.get("writer_id", "")).strip(),
                "source_record_id": src_rec,
                "pixel_sha256": pixel_hash,
            }
        )

    validated.sort(key=lambda r: (r["label"], r["sample_id"]))
    return mapping, validated, clean_sha256, mapping_sha256


def _assign_stratified(
    rows: list[dict[str, Any]],
    *,
    num_classes: int,
    config: SplitConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Stratified per-class split keeping identical pixel_sha256 rows in the same split."""
    # Group by (label, pixel_sha256) so duplicate pixels never leak across splits;
    # check also if the same pixel_sha256 appears across different classes.
    by_pixel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_pixel[row["pixel_sha256"]].append(row)
    for ph, group in by_pixel.items():
        labels = {r["label"] for r in group}
        if len(labels) > 1:
            raise ValueError(
                f"Cannot stratified-split unresolved cross-class pixel_sha256 conflict {ph[:12]}"
            )

    groups_by_class: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
    for ph in sorted(by_pixel.keys()):
        group = sorted(by_pixel[ph], key=lambda r: r["sample_id"])
        groups_by_class[group[0]["label"]].append(group)

    rng = random.Random(config.seed)
    ratios = (config.train_ratio, config.validation_ratio, config.test_ratio)
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}

    for cls_idx in range(num_classes):
        cls_groups = list(groups_by_class.get(cls_idx, []))
        cls_groups.sort(key=lambda g: g[0]["sample_id"])
        rng.shuffle(cls_groups)

        n_train, n_val, n_test = _allocate_counts_for_group(
            len(cls_groups), ratios, class_index=cls_idx
        )
        for group in cls_groups[:n_train]:
            splits["train"].extend(group)
        for group in cls_groups[n_train : n_train + n_val]:
            splits["validation"].extend(group)
        for group in cls_groups[n_train + n_val : n_train + n_val + n_test]:
            splits["test"].extend(group)

    return splits


def _assign_writer_group(
    rows: list[dict[str, Any]],
    *,
    num_classes: int,
    config: SplitConfig,
) -> dict[str, list[dict[str, Any]]]:
    """Split disjoint writer_id groups (preserving pixel_sha256 co-membership)."""
    if any(not r["writer_id"] for r in rows):
        raise ValueError(
            "writer_group split requires non-empty writer_id on every row; "
            "current manifest has missing writer_id metadata"
        )

    # Merge writer groups connected by any shared pixel_sha256
    by_writer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pixel_to_writers: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_writer[r["writer_id"]].append(r)
        pixel_to_writers[r["pixel_sha256"]].add(r["writer_id"])

    for ph, writers in pixel_to_writers.items():
        if len(writers) > 1:
            raise ValueError(
                f"pixel_sha256 {ph[:12]} spans multiple writer_ids {sorted(writers)}; resolve before splitting"
            )

    writers_sorted = sorted(by_writer.keys())
    if len(writers_sorted) < 3:
        raise ValueError(f"Need at least 3 distinct writers to split, got {len(writers_sorted)}")

    rng = random.Random(config.seed)
    rng.shuffle(writers_sorted)

    ratios = (config.train_ratio, config.validation_ratio, config.test_ratio)
    total = len(rows)
    targets = {
        "train": total * ratios[0],
        "validation": total * ratios[1],
        "test": total * ratios[2],
    }
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    class_counts: dict[str, Counter[int]] = {name: Counter() for name in SPLIT_NAMES}

    # Ensure first 3 shuffled writers seed train/val/test, then greedily assign remaining writers
    # by relative remaining capacity + missing class coverage.
    for split_name, w_id in zip(SPLIT_NAMES, writers_sorted[:3], strict=True):
        w_rows = by_writer[w_id]
        splits[split_name].extend(w_rows)
        class_counts[split_name].update(r["label"] for r in w_rows)

    for w_id in writers_sorted[3:]:
        w_rows = by_writer[w_id]
        w_classes = {r["label"] for r in w_rows}

        def _score(name: str) -> tuple[int, float]:
            # Prefer splits missing classes present in this writer, then largest capacity deficit ratio
            missing_gain = sum(1 for c in w_classes if class_counts[name][c] == 0)
            deficit_ratio = (targets[name] - len(splits[name])) / max(1.0, targets[name])
            return (missing_gain, deficit_ratio)

        chosen = max(SPLIT_NAMES, key=_score)
        splits[chosen].extend(w_rows)
        class_counts[chosen].update(r["label"] for r in w_rows)

    return splits


def create_dataset_splits(
    *,
    clean_dir: str | Path,
    mapping_path: str | Path,
    output_dir: str | Path,
    config: SplitConfig | None = None,
) -> dict[str, Any]:
    """Create disjoint train/validation/test manifests and split_report.json from clean data."""
    cfg = validate_split_config(config or SplitConfig())
    clean_root = Path(clean_dir).resolve(strict=True)
    map_file = Path(mapping_path).resolve(strict=True)
    out_root = Path(output_dir).resolve()

    mapping, rows, clean_sha256, mapping_sha256 = _load_and_validate_clean_rows(
        clean_root, map_file
    )

    output_files = [
        out_root / "train.csv",
        out_root / "validation.csv",
        out_root / "test.csv",
        out_root / "split_report.json",
    ]
    if not cfg.overwrite and any(p.exists() for p in output_files):
        raise FileExistsError(
            f"Split outputs already exist in {out_root}; pass overwrite=True to regenerate"
        )

    if cfg.method == "writer_group":
        splits = _assign_writer_group(rows, num_classes=mapping.num_classes, config=cfg)
    else:
        splits = _assign_stratified(rows, num_classes=mapping.num_classes, config=cfg)

    for name in SPLIT_NAMES:
        splits[name].sort(key=lambda r: (r["label"], r["sample_id"]))

    # Strict anti-leakage verification across all 3 splits
    id_sets = {name: {r["sample_id"] for r in splits[name]} for name in SPLIT_NAMES}
    src_sets = {name: {r["source_record_id"] for r in splits[name]} for name in SPLIT_NAMES}
    px_sets = {name: {r["pixel_sha256"] for r in splits[name]} for name in SPLIT_NAMES}
    wr_sets = {
        name: {r["writer_id"] for r in splits[name] if r["writer_id"]} for name in SPLIT_NAMES
    }

    def _pairwise_overlap(sets_map: dict[str, set[str]]) -> int:
        return (
            len(sets_map["train"] & sets_map["validation"])
            + len(sets_map["train"] & sets_map["test"])
            + len(sets_map["validation"] & sets_map["test"])
        )

    leakage = {
        "sample_id_overlap": _pairwise_overlap(id_sets),
        "source_record_id_overlap": _pairwise_overlap(src_sets),
        "pixel_sha256_overlap": _pairwise_overlap(px_sets),
        "writer_id_overlap": _pairwise_overlap(wr_sets) if cfg.method == "writer_group" else 0,
    }
    if any(val != 0 for val in leakage.values()):
        raise RuntimeError(f"Data leakage detected after splitting: {leakage}")

    per_class_counts: dict[str, dict[str, int]] = {}
    all_classes_present = True
    for entry in mapping.classes:
        tr_c = sum(1 for r in splits["train"] if r["label"] == entry.index)
        va_c = sum(1 for r in splits["validation"] if r["label"] == entry.index)
        te_c = sum(1 for r in splits["test"] if r["label"] == entry.index)
        if min(tr_c, va_c, te_c) == 0:
            all_classes_present = False
        per_class_counts[f"{entry.index:02d}_{entry.character}_{entry.source_code}"] = {
            "train": tr_c,
            "validation": va_c,
            "test": te_c,
            "total": tr_c + va_c + te_c,
        }

    if cfg.require_all_classes_in_each_split and not all_classes_present:
        raise ValueError("One or more splits are missing at least one of the 46 Hiragana classes")

    out_root.mkdir(parents=True, exist_ok=True)
    csv_hashes: dict[str, str] = {}
    for name in SPLIT_NAMES:
        csv_path = out_root / f"{name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS, lineterminator="\n")
            writer.writeheader()
            for r in splits[name]:
                writer.writerow({field: r[field] for field in SPLIT_FIELDS})
        csv_hashes[f"{name}_csv_sha256"] = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    total_rows = len(rows)
    counts = {name: len(splits[name]) for name in SPLIT_NAMES}
    actual_ratios = {name: round(counts[name] / total_rows, 6) for name in SPLIT_NAMES}

    digest_payload = json.dumps(
        {
            "method": cfg.method,
            "seed": cfg.seed,
            "clean_manifest_sha256": clean_sha256,
            "label_mapping_sha256": mapping_sha256,
            "csv_hashes": csv_hashes,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    split_digest = hashlib.sha256(digest_payload).hexdigest()

    report: dict[str, Any] = {
        "schema_version": 1,
        "task_id": "DATA-05",
        "dataset_version": mapping.dataset_version,
        "source_version": mapping.source_version,
        "method": cfg.method,
        "seed": cfg.seed,
        "configured_ratios": {
            "train": cfg.train_ratio,
            "validation": cfg.validation_ratio,
            "test": cfg.test_ratio,
        },
        "actual_ratios": actual_ratios,
        "total_rows": total_rows,
        "counts": counts,
        "all_46_classes_in_every_split": all_classes_present,
        "leakage_checks": leakage,
        "per_class_counts": per_class_counts,
        "hashes": {
            "clean_manifest_sha256": clean_sha256,
            "label_mapping_sha256": mapping_sha256,
            **csv_hashes,
        },
        "split_digest_sha256": split_digest,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    (out_root / "split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
