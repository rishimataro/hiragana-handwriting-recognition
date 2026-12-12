"""Shared Dataset V1 release metadata, checksum verification, and integration checks (DATA-08).

Freezes dataset version metadata and SHA-256 digests for the canonical label mapping and
split manifests, verifies cross-split disjointness and 46-class coverage, and exercises
end-to-end DATA-04/05/06/07 loading invariants without committing raw or processed PNGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from src.data.augmentation import augmentation_config_from_dict
from src.data.dataloader import BackendName, build_dataloaders_from_configs, inspect_loader_batch
from src.data.dataset import ManifestRecord, load_split_manifest
from src.data.label_mapping import load_label_mapping
from src.data.split import SPLIT_NAMES


def _sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using 64 KiB streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml_dict(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"YAML configuration file not found: {file_path}")
    loaded = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected mapping in YAML file: {file_path}")
    return loaded


def _validate_base_and_dataset_contract(
    base_cfg: dict[str, Any],
    dataset_doc: dict[str, Any],
) -> tuple[int, str, dict[str, Any]]:
    """Validate base.yaml and dataset.yaml contracts for frozen Dataset V1."""
    contract = base_cfg.get("data_contract")
    if not isinstance(contract, dict):
        raise ValueError("Missing data_contract mapping in base config")
    seed = int(base_cfg["seed"])
    num_classes = int(contract["num_classes"])
    image_size = contract["image_size"]
    input_channels = int(contract["input_channels"])
    if (seed, num_classes, input_channels) != (42, 46, 3) or image_size != [64, 64]:
        raise ValueError(
            "Base contract mismatch: expected seed=42, num_classes=46, "
            "image_size=[64, 64], input_channels=3"
        )
    if contract.get("tensor_layout") != "BCHW" or contract.get("label_dtype") != "torch.long":
        raise ValueError("Base contract requires tensor_layout='BCHW' and label_dtype='torch.long'")

    ds = dataset_doc.get("dataset")
    if not isinstance(ds, dict):
        raise ValueError("Missing dataset mapping in dataset config")
    version = str(ds.get("version") or "").strip()
    if not version or version == "pending-etl-subset":
        raise ValueError(f"Dataset V1 requires a frozen non-placeholder version, got {version!r}")

    split_cfg = ds.get("split")
    if not isinstance(split_cfg, dict) or split_cfg.get("status") != "confirmed":
        raise ValueError("Dataset V1 requires dataset.split.status == 'confirmed'")

    augmentation_config_from_dict(dataset_doc, seed=seed)
    return num_classes, version, ds


def build_dataset_v1_release_metadata(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    split_report_path: str | Path = "data/manifests/split_report.json",
) -> dict[str, Any]:
    """Assemble auditable Dataset V1 release metadata with SHA-256 digests."""
    base_cfg = _load_yaml_dict(base_config_path)
    dataset_doc = _load_yaml_dict(dataset_config_path)
    num_classes, version, ds = _validate_base_and_dataset_contract(base_cfg, dataset_doc)

    mapping_path = Path(ds["label_mapping"])
    mapping = load_label_mapping(mapping_path, expected_num_classes=num_classes)
    if mapping.dataset_version != version:
        raise ValueError(
            f"Label mapping dataset_version={mapping.dataset_version!r} != config version={version!r}"
        )

    manifests = ds["manifests"]
    split_paths = {split: Path(manifests[split]) for split in SPLIT_NAMES}
    report_path = Path(split_report_path)
    if not report_path.is_file():
        raise FileNotFoundError(f"Split report not found: {report_path}")
    split_report = json.loads(report_path.read_text(encoding="utf-8"))

    hashes = {
        "label_mapping_sha256": _sha256_file(mapping_path),
        "train_csv_sha256": _sha256_file(split_paths["train"]),
        "validation_csv_sha256": _sha256_file(split_paths["validation"]),
        "test_csv_sha256": _sha256_file(split_paths["test"]),
        "split_report_sha256": _sha256_file(report_path),
    }

    split_counts = {split: int(split_report["counts"][split]) for split in SPLIT_NAMES}
    return {
        "schema_version": 1,
        "release_tag": "dataset-v1",
        "dataset_version": version,
        "source_version": mapping.source_version,
        "subset": ds.get("subset"),
        "encoding_standard": mapping.encoding_standard,
        "class_order": mapping.class_order,
        "num_classes": num_classes,
        "total_samples": sum(split_counts.values()),
        "split_method": ds["split"]["method"],
        "split_ratios": {split: float(ds["split"][split]) for split in SPLIT_NAMES},
        "split_counts": split_counts,
        "split_digest_sha256": split_report.get("split_digest_sha256"),
        "hashes": hashes,
        "data_contract": dict(base_cfg["data_contract"]),
        "seed": int(base_cfg["seed"]),
        "paths": {
            "clean_directory": ds["directory"],
            "raw_directory": ds.get("raw_directory", "data/raw"),
            "label_mapping": ds["label_mapping"],
            "manifests": {split: manifests[split] for split in SPLIT_NAMES},
            "split_report": report_path.as_posix(),
        },
        "known_limitations": [
            "Raw/processed PNGs are excluded from Git tracking and distributed via shared Drive/local setup.",
            "Supplied ETL7 PNG source does not include writer_id metadata; frozen splits use stratified 70/15/15 (seed=42).",
        ],
        "team_access_verification": {
            "TV01_nguyenthuylinh05": "pending_confirmation",
            "TV02_Mintori09": "pending_confirmation",
            "TV03_TruyenThanhhhh": "pending_confirmation",
            "TV04_rishimataro": "verified_local",
        },
    }


def write_dataset_v1_release_metadata(
    metadata: dict[str, Any],
    output_path: str | Path,
    *,
    overwrite: bool = False,
) -> str:
    """Write canonical Dataset V1 release metadata JSON and return its SHA-256 digest."""
    out_file = Path(output_path)
    if out_file.exists() and not overwrite:
        raise FileExistsError(f"Release metadata already exists: {out_file}")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    out_file.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _verify_all_record_images(records: Sequence[ManifestRecord], *, split: str) -> int:
    """Open and decode every image file referenced by a split manifest."""
    verified = 0
    for record in records:
        if not record.resolved_path.is_file():
            raise FileNotFoundError(
                f"Missing image in split={split!r} for sample_id={record.sample_id!r}, "
                f"image_path={record.image_path!r}"
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(record.resolved_path) as opened:
                    opened.load()
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombWarning) as exc:
            raise ValueError(
                f"Corrupt image in split={split!r} for sample_id={record.sample_id!r}, "
                f"image_path={record.image_path!r}: {exc}"
            ) from exc
        verified += 1
    return verified


def _verify_hash_matches(expected: dict[str, Any], actual: dict[str, str], *, source: str) -> None:
    """Check expected manifest and mapping SHA-256 digests against live files."""
    for key, actual_hash in actual.items():
        if key in expected and expected[key] != actual_hash:
            raise ValueError(
                f"Dataset V1 checksum mismatch for {key} against {source}: "
                f"expected={expected[key]!r}, actual={actual_hash!r}"
            )


def validate_dataset_v1_release(
    *,
    base_config_path: str | Path = "configs/base.yaml",
    dataset_config_path: str | Path = "configs/dataset.yaml",
    release_metadata_path: str | Path | None = "data/manifests/dataset_v1_release.json",
    data_root: str | Path | None = None,
    verify_all_images: bool = False,
    sample_batches: bool = True,
    backend: BackendName = "auto",
) -> dict[str, Any]:
    """Validate frozen Dataset V1 contracts, checksums, splits, leakage, and batches."""
    base_cfg = _load_yaml_dict(base_config_path)
    dataset_doc = _load_yaml_dict(dataset_config_path)
    num_classes, version, ds = _validate_base_and_dataset_contract(base_cfg, dataset_doc)

    mapping_path = Path(ds["label_mapping"])
    mapping = load_label_mapping(mapping_path, expected_num_classes=num_classes)
    if mapping.dataset_version != version:
        raise ValueError(
            f"Label mapping dataset_version={mapping.dataset_version!r} != {version!r}"
        )

    effective_root = Path(data_root) if data_root is not None else Path(ds["directory"])
    manifests = ds["manifests"]
    split_records: dict[str, tuple[ManifestRecord, ...]] = {}
    actual_hashes: dict[str, str] = {"label_mapping_sha256": _sha256_file(mapping_path)}

    for split in SPLIT_NAMES:
        manifest_path = Path(manifests[split])
        split_records[split] = load_split_manifest(
            manifest_path,
            effective_root,
            num_classes=num_classes,
            label_mapping=mapping,
        )
        actual_hashes[f"{split}_csv_sha256"] = _sha256_file(manifest_path)

    split_report_path = Path(manifests["train"]).parent / "split_report.json"
    if split_report_path.is_file():
        actual_hashes["split_report_sha256"] = _sha256_file(split_report_path)
        split_report = json.loads(split_report_path.read_text(encoding="utf-8"))
        report_hashes = split_report.get("hashes", {})
        _verify_hash_matches(report_hashes, actual_hashes, source=str(split_report_path))

    if release_metadata_path is not None:
        release_file = Path(release_metadata_path)
        if not release_file.is_file():
            raise FileNotFoundError(f"Dataset V1 release metadata not found: {release_file}")
        release_meta = json.loads(release_file.read_text(encoding="utf-8"))
        if release_meta.get("dataset_version") != version:
            raise ValueError(
                f"Release metadata version={release_meta.get('dataset_version')!r} != {version!r}"
            )
        _verify_hash_matches(
            release_meta.get("hashes", {}), actual_hashes, source=str(release_file)
        )

    sample_sets = {s: {r.sample_id for r in recs} for s, recs in split_records.items()}
    source_sets = {
        s: {r.source_record_id for r in recs if r.source_record_id}
        for s, recs in split_records.items()
    }
    sample_overlap = (
        len(sample_sets["train"] & sample_sets["validation"])
        + len(sample_sets["train"] & sample_sets["test"])
        + len(sample_sets["validation"] & sample_sets["test"])
    )
    source_overlap = (
        len(source_sets["train"] & source_sets["validation"])
        + len(source_sets["train"] & source_sets["test"])
        + len(source_sets["validation"] & source_sets["test"])
    )
    if sample_overlap or source_overlap:
        raise ValueError(
            f"Cross-split leakage detected: sample_id_overlap={sample_overlap}, "
            f"source_record_id_overlap={source_overlap}"
        )

    all_classes_present = all(
        len({r.label for r in split_records[split]}) == num_classes for split in SPLIT_NAMES
    )
    if not all_classes_present:
        raise ValueError("One or more splits do not cover all 46 classes")

    verified_images = 0
    if verify_all_images:
        for split in SPLIT_NAMES:
            verified_images += _verify_all_record_images(split_records[split], split=split)

    batches: dict[str, Any] = {}
    if sample_batches:
        loaders = build_dataloaders_from_configs(
            base_config_path=base_config_path,
            dataset_config_path=dataset_config_path,
            data_root=effective_root,
            backend=backend,
        )
        batches = {split: inspect_loader_batch(loaders[split]) for split in SPLIT_NAMES}

    split_counts = {split: len(split_records[split]) for split in SPLIT_NAMES}
    return {
        "dataset_version": version,
        "num_classes": num_classes,
        "split_counts": split_counts,
        "total_samples": sum(split_counts.values()),
        "cross_split_overlap": {
            "sample_id": sample_overlap,
            "source_record_id": source_overlap,
        },
        "all_classes_present_in_all_splits": all_classes_present,
        "hashes": actual_hashes,
        "verified_image_count": verified_images,
        "batches": batches,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Validate Dataset V1 release integrity and print a JSON audit summary."""
    parser = argparse.ArgumentParser(
        description="Validate frozen Shared Dataset V1 metadata, checksums, splits, and batches."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--release-metadata", default="data/manifests/dataset_v1_release.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--verify-all-images", action="store_true")
    parser.add_argument("--skip-batches", action="store_true")
    parser.add_argument("--backend", choices=("auto", "python", "torch"), default="auto")
    args = parser.parse_args(argv)

    try:
        report = validate_dataset_v1_release(
            base_config_path=args.base_config,
            dataset_config_path=args.dataset_config,
            release_metadata_path=args.release_metadata,
            data_root=args.data_root,
            verify_all_images=args.verify_all_images,
            sample_batches=not args.skip_batches,
            backend=args.backend,
        )
    except (FileNotFoundError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
