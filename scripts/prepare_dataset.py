"""Import, clean, or split the supplied ETL7 PNG dataset into auditable local artifacts.

Run from repository root: python -m scripts.prepare_dataset --help.
- --mode acquire (default): DATA-01 raw-preserving snapshot export.
- --mode clean: DATA-02 46-class Hiragana filtering, pixel deduplication, and label_mapping.json.
- --mode split: DATA-05 frozen stratified/group train, validation, and test manifests.
No automatic download, raw modification, or model training.
"""

import argparse
import json

from src.data.acquisition import acquire_png_dataset
from src.data.cleaning import clean_png_dataset
from src.data.split import SplitConfig, create_dataset_splits


def main() -> int:
    """Return 0 for a valid snapshot/release/split, 1 for data quality issues, and 2 for invalid input."""
    parser = argparse.ArgumentParser(
        description="Validate, import (DATA-01), clean/map (DATA-02), or split (DATA-05) ETL7 PNG source"
    )
    parser.add_argument(
        "--mode",
        choices=("acquire", "clean", "split"),
        default="acquire",
        help="Pipeline stage: 'acquire' (DATA-01), 'clean' (DATA-02), or 'split' (DATA-05)",
    )
    parser.add_argument(
        "--source", default="data/raw", help="Source directory (raw or clean snapshot)"
    )
    parser.add_argument(
        "--output", required=True, help="Output directory (snapshot or manifests dir)"
    )
    parser.add_argument("--source-url", help="Source reference URL (required in acquire mode)")
    parser.add_argument(
        "--source-version",
        help="Supplied-source snapshot identifier (required in acquire and clean modes)",
    )
    parser.add_argument(
        "--usage-note", help="Source/conversion/usage provenance note (required in acquire mode)"
    )
    parser.add_argument(
        "--dataset-version",
        help="Clean dataset version identifier (required in clean mode)",
    )
    parser.add_argument(
        "--mapping-output",
        default="data/manifests/label_mapping.json",
        help="Canonical 46-class label_mapping.json path (clean output / split input)",
    )
    parser.add_argument(
        "--overwrite-mapping",
        action="store_true",
        help="Allow overwriting an existing label_mapping.json in clean mode",
    )
    parser.add_argument(
        "--min-dynamic-range",
        type=int,
        default=16,
        help="Minimum max-min pixel intensity range in clean mode (default: 16)",
    )
    parser.add_argument(
        "--split-method",
        choices=("stratified", "writer_group"),
        default="stratified",
        help="Splitting method in split mode (default: stratified)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed in split mode (default: 42)"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.7, help="Train split ratio (default: 0.7)"
    )
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.15,
        help="Validation split ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.15, help="Test split ratio (default: 0.15)"
    )
    parser.add_argument(
        "--overwrite-splits",
        action="store_true",
        help="Allow overwriting existing train/validation/test manifests in split mode",
    )
    args = parser.parse_args()

    try:
        if args.mode == "acquire":
            if not args.source_url or not args.usage_note or not args.source_version:
                parser.error(
                    "--source-url, --source-version, and --usage-note are required when --mode=acquire"
                )
            summary = acquire_png_dataset(
                args.source,
                args.output,
                source_url=args.source_url,
                source_version=args.source_version,
                usage_note=args.usage_note,
            )
            print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
            return 1 if summary["errors"] else 0

        if args.mode == "clean":
            if not args.dataset_version or not args.source_version:
                parser.error(
                    "--dataset-version and --source-version are required when --mode=clean"
                )
            report = clean_png_dataset(
                args.source,
                args.output,
                mapping_output=args.mapping_output,
                dataset_version=args.dataset_version,
                source_version=args.source_version,
                min_dynamic_range=args.min_dynamic_range,
                overwrite_mapping=args.overwrite_mapping,
            )
            print(json.dumps(report, ensure_ascii=False, sort_keys=True))
            return 0 if report["release_ready"] else 1

        split_report = create_dataset_splits(
            clean_dir=args.source,
            mapping_path=args.mapping_output,
            output_dir=args.output,
            config=SplitConfig(
                method=args.split_method,
                seed=args.seed,
                train_ratio=args.train_ratio,
                validation_ratio=args.validation_ratio,
                test_ratio=args.test_ratio,
                overwrite=args.overwrite_splits,
            ),
        )
        print(json.dumps(split_report, ensure_ascii=False, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
