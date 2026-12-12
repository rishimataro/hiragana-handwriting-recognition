"""Import or clean the supplied ETL7 PNG dataset into auditable local artifacts.

Run from repository root: python -m scripts.prepare_dataset --help.
- --mode acquire (default): DATA-01 raw-preserving snapshot export.
- --mode clean: DATA-02 46-class Hiragana filtering, pixel deduplication, and label_mapping.json.
No automatic download, raw modification, split or model training.
"""

import argparse
import json

from src.data.acquisition import acquire_png_dataset
from src.data.cleaning import clean_png_dataset


def main() -> int:
    """Return 0 for a valid snapshot/release, 1 for data quality issues, and 2 for invalid input."""
    parser = argparse.ArgumentParser(
        description="Validate, import (DATA-01), or clean/map (DATA-02) local ETL7 PNG source"
    )
    parser.add_argument(
        "--mode",
        choices=("acquire", "clean"),
        default="acquire",
        help="Pipeline stage: 'acquire' (DATA-01 default) or 'clean' (DATA-02 46-class mapping)",
    )
    parser.add_argument("--source", default="data/raw", help="Raw hex-label PNG directory")
    parser.add_argument("--output", required=True, help="New output directory, outside raw")
    parser.add_argument("--source-url", help="Source reference URL (required in acquire mode)")
    parser.add_argument(
        "--source-version", required=True, help="Supplied-source snapshot identifier"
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
        help="Destination path for canonical 46-class label_mapping.json (clean mode)",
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
    args = parser.parse_args()

    try:
        if args.mode == "acquire":
            if not args.source_url or not args.usage_note:
                parser.error("--source-url and --usage-note are required when --mode=acquire")
            summary = acquire_png_dataset(
                args.source,
                args.output,
                source_url=args.source_url,
                source_version=args.source_version,
                usage_note=args.usage_note,
            )
            print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
            return 1 if summary["errors"] else 0

        if not args.dataset_version:
            parser.error("--dataset-version is required when --mode=clean")
        report = clean_png_dataset(
            args.source,
            args.output,
            mapping_output=args.mapping_output,
            dataset_version=args.dataset_version,
            source_version=args.source_version,
            min_dynamic_range=args.min_dynamic_range,
            overwrite_mapping=args.overwrite_mapping,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["release_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
