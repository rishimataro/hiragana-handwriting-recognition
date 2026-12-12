"""Import the supplied ETL7 PNG source into an auditable local snapshot.

Run from repository root: python -m scripts.prepare_dataset --help.
No automatic download, raw modification, class filtering, split or model training.
"""

import argparse
import json

from src.data.acquisition import acquire_png_dataset


def main() -> int:
    """Return 0 for a valid snapshot, 1 for bad records, and 2 for invalid input."""
    parser = argparse.ArgumentParser(description="Validate and import local ETL7 PNG source")
    parser.add_argument("--source", default="data/raw", help="Raw hex-label PNG directory")
    parser.add_argument("--output", required=True, help="New snapshot directory, outside raw")
    parser.add_argument("--source-url", required=True, help="Source reference URL, not downloaded")
    parser.add_argument(
        "--source-version", required=True, help="Supplied-source snapshot identifier"
    )
    parser.add_argument(
        "--usage-note", required=True, help="Source/conversion/usage provenance note"
    )
    args = parser.parse_args()
    try:
        summary = acquire_png_dataset(
            args.source,
            args.output,
            source_url=args.source_url,
            source_version=args.source_version,
            usage_note=args.usage_note,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
