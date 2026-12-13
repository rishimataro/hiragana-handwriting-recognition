"""Four-model comparison CLI entry point (EVAL-05).

Collects standardized ``metrics.json`` (and sibling/explicit ``benchmark.json``) artifacts,
validates shared test-split comparability, flags missing or mismatched runs without
fabricating numbers, and exports ``comparison_table.{json,csv,md}``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.evaluation.comparison import (
    aggregate_model_results,
    normalize_model_key,
    render_comparison_markdown,
    save_comparison_csv,
    save_comparison_json,
)
from src.evaluation.metrics import load_metrics_json


def _discover_artifacts(
    metrics_files: Sequence[str],
    metrics_dir: str | None,
) -> tuple[list[Path], dict[str, Path]]:
    found_metrics: list[Path] = [Path(p) for p in metrics_files]
    if metrics_dir is not None:
        root = Path(metrics_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Metrics directory does not exist: {root}")
        found_metrics.extend(sorted(root.rglob("metrics.json")))

    # Preserve order while deduplicating resolved paths.
    unique_metrics: list[Path] = []
    seen: set[Path] = set()
    for path in found_metrics:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_metrics.append(path)

    benchmarks: dict[str, Path] = {}
    for m_path in unique_metrics:
        sibling = m_path.parent / "benchmark.json"
        if sibling.is_file():
            payload = load_metrics_json(m_path)
            canonical = normalize_model_key(str(payload["model_key"]))
            benchmarks[canonical] = sibling
    return unique_metrics, benchmarks


def run_comparison(
    *,
    metrics_files: Sequence[str] = (),
    metrics_dir: str | None = None,
    explicit_benchmarks: Sequence[str] = (),
    output_dir: str | Path = "artifacts/metrics/comparison",
    expected_split: str = "test",
    expected_dataset_version: str | None = None,
    expected_split_digest: str | None = None,
    expected_num_classes: int = 46,
) -> dict[str, Any]:
    """Aggregate evaluation outputs across the four models and write JSON/CSV/Markdown tables."""
    found_metrics, benchmarks = _discover_artifacts(metrics_files, metrics_dir)
    for spec in explicit_benchmarks:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --benchmark value {spec!r}; expected format '<model_key>=<path>'"
            )
        raw_key, raw_path = spec.split("=", 1)
        benchmarks[normalize_model_key(raw_key)] = Path(raw_path.strip())

    report = aggregate_model_results(
        found_metrics,
        benchmark_sources=benchmarks,
        expected_split=expected_split,
        expected_dataset_version=expected_dataset_version,
        expected_split_digest=expected_split_digest,
        expected_num_classes=expected_num_classes,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = save_comparison_json(report, out / "comparison_table.json")
    csv_path = save_comparison_csv(report, out / "comparison_table.csv")
    md_text = render_comparison_markdown(report)
    md_path = out / "comparison_table.md"
    md_path.write_text(md_text, encoding="utf-8")

    return {
        "report": report,
        "markdown": md_text,
        "artifacts": {
            "comparison_json": str(json_path),
            "comparison_csv": str(csv_path),
            "comparison_md": str(md_path),
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct argument parser for the four-model comparison CLI."""
    parser = argparse.ArgumentParser(
        description="Aggregate and compare 4-model evaluation metrics on the frozen test split (EVAL-05)."
    )
    parser.add_argument(
        "--metrics",
        action="append",
        default=[],
        help="Path to a model's metrics.json (repeatable)",
    )
    parser.add_argument(
        "--metrics-dir",
        default=None,
        help="Directory to scan recursively for metrics.json and sibling benchmark.json files",
    )
    parser.add_argument(
        "--benchmark",
        action="append",
        default=[],
        help="Explicit benchmark JSON mapping in '<model_key>=<path>' format (repeatable)",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/metrics/comparison",
        help="Directory to write comparison_table.{json,csv,md}",
    )
    parser.add_argument("--expected-split", choices=("validation", "test"), default="test")
    parser.add_argument("--expected-dataset-version", default=None)
    parser.add_argument("--expected-split-digest", default=None)
    parser.add_argument("--num-classes", type=int, default=46)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute comparison CLI and return 0 on success or 2 on validation/runtime error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = run_comparison(
            metrics_files=args.metrics,
            metrics_dir=args.metrics_dir,
            explicit_benchmarks=args.benchmark,
            output_dir=args.output_dir,
            expected_split=args.expected_split,
            expected_dataset_version=args.expected_dataset_version,
            expected_split_digest=args.expected_split_digest,
            expected_num_classes=args.num_classes,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2

    print(result["markdown"])
    print(json.dumps(result["artifacts"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
