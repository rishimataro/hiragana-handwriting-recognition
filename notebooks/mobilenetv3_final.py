"""Small CPU-safe guards for TV04's Colab final evaluation notebook.

This module never evaluates a model. The shared CLI owns evaluation/benchmarking.
An existing output directory, including an interrupted attempt, blocks another run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

RUN_ID = "mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744"
DATASET_VERSION = "etl7-hiragana46-clean-v1"
SPLIT_DIGEST = "e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2"


def file_sha256(path: str | Path) -> str:
    """Hash an artifact without loading the whole checkpoint into memory."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reserve_final_run(output_dir: str | Path, frozen_plan: Mapping[str, Any]) -> Path:
    """Persist the pre-test plan; refuse to overwrite even an interrupted attempt."""
    target = Path(output_dir)
    serialized = json.dumps(dict(frozen_plan), indent=2, ensure_ascii=False, allow_nan=False)
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Refusing another test evaluation: existing output directory {target}. "
            "Read its artifacts; if incomplete, investigate the original attempt before any retry."
        ) from exc
    (target / "frozen_run.json").write_text(serialized + "\n", encoding="utf-8")
    return target


def _expect(payload: Mapping[str, Any], expected: Mapping[str, Any], name: str) -> None:
    for field, value in expected.items():
        if payload.get(field) != value:
            raise ValueError(f"{name}: {field}={payload.get(field)!r}, expected {value!r}")


def verify_frozen_checkpoint(output_dir: str | Path, checkpoint_path: str | Path) -> None:
    """Prevent a later handoff from attaching replaced weights to earlier test metrics."""
    receipt = json.loads((Path(output_dir) / "frozen_run.json").read_text(encoding="utf-8"))
    if str(checkpoint_path) != receipt.get("checkpoint_path"):
        raise ValueError("checkpoint_path differs from the frozen receipt")
    if file_sha256(checkpoint_path) != receipt.get("checkpoint_sha256"):
        raise ValueError("checkpoint_sha256 differs from the pre-test frozen receipt")


def read_final_results(output_dir: str | Path) -> dict[str, Any]:
    """Read saved results only; verify the frozen run, 46-class total and T4 protocol."""
    root = Path(output_dir)
    payloads = {
        name: json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("metrics", "confusion_matrix", "benchmark")
    }
    identity = {"model_key": "mobilenetv3_small", "run_id": RUN_ID}
    receipt = json.loads((root / "frozen_run.json").read_text(encoding="utf-8"))
    _expect(
        receipt,
        {
            "run_id": RUN_ID,
            "dataset_version": DATASET_VERSION,
            "seed": 42,
            "split_digest_sha256": SPLIT_DIGEST,
            "checkpoint_epoch": 30,
        },
        "frozen_run",
    )
    metrics = payloads["metrics"]
    _expect(metrics, {"checkpoint_path": receipt["checkpoint_path"]}, "metrics")
    _expect(
        metrics,
        {
            **identity,
            "schema_version": 1,
            "unit": "ratio_0_1",
            "split": "test",
            "run_stage": "final",
            "dataset_version": DATASET_VERSION,
            "split_digest_sha256": SPLIT_DIGEST,
            "seed": 42,
            "checkpoint_epoch": 30,
            "num_classes": 46,
            "n_samples": 2415,
        },
        "metrics",
    )
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        value = metrics.get("metrics", {}).get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"metrics: {key} must be a finite fraction")
    _validate_matrix(payloads["confusion_matrix"], metrics, identity)
    benchmark = payloads["benchmark"]
    _expect(benchmark, identity, "benchmark")
    _expect(
        benchmark.get("protocol", {}),
        {
            "batch_size": 32,
            "input_shape": [32, 3, 64, 64],
            "dtype": "float32",
            "warmup_runs": 10,
            "timed_runs": 50,
        },
        "benchmark protocol",
    )
    if "T4" not in str(benchmark.get("device", {}).get("cuda_device_name")):
        raise ValueError("benchmark: expected a Colab T4 GPU")
    return payloads


def _validate_matrix(
    payload: Mapping[str, Any], metrics: Mapping[str, Any], identity: Mapping[str, Any]
) -> None:
    _expect(
        payload,
        {
            **identity,
            "split": "test",
            "num_classes": 46,
            "n_samples": 2415,
        },
        "confusion_matrix",
    )
    matrix = payload.get("matrix", [])
    if len(matrix) != 46 or any(len(row) != 46 for row in matrix):
        raise ValueError("confusion_matrix: expected shape 46x46")
    if any(type(value) is not int or value < 0 for row in matrix for value in row):
        raise ValueError("confusion_matrix: counts must be nonnegative integers")
    correct = sum(matrix[i][i] for i in range(46))
    if sum(map(sum, matrix)) != 2415:
        raise ValueError("confusion_matrix: total must equal 2415")
    if metrics.get("n_correct") != correct or metrics.get("n_errors") != 2415 - correct:
        raise ValueError("confusion_matrix: diagonal does not match metrics counts")
    if not math.isclose(metrics["metrics"]["accuracy"], correct / 2415, abs_tol=1e-9):
        raise ValueError("confusion_matrix: diagonal does not match accuracy")
