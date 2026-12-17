"""Small CPU-safe guards for TV01's Colab ResNet-18 training and final evaluation notebook.

This module never trains or evaluates a model. The shared CLIs own training and
evaluation/benchmarking. An existing final output directory, including an
interrupted attempt, blocks another test evaluation run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

RUN_ID = "resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852"
MODEL_KEY = "resnet18"
DATASET_VERSION = "etl7-hiragana46-clean-v1"
SPLIT_DIGEST = "e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2"
FROZEN_BEST_EPOCH = 18
N_TEST_SAMPLES = 2415
NUM_CLASSES = 46


def file_sha256(path: str | Path) -> str:
    """Hash an artifact without loading the whole checkpoint into memory."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def find_matching_resnet18_run(
    logs_root: Path,
    *,
    expected_lr: float,
    expected_aug: bool,
    expected_epochs: int = 30,
    expected_seed: int = 42,
    exclude_smoke: bool = True,
    checkpoints_root: Path | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Inspect existing ResNet-18 runs and halt on duplicates or incomplete artifacts."""
    logs_dir = Path(logs_root)
    ckpt_dir = Path(checkpoints_root) if checkpoints_root is not None else logs_dir.parent / "checkpoints"

    matches: list[tuple[str, dict[str, Any]]] = []
    incomplete_runs: list[str] = []

    if logs_dir.is_dir():
        for run_dir in sorted(logs_dir.glob("resnet18_*")):
            if not run_dir.is_dir():
                continue
            if exclude_smoke and "smoke-exp00" in run_dir.name:
                continue
            meta_p = run_dir / "run_metadata.json"
            cfg_p = run_dir / "resolved_config.yaml"
            hist_p = run_dir / "history.csv"
            if not meta_p.is_file() or not cfg_p.is_file():
                incomplete_runs.append(run_dir.name)
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
            same_cfg = (
                meta.get("model_key") == MODEL_KEY
                and int(cfg.get("seed", -1)) == expected_seed
                and math.isclose(float(cfg["training"]["learning_rate"]), float(expected_lr), rel_tol=0.0, abs_tol=1e-12)
                and bool(cfg["dataset"]["augmentation"]["enabled"]) is bool(expected_aug)
                and int(cfg["training"]["epochs"]) == int(expected_epochs)
            )
            if not same_cfg:
                continue
            info: dict[str, Any] = {
                "run_id": run_dir.name,
                "status": meta.get("status"),
                "meta": meta,
                "hist": hist_p,
            }
            state = "completed" if meta.get("status") == "completed" else "interrupted"
            matches.append((state, info))

    if ckpt_dir.is_dir():
        for run_ckpt_dir in sorted(ckpt_dir.glob("resnet18_*")):
            if not run_ckpt_dir.is_dir():
                continue
            if exclude_smoke and "smoke-exp00" in run_ckpt_dir.name:
                continue
            corresponding_meta = logs_dir / run_ckpt_dir.name / "run_metadata.json"
            if not corresponding_meta.is_file() and run_ckpt_dir.name not in incomplete_runs:
                incomplete_runs.append(run_ckpt_dir.name)

    if len(matches) > 1:
        run_ids = [info["run_id"] for _, info in matches]
        raise RuntimeError(
            f"Multiple matching ResNet-18 runs found for the same config: {run_ids}. "
            "Resolve duplicates before launching training."
        )
    if matches:
        return matches[0]
    if incomplete_runs:
        return "incomplete", {"incomplete_runs": incomplete_runs}
    return "not_found", None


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
    identity = {"model_key": MODEL_KEY, "run_id": RUN_ID}
    receipt = json.loads((root / "frozen_run.json").read_text(encoding="utf-8"))
    _expect(
        receipt,
        {
            "run_id": RUN_ID,
            "dataset_version": DATASET_VERSION,
            "seed": 42,
            "split_digest_sha256": SPLIT_DIGEST,
            "checkpoint_epoch": FROZEN_BEST_EPOCH,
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
            "checkpoint_epoch": FROZEN_BEST_EPOCH,
            "num_classes": NUM_CLASSES,
            "n_samples": N_TEST_SAMPLES,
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
    if "T4" not in str(benchmark.get("device", {}).get("gpu_name")):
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
            "num_classes": NUM_CLASSES,
            "n_samples": N_TEST_SAMPLES,
        },
        "confusion_matrix",
    )
    matrix = payload.get("matrix", [])
    if len(matrix) != NUM_CLASSES or any(len(row) != NUM_CLASSES for row in matrix):
        raise ValueError("confusion_matrix: expected shape 46x46")
    if any(type(value) is not int or value < 0 for row in matrix for value in row):
        raise ValueError("confusion_matrix: counts must be nonnegative integers")
    correct = sum(matrix[i][i] for i in range(NUM_CLASSES))
    if sum(map(sum, matrix)) != N_TEST_SAMPLES:
        raise ValueError("confusion_matrix: total must equal 2415")
    if metrics.get("n_correct") != correct or metrics.get("n_errors") != N_TEST_SAMPLES - correct:
        raise ValueError("confusion_matrix: diagonal does not match metrics counts")
    if not math.isclose(metrics["metrics"]["accuracy"], correct / N_TEST_SAMPLES, abs_tol=1e-9):
        raise ValueError("confusion_matrix: diagonal does not match accuracy")
