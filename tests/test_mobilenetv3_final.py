"""CPU checks for the MobileNetV3 notebook's one-shot evaluation guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from notebooks.mobilenetv3_final import (
    DATASET_VERSION,
    RUN_ID,
    SPLIT_DIGEST,
    file_sha256,
    read_final_results,
    reserve_final_run,
    verify_frozen_checkpoint,
)
from src.evaluation.confusion_matrix import compute_confusion_matrix
from src.evaluation.metrics import build_metrics_payload, compute_classification_metrics


def test_reservation_survives_failure_and_blocks_second_attempt(tmp_path: Path) -> None:
    output = tmp_path / "final"
    plan = {"run_id": RUN_ID, "checkpoint_sha256": "a" * 64}
    reserve_final_run(output, plan)
    assert json.loads((output / "frozen_run.json").read_text()) == plan
    with pytest.raises(FileExistsError, match="existing"):
        reserve_final_run(output, plan)
    assert not (output / "metrics.json").exists()


def test_existing_artifacts_are_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text("original")
    with pytest.raises(FileExistsError):
        reserve_final_run(tmp_path, {})
    assert (tmp_path / "metrics.json").read_text() == "original"


@pytest.fixture
def final_artifacts(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"trusted fixture bytes; not a torch checkpoint")
    identity = {
        "model_key": "mobilenetv3_small",
        "run_id": RUN_ID,
        "split": "test",
        "num_classes": 46,
        "n_samples": 2415,
    }
    targets = [i % 46 for i in range(2415)]
    predictions = [1, *targets[1:]]
    matrix = compute_confusion_matrix(targets, predictions, num_classes=46)
    metrics = build_metrics_payload(
        compute_classification_metrics(targets, predictions, num_classes=46),
        model_key="mobilenetv3_small",
        run_id=RUN_ID,
        split="test",
        run_stage="final",
        dataset_version=DATASET_VERSION,
        split_digest_sha256=SPLIT_DIGEST,
        checkpoint_path=checkpoint,
        checkpoint_epoch=30,
        seed=42,
    )
    payloads = {
        "frozen_run.json": {
            "run_id": RUN_ID,
            "dataset_version": DATASET_VERSION,
            "seed": 42,
            "split_digest_sha256": SPLIT_DIGEST,
            "checkpoint_epoch": 30,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": file_sha256(checkpoint),
        },
        "metrics.json": metrics,
        "confusion_matrix.json": {**identity, "matrix": matrix},
        "benchmark.json": {
            "model_key": "mobilenetv3_small",
            "run_id": RUN_ID,
            "device": {
                "gpu_name": "Tesla T4",
                "selected_device": "cuda:0",
                "cuda_available": True,
            },
            "protocol": {
                "batch_size": 32,
                "input_shape": [32, 3, 64, 64],
                "dtype": "float32",
                "warmup_runs": 10,
                "timed_runs": 50,
            },
            "latency": {"median_ms": 1.0, "peak_cuda_memory_mb": 1.0},
        },
    }
    for name, payload in payloads.items():
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path


def test_read_results_does_not_execute_evaluation(final_artifacts: Path) -> None:
    result = read_final_results(final_artifacts)
    assert result["metrics"]["n_errors"] == 1


def test_handoff_rejects_changed_weights(final_artifacts: Path) -> None:
    checkpoint = final_artifacts / "best.pt"
    verify_frozen_checkpoint(final_artifacts, checkpoint)
    checkpoint.write_bytes(b"replaced after final test")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        verify_frozen_checkpoint(final_artifacts, checkpoint)


def test_handoff_rejects_other_checkpoint_path(final_artifacts: Path) -> None:
    with pytest.raises(ValueError, match="checkpoint_path"):
        verify_frozen_checkpoint(final_artifacts, final_artifacts / "last.pt")


def test_results_reject_wrong_checkpoint_link(final_artifacts: Path) -> None:
    path = final_artifacts / "metrics.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "checkpoint_path": "other/best.pt"}))
    with pytest.raises(ValueError, match="checkpoint_path"):
        read_final_results(final_artifacts)


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "validation"),
        ("run_id", "other"),
        ("n_samples", 2400),
        ("split_digest_sha256", "other"),
        ("seed", 7),
        ("checkpoint_epoch", 25),
    ],
)
def test_rejects_wrong_provenance(final_artifacts: Path, field: str, value: object) -> None:
    path = final_artifacts / "metrics.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, field: value}))
    with pytest.raises(ValueError, match=field):
        read_final_results(final_artifacts)


def test_rejects_matrix_total_mismatch(final_artifacts: Path) -> None:
    path = final_artifacts / "confusion_matrix.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "matrix": [[0] * 46 for _ in range(46)]}))
    with pytest.raises(ValueError, match="total"):
        read_final_results(final_artifacts)


def test_rejects_nonfinite_metric(final_artifacts: Path) -> None:
    path = final_artifacts / "metrics.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "metrics": {**payload["metrics"], "macro_f1": None}}))
    with pytest.raises(ValueError, match="macro_f1"):
        read_final_results(final_artifacts)


def test_rejects_cpu_benchmark(final_artifacts: Path) -> None:
    path = final_artifacts / "benchmark.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "device": {"device": "cpu"}}))
    with pytest.raises(ValueError, match="T4"):
        read_final_results(final_artifacts)
