"""Unit and integration tests for EVAL-01..05 evaluation, metrics, confusion matrix,
error analysis, benchmarking, and four-model comparison pipelines.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from scripts.compare_models import main as compare_main
from scripts.compare_models import run_comparison
from src.data.label_mapping import build_etl7_hiragana_mapping, write_label_mapping
from src.evaluation.comparison import (
    CANONICAL_MODELS,
    aggregate_model_results,
    render_comparison_markdown,
    save_comparison_csv,
    save_comparison_json,
)
from src.evaluation.confusion_matrix import (
    class_axis_labels,
    compute_confusion_matrix,
    confusion_matrix_total,
    extract_confused_pairs,
    save_confusion_matrix_csv,
    save_confusion_matrix_json,
    validate_confusion_matrix,
)
from src.evaluation.error_analysis import (
    collect_misclassified_samples,
    render_error_gallery,
    save_confused_pairs_csv,
    save_misclassified_csv,
    softmax_probabilities,
    summarize_errors_by_class,
)
from src.evaluation.metrics import (
    METRIC_UNIT,
    METRICS_SCHEMA_VERSION,
    build_metrics_payload,
    compute_classification_metrics,
    load_metrics_json,
    save_metrics_json,
    save_per_class_metrics_csv,
    validate_classification_inputs,
)

# ---------------------------------------------------------------------------
# EVAL-02: Classification metrics (hand-calculated fixtures, 46-class contract)
# ---------------------------------------------------------------------------


def test_metrics_hand_calculated_exact_3_classes() -> None:
    # True:  [0, 0, 1, 1, 2, 2]
    # Pred:  [0, 1, 1, 1, 0, 2]
    # Class 0: TP=1, FP=1, FN=1 -> P=1/2, R=1/2, F1=1/2
    # Class 1: TP=2, FP=1, FN=0 -> P=2/3, R=1.0, F1=4/5
    # Class 2: TP=1, FP=0, FN=1 -> P=1.0, R=1/2, F1=2/3
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 0, 2]
    res = compute_classification_metrics(y_true, y_pred, num_classes=3, zero_division=0.0)

    assert res["n_samples"] == 6
    assert res["n_correct"] == 4
    assert res["n_errors"] == 2
    assert res["accuracy"] == pytest.approx(4 / 6)
    assert res["macro_precision"] == pytest.approx((0.5 + 2 / 3 + 1.0) / 3)
    assert res["macro_recall"] == pytest.approx((0.5 + 1.0 + 0.5) / 3)
    assert res["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert res["unit"] == METRIC_UNIT


def test_metrics_preserves_all_46_classes_with_zero_division() -> None:
    # Only classes 0 and 1 appear; classes 2..45 have zero predictions and zero support.
    # Macro average MUST divide by all 46 classes (never dropping missing classes!).
    y_true = [0, 0, 1]
    y_pred = [0, 0, 1]
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )

    res_zd0 = compute_classification_metrics(
        y_true, y_pred, num_classes=46, zero_division=0.0, label_mapping=mapping
    )
    assert res_zd0["accuracy"] == pytest.approx(1.0)
    assert res_zd0["macro_precision"] == pytest.approx(2.0 / 46.0)
    assert res_zd0["macro_recall"] == pytest.approx(2.0 / 46.0)
    assert res_zd0["macro_f1"] == pytest.approx(2.0 / 46.0)
    assert len(res_zd0["per_class"]) == 46
    assert len(res_zd0["classes_without_predictions"]) == 44
    assert res_zd0["per_class"][0]["character"] == "あ"
    assert res_zd0["per_class"][45]["character"] == "ん"

    res_zd1 = compute_classification_metrics(y_true, y_pred, num_classes=46, zero_division=1.0)
    assert res_zd1["macro_precision"] == pytest.approx(1.0)
    assert res_zd1["macro_recall"] == pytest.approx(1.0)
    assert res_zd1["macro_f1"] == pytest.approx(1.0)


def test_metrics_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_classification_inputs([], [], num_classes=46)
    with pytest.raises(ValueError, match="Length mismatch"):
        validate_classification_inputs([0, 1], [0], num_classes=46)
    with pytest.raises(ValueError, match="out of valid range"):
        validate_classification_inputs([0, 46], [0, 1], num_classes=46)
    with pytest.raises(ValueError, match="out of valid range"):
        validate_classification_inputs([0, 1], [-1, 1], num_classes=46)
    with pytest.raises(ValueError, match="must be an int"):
        validate_classification_inputs([True], [0], num_classes=46)
    with pytest.raises(ValueError, match="zero_division"):
        compute_classification_metrics([0], [0], num_classes=46, zero_division=0.5)


def test_metrics_json_and_per_class_csv_round_trip(tmp_path: Path) -> None:
    y_true = list(range(46))
    y_pred = list(range(46))
    y_pred[0] = 1
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )
    raw = compute_classification_metrics(y_true, y_pred, num_classes=46, label_mapping=mapping)
    payload = build_metrics_payload(
        raw,
        model_key="densenet121",
        run_id="densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042",
        run_stage="final",
        split="test",
        dataset_version="etl7-hiragana46-clean-v1",
        split_digest_sha256="abc123",
        mapping_ref="data/manifests/label_mapping.json",
        checkpoint_path="artifacts/densenet121/checkpoints/run/best.pt",
        checkpoint_epoch=28,
        seed=42,
    )
    json_path = save_metrics_json(payload, tmp_path / "metrics.json")
    loaded = load_metrics_json(json_path)
    assert loaded["schema_version"] == METRICS_SCHEMA_VERSION
    assert loaded["metrics"]["accuracy"] == pytest.approx(45 / 46)
    assert loaded["n_samples"] == 46

    csv_path = save_per_class_metrics_csv(loaded["per_class"], tmp_path / "per_class.csv")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 46
    assert rows[0]["character"] == "あ"


# ---------------------------------------------------------------------------
# EVAL-03: Confusion matrix and error analysis
# ---------------------------------------------------------------------------


def test_confusion_matrix_46x46_and_confused_pairs(tmp_path: Path) -> None:
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )
    y_true = [0, 0, 0, 22, 22, 33]
    y_pred = [0, 0, 4, 33, 33, 33]
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=46)

    assert len(cm) == 46
    assert all(len(row) == 46 for row in cm)
    assert confusion_matrix_total(cm) == len(y_true)
    validate_confusion_matrix(cm, num_classes=46, expected_total=len(y_true))
    assert cm[0][0] == 2
    assert cm[0][4] == 1
    assert cm[22][33] == 2

    pairs = extract_confused_pairs(cm, label_mapping=mapping)
    assert len(pairs) == 2
    assert pairs[0]["true_label"] == 22  # ぬ
    assert pairs[0]["pred_label"] == 33  # め
    assert pairs[0]["count"] == 2
    assert pairs[0]["true_character"] == "ぬ"
    assert pairs[0]["pred_character"] == "め"

    labels = class_axis_labels(46, label_mapping=mapping)
    assert labels[0] == "00:あ(a)"
    assert labels[45] == "45:ん(n)"

    csv_path = save_confusion_matrix_csv(cm, tmp_path / "cm.csv", label_mapping=mapping)
    json_path = save_confusion_matrix_json(
        cm, tmp_path / "cm.json", label_mapping=mapping, model_key="densenet121", split="test"
    )
    assert csv_path.is_file()
    cm_doc = json.loads(json_path.read_text(encoding="utf-8"))
    assert cm_doc["n_samples"] == len(y_true)
    assert cm_doc["num_classes"] == 46


def test_error_analysis_and_pillow_gallery(tmp_path: Path) -> None:
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )
    img_path = tmp_path / "sample_err.png"
    Image.new("RGB", (64, 64), color=(15, 15, 15)).save(img_path)

    logits = [
        [5.0] + [0.0] * 45,  # correct class 0
        [0.1] * 33 + [4.0] + [0.1] * 12,  # predicts 33 (め) while true is 22 (ぬ)
    ]
    probs = softmax_probabilities(logits[1])
    assert sum(probs) == pytest.approx(1.0)
    assert probs[33] > 0.5

    errors = collect_misclassified_samples(
        [0, 22],
        [0, 33],
        num_classes=46,
        logits=logits,
        sample_ids=["s000", "s001"],
        image_paths=["sample_err.png", "sample_err.png"],
        resolved_paths=[img_path, img_path],
        label_mapping=mapping,
    )
    assert len(errors) == 1
    assert errors[0]["sample_id"] == "s001"
    assert errors[0]["true_character"] == "ぬ"
    assert errors[0]["pred_character"] == "め"
    assert errors[0]["confidence_note"] == "uncalibrated_softmax_display_only"

    err_csv = save_misclassified_csv(errors, tmp_path / "errors.csv")
    assert err_csv.is_file()

    cm = compute_confusion_matrix([0, 22], [0, 33], num_classes=46)
    by_cls = summarize_errors_by_class(cm, label_mapping=mapping)
    assert by_cls[0]["class_index"] == 22
    assert by_cls[0]["errors"] == 1

    pairs_csv = save_confused_pairs_csv(
        extract_confused_pairs(cm, label_mapping=mapping), tmp_path / "pairs.csv"
    )
    assert pairs_csv.is_file()

    gallery_path = render_error_gallery(errors, tmp_path / "gallery.png", data_root=tmp_path)
    assert gallery_path.is_file()
    with Image.open(gallery_path) as rendered:
        assert rendered.size[0] > 0 and rendered.size[1] > 0

    empty_gallery = render_error_gallery([], tmp_path / "empty_gallery.png")
    assert empty_gallery.is_file()


# ---------------------------------------------------------------------------
# EVAL-05: Four-model aggregation and protocol comparability checks
# ---------------------------------------------------------------------------


def _make_metrics_doc(
    *,
    model_key: str,
    run_id: str,
    split: str = "test",
    dataset_version: str = "etl7-hiragana46-clean-v1",
    split_digest: str = "digest_v1",
    n_samples: int = 2415,
    accuracy: float = 0.99,
) -> dict[str, Any]:
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "unit": METRIC_UNIT,
        "model_key": model_key,
        "run_id": run_id,
        "run_stage": "final",
        "split": split,
        "dataset_version": dataset_version,
        "split_digest_sha256": split_digest,
        "mapping_ref": "data/manifests/label_mapping.json",
        "checkpoint_path": f"artifacts/{model_key}/checkpoints/{run_id}/best.pt",
        "checkpoint_epoch": 28,
        "seed": 42,
        "source_commit": "abc1234",
        "evaluated_at_utc": "2026-12-13T12:00:00+00:00",
        "num_classes": 46,
        "zero_division": 0.0,
        "n_samples": n_samples,
        "n_correct": int(round(n_samples * accuracy)),
        "n_errors": n_samples - int(round(n_samples * accuracy)),
        "metrics": {
            "accuracy": accuracy,
            "macro_precision": accuracy,
            "macro_recall": accuracy,
            "macro_f1": accuracy,
        },
        "classes_without_predictions": [],
        "classes_without_support": [],
        "per_class": [],
    }


def test_comparison_flags_missing_and_non_comparable_models(tmp_path: Path) -> None:
    den_path = save_metrics_json(
        _make_metrics_doc(model_key="densenet121", run_id="den_final", accuracy=0.998),
        tmp_path / "densenet121" / "metrics.json",
    )
    mnv_path = save_metrics_json(
        _make_metrics_doc(model_key="mobilenetv3_small", run_id="mnv_final", accuracy=0.989),
        tmp_path / "mobilenetv3" / "metrics.json",
    )
    # Wrong split (validation instead of test) -> must be flagged not_comparable!
    res_val_path = save_metrics_json(
        _make_metrics_doc(
            model_key="resnet18", run_id="res_val_only", split="validation", accuracy=0.995
        ),
        tmp_path / "resnet18" / "metrics.json",
    )

    report = aggregate_model_results(
        [den_path, mnv_path, res_val_path],
        expected_split="test",
    )
    by_model = {row["model_key"]: row for row in report["models"]}
    assert tuple(by_model.keys()) == CANONICAL_MODELS
    assert by_model["densenet121"]["status"] == "ok"
    assert by_model["mobilenetv3_small"]["status"] == "ok"
    assert by_model["resnet18"]["status"] == "not_comparable"
    assert any("validation" in r or "split=" in r for r in by_model["resnet18"]["reasons"])
    assert by_model["vgg16"]["status"] == "missing"
    assert by_model["vgg16"]["accuracy"] is None

    out_dir = tmp_path / "comparison"
    res = run_comparison(metrics_dir=str(tmp_path), output_dir=out_dir)
    assert Path(res["artifacts"]["comparison_json"]).is_file()
    assert Path(res["artifacts"]["comparison_csv"]).is_file()
    assert Path(res["artifacts"]["comparison_md"]).is_file()
    md = render_comparison_markdown(report)
    assert "densenet121" in md
    assert "missing" in md
    assert "not_comparable" in md

    save_comparison_json(report, out_dir / "copy.json")
    save_comparison_csv(report, out_dir / "copy.csv")
    assert compare_main(["--metrics-dir", str(tmp_path), "--output-dir", str(out_dir)]) == 0


# ---------------------------------------------------------------------------
# EVAL-01 & EVAL-04: PyTorch Evaluator, Benchmark, and scripts/evaluate.py E2E
# ---------------------------------------------------------------------------


def _build_tiny_cnn(num_classes: int = 46) -> Any:
    torch = pytest.importorskip("torch")
    return torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(8, num_classes),
    )


def _create_synthetic_eval_workspace(tmp_path: Path) -> dict[str, Path]:
    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )
    mapping_path = tmp_path / "label_mapping.json"
    write_label_mapping(mapping, mapping_path, overwrite=True)

    data_root = tmp_path / "images"
    data_root.mkdir()
    test_csv = tmp_path / "test.csv"
    with test_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "image_path", "label", "writer_id", "source_record_id"],
        )
        writer.writeheader()
        for idx in range(12):
            cls = idx % 46
            rel = f"img_{idx:03d}.png"
            img = Image.new("L", (64, 64), color=10)
            draw = ImageDraw.Draw(img)
            draw.rectangle([12 + (idx % 6), 12, 50, 48 - (idx % 6)], outline=240, width=4)
            img.save(data_root / rel)
            writer.writerow(
                {
                    "sample_id": f"test_{idx:04d}",
                    "image_path": rel,
                    "label": cls,
                    "writer_id": f"w{idx}",
                    "source_record_id": f"r{idx}",
                }
            )
    return {
        "mapping_path": mapping_path,
        "data_root": data_root,
        "test_csv": test_csv,
    }


def test_evaluator_deterministic_order_no_weight_change_and_guards(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from src.data.dataloader import DataLoaderConfig, build_dataloader
    from src.data.dataset import DatasetConfig, HiraganaManifestDataset
    from src.evaluation.evaluator import evaluate_model

    ws = _create_synthetic_eval_workspace(tmp_path)
    ds = HiraganaManifestDataset(
        ws["test_csv"],
        ws["data_root"],
        split="test",
        config=DatasetConfig(split="test", num_classes=46, return_metadata=True, as_torch=True),
        label_mapping=ws["mapping_path"],
    )
    loader = build_dataloader(
        ds,
        config=DataLoaderConfig(batch_size=5, num_workers=0, shuffle_train=False),
        backend="torch",
    )

    model = _build_tiny_cnn(num_classes=46)
    before_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    out = evaluate_model(model, loader, device="cpu", num_classes=46)
    assert out["n_samples"] == 12
    assert len(out["logits"]) == 12
    assert len(out["logits"][0]) == 46
    assert out["sample_ids"] == [f"test_{i:04d}" for i in range(12)]
    assert out["targets"] == list(range(12))
    assert not model.training
    for k, v in model.state_dict().items():
        assert torch.equal(v, before_weights[k])

    # Guard: shuffled loader must be rejected
    bad_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
    with pytest.raises(ValueError, match="RandomSampler"):
        evaluate_model(model, bad_loader, device="cpu", num_classes=46)

    # Guard: drop_last=True must be rejected
    drop_loader = torch.utils.data.DataLoader(ds, batch_size=5, shuffle=False, drop_last=True)
    with pytest.raises(ValueError, match="drop_last=False"):
        evaluate_model(model, drop_loader, device="cpu", num_classes=46)


def test_benchmark_and_evaluate_cli_end_to_end(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from scripts.evaluate import run_evaluation
    from src.evaluation.benchmark import (
        benchmark_inference_latency,
        count_model_parameters,
        load_benchmark_json,
        measure_artifact_sizes,
        save_benchmark_json,
    )
    from src.training.checkpoint import save_checkpoint

    ws = _create_synthetic_eval_workspace(tmp_path)
    model = _build_tiny_cnn(num_classes=46)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    ckpt_paths = save_checkpoint(
        checkpoint_root=tmp_path / "ckpts",
        run_id="densenet121_etl7-hiragana46-clean-v1_test_s42_20261213-1200",
        model=model,
        optimizer=optimizer,
        scheduler=None,
        early_stopping_state=None,
        epoch=5,
        val_loss=0.1,
        val_accuracy=0.95,
        best_metric=0.1,
        is_best=True,
        model_key="densenet121",
        model_config={"name": "densenet121", "variant": "densenet121", "weights": None},
        resolved_config={"seed": 42},
        dataset_version="etl7-hiragana46-clean-v1",
        split_digest_sha256="synthetic_digest",
        mapping_ref=str(ws["mapping_path"]),
        seed=42,
    )

    # EVAL-04 benchmark checks
    counts = count_model_parameters(model)
    assert counts["total_parameters"] > 0
    assert counts["trainable_parameters"] == counts["total_parameters"]

    sizes = measure_artifact_sizes(model=model, checkpoint_path=ckpt_paths["best"])
    assert sizes["checkpoint_file_bytes"] > sizes["weights_only_bytes"] > 0

    bench = benchmark_inference_latency(
        model,
        model_key="densenet121",
        run_id="densenet121_etl7-hiragana46-clean-v1_test_s42_20261213-1200",
        checkpoint_path=ckpt_paths["best"],
        device="cpu",
        batch_size=4,
        warmup_runs=1,
        timed_runs=3,
    )
    assert bench["latency"]["median_ms"] >= 0.0
    assert bench["protocol"]["batch_size"] == 4
    b_path = save_benchmark_json(bench, tmp_path / "bench.json")
    assert load_benchmark_json(b_path)["model_key"] == "densenet121"

    # Full scripts/evaluate.py E2E check
    summary = run_evaluation(
        checkpoint_path=ckpt_paths["best"],
        model_config_path="configs/models/densenet121.yaml",
        overrides={
            "dataset": {
                "manifests": {
                    "train": str(ws["test_csv"]),
                    "validation": str(ws["test_csv"]),
                    "test": str(ws["test_csv"]),
                },
                "label_mapping": str(ws["mapping_path"]),
                "release_metadata": "",
            },
            "training": {"batch_size": 4},
            "runtime": {"device": "cpu", "num_workers": 0},
        },
        split="test",
        data_root=ws["data_root"],
        output_dir=tmp_path / "eval_out",
        run_benchmark=True,
        warmup_runs=1,
        timed_runs=2,
        skip_plot=True,
        model_builder=_build_tiny_cnn,
    )
    assert summary["n_samples"] == 12
    for key in (
        "metrics_json",
        "per_class_metrics_csv",
        "confusion_matrix_csv",
        "confusion_matrix_json",
        "confused_pairs_csv",
        "misclassified_samples_csv",
        "error_gallery_png",
        "benchmark_json",
    ):
        assert Path(summary["artifacts"][key]).is_file(), f"Missing artifact {key}"
