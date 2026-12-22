"""Unit and integration tests for shared TorchVision library comparison modules and CLIs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from scripts.evaluate_library import build_arg_parser as build_eval_lib_parser
from scripts.train_library import build_arg_parser as build_train_lib_parser
from src.data.label_mapping import build_etl7_hiragana_mapping, write_label_mapping
from src.evaluation.metrics import METRIC_UNIT, METRICS_SCHEMA_VERSION, save_metrics_json
from src.models.library_models import (
    SUPPORTED_WEIGHTS_MODES,
    compare_custom_vs_library,
    get_library_model_spec,
    list_library_models,
    make_library_variant,
    render_custom_vs_library_markdown,
    save_custom_vs_library_report,
    validate_weights_mode,
)


def test_library_specs_cover_all_four_canonical_models() -> None:
    models = list_library_models()
    assert models == ("resnet18", "vgg16", "densenet121", "mobilenetv3_small")
    assert SUPPORTED_WEIGHTS_MODES == ("none", "pretrained")

    for name in models:
        scratch_spec = get_library_model_spec(name, num_classes=46, weights_mode="none")
        assert scratch_spec["model_key"] == name
        assert scratch_spec["backend"] == "torchvision"
        assert scratch_spec["weights_arg"] is None
        assert scratch_spec["scratch_contract_compliant"] is True
        assert scratch_spec["has_softmax"] is False

        pre_spec = get_library_model_spec(name, num_classes=46, weights_mode="pretrained")
        assert pre_spec["weights_arg"] == "DEFAULT"
        assert pre_spec["scratch_contract_compliant"] is False

    # Alias normalization works seamlessly
    assert get_library_model_spec("DenseNet-121")["model_key"] == "densenet121"
    assert get_library_model_spec("mobilenetv3")["model_key"] == "mobilenetv3_small"


def test_library_validation_and_variant_prefixing() -> None:
    assert validate_weights_mode("NONE") == "none"
    assert validate_weights_mode(" pretrained ") == "pretrained"

    with pytest.raises(ValueError, match="Unsupported weights_mode"):
        validate_weights_mode("imagenet")
    with pytest.raises(ValueError, match="num_classes"):
        get_library_model_spec("densenet121", num_classes=0)

    assert make_library_variant("exp04", weights_mode="none") == "tv-scratch-exp04"
    assert make_library_variant("tv-scratch-exp04", weights_mode="none") == "tv-scratch-exp04"
    assert make_library_variant("exp04", weights_mode="pretrained") == "tv-pretrained-exp04"


def test_cli_parsers_accept_expected_arguments() -> None:
    train_args = build_train_lib_parser().parse_args(
        [
            "--model-config",
            "configs/models/densenet121.yaml",
            "--weights-mode",
            "pretrained",
            "--variant",
            "exp04",
        ]
    )
    assert train_args.weights_mode == "pretrained"
    assert train_args.variant == "exp04"

    eval_args = build_eval_lib_parser().parse_args(
        [
            "--checkpoint",
            "best.pt",
            "--model-config",
            "configs/models/densenet121.yaml",
            "--weights-mode",
            "none",
            "--compare-with",
            "artifacts/metrics/densenet121_final_test",
        ]
    )
    assert eval_args.weights_mode == "none"
    assert eval_args.compare_with == "artifacts/metrics/densenet121_final_test"


def _sample_metrics(
    *,
    model_key: str = "densenet121",
    run_id: str = "run_a",
    accuracy: float = 0.9963,
    n_errors: int = 9,
    split: str = "test",
) -> dict[str, Any]:
    return {
        "schema_version": METRICS_SCHEMA_VERSION,
        "unit": METRIC_UNIT,
        "model_key": model_key,
        "run_id": run_id,
        "run_stage": "final",
        "split": split,
        "dataset_version": "etl7-hiragana46-clean-v1",
        "split_digest_sha256": "digest_v1",
        "mapping_ref": "data/manifests/label_mapping.json",
        "checkpoint_path": "best.pt",
        "checkpoint_epoch": 28,
        "seed": 42,
        "source_commit": "abc1234",
        "evaluated_at_utc": "2026-12-19T00:00:00+00:00",
        "num_classes": 46,
        "zero_division": 0.0,
        "n_samples": 2415,
        "n_correct": 2415 - n_errors,
        "n_errors": n_errors,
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


def test_compare_custom_vs_library_scratch_and_pretrained(tmp_path: Path) -> None:
    custom_p = save_metrics_json(
        _sample_metrics(run_id="custom_exp04", accuracy=0.9963, n_errors=9),
        tmp_path / "custom" / "metrics.json",
    )
    lib_p = save_metrics_json(
        _sample_metrics(run_id="tv_scratch_exp04", accuracy=0.9950, n_errors=12),
        tmp_path / "lib" / "metrics.json",
    )

    rep_scratch = compare_custom_vs_library(custom_p, lib_p, library_weights_mode="none")
    assert rep_scratch["strictly_comparable_under_scratch_contract"] is True
    assert rep_scratch["deltas_library_minus_custom"]["error_count_diff"] == 3
    md = render_custom_vs_library_markdown(rep_scratch)
    assert "custom_from_scratch" in md
    assert "torchvision_scratch" in md

    rep_pre = compare_custom_vs_library(custom_p, lib_p, library_weights_mode="pretrained")
    assert rep_pre["strictly_comparable_under_scratch_contract"] is False
    assert any("pretrained" in w.lower() for w in rep_pre["warnings"])

    saved = save_custom_vs_library_report(rep_scratch, tmp_path / "out")
    assert saved["json"].is_file()
    assert saved["markdown"].is_file()
    assert json.loads(saved["json"].read_text(encoding="utf-8"))["comparison_type"] == (
        "scratch_custom_vs_library"
    )


@pytest.mark.parametrize("model_name", ("resnet18", "vgg16", "densenet121", "mobilenetv3_small"))
def test_build_library_models_forward_shape_and_loss(model_name: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models.library_models import build_library_model

    model = build_library_model(model_name, num_classes=46, weights_mode="none")
    model.train()
    x = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 45], dtype=torch.long)

    logits = model(x)
    assert tuple(logits.shape) == (2, 46)
    assert bool(torch.isfinite(logits).all().item())

    loss = torch.nn.CrossEntropyLoss()(logits, y)
    assert bool(torch.isfinite(loss).item())
    loss.backward()


def test_densenet121_custom_and_torchvision_parameter_parity() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.evaluation.benchmark import count_model_parameters
    from src.models.densenet121 import build_model as build_custom_densenet
    from src.models.library_models import build_library_model

    custom_params = count_model_parameters(build_custom_densenet(num_classes=46))
    tv_params = count_model_parameters(
        build_library_model("densenet121", num_classes=46, weights_mode="none")
    )
    assert custom_params["total_parameters"] == tv_params["total_parameters"] == 7_001_006


def test_mobilenetv3_small_custom_and_torchvision_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.evaluation.benchmark import count_model_parameters
    from src.models.library_models import build_library_model
    from src.models.mobilenetv3 import build_model as build_custom_mobilenetv3

    custom = build_custom_mobilenetv3(num_classes=46)
    library = build_library_model("mobilenetv3_small", num_classes=46, weights_mode="none")
    assert (
        count_model_parameters(custom)["total_parameters"]
        == count_model_parameters(library)["total_parameters"]
        == 1_565_006
    )
    # Same parameter tensor shapes in the same order: only module names differ.
    custom_shapes = [tuple(p.shape) for p in custom.parameters()]
    library_shapes = [tuple(p.shape) for p in library.parameters()]
    assert custom_shapes == library_shapes
    with torch.no_grad():
        assert tuple(library.eval()(torch.randn(1, 3, 64, 64)).shape) == (1, 46)


def test_vgg16_custom_and_torchvision_contrast_and_shape() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.evaluation.benchmark import count_model_parameters
    from src.models.library_models import build_library_model
    from src.models.vgg16 import build_model as build_custom_vgg16

    custom = build_custom_vgg16(num_classes=46)
    library = build_library_model("vgg16", num_classes=46, weights_mode="none")
    custom_total = count_model_parameters(custom)["total_parameters"]
    library_total = count_model_parameters(library)["total_parameters"]

    # Custom vgg16_bn_compact uses 2x2 -> 512 head; torchvision keeps 7x7 -> 4096 -> 4096.
    assert custom_total == 15_791_598
    assert library_total == 134_457_454
    assert library_total > custom_total

    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64)
        out_custom = custom.eval()(x)
        out_library = library.eval()(x)
        assert tuple(out_custom.shape) == (1, 46)
        assert tuple(out_library.shape) == (1, 46)
        assert bool(torch.isfinite(out_library).all().item())


def test_resnet18_custom_and_torchvision_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.evaluation.benchmark import count_model_parameters
    from src.models.library_models import build_library_model
    from src.models.resnet18 import build_model as build_custom_resnet18

    custom = build_custom_resnet18(num_classes=46)
    library = build_library_model("resnet18", num_classes=46, weights_mode="none")
    assert (
        count_model_parameters(custom)["total_parameters"]
        == count_model_parameters(library)["total_parameters"]
        == 11_200_110
    )
    custom_shapes = [tuple(p.shape) for p in custom.parameters()]
    library_shapes = [tuple(p.shape) for p in library.parameters()]
    assert custom_shapes == library_shapes
    with torch.no_grad():
        out = library.eval()(torch.randn(1, 3, 64, 64))
        assert tuple(out.shape) == (1, 46)
        assert bool(torch.isfinite(out).all().item())


def test_exp04_override_disables_early_stopping_for_full_30_epoch_run() -> None:
    from src.utils.config import compose_config

    resolved = compose_config(
        dataset_config_path="configs/dataset.yaml",
        model_config_path="configs/models/mobilenetv3_small.yaml",
        experiment_config_path="experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml",
        cli_overrides=["training.early_stopping.enabled=false"],
        require_model=True,
    )
    training = resolved["training"]
    # A string "false" would be truthy in the trainer's bool(...) and silently keep early stop.
    assert training["early_stopping"]["enabled"] is False
    assert training["epochs"] == 30
    assert training["scheduler"]["t_max"] == 30


def test_train_and_evaluate_library_smoke_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from scripts.evaluate_library import run_library_evaluation
    from scripts.train_library import run_library_training

    mapping = build_etl7_hiragana_mapping(
        dataset_version="etl7-hiragana46-clean-v1", source_version="etl7-png-v1"
    )
    mapping_path = tmp_path / "label_mapping.json"
    write_label_mapping(mapping, mapping_path, overwrite=True)

    data_root = tmp_path / "images"
    data_root.mkdir()
    manifest_csv = tmp_path / "split.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "image_path", "label", "writer_id", "source_record_id"],
        )
        writer.writeheader()
        for idx in range(6):
            rel = f"img_{idx:03d}.png"
            img = Image.new("L", (64, 64), color=10)
            ImageDraw.Draw(img).rectangle([12 + idx, 12, 50, 50 - idx], outline=240, width=4)
            img.save(data_root / rel)
            writer.writerow(
                {
                    "sample_id": f"s_{idx:03d}",
                    "image_path": rel,
                    "label": idx,
                    "writer_id": f"w{idx}",
                    "source_record_id": f"r{idx}",
                }
            )

    overrides = {
        "dataset": {
            "manifests": {
                "train": str(manifest_csv),
                "validation": str(manifest_csv),
                "test": str(manifest_csv),
            },
            "label_mapping": str(mapping_path),
            "release_metadata": "",
        },
        "training": {"epochs": 1, "batch_size": 3},
        "runtime": {"device": "cpu", "num_workers": 0},
    }

    train_out = run_library_training(
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides=overrides,
        weights_mode="none",
        data_root=data_root,
        output_root=tmp_path / "tv_artifacts",
        variant="smoke",
        max_batches=1,
        label_mapping=mapping_path,
    )
    assert "tv-scratch-smoke" in train_out["run_id"]
    ckpt_path = Path(train_out["checkpoint_dir"]) / "best.pt"
    assert ckpt_path.is_file()

    custom_dir = tmp_path / "custom_eval"
    save_metrics_json(
        _sample_metrics(
            model_key="mobilenetv3_small", run_id="custom_mnv", n_errors=0, accuracy=1.0
        ),
        custom_dir / "metrics.json",
    )

    eval_out = run_library_evaluation(
        checkpoint_path=ckpt_path,
        model_config_path="configs/models/mobilenetv3_small.yaml",
        overrides=overrides,
        weights_mode="none",
        split="test",
        data_root=data_root,
        output_dir=tmp_path / "tv_eval",
        compare_with_dir=custom_dir,
        skip_plot=True,
    )
    assert eval_out["n_samples"] == 6
    assert Path(eval_out["artifacts"]["metrics_json"]).is_file()
    assert Path(eval_out["artifacts"]["custom_vs_library_md"]).is_file()
