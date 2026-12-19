"""Build assets/metrics/official_metrics.json from frozen evaluation artifacts.

Run from the repository root:
    python demo/flutter_app/tool/build_official_metrics.py

Only copies numbers that exist in the repository. A model without
metrics.json/benchmark.json stays "missing" (or "partial" when only a
documented metric table exists) so the app never shows invented numbers.
TODO(INT-06): add ResNet-18 and VGG-16 artifact paths once their owners
publish metrics.json and benchmark.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL = ROOT / "artifacts/metrics/mobilenetv3_densenet121_final_inputs"
OUT = Path(__file__).resolve().parents[1] / "assets/metrics/official_metrics.json"


def _from_artifacts(key: str, display_name: str, folder: str) -> dict:
    metrics = json.loads((FINAL / folder / "metrics.json").read_text(encoding="utf-8"))
    bench = json.loads((FINAL / folder / "benchmark.json").read_text(encoding="utf-8"))
    if metrics["model_key"] != key or bench["model_key"] != key:
        raise ValueError(f"{folder}: model_key does not match {key}")
    if metrics["run_id"] != bench["run_id"]:
        raise ValueError(f"{folder}: metrics and benchmark come from different runs")
    return {
        "key": key,
        "display_name": display_name,
        "status": "ok",
        "run_id": metrics["run_id"],
        "checkpoint_epoch": metrics["checkpoint_epoch"],
        "source": f"artifacts/metrics/mobilenetv3_densenet121_final_inputs/{folder}/",
        "metrics": {
            **metrics["metrics"],
            "n_samples": metrics["n_samples"],
            "n_errors": metrics["n_errors"],
        },
        "benchmark": {
            "total_parameters": bench["parameters"]["total_parameters"],
            "weights_only_mb": bench["artifact_sizes"]["weights_only_mb"],
            "median_ms": bench["latency"]["median_ms"],
            "peak_cuda_memory_mb": bench["latency"]["peak_cuda_memory_mb"],
        },
        "_split_digest": metrics["split_digest_sha256"],
        "_dataset": metrics["dataset_version"],
    }


def main() -> None:
    densenet = _from_artifacts("densenet121", "DenseNet-121", "densenet121")
    mobilenet = _from_artifacts("mobilenetv3_small", "MobileNetV3-Small", "mobilenetv3")
    if densenet["_split_digest"] != mobilenet["_split_digest"]:
        raise ValueError("Models were evaluated on different test splits")

    # Values copied from docs/tasks/VGG-06.md (TV02); no benchmark published yet.
    vgg16 = {
        "key": "vgg16",
        "display_name": "VGG-16",
        "status": "partial",
        "run_id": "vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758",
        "checkpoint_epoch": 11,
        "source": "docs/tasks/VGG-06.md",
        "note": "Chưa có benchmark.json nên thiếu params, kích thước và latency",
        "metrics": {
            "accuracy": 0.987991718426501,
            "macro_precision": 0.9885467108107246,
            "macro_recall": 0.9879945731053199,
            "macro_f1": 0.9880378606250616,
            "n_samples": 2415,
            "n_errors": 29,
        },
    }
    resnet18 = {
        "key": "resnet18",
        "display_name": "ResNet-18",
        "status": "missing",
        "source": "PR #133 (RES-03..07, chưa merge)",
        "note": "Chờ TV01 bàn giao metrics.json và benchmark.json",
    }

    models = [densenet, resnet18, mobilenet, vgg16]
    report = {
        "schema_version": 1,
        "dataset_version": densenet["_dataset"],
        "split": "test",
        "n_samples": 2415,
        "split_digest_sha256": densenet["_split_digest"],
        "benchmark_protocol": "Tesla T4, PyTorch 2.14.1, float32, batch 32, chỉ forward pass",
        "models": [{k: v for k, v in m.items() if not k.startswith("_")} for m in models],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
