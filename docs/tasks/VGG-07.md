# VGG-07: Export Model and Complete Report Notebook

- **Task ID:** VGG-07 (`#32`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID (official, 30/30 epochs):** `vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739` (`SHA-256: c8d657da9cc6b670c9ffefce1903766305dde2d3de5798a1733a75c6306762d8`)
- **Dataset:** `etl7-hiragana46-clean-v1` (`data/manifests/dataset_v1_release.json`, `data/manifests/label_mapping.json`)
- **Notebook:** `notebooks/models/04_vgg16.ipynb`
- **TorchVision Comparison Notebook:** `notebooks/models/04b_vgg16_torchvision.ipynb`
- **Research Report:** `docs/research/vgg16.md`

## Artifact Bundle & Reproduce

- **Model Config:** `configs/models/vgg16.yaml`
- **Experiment Config:** `experiments/configs/vgg16_exp04_adamw_cosine.yaml`
- **Checkpoint (gitignored):** `artifacts/vgg16_30ep/vgg16/checkpoints/vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739/best.pt` (`180.8336 MiB` full / `60.30 MiB` weights-only)
- **Evaluation Outputs (gitignored):** `artifacts/vgg16_30ep/metrics/vgg16_final_test/` (`metrics.json`, `benchmark.json`, `frozen_run.json`, `learning_curves.png`, `confusion_matrix.png`, `error_gallery.png`, `confused_pairs.csv`, `misclassified_samples.csv`, `per_class_metrics.csv`)
- **TorchVision Comparison Outputs (gitignored):** `artifacts/vgg16_30ep/metrics/vgg16_torchvision_none_test/` (`custom_vs_library.md`, `custom_vs_library.json`, `metrics.json`, `benchmark.json`, `confusion_matrix.png`, `error_gallery.png`, `confused_pairs.csv`, `misclassified_samples.csv`, `per_class_metrics.csv`)
- **Training Logs (gitignored):** `artifacts/vgg16_30ep/vgg16/logs/` (`EXP-01..04`, 30/30 epochs) và `artifacts/vgg16_30ep/vgg16_torchvision/logs/` (`tv_scratch_exp04`, 30/30 epochs)

```bash
PYTHONPATH=. python3 scripts/train.py \
  --model-config configs/models/vgg16.yaml \
  --experiment-config experiments/configs/vgg16_exp04_adamw_cosine.yaml \
  --variant adamw-cosine \
  --run-id vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739 \
  --epochs 30 \
  --seed 42 \
  --device cuda:0

PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/vgg16_30ep/vgg16/checkpoints/vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739/best.pt \
  --split test \
  --run-stage final \
  --output-dir artifacts/vgg16_30ep/metrics/vgg16_final_test \
  --run-benchmark \
  --batch-size 32 \
  --warmup-runs 10 \
  --timed-runs 50 \
  --device cuda:0
```
