# VGG-07: Export Model and Complete Report Notebook

- **Task ID:** VGG-07 (`#32`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID:** `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758`
- **Dataset:** `etl7-hiragana46-clean-v1` (`data/manifests/dataset_v1_release.json`, `data/manifests/label_mapping.json`)
- **Notebook:** `notebooks/models/04_vgg16.ipynb`

## Artifact Bundle & Reproduce

- **Model Config:** `configs/models/vgg16.yaml`
- **Experiment Config:** `experiments/configs/vgg16_exp03_aug.yaml`
- **Checkpoint (gitignored):** `artifacts/checkpoints/vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758/best.pt`
- **Evaluation Output (gitignored):** `artifacts/metrics/vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758_test/metrics.json`

```bash
PYTHONPATH=. python3 scripts/train.py \
  --model-config configs/models/vgg16.yaml \
  --experiment-config experiments/configs/vgg16_exp03_aug.yaml \
  --variant baseline-aug \
  --device cuda

PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/checkpoints/vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758/best.pt \
  --split test \
  --device cuda
```
