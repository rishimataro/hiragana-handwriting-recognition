# VGG-07: Export Model and Complete Report Notebook

- **Task ID:** VGG-07 (`#32`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID (official):** `vgg16_exp04_adamw_cosine_s42` (`SHA-256: 3d3326270f66b0f7dc050fa3e8bfb3b8ad553a9d1beec64f71eeea8169bf9828`)
- **Dataset:** `etl7-hiragana46-clean-v1` (`data/manifests/dataset_v1_release.json`, `data/manifests/label_mapping.json`)
- **Notebook:** `notebooks/models/04_vgg16.ipynb`
- **Research Report:** `docs/research/vgg16.md`

## Artifact Bundle & Reproduce

- **Model Config:** `configs/models/vgg16.yaml`
- **Experiment Config:** `experiments/configs/vgg16_exp04_adamw_cosine.yaml`
- **Checkpoint (gitignored):** `artifacts/checkpoints/vgg16_exp04_adamw_cosine_s42/best.pt` (`180.8331 MiB` full / `60.30 MiB` weights-only)
- **Evaluation Outputs (gitignored):** `artifacts/metrics/vgg16_exp04_final_test/` (`metrics.json`, `benchmark.json`, `frozen_run.json`, `learning_curves.png`, `confusion_matrix.png`, `error_gallery.png`, `confused_pairs.csv`, `misclassified_samples.csv`, `per_class_metrics.csv`)
- **Training Logs (gitignored):** `artifacts/logs/vgg16_exp04_adamw_cosine_s42/` (`history.csv`, `resolved_config.yaml`, `run_metadata.json`, `train.log`)

```bash
PYTHONPATH=. python3 scripts/train.py \
  --model-config configs/models/vgg16.yaml \
  --experiment-config experiments/configs/vgg16_exp04_adamw_cosine.yaml \
  --variant adamw-cosine \
  --run-id vgg16_exp04_adamw_cosine_s42 \
  --epochs 30 \
  --seed 42 \
  --device cuda:0

PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/checkpoints/vgg16_exp04_adamw_cosine_s42/best.pt \
  --split test \
  --run-stage final \
  --output-dir artifacts/metrics/vgg16_exp04_final_test \
  --run-benchmark \
  --batch-size 32 \
  --warmup-runs 10 \
  --timed-runs 50 \
  --device cuda:0
```
