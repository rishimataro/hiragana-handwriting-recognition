# FINAL-02: Training Methodology Report

- **Task ID:** FINAL-02 (`#56`)
- **Owner:** TV02 (`@Mintori09`)
- **Source of Truth:** `configs/base.yaml`, `configs/dataset.yaml`, `scripts/train.py`

## 1. Shared Training Protocol & Contract

- **Data Contract:** `num_classes = 46`, input `(B, 3, 64, 64)` RGB (grayscale repeated 3 channels), target `torch.long` in `[0, 45]`.
- **Train / Validation / Test Separation:** Fixed `etl7-hiragana46-clean-v1` stratified 70/15/15 split (`11,270 / 2,415 / 2,415`, `seed = 42`). Augmentation is **train-only**; `test` split is never used for tuning, early stopping, or model selection.
- **From-Scratch Constraint:** All models initialize with `weights=None` (no pretrained weights).
- **Loss & Optimizer:** `CrossEntropyLoss` on raw logits `(B, 46)` (no Softmax before loss); `Adam` optimizer (`lr=0.001` baseline, `weight_decay=0.0`).
- **Checkpoint & Early Stopping:** Best checkpoint (`best.pt`) selected by lowest `val_loss`; early stopping monitors `val_loss` (`patience=5` in `base.yaml`).
- **Reproducibility:** Global `seed = 42` (`src/utils/seed.py`) with `torch.use_deterministic_algorithms(True, warn_only=True)`.

## 2. Experiment Provenance (VGG-16)

| Experiment | Config | LR | Epochs (Max / Stop) | Augmentation | Batch Size | Run ID | Best `val_loss` / `val_acc` |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **EXP-00** | Smoke run (`notebooks/models/04_vgg16.ipynb`) | `0.001` | Smoke | `false` | 32 | `exp00_vgg16_smoke` | Smoke only |
| **EXP-01** | `experiments/configs/vgg16_exp01_baseline.yaml` | `0.001` | 30 | `false` | 32 | — | Not run on Colab in this session |
| **EXP-02** | `experiments/configs/vgg16_exp02_lr0003.yaml` | `0.0003` | 30 / 9 (`early_stop`) | `false` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline_s42_20261216-1715` | `0.0327` / `0.9901` (epoch 4) |
| **EXP-03** | `experiments/configs/vgg16_exp03_aug.yaml` | `0.001` | 30 / 23 (`early_stop`) | `true` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1720` | `0.0290` / `0.9917` (epoch 18) |
| **EXP-03 (eval freeze)** | `experiments/configs/vgg16_exp03_aug.yaml` | `0.001` | 30 / 16 (`early_stop`) | `true` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758` | `0.0395` / `0.9896` (epoch 11) |

- **Model Selection & Post-Freeze Test:** `EXP-03` was selected by lowest `val_loss` (`0.0290`). After freezing `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758/best.pt`, `scripts/evaluate.py --split test` achieved **Accuracy `0.9880`**, **Macro F1 `0.9880`** (`29 / 2415` errors).

## 3. Reproduce Commands

```bash
PYTHONPATH=. python3 scripts/train.py \
  --model-config configs/models/vgg16.yaml \
  --experiment-config experiments/configs/vgg16_exp03_aug.yaml \
  --variant baseline-aug \
  --device cuda

PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/checkpoints/<run_id>/best.pt \
  --split test \
  --device cuda
```
