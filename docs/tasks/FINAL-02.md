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
| **EXP-01** | `experiments/configs/vgg16_exp01_baseline.yaml` | `0.001` | 30 / 21 (interrupted) | `false` | 32 | `exp01_vgg16_baseline` | `0.0300` / `0.9950` (epoch 18) |
| **EXP-02** | `experiments/configs/vgg16_exp02_lr0003.yaml` | `0.0003` | 30 / 9 (`early_stop`) | `false` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline_s42_20261216-1715` | `0.0327` / `0.9901` (epoch 4) |
| **EXP-03** | `experiments/configs/vgg16_exp03_aug.yaml` | `0.001` | 30 / 23 (`early_stop`) | `true` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1720` | `0.0290` / `0.9917` (epoch 18) |
| **EXP-03 (old eval freeze)** | `experiments/configs/vgg16_exp03_aug.yaml` | `0.001` | 30 / 16 (`early_stop`) | `true` | 32 | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758` | `0.0395` / `0.9896` (epoch 11) |
| **EXP-04 (Selected)** | `experiments/configs/vgg16_exp04_adamw_cosine.yaml` | `0.0003` (AdamW, `wd=0.0005`, Cosine) | 30 / 12 (`early_stop`) | `false` | 32 | `vgg16_exp04_adamw_cosine_s42` | **`0.019021` / `0.994617`** (epoch 7) |

- **Model Selection & Post-Freeze Test:** `EXP-04` (`vgg16_exp04_adamw_cosine_s42`) was selected prior to testing by lowest `val_loss` (`0.019021`, epoch 7; `-34.4%` vs `EXP-03` `0.0290`, `-36.5%` vs `EXP-01` `0.0300`). After freezing `best.pt` (`SHA-256: 3d3326270f66b0f7dc050fa3e8bfb3b8ad553a9d1beec64f71eeea8169bf9828`, `180.8331 MiB`), `scripts/evaluate.py --split test --run-stage final --run-benchmark` achieved **Accuracy `0.9905`**, **Macro F1 `0.9905`** (`23 / 2415` errors), **`15.347 ms/batch`** median latency (`bs=32`, T4), **`280.3438 MiB`** peak CUDA memory. Previous `EXP-03` (`...1758`) test score was `0.9880` (`29 / 2415` errors).
- **Determinism Note:** On Tesla T4 (`PyTorch 2.14.1+cu130`), PyTorch emits `adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation` under `warn_only=True`, explaining minor run-to-run variation at the same `seed=42`.

## 3. Reproduce Commands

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
