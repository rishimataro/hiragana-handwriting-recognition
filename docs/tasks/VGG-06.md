# VGG-06: Evaluate VGG-16 and Analyze Errors

- **Task ID:** VGG-06 (`#31`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID:** `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758`
- **Config:** `configs/models/vgg16.yaml` + `experiments/configs/vgg16_exp03_aug.yaml` (`Adam lr=0.001`, `augmentation.enabled=true`, `seed=42`, `best_epoch=11`, `val_loss=0.0395`, `val_acc=0.9896`)
- **Dataset:** `etl7-hiragana46-clean-v1` (`test` split, `n_samples=2415`, 46 classes)

## Test Metrics (`scripts/evaluate.py --split test`)

| Metric | Value |
| :--- | :--- |
| **Accuracy** | `0.9880` (`0.987991718426501`) |
| **Macro Precision** | `0.9885` (`0.9885467108107246`) |
| **Macro Recall** | `0.9880` (`0.9879945731053199`) |
| **Macro F1** | `0.9880` (`0.9880378606250616`) |
| **Total Errors** | `29 / 2415` |

## Top Confused Pairs

| True | Predicted | Count | Rate (within true class) | Share of total errors |
| :--- | :--- | :---: | :---: | :---: |
| `き` (`ki`, 6) | `を` (`wo`, 44) | 3 / 52 | 5.77% | 10.34% |
| `ん` (`n`, 45) | `れ` (`re`, 41) | 3 / 53 | 5.66% | 10.34% |
| `は` (`ha`, 25) | `ほ` (`ho`, 29) | 2 / 53 | 3.77% | 6.90% |

## Reproduce

```bash
PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/checkpoints/vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758/best.pt \
  --split test \
  --device cuda
```
