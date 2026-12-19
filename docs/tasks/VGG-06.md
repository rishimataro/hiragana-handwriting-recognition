# VGG-06: Evaluate VGG-16 and Analyze Errors

- **Task ID:** VGG-06 (`#31`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID (official):** `vgg16_exp04_adamw_cosine_s42`
- **Config:** `configs/models/vgg16.yaml` + `experiments/configs/vgg16_exp04_adamw_cosine.yaml` (`AdamW lr=0.0003`, `wd=0.0005`, `CosineAnnealingLR`, `augmentation.enabled=false`, `seed=42`, `best_epoch=7`, `val_loss=0.019021`, `val_acc=0.994617`)
- **Checkpoint Provenance:** `SHA-256: 3d3326270f66b0f7dc050fa3e8bfb3b8ad553a9d1beec64f71eeea8169bf9828` (`180.8331 MiB` full / `60.30 MiB` weights-only), training commit `6857dd2`, frozen at `2026-12-18T19:18:01.500287+00:00`
- **Dataset:** `etl7-hiragana46-clean-v1` (`test` split, `n_samples=2415`, 46 classes, `split_digest_sha256: e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`)

## Test Metrics (`scripts/evaluate.py --split test --run-stage final --run-benchmark`)

| Metric | `EXP-04` (official) | `EXP-03` (previous, `...1758`) |
| :--- | :--- | :--- |
| **Accuracy** | **`0.9905`** (`0.9904761904761905`) | `0.9880` (`0.987991718426501`) |
| **Macro Precision** | **`0.9907`** (`0.9906774076597461`) | `0.9885` (`0.9885467108107246`) |
| **Macro Recall** | **`0.9905`** (`0.9904556067394461`) | `0.9880` (`0.9879945731053199`) |
| **Macro F1** | **`0.9905`** (`0.9904697932070569`) | `0.9880` (`0.9880378606250616`) |
| **Total Errors** | **`23 / 2415`** | `29 / 2415` |

## T4 Inference Benchmark (`bs=32`, FP32, `warmup=10`, `timed=50`)

- **Parameters:** `15,791,598` (`15,791,598` trainable)
- **Median latency:** `15.347 ms/batch` (`0.4796 ms/sample`, `2,085.1 samples/sec`)
- **Peak CUDA memory:** `280.3438 MiB`

## Top Confused Pairs (`EXP-04`, 23 total errors)

| True | Predicted | Count | Rate (within true class) | Share of total errors |
| :--- | :--- | :---: | :---: | :---: |
| `き` (`ki`, 6) | `を` (`wo`, 44) | 2 / 52 | 3.85% | 8.70% |

All remaining 21 errors are isolated single-occurrence pairs (count = 1 each).

## Reproduce

```bash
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
