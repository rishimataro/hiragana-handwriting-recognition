# VGG-06: Evaluate VGG-16 and Analyze Errors

- **Task ID:** VGG-06 (`#31`)
- **Owner:** TV02 (`@Mintori09`)
- **Frozen Run ID (official, 30/30 epochs):** `vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739`
- **Config:** `configs/models/vgg16.yaml` + `experiments/configs/vgg16_exp04_adamw_cosine.yaml` (`AdamW lr=0.0003`, `wd=0.0005`, `CosineAnnealingLR`, `augmentation.enabled=false`, `seed=42`, `30/30 epochs`, `best_epoch=25`, `val_loss=0.007747`, `val_acc=0.998344`, `train_acc=1.000000`)
- **Checkpoint Provenance:** `SHA-256: c8d657da9cc6b670c9ffefce1903766305dde2d3de5798a1733a75c6306762d8` (`180.8336 MiB` full / `60.30 MiB` weights-only), training commit `7cef7f8`, frozen at `2026-12-23T04:43:31.920947+00:00`
- **Dataset:** `etl7-hiragana46-clean-v1` (`test` split, `n_samples=2415`, 46 classes, `split_digest_sha256: e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`)

## Test Metrics (`scripts/evaluate.py --split test --run-stage final --run-benchmark`)

| Metric | `EXP-04` (30/30 ep, latest) | `EXP-04` (early stop, `vgg16_exp04_adamw_cosine_s42`) | `EXP-03` (old, `...1758`) |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **`0.9959`** (`0.9958592132505176`) | `0.9905` (`0.9904761904761905`) | `0.9880` (`0.987991718426501`) |
| **Macro Precision** | **`0.9960`** (`0.995957045076381`) | `0.9907` (`0.9906774076597461`) | `0.9885` (`0.9885467108107246`) |
| **Macro Recall** | **`0.9958`** (`0.9958430617782547`) | `0.9905` (`0.9904556067394461`) | `0.9880` (`0.9879945731053199`) |
| **Macro F1** | **`0.9959`** (`0.9958536575372463`) | `0.9905` (`0.9904697932070569`) | `0.9880` (`0.9880378606250616`) |
| **Total Errors** | **`10 / 2415`** | `23 / 2415` | `29 / 2415` |
| **Wilson 95% CI** | **`99.24–99.77%`** | — | — |
| **Classes F1 = 1 / Recall = 1** | **`31/46` / `38/46`** | — | — |

## T4 Inference Benchmark (`bs=32`, FP32, `warmup=10`, `timed=50`)

- **Parameters:** `15,791,598` (`15,791,598` trainable)
- **Median latency:** `15.2012 ms/batch` (`0.4750 ms/sample`, `2,105.09 samples/sec`, P95 `20.0627 ms/batch`)
- **Peak CUDA memory:** `280.3438 MiB`
- **Training time (30 ep):** `802.8914 s` (`26.7630 s/epoch`)

## Error Analysis (`EXP-04` 30/30 ep, 10 total errors)

- **Lowest recall classes:** `の` (`no`, recall `96.1538%`, F1 `97.0874%`, 2 errors) and `る` (`ru`, recall `96.1538%`, F1 `98.0392%`, 2 errors).
- **Confused pairs:** 10 isolated single-occurrence pairs (no pair repeated ≥ 2 times): `の→ぬ`, `の→み`, `も→か`, `ゆ→か`, `ら→こ`, `る→ま`, `る→ろ`, `く→こ`, `つ→の`, `わ→や`.
- **Error confidence:** `6/10` misclassified samples have `pred_confidence >= 0.9` (median `0.930`).

## Reproduce

```bash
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
