# Nghiên cứu MobileNetV3-Small — TV04

## Nguồn

- [Searching for MobileNetV3 (Howard et al., 2019 — arXiv:1905.02244)](https://arxiv.org/abs/1905.02244), Table 2 (MobileNetV3-Small).
- Không sử dụng pretrained weights, transfer learning hay `torchvision.models`. Toàn bộ layer/block được tự cài đặt trong `src/models/mobilenetv3/` và khởi tạo ngẫu nhiên (`Kaiming normal` cho `Conv2d`, `ones/zeros` cho `BatchNorm2d`, `normal(0, 0.01)` cho `Linear`).

## Kiến trúc & Bảng Stage / Shape cho đầu vào `64×64×3`

Mặc định giữ nguyên 5 lần giảm chiều (`stride=2`), rất phù hợp với ảnh `64×64`: $64 \to 32 \to 16 \to 8 \to 4 \to 2 \to \text{GAP}(1 \times 1)$, không bị thoái hóa thành `1×1` trước global pooling.

| Stage | Toán tử / Block | Kernel | Exp | Out (`width_mult=1.0`) | SE | Activation | Stride | Output Shape (`B, C, H, W`) |
|---|---|---|---|---|---|---|---|---|
| Input | Ảnh RGB chuẩn hóa | — | — | 3 | — | — | — | `(B, 3, 64, 64)` |
| Stem | `ConvNormActivation` | `3×3` | — | 16 | No | `HardSwish` | 2 | `(B, 16, 32, 32)` |
| bneck 1 | `InvertedResidual` | `3×3` | 16 | 16 | Yes | `ReLU` | 2 | `(B, 16, 16, 16)` |
| bneck 2 | `InvertedResidual` | `3×3` | 72 | 24 | No | `ReLU` | 2 | `(B, 24, 8, 8)` |
| bneck 3 | `InvertedResidual` | `3×3` | 88 | 24 | No | `ReLU` | 1 | `(B, 24, 8, 8)` |
| bneck 4 | `InvertedResidual` | `5×5` | 96 | 40 | Yes | `HardSwish` | 2 | `(B, 40, 4, 4)` |
| bneck 5 | `InvertedResidual` | `5×5` | 240 | 40 | Yes | `HardSwish` | 1 | `(B, 40, 4, 4)` |
| bneck 6 | `InvertedResidual` | `5×5` | 240 | 40 | Yes | `HardSwish` | 1 | `(B, 40, 4, 4)` |
| bneck 7 | `InvertedResidual` | `5×5` | 120 | 48 | Yes | `HardSwish` | 1 | `(B, 48, 4, 4)` |
| bneck 8 | `InvertedResidual` | `5×5` | 144 | 48 | Yes | `HardSwish` | 1 | `(B, 48, 4, 4)` |
| bneck 9 | `InvertedResidual` | `5×5` | 288 | 96 | Yes | `HardSwish` | 2 | `(B, 96, 2, 2)` |
| bneck 10 | `InvertedResidual` | `5×5` | 576 | 96 | Yes | `HardSwish` | 1 | `(B, 96, 2, 2)` |
| bneck 11 | `InvertedResidual` | `5×5` | 576 | 96 | Yes | `HardSwish` | 1 | `(B, 96, 2, 2)` |
| Conv last | `ConvNormActivation` | `1×1` | — | 576 | No | `HardSwish` | 1 | `(B, 576, 2, 2)` |
| Pool + Flatten | `AdaptiveAvgPool2d(1)` | — | — | 576 | — | — | — | `(B, 576)` |
| Classifier | `Linear(576→1024)` + `HardSwish` + `Dropout(0.2)` + `Linear(1024→46)` | — | — | 46 | — | — | — | `(B, 46)` raw logits |

## Khác biệt so với bản gốc ImageNet (`224×224`, 1000 lớp)

1. Đầu vào mặc định `64×64×3` thay vì `224×224×3`; feature map trước `AdaptiveAvgPool2d(1)` là `2×2` thay vì `7×7`.
2. Lớp phân loại đầu ra `num_classes=46` (46 Hiragana cơ bản theo Gojūon mapping) với raw logits cho `nn.CrossEntropyLoss` (không dùng Softmax trong `forward`).
3. Hỗ trợ `width_mult` qua `make_divisible(..., 8)` (`configs/models/mobilenetv3_small.yaml`: `variant: mobilenet_v3_small`, `weights: null`).

## Trạng thái kiểm chứng

- **Kiến trúc & cấu hình (`MNV-01..02`):** Đã triển khai `src/models/mobilenetv3/{layers,blocks,model,__init__}.py`, `tests/test_{models,mobilenetv3}.py`, `experiments/configs/mobilenetv3_exp01..06*.yaml`, và `notebooks/models/06_mobilenetv3.ipynb`.
- **Kiểm thử trên Google Colab Tesla T4 (`98c5d17`, Python `3.13.18`, PyTorch `2.14.1+cu130`, `SEED=42`):**
  - `pytest tests/test_models.py tests/test_mobilenetv3.py tests/test_training.py tests/test_checkpoint.py -v`: **`50 passed in 20.19s`** (`0 failed`, `0 skipped`).
  - `profile_smoke_step(batch_size=32, steps=10)`: `1,565,006` tham số (tất cả trainable), `mean_step_seconds = 0.237281s`, `peak_cuda_memory_mb = 103.471 MB`.
- **Còn chờ dependency thành viên khác:**
  - `MNV-03` (#42): đã tích hợp chạy qua `scripts/train.py`, phần đăng ký qua `src/models/registry.py` đang chờ `INT-01` (`@nguyenthuylinh05`).
  - `MNV-06` (#45) & `MNV-07` (#46): đang chờ `EVAL-01..03` (`src/evaluation/*`, `@TruyenThanhhhh`) và `INT-01`/`INT-02` để đánh giá chính thức trên tập `test` (`2,415` ảnh), confusion matrix và error analysis.

## Kết quả thực nghiệm trên Google Colab T4 GPU (`MNV-03..05`)

Tất cả các run dùng chung `etl7-hiragana46-clean-v1` (`11,270` train / `2,415` val / `2,415` test, chỉ chọn cấu hình qua validation, tuyệt đối không chạm tập `test`).

| Thí nghiệm | Cấu hình chính | Commit / Run ID | Stop / Epochs | Best Val Loss (@ep) | Val Acc tại Best Loss | Max Val Acc (@ep) |
|---|---|---|---|---|---|---|
| `EXP-00` (smoke) | Adam `lr=0.001`, 1 epoch, 4 batches | `fd6b3af` / `..._smoke-exp00_s42_20261212-1639` | `max_epochs` / `1` | `3.830613` (`ep 1`) | `0.00%` | `0.00%` (`ep 1`) |
| `EXP-01` (baseline) | Adam `lr=0.001`, `wd=0`, no aug, `bs=32` | `fd6b3af` / `..._baseline_s42_20261212-1639` | `early_stop` / `13` | `0.111854` (`ep 8`) | `96.81%` | `97.06%` (`ep 13`) |
| `EXP-01` *(đợt cũ Drive)* | Adam `lr=0.001`, `wd=0`, no aug, `bs=32` | `6ed2282` / `..._baseline_s42_20261212-1514` | `early_stop` / `19` | `0.083399` (`ep 14`) | `97.85%` | `98.14%` (`ep 16`) |
| `EXP-02` | Adam `lr=0.0003`, `wd=0`, no aug, `bs=32` | `fd6b3af` / `..._lr-0p0003_s42_20261212-1643` | `early_stop` / `12` | `0.169204` (`ep 7`) | `94.74%` | `95.40%` (`ep 9`) |
| `EXP-03` (`lr=0.0003`) | Adam `lr=0.0003` + train-only aug mặc định, `bs=32` | `fd6b3af` / `..._lr-0p0003-aug_s42_20261212-1647` | `early_stop` / `24` | `0.138357` (`ep 19`) | `96.15%` | `96.69%` (`ep 23`) |
| `EXP-03` (`lr=0.001`) | Adam `lr=0.001` + train-only aug mặc định, `bs=32` | `fd6b3af` / `..._lr-0p001-aug_s42_20261212-1711` | `early_stop` / `20` | `0.100468` (`ep 15`) | `97.14%` | `97.14%` (`ep 15`) |
| **`EXP-04` (Đã chọn)** | **AdamW (`lr=0.001`, `wd=0.0005`) + `CosineAnnealingLR` + `patience=8` + aug mặc định, `bs=32`** | `98c5d17` / `..._adamw-cosine_s42_20261213-0744` | **`max_epochs` / `30`** | **`0.052315` (`ep 30`)** | **`98.84%`** | **`98.92%` (`ep 25`)** |
| `EXP-05` | `EXP-04` + aug nới nhẹ (`rot=8°`, `trans=0.08`, `scale=0.92..1.08`), `bs=32` | `98c5d17` / `..._adamw-cosine-aug8_s42_20261213-0755` | `max_epochs` / `30` | `0.059200` (`ep 30`) | `98.39%` | `98.39%` (`ep 30`) |
| `EXP-06` | `EXP-04` + `label_smoothing=0.05`, `bs=32` | `98c5d17` / `..._adamw-cosine-ls005_s42_20261213-0806` | `max_epochs` / `30` | `0.420283` (`ep 24`)* | `98.88%` | `98.96%` (`ep 28`) |
| `EXP-06b` *(ablation)* | `EXP-06` + `batch_size=64` | `98c5d17` / `..._adamw-cosine-ls005-bs64_s42_20261213-0817` | `max_epochs` / `30` | `0.444506` (`ep 30`)* | `98.14%` | `98.22%` (`ep 19`) |

*\*Với `label_smoothing=0.05`, hàm loss có sàn dương lý thuyết (`train_loss ≈ 0.3866` khi `train_acc = 1.0000`), nên cần đối chiếu `EXP-06`/`EXP-06b` với `EXP-04` qua `val_accuracy` thay vì giá trị thô của `val_loss`.*

### Quyết định chốt cấu hình trên Validation (`MNV-05` → `MNV-06`)

- **Cấu hình được chọn:** **`EXP-04`** (`experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml`, run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744`).
- **Lý do chọn `EXP-04`:**
  1. `CosineAnnealingLR` + `AdamW (weight_decay=0.0005)` loại bỏ hoàn toàn các cú spike `val_loss` ở nửa sau epoch (`17..30`), giảm `best_val_loss` gần một nửa so với `EXP-03` (`0.100468 → 0.052315`) và đạt **`98.84%`** tại best checkpoint (`ep 30`, đỉnh **`98.92%`** tại `ep 25`).
  2. Giữ nguyên `loss: cross_entropy` với **`label_smoothing: 0.0`** và **`batch_size: 32`**, đồng nhất 100% với hợp đồng hàm loss khởi đầu và cấu hình baseline của 3 kiến trúc còn lại (`ResNet-18`, `VGG-16`, `DenseNet-121`), trong khi độ chính xác trên `2,415` ảnh validation gần như tương đương `EXP-06` (`98.84%` vs `98.88%` tại best checkpoint, chỉ chênh `1` ảnh).
  3. Checkpoint chuẩn bị sẵn sàng trên Drive nhóm để chấm tập `test` 1 lần duy nhất khi `EVAL-01..03` hoàn thiện: `artifacts/mobilenetv3/checkpoints/mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt`.
