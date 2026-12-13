# Nghiên cứu DenseNet-121 — TV03

## Nguồn

- [Densely Connected Convolutional Networks (Huang et al., 2017 — arXiv:1608.06993)](https://arxiv.org/abs/1608.06993), Table 1 (DenseNet-121, growth rate $k=32$, compression $\theta=0.5$, bottleneck $4k=128$).
- Không sử dụng pretrained weights, transfer learning hay `torchvision.models`. Toàn bộ kiến trúc (`DenseLayer`, `DenseBlock`, `Transition`, `DenseNet121`) được tự cài đặt trong `src/models/densenet121/` và khởi tạo ngẫu nhiên (`Kaiming normal` cho `Conv2d`, `ones/zeros` cho `BatchNorm2d`, `normal(0, 0.01)` cho `Linear`).

## Kiến trúc & Bảng Stage / Shape cho đầu vào `64×64×3`

Mạng giữ nguyên cấu hình chuẩn `(6, 12, 24, 16)` với 5 bước giảm chiều không gian (`stride=2`): $64 \to 32 \to 16 \to 8 \to 4 \to 2 \to \text{GAP}(1 \times 1)$. Feature map trước global average pooling đạt kích thước `2×2` (không bị thoái hóa về `1×1`), phù hợp với ảnh Hiragana `64×64×3` trong hợp đồng dữ liệu chung.

| Stage | Toán tử / Block | Cấu hình lớp | Kênh vào → Kênh ra | Stride | Output Shape (`B, C, H, W`) |
|---|---|---|---|---|---|
| Input | Ảnh RGB chuẩn hóa | — | `3` | — | `(B, 3, 64, 64)` |
| Stem Conv | `Conv2d(7×7, pad=3)` + `BN` + `ReLU` | 1 conv | `3 → 64` | 2 | `(B, 64, 32, 32)` |
| Stem Pool | `MaxPool2d(3×3, pad=1)` | — | `64 → 64` | 2 | `(B, 64, 16, 16)` |
| DenseBlock 1 | 6 × `DenseLayer(BN-ReLU-1×1-BN-ReLU-3×3, k=32)` | `6` layers | `64 → 256` | 1 | `(B, 256, 16, 16)` |
| Transition 1 | `BN-ReLU-Conv(1×1)` + `AvgPool2d(2×2)` | $\theta = 0.5$ | `256 → 128` | 2 | `(B, 128, 8, 8)` |
| DenseBlock 2 | 12 × `DenseLayer(..., k=32)` | `12` layers | `128 → 512` | 1 | `(B, 512, 8, 8)` |
| Transition 2 | `BN-ReLU-Conv(1×1)` + `AvgPool2d(2×2)` | $\theta = 0.5$ | `512 → 256` | 2 | `(B, 256, 4, 4)` |
| DenseBlock 3 | 24 × `DenseLayer(..., k=32)` | `24` layers | `256 → 1024` | 1 | `(B, 1024, 4, 4)` |
| Transition 3 | `BN-ReLU-Conv(1×1)` + `AvgPool2d(2×2)` | $\theta = 0.5$ | `1024 → 512` | 2 | `(B, 512, 2, 2)` |
| DenseBlock 4 | 16 × `DenseLayer(..., k=32)` | `16` layers | `512 → 1024` | 1 | `(B, 1024, 2, 2)` |
| Final Norm + Pool | `BatchNorm2d(1024)` + `ReLU` + `AdaptiveAvgPool2d(1)` | — | `1024 → 1024` | — | `(B, 1024)` |
| Classifier | `Linear(1024 → 46)` | — | `1024 → 46` | — | `(B, 46)` raw logits |

- **Tổng số tham số (cho `num_classes=46`):** **`7,001,006`** tham số (`100%` trainable, `0` non-trainable).
- **Cơ chế dense connectivity:** Ở tầng thứ $\ell$ trong mỗi `DenseBlock`, đầu ra mới $H_\ell([x_0, \dots, x_{\ell-1}])$ (`k=32` kênh) được **nối theo chiều kênh (`torch.cat(..., dim=1)`)** với toàn bộ feature map trước đó, giúp tái sử dụng đặc trưng nét chữ (feature reuse) và truyền gradient trực tiếp qua 121 lớp sâu khi train từ đầu.

## Khác biệt so với bản gốc ImageNet (`224×224`, 1000 lớp)

1. Đầu vào mặc định `64×64×3` thay vì `224×224×3` (hàm `forward` vẫn tương thích cả `224×224×3` nhờ `AdaptiveAvgPool2d(1)`); feature map cuối trước global average pooling là `2×2` thay vì `7×7`.
2. Lớp phân loại đầu ra `num_classes=46` (46 ký tự Hiragana cơ bản theo Gojūon mapping) trả về **raw logits** `(B, 46)` cho `nn.CrossEntropyLoss` (không dùng Softmax trong `forward`).
3. Không dùng pretrained weights (`configs/models/densenet121.yaml`: `weights: null`, `growth_rate: 32`, `drop_rate: 0.0`).

## Trạng thái kiểm chứng

- **Kiến trúc, cấu hình & notebook (`DEN-01..03`):** Đã triển khai `src/models/densenet121/{blocks,model,__init__}.py`, `tests/test_densenet121.py`, `experiments/configs/densenet121_exp01..05*.yaml`, và `notebooks/models/05_densenet121.ipynb`.
- **Kiểm thử tự động:**
  - `python scripts/check_scaffold.py`: pass (`0` lỗi).
  - `python -m ruff check .` & `ruff format --check`: pass.
  - `pytest tests/test_densenet121.py tests/test_training.py tests/test_checkpoint.py -v`: **`47 passed`** (`0 failed`, `0 skipped`).
- **Còn chờ giai đoạn đánh giá chính thức:**
  - `DEN-06` & `DEN-07`: đánh giá chính thức 1 lần duy nhất trên tập `test` (`2,415` ảnh), confusion matrix 46×46 và error analysis thông qua module `src/evaluation/*` (`EVAL-01..06`).

## Kết quả thực nghiệm trên Google Colab T4 GPU (`DEN-04..05`)

Tất cả các run dùng chung `etl7-hiragana46-clean-v1` (`11,270` train / `2,415` val / `2,415` test, `seed=42`, chỉ chọn cấu hình qua validation, tuyệt đối không chạm tập `test`).

| Thí nghiệm | Cấu hình chính | Run ID | Stop / Epochs | Best Val Loss (@ep) | Val Acc tại Best Loss | Max Val Acc (@ep) |
|---|---|---|---|---|---|---|
| `EXP-01` (baseline) | Adam `lr=0.001`, `wd=0`, no aug, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_baseline_s42_20261213-1012` | `early_stop` / `19` (`1..19`) | `0.0180` (`ep 14`) | `99.46%` | `99.46%` (`ep 14`) |
| `EXP-02` | Adam `lr=0.0003`, `wd=0`, no aug, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_lr-0p0003_s42_20261213-1023` | `early_stop` / `12` (`1..12`) | `0.0163` (`ep 7`) | `99.63%` | `99.63%` (`ep 7`) |
| `EXP-03` | Adam `lr=0.001`, `wd=0`, train-only aug mặc định, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_baseline-aug_s42_20261213-1030` | `early_stop` / `18` (`1..18`) | `0.0169` (`ep 13`) | `99.42%` | `99.42%` (`ep 13`) |
| **`EXP-04` (Đã chọn)** | **AdamW (`lr=0.001`, `wd=0.0005`) + `CosineAnnealingLR` + `patience=8` + aug mặc định, `bs=32`** | `densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042` | **`max_epochs` / `30` (`1..30`)** | **`0.0084` (`ep 28`)** | **`99.83%`** | **`99.83%` (`ep 28`)** |
| `EXP-05` | `EXP-04` + `label_smoothing=0.05`, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_adamw-cosine-ls005_s42_20261213-1101` | `max_epochs` / `30` (`1..30`) | `0.3904` (`ep 28`)* | `99.75%` | `99.75%` (`ep 28`) |

*\*Với `label_smoothing=0.05`, hàm Cross-Entropy có sàn dương lý thuyết (`≈ 0.3866` khi xác suất dự đoán đúng tiến về `1.0`), nên cần so sánh `EXP-05` với `EXP-04` qua `val_accuracy` thay vì giá trị thô của `val_loss`.*

### Phân tích & Quyết định chốt cấu hình trên Validation (`DEN-05` → `DEN-06`)

- **Cấu hình được chọn:** **`EXP-04`** (`experiments/configs/densenet121_exp04_adamw_cosine.yaml`, run `densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042`).
- **Nhận xét từ chuỗi thí nghiệm:**
  1. Ở baseline (`EXP-01`, Adam `lr=0.001` cố định), DenseNet-121 hội tụ nhanh nhưng xuất hiện dao động `val_loss` ở nửa sau (`ep 15..19`), dừng sớm tại `ep 19` (`best_val_loss=0.0180`, `99.46%`).
  2. Giảm `lr` xuống `0.0003` (`EXP-02`) giúp giảm `val_loss` xuống `0.0163` và tăng độ chính xác lên `99.63%`, chứng tỏ tốc độ học cố định `0.001` là hơi lớn ở giai đoạn tinh chỉnh cuối.
  3. Kết hợp **`AdamW (weight_decay=0.0005)` + `CosineAnnealingLR` + train-only augmentation (`EXP-04`)** giải quyết triệt để dao động cuối kỳ: `val_loss` giảm hơn 2 lần so với baseline (`0.0180 → 0.0084`) và `val_accuracy` đạt **`99.83%`** (`2,411 / 2,415` ảnh validation đúng — chỉ sai `4` ảnh).
  4. Thêm `label_smoothing=0.05` (`EXP-05`) đạt `99.75%` (kém `EXP-04` 2 ảnh), đồng thời `EXP-04` giữ nguyên `loss: cross_entropy` (`label_smoothing=0.0`, `batch_size=32`), đồng nhất 100% hợp đồng hàm loss khởi đầu với các mô hình còn lại.
- **Checkpoint sẵn sàng cho đánh giá tập `test` duy nhất (`EVAL`):**
  `artifacts/densenet121/checkpoints/densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042/best.pt`
