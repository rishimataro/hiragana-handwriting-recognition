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

## Trạng thái kiểm chứng (`DEN-01..07`)

- **Môi trường Colab đã kiểm chứng:** Python `3.13.18`, PyTorch `2.14.1+cu130`, TorchVision `0.29.1+cu130`, CUDA `13.0`, GPU `Tesla T4` (`14.56 GB VRAM`), `SEED=42`.
- **Kiến trúc, cấu hình & notebook (`DEN-01..03`):** Đã triển khai `src/models/densenet121/{blocks,model,__init__}.py`, `tests/test_densenet121.py`, `experiments/configs/densenet121_exp01..05*.yaml`, và `notebooks/models/05_densenet121.ipynb`.
- **Kiểm thử tự động trên Google Colab Tesla T4:**
  - `python scripts/check_scaffold.py`, `ruff check .`, `ruff format --check`: pass.
  - `pytest tests/test_densenet121.py tests/test_training.py tests/test_checkpoint.py -v`: **`47 passed`** (`0 failed`, `0 skipped`).
  - `profile_smoke_step(batch_size=32, steps=10)` (training forward+backward): `7,001,006` tham số (100% trainable), `mean_step_seconds = 0.241978s`, `peak_cuda_memory_mb = 442.912 MB`.

## Kết quả thực nghiệm trên Validation — Google Colab T4 GPU (`DEN-04..05`)

Tất cả các run dùng chung `etl7-hiragana46-clean-v1` (`11,270` train / `2,415` val / `2,415` test, `seed=42`, chỉ chọn cấu hình qua validation, tuyệt đối không chạm tập `test` trong lúc train/tuning).

| Thí nghiệm | Cấu hình chính | Run ID | Stop / Epochs | Best Val Loss (@ep) | Val Acc tại Best Loss | Max Val Acc (@ep) |
|---|---|---|---|---|---|---|
| `EXP-01` (baseline) | Adam `lr=0.001`, `wd=0`, no aug, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_baseline_s42_20261213-1012` | `early_stop` / `19` (`1..19`) | `0.0180` (`ep 14`) | `99.46%` | `99.46%` (`ep 14`) |
| `EXP-02` | Adam `lr=0.0003`, `wd=0`, no aug, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_lr-0p0003_s42_20261213-1023` | `early_stop` / `12` (`1..12`) | `0.0163` (`ep 7`) | `99.63%` | `99.63%` (`ep 7`) |
| `EXP-03` | Adam `lr=0.001`, `wd=0`, train-only aug mặc định, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_baseline-aug_s42_20261213-1030` | `early_stop` / `18` (`1..18`) | `0.0169` (`ep 13`) | `99.42%` | `99.42%` (`ep 13`) |
| **`EXP-04` (Đã chọn)** | **AdamW (`lr=0.001`, `wd=0.0005`) + `CosineAnnealingLR` + `patience=8` + aug mặc định, `bs=32`** | `densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042` | **`max_epochs` / `30` (`1..30`)** | **`0.0084` (`ep 28`)** | **`99.83%`** | **`99.83%` (`ep 28`)** |
| `EXP-05` | `EXP-04` + `label_smoothing=0.05`, `bs=32` | `densenet121_etl7-hiragana46-clean-v1_adamw-cosine-ls005_s42_20261213-1101` | `max_epochs` / `30` (`1..30`) | `0.3904` (`ep 28`)* | `99.75%` | `99.75%` (`ep 28`) |

*\*Với `label_smoothing=0.05`, hàm Cross-Entropy có sàn dương lý thuyết (`≈ 0.3866` khi xác suất dự đoán đúng tiến về `1.0`), nên cần so sánh `EXP-05` với `EXP-04` qua `val_accuracy` thay vì giá trị thô của `val_loss`.*

### Phân tích & Quyết định chốt cấu hình trên Validation (`DEN-05` → `DEN-06`)

- **Cấu hình được khóa (frozen) trước khi đánh giá test:** **`EXP-04`** (`experiments/configs/densenet121_exp04_adamw_cosine.yaml`, run `densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042`, `best_epoch=28`).
- **Lý do chọn `EXP-04`:**
  1. Ở baseline (`EXP-01`, Adam `lr=0.001` cố định), DenseNet-121 hội tụ nhanh nhưng xuất hiện dao động `val_loss` ở nửa sau (`ep 15..19`), dừng sớm tại `ep 19` (`best_val_loss=0.0180`, `99.46%`).
  2. Giảm `lr` xuống `0.0003` (`EXP-02`) giảm `val_loss` xuống `0.0163` (`99.63%`), cho thấy tốc độ học cố định `0.001` hơi lớn ở giai đoạn tinh chỉnh cuối.
  3. Kết hợp **`AdamW (weight_decay=0.0005)` + `CosineAnnealingLR` + train-only augmentation (`EXP-04`)** loại bỏ dao động cuối kỳ: `val_loss` giảm hơn 2 lần so với baseline (`0.0180 → 0.0084`) và `val_accuracy` đạt **`99.83%`** (`2,411 / 2,415` ảnh validation đúng — chỉ sai `4` ảnh).
  4. `EXP-05` (`label_smoothing=0.05`) đạt `99.75%` (kém `EXP-04` 2 ảnh), đồng thời `EXP-04` giữ nguyên `loss: cross_entropy` (`label_smoothing=0.0`, `batch_size=32`), đồng nhất 100% hợp đồng hàm loss khởi đầu với các mô hình còn lại.

## Kết quả đánh giá chính thức trên tập Test & Phân tích lỗi (`DEN-06`, `DEN-07`)

Đánh giá **1 lần duy nhất** trên tập `test.csv` đã đóng băng (`2,415` ảnh, `shuffle=False`, `drop_last=False`, không augmentation) bằng shared evaluation CLI `python -m scripts.evaluate` (`EVAL-01..04`, PR #110), không tinh chỉnh lại siêu tham số sau khi xem kết quả test.

### Chỉ số phân loại chính thức (`test`, `N = 2,415`, 46 lớp cố định)

| Metric | Giá trị (tỷ lệ `0–1`) | Giá trị (`%`) | Ghi chú |
|---|---:|---:|---|
| **Test Accuracy** | `0.9963` | **`99.63%`** | Đúng `2,406 / 2,415` ảnh (`9` lỗi) |
| **Test Macro Precision** | `0.9963` | **`99.63%`** | Trung bình đều 46 lớp (`0..45`) |
| **Test Macro Recall** | `0.9963` | **`99.63%`** | Trung bình đều 46 lớp (`0..45`) |
| **Test Macro F1** | `0.9963` | **`99.63%`** | Trung bình đều 46 lớp (`0..45`) |

### Phân tích các cặp ký tự nhầm lẫn trên tập Test (toàn bộ `9` lỗi / `8` cặp)

| Nhãn thật | Ký tự thật | Nhãn dự đoán | Ký tự dự đoán | Số lần nhầm | Support lớp thật | Tỷ lệ lỗi trong lớp thật | Tỷ trọng trong tổng lỗi (`9`) |
|---:|:---:|---:|:---:|---:|---:|---:|---:|
| `40` | `る` (`ru`) | `42` | `ろ` (`ro`) | `2` | `52` | `3.85%` | `22.22%` |
| `24` | `の` (`no`) | `33` | `め` (`me`) | `1` | `52` | `1.92%` | `11.11%` |
| `28` | `へ` (`he`) | `17` | `つ` (`tsu`) | `1` | `52` | `1.92%` | `11.11%` |
| `34` | `も` (`mo`) | `16` | `ち` (`chi`) | `1` | `52` | `1.92%` | `11.11%` |
| `36` | `ゆ` (`yu`) | `5` | `か` (`ka`) | `1` | `52` | `1.92%` | `11.11%` |
| `7` | `く` (`ku`) | `9` | `こ` (`ko`) | `1` | `53` | `1.89%` | `11.11%` |
| `17` | `つ` (`tsu`) | `38` | `ら` (`ra`) | `1` | `53` | `1.89%` | `11.11%` |
| `27` | `ふ` (`fu`) | `28` | `へ` (`he`) | `1` | `53` | `1.89%` | `11.11%` |

- **Nhận xét dữ liệu thực tế:** Cặp nhầm lặp lại duy nhất là `る (ru) → ろ (ro)` (`2/9` lỗi), vốn là hai ký tự Hiragana có cấu trúc nét gần như đồng nhất và chỉ khác vòng khép nhỏ ở cuối nét (dễ bị mờ hoặc mất chi tiết khi viết tay nhanh trên ảnh `64×64`). Bảy lỗi còn lại phân tán đơn lẻ (`1` mẫu mỗi cặp) ở các nét cong/góc gần nhau (`の/め`, `へ/つ`, `く/こ`, `も/ち`).

### Benchmark tài nguyên & tốc độ suy luận (`EVAL-04`, Colab Tesla T4 GPU)

| Thông số đo | Giá trị thực tế | Điều kiện đo |
|---|---:|---|
| Tổng tham số (100% trainable) | `7,001,006` | `num_classes=46`, `64×64×3` |
| Dung lượng trọng số thuần (`state_dict`) | `27.2802 MB` | Không gồm optimizer/scheduler state |
| Dung lượng checkpoint đầy đủ (`best.pt`) | `81.0049 MB` | Gồm model + AdamW + scheduler + RNG state |
| Median Latency (forward-only, `bs=32`) | `24.9852 ms / batch` (`0.7808 ms / ảnh`) | `float32`, `warmup=10`, `timed_runs=50`, CUDA synced |
| Throughput suy luận | `1,280.76 ảnh / giây` | Forward-only, không tính tiền xử lý ảnh |
| Peak CUDA VRAM (suy luận `bs=32`) | `57.1309 MB` | So với `442.912 MB` khi train forward+backward (`bs=32`) |

- **Trade-off kiến trúc:** Cơ chế nối kênh dày đặc (`torch.cat`) giúp DenseNet-121 đạt độ chính xác rất cao (`99.63%` test) chỉ với `7.0M` tham số (`27.28 MB` weights-only), nhưng giữ nhiều feature map trung gian trong quá trình lan truyền ngược nên peak VRAM khi train (`442.91 MB` ở `bs=32`) cao hơn đáng kể so với mô hình nhẹ như MobileNetV3-Small (`103.47 MB`), trong khi VRAM lúc suy luận (`no_grad`) chỉ còn `57.13 MB`.

### Đường dẫn Artifact bàn giao trên Drive nhóm (`DEN-07`)

- **Frozen Best Checkpoint:** `artifacts/densenet121/checkpoints/densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042/best.pt`
- **Training Logs & History:** `artifacts/densenet121/logs/densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042/{history.csv,resolved_config.yaml,run_metadata.json,train.log}`
- **Official Test Evaluation Bundle:** `artifacts/metrics/densenet121_final_test/{metrics.json,per_class_metrics.csv,confusion_matrix.csv,confusion_matrix.json,confusion_matrix.png,confused_pairs.csv,misclassified_samples.csv,error_gallery.png,benchmark.json}`
