# Nghiên cứu VGG-16 — TV02

## Nguồn tham khảo

Simonyan & Zisserman (2014), [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556) (`arXiv:1409.1556`, Configuration D). Dự án huấn luyện hoàn toàn **từ đầu (train from scratch)**, `weights=None`, không dùng pretrained weights hay transfer learning.

## Mục tiêu và hợp đồng mô hình

TV02 (`@Mintori09`) sở hữu:

- Mã nguồn kiến trúc: [src/models/vgg16/blocks.py](../../src/models/vgg16/blocks.py), [src/models/vgg16/model.py](../../src/models/vgg16/model.py), [src/models/vgg16/\_\_init\_\_.py](../../src/models/vgg16/__init__.py).
- Cấu hình mô hình: [configs/models/vgg16.yaml](../../configs/models/vgg16.yaml) (`name: vgg16`, `variant: vgg16_bn_compact`, `weights: null`).
- Cấu hình thí nghiệm: `experiments/configs/vgg16_exp01_baseline.yaml` .. `vgg16_exp04_adamw_cosine.yaml`.
- Notebook & báo cáo: [04_vgg16.ipynb](../../notebooks/models/04_vgg16.ipynb), [FINAL-02.md](../tasks/FINAL-02.md), [VGG-06.md](../tasks/VGG-06.md), [VGG-07.md](../tasks/VGG-07.md).

Hợp đồng đầu vào/đầu ra:

- `build_model(num_classes: int = 46)` nhận tensor 4D `(B, 3, 64, 64)` (`BCHW`, grayscale nhân thành 3 kênh) và trả raw logits `(B, 46)` (không `Softmax` trước `CrossEntropyLoss`).
- Kiểm tra đầu vào tại `forward()`: yêu cầu tensor 4D, đúng `in_channels`, kích thước không gian `>= (32, 32)` cho 5 tầng `MaxPool2d(2, 2)`.
- Khởi tạo trọng số ngẫu nhiên trong `_initialize_weights()`:
  - `Conv2d`: Kaiming normal (`mode="fan_out"`, `nonlinearity="relu"`), `bias=0` (khi có bias).
  - `BatchNorm2d`: `weight=1`, `bias=0`.
  - `Linear`: normal `(mean=0.0, std=0.01)`, `bias=0`.

## Khác biệt so với VGG-16 gốc (ImageNet)

Biến thể mặc định của dự án được đặt tên rõ là **`vgg16_bn_compact`** (không gọi là VGG-16 nguyên bản của ImageNet):

| Thành phần | VGG-16 gốc (ImageNet, Config D) | `vgg16_bn_compact` (dự án này) | Lý do |
| :--- | :--- | :--- | :--- |
| Kích thước đầu vào | `224×224×3` | `64×64×3` | Khớp hợp đồng dữ liệu `etl7-hiragana46-clean-v1` |
| Chuẩn hóa sau Conv | Không có `BatchNorm2d` | `BatchNorm2d` sau mỗi `Conv2d 3×3` (`bias=False`) | Ổn định gradient khi train from scratch trên ảnh `64×64`; có thể tắt bằng `batch_norm=False` (`vgg16_compact`) |
| Pooling trước classifier | Flatten `7×7×512 = 25,088` | `AdaptiveAvgPool2d((2, 2))` → `2,048` | Khớp spatial cuối `2×2` của ảnh `64×64` và vẫn chạy được với `224×224` |
| Classifier head | `4096 → 4096 → 1000` | `2048 → 512 → Dropout(0.5) → 46` | Giảm mạnh overfitting và chi phí bộ nhớ cho bài toán 46 lớp Hiragana |
| Số tham số | ~138M (ImageNet) | **`15,791,598`** (tính giải tích từ code) | Nhỏ hơn ~8.7× so với bản ImageNet gốc |

## Lịch trình kích thước feature map và số tham số (`64×64`)

Cấu trúc 5 stage gồm `[2, 2, 3, 3, 3]` lớp `Conv2d(3×3, stride=1, padding=1)`, mỗi stage kết thúc bằng `MaxPool2d(kernel_size=2, stride=2)`:

| Stage | Số lớp Conv | Kênh vào → ra | Spatial sau MaxPool | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Input | — | `3` | `64×64` | Tensor `(B, 3, 64, 64)` |
| `block1` | 2 | `3 → 64` | `32×32` | `Conv3×3 + BN + ReLU` × 2 + MaxPool |
| `block2` | 2 | `64 → 128` | `16×16` | `Conv3×3 + BN + ReLU` × 2 + MaxPool |
| `block3` | 3 | `128 → 256` | `8×8` | `Conv3×3 + BN + ReLU` × 3 + MaxPool |
| `block4` | 3 | `256 → 512` | `4×4` | `Conv3×3 + BN + ReLU` × 3 + MaxPool |
| `block5` | 3 | `512 → 512` | `2×2` | `Conv3×3 + BN + ReLU` × 3 + MaxPool |
| `avgpool` | — | `512` | `2×2` | `AdaptiveAvgPool2d((2, 2))` → flatten `2,048` |
| `classifier` | — | `2048 → 512 → 46` | — | `Linear → ReLU → Dropout(0.5) → Linear` (logits) |

Phân bổ tham số (**đã xác minh trực tiếp bằng PyTorch `2.14.1+cu130` trên Colab Tesla T4**):

| Biến thể | `features` (Conv + BN/bias) | `classifier` | Tổng tham số | Weights-only `state_dict` đo được |
| :--- | ---: | ---: | ---: | ---: |
| `vgg16_bn_compact` (`batch_norm=True`, mặc định) | `14,718,912` (`14,710,464` conv + `8,448` BN) | `1,072,686` | **`15,791,598`** | **`60.2998 MiB`** |
| `vgg16_compact` (`batch_norm=False`) | `14,714,688` (`14,710,464` conv + `4,224` bias) | `1,072,686` | **`15,787,374`** | ~`60.22 MiB` (lý thuyết) |

> Ghi chú: `60.2998 MiB` là dung lượng file `torch.save(model.state_dict())` đo thật trên Colab. Full checkpoint (`best.pt` kèm optimizer state) chưa đo lại vì chưa mount Drive trong phiên CLI.

## Benchmark inference thực tế trên Google Colab Tesla T4 (`2026-12-19`)

Chạy trực tiếp qua `colab` CLI trên `Tesla T4` (`capability (7, 5)`, `PyTorch 2.14.1+cu130`, `vgg16_bn_compact`, FP32, `eval()` + `torch.no_grad()`, tensor ngẫu nhiên `(B, 3, 64, 64)` với `torch.cuda.synchronize()`, `warmup=10`, `timed=50`):

| Chỉ số | Giá trị đo được |
| :--- | ---: |
| **Tham số (`total / trainable`)** | `15,791,598 / 15,791,598` |
| **Weights-only `state_dict` (`.pt`)** | `60.2998 MiB` |
| **Median forward latency (`bs=32`)** | **`13.7803 ms/batch`** |
| **Mean forward latency (`bs=32`)** | `13.8442 ms/batch` |
| **P95 forward latency (`bs=32`)** | `14.1329 ms/batch` |
| **Throughput (`bs=32`, từ median)** | `2,322.16 img/s` |
| **Peak CUDA allocated memory (`bs=32`)** | **`279.8438 MiB`** |
| **Median forward latency (`bs=1`)** | `2.1787 ms/image` |

**Kết quả unit test trên Colab (`tests/test_vgg16.py`):** **8/8 PASSED** (`8.45s`, `PyTorch 2.14.1+cu130`, `EXIT: 0`), bao gồm `test_vgg16_config_composes`, `test_vgg16_architecture_spec_and_validation`, `test_vgg16_source_has_no_pretrained_or_softmax`, `test_vgg16_batch_sizes_and_gradients[1,4,16]`, `test_vgg16_blocks_scratch_init_and_input_validation`, và `test_vgg16_five_pooling_stages_and_classifier_features`.

## Kết quả thực nghiệm (tổng hợp từ `FINAL-02.md`, `VGG-06.md` và phiên Colab T4 `2026-12-19`)

Tất cả các run dùng chung dataset **`etl7-hiragana46-clean-v1`** (`11,270` train / `2,415` val / `2,415` test, `seed=42`, stratified `70/15/15`, `split_digest_sha256: e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`), `CrossEntropyLoss`, `patience=5` theo `val_loss`, augmentation chỉ áp dụng trên tập `train`.

| Experiment | Config | Optimizer / LR | Epochs (Max / Stop) | Aug | Run ID | Best `val_loss` / `val_acc` | Trạng thái |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **EXP-00** | Smoke (`04_vgg16.ipynb`) | Adam `0.001` | Smoke | `false` | `exp00_vgg16_smoke` | Smoke only | Kiểm tra tích hợp |
| **EXP-01 (local)** | [vgg16_exp01_baseline.yaml](../../experiments/configs/vgg16_exp01_baseline.yaml) | Adam `0.001` | `21 / 30` (bị dừng) | `false` | `exp01_vgg16_baseline` | `0.0300` / `0.9950` (epoch 18) | Có `best.pt` (`181M`) ở local |
| **EXP-02** | [vgg16_exp02_lr0003.yaml](../../experiments/configs/vgg16_exp02_lr0003.yaml) | Adam `0.0003` | `30 / 9` (`early_stop`) | `false` | `vgg16_etl7-hiragana46-clean-v1_baseline_s42_20261216-1715` | `0.0327` / `0.9901` (epoch 4) | Đã ghi nhận |
| **EXP-03 (run 1)** | [vgg16_exp03_aug.yaml](../../experiments/configs/vgg16_exp03_aug.yaml) | Adam `0.001` | `30 / 23` (`early_stop`) | `true` | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1720` | `0.0290` / `0.9917` (epoch 18) | Đã ghi nhận |
| **EXP-03 (run 2)** | [vgg16_exp03_aug.yaml](../../experiments/configs/vgg16_exp03_aug.yaml) | Adam `0.001` | `30 / 16` (`early_stop`) | `true` | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261216-1758` | `0.0395` / `0.9896` (epoch 11) | Lần test cũ (`98.80%`, `29` lỗi) |
| **EXP-04 (30/30 ep, SELECTED)** | [vgg16_exp04_adamw_cosine.yaml](../../experiments/configs/vgg16_exp04_adamw_cosine.yaml) | **AdamW `0.0003`, `wd=0.0005`, Cosine** | **`30 / 30`** (`max_epochs`) | `false` | `vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739` | **`0.007747` / `0.998344`** (epoch 25, `train_acc=100%`) | **Mới nhất — chọn bằng `val_loss` thấp nhất, đã freeze & chạy final test** |
| **EXP-01 (30/30 ep)** | [vgg16_exp01_baseline.yaml](../../experiments/configs/vgg16_exp01_baseline.yaml) | Adam `0.001` | `30 / 30` (`max_epochs`) | `false` | `vgg16_etl7-hiragana46-clean-v1_baseline_s42_20261222-0714` | `0.030779` / `0.992961` (epoch 21) | Đã chạy đủ 30/30 (`804.77 s`) |
| **EXP-02 (30/30 ep)** | [vgg16_exp02_lr0003.yaml](../../experiments/configs/vgg16_exp02_lr0003.yaml) | Adam `0.0003` | `30 / 30` (`max_epochs`) | `false` | `vgg16_etl7-hiragana46-clean-v1_lr-0p0003_s42_20261222-0722` | `0.009718` / `0.996273` (epoch 23) | Đã chạy đủ 30/30 (`796.73 s`) |
| **EXP-03 (30/30 ep)** | [vgg16_exp03_aug.yaml](../../experiments/configs/vgg16_exp03_aug.yaml) | Adam `0.001` | `30 / 30` (`max_epochs`) | `true` | `vgg16_etl7-hiragana46-clean-v1_baseline-aug_s42_20261222-0728` | `0.026559` / `0.993789` (epoch 28) | Đã chạy đủ 30/30 (`904.63 s`) |
| **EXP-04 (cũ, early stop)** | [vgg16_exp04_adamw_cosine.yaml](../../experiments/configs/vgg16_exp04_adamw_cosine.yaml) | AdamW `0.0003`, `wd=0.0005`, Cosine | `30 / 12` (`early_stop`) | `false` | `vgg16_exp04_adamw_cosine_s42` | `0.019021` / `0.994617` (epoch 7) | Lưu lịch sử (`23/2415` lỗi) |

> **Giải trình kỹ thuật về sai lệch nhỏ giữa các lần chạy cùng `seed=42`:** khi huấn luyện trên Tesla T4 (`PyTorch 2.14.1+cu130`), PyTorch phát cảnh báo:
> `UserWarning: adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True, warn_only=True)'.`
> Đây là nguyên nhân chính khiến hai lần chạy cùng `seed=42` (ví dụ `EXP-03` run 1 vs run 2) không thể khớp bit-for-bit trên GPU.

## Kết quả final test mới nhất — `EXP-04` 30/30 epochs (`2026-12-23`, frozen before test)

- **Run ID:** `vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739` (`stop_reason=max_epochs`, `30/30` epochs, tổng thời gian train **`802.8914 s`**, **`26.7630 s/epoch`**).
- **Best validation checkpoint:** epoch `25`, **`val_loss = 0.007747`**, **`val_acc = 99.8344%`**, `train_loss = 0.000170`, **`train_acc = 100.0000%`**.
- **Source commit (training):** `7cef7f8`.
- **Freeze timestamp (UTC):** `2026-12-23T04:43:31.920947+00:00` (trước khi chạy `scripts/evaluate.py`).
- **Checkpoint `best.pt`:** **`180.8336 MiB`** (`189,617,756` bytes), weights-only **`60.30 MiB`** (`63,229,165` bytes).
- **Checkpoint `SHA-256`:** `c8d657da9cc6b670c9ffefce1903766305dde2d3de5798a1733a75c6306762d8`.
- **Dataset split digest:** `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`.
- **Artifacts local (gitignored):** `artifacts/vgg16_30ep/metrics/vgg16_final_test/` (`metrics.json`, `benchmark.json`, `frozen_run.json`, `learning_curves.png`, `confusion_matrix.png`, `error_gallery.png`, `confused_pairs.csv`, `misclassified_samples.csv`, `per_class_metrics.csv`) và `artifacts/vgg16_30ep/vgg16/logs/`.

### Chỉ số chất lượng (`test`, `N=2,415`, 46 lớp)

| Chỉ số | `EXP-04` (30/30 ep, mới nhất) | `EXP-04` (early stop cũ) | `EXP-03` (cũ, `VGG-06`) |
| :--- | ---: | ---: | ---: |
| **Accuracy** | **`0.995859` (`99.59%`)** | `0.990476` (`99.05%`) | `0.987992` (`98.80%`) |
| **Macro Precision** | **`0.995957` (`99.60%`)** | `0.990677` (`99.07%`) | `0.988547` (`98.85%`) |
| **Macro Recall** | **`0.995843` (`99.58%`)** | `0.990456` (`99.05%`) | `0.987995` (`98.80%`) |
| **Macro F1** | **`0.995854` (`99.59%`)** | `0.990470` (`99.05%`) | `0.988038` (`98.80%`) |
| **Số mẫu sai** | **`10 / 2,415` (`0.41%`)** | `23 / 2,415` (`0.95%`) | `29 / 2,415` (`1.20%`) |
| **Wilson 95% CI** | **`99.24–99.77%`** | — | — |
| **Lớp F1 = 1 / Recall = 1** | **`31/46` / `38/46`** | — | — |

### Benchmark chính thức (`scripts/evaluate.py --run-benchmark`, Tesla T4, `bs=32`, FP32)

| Chỉ số | Giá trị đo được (`benchmark.json`) |
| :--- | ---: |
| **Median forward latency (`bs=32`)** | **`15.2012 ms/batch`** (`0.4750 ms/sample`) |
| **Mean / Min / P95 (`bs=32`)** | `15.9450` / `14.9707` / `20.0627 ms/batch` |
| **Throughput (`bs=32`)** | **`2,105.09 samples/sec`** |
| **Peak CUDA inference memory (`bs=32`)** | **`280.3438 MiB`** |
| **Weights-only / full checkpoint** | **`60.30 MiB` / `180.8336 MiB`** |

### Phân tích lỗi (`EXP-04` 30/30 ep, trên `10` lỗi)

- **Lớp recall thấp nhất:** `の` (`no`, recall `96.1538%`, F1 `97.0874%`, 2 lỗi) và `る` (`ru`, recall `96.1538%`, F1 `98.0392%`, 2 lỗi).
- **Cặp nhầm:** cả `10` lỗi đều là các cặp đơn lẻ (không cặp nào lặp lại ≥ 2 lần): `の→ぬ`, `の→み`, `も→か`, `ゆ→か`, `ら→こ`, `る→ま`, `る→ろ`, `く→こ`, `つ→の`, `わ→や`.
- **Điểm tin cậy trên lỗi:** `6/10` mẫu sai có `pred_confidence >= 0.9` (trung vị `0.930`).

## Đối chứng với thư viện chuẩn (`torchvision.models.vgg16_bn`, `weights=None`)

Theo [docs/LIBRARY_COMPARISON_GUIDE.md](../LIBRARY_COMPARISON_GUIDE.md), TV02 chạy thêm đối chứng **`torchvision.models.vgg16_bn`** khởi tạo ngẫu nhiên (`weights=None`, tuân thủ 100% hợp đồng scratch-only) bằng cùng `experiments/configs/vgg16_exp04_adamw_cosine.yaml`, cùng split `etl7-hiragana46-clean-v1` (`split_digest_sha256: e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`), cùng `seed=42`, cùng Tesla T4 (`PyTorch 2.14.1+cu130`, `torchvision 0.29.1+cu130`), nguồn code `4e36575` (`main`).

Notebook tái lập: [04b_vgg16_torchvision.ipynb](../../notebooks/models/04b_vgg16_torchvision.ipynb).

### Thông tin run thư viện (30/30 epochs mới nhất)

- **Run ID:** `vgg16_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261222-0747`
- **Stop reason:** `max_epochs` tại epoch `30` (`best_epoch=29`, `best_val_loss=0.019001`, `val_acc@best_epoch=99.7101%`, `train_loss=0.014325`, `train_acc=99.5386%`)
- **Thời gian huấn luyện (Colab T4):** **`1,439.8125 s`** (`47.9937 s/epoch`, ~24 phút cho 30 epoch)
- **Artifacts local (gitignored):** `artifacts/vgg16_30ep/metrics/vgg16_torchvision_none_test/` (`custom_vs_library.md`, `custom_vs_library.json`, `metrics.json`, `benchmark.json`, `confusion_matrix.png`, `error_gallery.png`, `confused_pairs.csv`) và `artifacts/vgg16_30ep/vgg16_torchvision/logs/`.
- **Lịch sử run cũ (early stop):** `vgg16_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261219-0814` (`early_stop` epoch 23, `best_epoch=18`, `best_val_loss=0.019144`, `993.44 s`, `17/2,415` lỗi).

### Bảng so sánh Custom vs TorchVision (`test`, `N=2,415`, 46 lớp, 30/30 epochs)

| Chỉ số | Custom (`vgg16_bn_compact`) | TorchVision (`vgg16_bn`, `weights=None`) | Chênh lệch (`Library − Custom`) |
| :--- | ---: | ---: | :--- |
| **Run ID** | `vgg16_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-0739` | `vgg16_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261222-0747` | — |
| **Accuracy** | **`0.995859` (`99.59%`)** | `0.994617` (`99.46%`) | **`−0.12` pp** (`−0.1242`) |
| **Macro Precision** | **`0.995957` (`99.60%`)** | `0.994713` (`99.47%`) | `−0.12` pp |
| **Macro Recall** | **`0.995843` (`99.58%`)** | `0.994589` (`99.46%`) | `−0.13` pp |
| **Macro F1** | **`0.995854` (`99.59%`)** | `0.994596` (`99.46%`) | **`−0.13` pp** (`−0.1258`) |
| **Số mẫu sai** | **`10 / 2,415` (`0.41%`)** | `13 / 2,415` (`0.54%`) | **`+3` lỗi** |
| **Wilson 95% CI** | **`99.24–99.77%`** | `99.08–99.69%` | — |
| **Tổng tham số** | **`15,791,598`** | `134,457,454` | **`+118,665,856` (~8.51×)** |
| **Weights-only (`state_dict`)** | **`60.30 MB`** | `512.98 MB` | **`+452.68 MB` (~8.51×)** |
| **Full checkpoint** | **`180.83 MB`** | `1,538.87 MB` | ~`8.51×` |
| **Median latency (`bs=32`, T4)** | **`15.20 ms`** | `20.13 ms` | **`+4.93 ms` (+32.4%)** |
| **Peak CUDA memory (`bs=32`, T4)** | **`280.34 MiB`** | `732.52 MiB` | **`+452.17 MiB` (~2.61×)** |

### Phân tích đánh đổi & lỗi

- **Lý do chênh lệch lớn về kích thước:** Cả hai đều bật `BatchNorm2d` sau mỗi `Conv3×3`, nhưng `torchvision.models.vgg16_bn` giữ classifier gốc ImageNet `AdaptiveAvgPool2d((7, 7)) → 25,088 → 4,096 → 4,096 → 46`, trong khi bản tự dựng `vgg16_bn_compact` dùng `AdaptiveAvgPool2d((2, 2)) → 2,048 → 512 → 46` phù hợp hơn với ảnh đầu vào `64×64`.
- **Hiệu quả thực tế (30/30 epochs):** Bản tự cài đặt **`vgg16_bn_compact` ít hơn `3` lỗi (`+0.12` pp Accuracy, `+0.13` pp Macro F1)** trong khi nhẹ hơn **~8.51×** tham số/weights, tiết kiệm **~2.61×** peak VRAM và nhanh hơn **`4.93 ms/batch`**.
- **Lỗi của `torchvision` (13 lỗi):** cả 13 lỗi đều phân tán đơn lẻ (không cặp nào lặp lại ≥ 2 lần); lớp recall thấp nhất là `へ` và `る` (cùng `96.1538%`, F1 `98.0392%`); `4/13` mẫu sai có `pred_confidence >= 0.9` (trung vị `0.727`).

## Checklist trước bảo vệ cuối kỳ

- [x] Kiến trúc `vgg16_bn_compact` train from scratch (`weights=None`), **8/8 `tests/test_vgg16.py` PASSED** trên Colab T4.
- [x] So sánh đầy đủ `EXP-00..04` trên validation; giải trình rõ nguyên nhân sai lệch seed (`adaptive_avg_pool2d_backward_cuda`).
- [x] Freeze receipt (`frozen_run.json` + `SHA-256`) ghi **trước** khi chạy `test`.
- [x] Final test (`99.05%`, `23/2,415` lỗi) + T4 benchmark (`benchmark.json`) + biểu đồ (`learning_curves.png`, `confusion_matrix.png`, `error_gallery.png`) đã lưu tại `artifacts/metrics/vgg16_exp04_final_test/`.
- [ ] Gửi bộ số liệu `EXP-04` + ảnh PNG cho TV03 (`EVAL-05 #48`) và TV01 (`INT-04 #52`) ghép bảng so sánh 4 mô hình.
- [x] Đồng bộ `EXP-04` sang [FINAL-02.md](../tasks/FINAL-02.md), [VGG-06.md](../tasks/VGG-06.md) và [VGG-07.md](../tasks/VGG-07.md).

## Lệnh tái lập

```bash
# Train EXP-03 (baseline-aug)
PYTHONPATH=. python3 scripts/train.py \
  --model-config configs/models/vgg16.yaml \
  --experiment-config experiments/configs/vgg16_exp03_aug.yaml \
  --variant baseline-aug \
  --device cuda

# Evaluate & benchmark trên Colab T4 (không tune bằng test)
PYTHONPATH=. python3 scripts/evaluate.py \
  --model-config configs/models/vgg16.yaml \
  --checkpoint artifacts/checkpoints/<run_id>/best.pt \
  --split test \
  --run-benchmark \
  --batch-size 32 \
  --device cuda
```
