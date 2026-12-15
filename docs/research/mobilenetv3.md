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
  - `MNV-06` (#45) & `MNV-07` (#46): EVAL đã merge qua PR #110 (`14e427e`); đã chuẩn bị notebook final test, benchmark và reload. Chưa có artifact test MobileNetV3 được xác minh trong phiên 15/12/2026. Evaluator dùng builder fallback hiện có nên không bị chặn bởi registry/inference; #42 vẫn chờ INT-01.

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
  3. Checkpoint đã ghi nhận ở các phiên trước trên Drive nhóm, cần preflight xác minh file/hash trước khi chấm `test` một lần: `artifacts/mobilenetv3/checkpoints/mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt`.

EXP-04 là cấu hình tổng hợp AdamW/scheduler/patience so với EXP-03, không phải ablation một yếu tố. EXP-05/06/06b lần lượt khảo sát augmentation, label smoothing và batch size trên nền đã ghi trong bảng; không suy luận tác động riêng của AdamW từ EXP-04.

## Final test và benchmark (`MNV-06`) — chờ kết quả Colab T4

[Notebook MobileNetV3](../../notebooks/models/06_mobilenetv3.ipynb), mục 6–8, đã chuẩn bị:

1. Setup checkout riêng `/content/hiragana-handwriting-recognition`, khóa code đánh giá tại `8757c47a4c5fc156a40b63e691b94478d6cf16dd` (đã chứa helper [mobilenetv3_final.py](../../notebooks/mobilenetv3_final.py)). Mở notebook của PR/feature branch trên Colab; setup tự clone checkout chứa helper, không tải bằng tay. Commit training checkpoint `98c5d17` được ghi riêng với commit đánh giá trong freeze receipt.
2. Kiểm tra GPU T4, checkpoint EXP-04 epoch 30/seed 42, mapping và hashes cả ba manifests so với release V1; ghi SHA-256 checkpoint, config resolved, commit training/evaluation và thời điểm freeze vào `frozen_run.json` **trước test**.
3. Gọi shared CLI với `--split test --run-stage final --run-benchmark --batch-size 32 --device cuda:0 --warmup-runs 10 --timed-runs 50`. Không giới hạn batch, không train lại, không dùng checkpoint khác.
4. Đích duy nhất `artifacts/metrics/mobilenetv3_final_test/`; thư mục tồn tại chặn lần chạy mới, kể cả attempt lỗi. Đối chiếu cả artifact cũ ở nơi khác trước khi chạy; guard local/Drive không bảo đảm khóa phân tán giữa các runtime. Không xóa marker hoặc đổi thư mục để vượt chặn.
5. Cell đọc artifacts có thể chạy lại, kiểm tra metric hữu hạn, `N=2415`, ma trận 46×46 tổng 2415 và diagonal khớp accuracy; xem PNG và CSV mẫu sai. Nếu CLI lỗi sau khi đã tính test, điều tra/khôi phục artifact, không tự chạy lại evaluator.

| Chỉ số final | MobileNetV3-Small | DenseNet-121 (báo cáo TV03, PR #109) |
|---|---|---|
| Accuracy / Macro P / R / F1 | Chưa đo | 99.63% / 99.63% / 99.63% / 99.63% (làm tròn) |
| Sai / tổng mẫu | Chưa đo / 2415 | 9 / 2415 |
| Tham số | 1,565,006 (đã profile) | 7,001,006 |
| Median forward latency, T4 bs=32 | Chưa đo | 24.9852 ms/batch |
| Peak CUDA inference memory, bs=32 | Chưa đo | 57.1309 MB |
| Weights-only / full checkpoint | Chờ benchmark.json | 27.2802 / 81.0049 MB |

Nguồn DenseNet: [báo cáo TV03](densenet121.md). Không thay số chưa đo bằng validation 98.84% hoặc train VRAM 103.471 MB. Chỉ đối chiếu latency sau khi xác nhận cùng GPU, phiên bản torch/CUDA, dtype, input/batch, warmup và số lượt đo. Benchmark forward-only không gồm preprocessing/I/O, không đại diện tốc độ end-to-end.

Artifact dự kiến: `metrics.json`, `per_class_metrics.csv`, `confusion_matrix.{json,csv,png}`, `confused_pairs.csv`, `misclassified_samples.csv`, `error_gallery.png`, `benchmark.json`, cùng `frozen_run.json` và stdout CLI. Chưa xác nhận các file này tồn tại trên Drive trong phiên này.

Phân tích lỗi sau chạy: lấy top cặp từ CSV, đối chiếu `sample_id` và gallery với ảnh thật; mô tả nét mảnh, vòng khép hoặc biến thể viết tay nếu thấy bằng chứng. Ghi số lỗi/support mỗi lớp và trường hợp chưa rõ nguyên nhân; không sửa/tuning sau khi xem test.

## Bàn giao và so sánh (`MNV-07`) — chuẩn bị, chưa nghiệm thu

- History/config/metadata: `artifacts/mobilenetv3/logs/<RUN_ID>/{history.csv,resolved_config.yaml,run_metadata.json}`, với `<RUN_ID>` là full ID EXP-04 đã chọn ở trên.
- Notebook vẽ train/validation loss và accuracy từ history thật, reload checkpoint ở eval mode và forward một ảnh **train** qua preprocessing/mapping chung; không mở lại test loader. `handoff_bundle.json` tham chiếu checkpoint/config/mapping/history kèm SHA-256; checkpoint gốc chứa weights, không copy hoặc commit weights vào Git.
- Cell so sánh dùng hai `--metrics` tường minh cho `mobilenetv3_final_test` và `densenet121_final_test`, snapshot metadata vào `artifacts/metrics/mobilenetv3_densenet121_final_inputs/`. Notebook [07_model_comparison.ipynb](../../notebooks/07_model_comparison.ipynb) của TV03 giữ nguyên: sau setup, đặt `PATHS = {**PATHS, "metrics": COMPARISON_INPUT}` (khai báo đường dẫn snapshot nếu runtime mới) rồi chạy mục 2–4. Không chạy lại cell evaluator ví dụ. Các model chưa có kết quả giữ `missing`.
- Cần nhận kết quả: outputs notebook đã chạy, thư mục JSON/CSV/PNG final, `handoff_bundle.json` và bảng so sánh; TV01 xác nhận đọc được đường dẫn Drive. Chưa có bằng chứng T4 final/reload/bàn giao nên #45/#46 vẫn mở.

## Đối chiếu issue để đề xuất nghiệm thu (15/12/2026)

| Issue | Bằng chứng hiện có | Đề xuất / phần còn thiếu |
|---|---|---|
| #41 MNV-02 | Tests/model/config và 50 tests PyTorch pass T4 `98c5d17`; profile phía trên | Đề xuất reviewer nghiệm thu; đính kèm log T4 hiện có, không chạy lại training |
| #43 MNV-04 | Baseline `fd6b3af`, 13 epoch, best ep 8, run ID và bảng validation | Đề xuất đóng sau xác nhận checkpoint/history Drive đọc được; dependency registry của #42 vẫn cần ghi rõ |
| #44 MNV-05 | EXP-02/03 thật, bảng EXP-04..06b và quyết định bằng validation | Đề xuất reviewer nghiệm thu; giữ ghi chú EXP-04 thay nhiều yếu tố |
| #55 FINAL-01 | EDA/preprocessing notebook và dry-run local 16.100 ảnh được ghi ở handoff trước | Cần log/chart artifact hoặc outputs tái lập làm bằng chứng truy cập được; không xác nhận chỉ từ notebook không outputs |
| #42 MNV-03 | Shared train đã chạy; builder fallback hoạt động | Giữ mở: chưa build qua registry INT-01 |

Không đăng comment, đóng issue hoặc đổi Project trong phiên chuẩn bị này.
