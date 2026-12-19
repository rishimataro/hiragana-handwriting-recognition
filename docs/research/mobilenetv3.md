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
  - `MNV-06` (#45): đã nhận và đối chiếu bộ final test/benchmark T4 ngày 15/12/2026, sẵn sàng review kỹ thuật. `MNV-07` (#46): notebook có outputs history/reload/so sánh và bundle thật; còn chờ TV01 xác nhận truy cập Drive và review/merge. Evaluator dùng builder fallback hiện có; #42 vẫn chờ INT-01.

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

## EXP-07 — kết quả train/validation trên Colab T4

Cấu hình versioned: `experiments/configs/mobilenetv3_exp07_60epochs.yaml`. Đây là thử nghiệm tiếp theo sau báo cáo EXP-04; không thay model/checkpoint hoặc kết quả test chính thức đã lưu.

| Trường thay đổi | EXP-04 | EXP-07 |
|---|---:|---:|
| `training.epochs` (tối đa) | 30 | 60 |
| `training.scheduler.t_max` | 30 | 60 |
| `training.early_stopping.patience` | 8 | 10 |

Các trường còn lại giữ nguyên sau compose: seed 42, batch 32, AdamW lr=0.001/wd=0.0005, cosine eta_min=1e-5, monitor val_loss/mode min, loss/smoothing, augmentation mặc định, model width/dropout, preprocessing/mapping/split V1. Tăng T_max cùng epoch budget giữ lịch cosine trải trên run mới; không quy kết tác động riêng từng tham số từ thử nghiệm này. Patience 10 có thể dừng trước 60 epoch, cần báo số epoch thực tế.

[Notebook](../../notebooks/models/06_mobilenetv3.ipynb) mục **9** có ba cell: prepare YAML → fresh train/validation → summary/history. Chỉ chạy **setup + mục 9**, bỏ qua cell release_validation và các mục 1–8. Engine khóa commit đã xuất bản `62c6122`; prepare cell tạo config EXP-07 ngoài checkout từ EXP-04, được test khớp YAML versioned, nên không cần tải config riêng. Config resolved vẫn được trainer lưu theo run.

Output riêng: `artifacts/mobilenetv3/exp07_validation/{checkpoints,logs}/<run_id>/`, variant `adamw-cosine-60ep`; khởi tạo mới, không resume EXP-04, không gọi evaluator/test/benchmark. Cell train stream log từng dòng về Colab và kiểm tra exit code; dừng cell sẽ terminate child khi nhận KeyboardInterrupt. Summary chỉ đọc history và metadata ở root mới, phân biệt validation accuracy tại best val_loss với max validation accuracy, kèm stop reason/epoch thực tế. Không chọn ứng viên từ 26 lỗi test cũ.

Đã nhận notebook `06_mobilenetv3 (5).ipynb`, history/config/metadata và best/last checkpoint. Run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine-60ep_s42_20261215-0807`, source `62c6122`, Tesla T4, Python 3.13.18, torch 2.14.1+cu130/CUDA 13.0, seed 42; status completed/early_stop. Đã kiểm tra config resolved khớp EXP-07 (chỉ khác checkpoint output directory), 46 epoch liên tiếp với số liệu hữu hạn, LR đúng lịch cosine T_max=60, best-loss và stop metadata khớp history. Sau best epoch 36 có đúng 10 epoch không cải thiện, dừng ở 46 là đúng patience 10; không phải lỗi thiếu 14 epoch.

| Chỉ số validation | EXP-04 | EXP-07 |
|---|---:|---:|
| Epoch thực tế / budget | 30 / 30 | 46 / 60 |
| Lý do dừng | max_epochs | early_stop |
| Best val_loss | 0.05231522272238896 | 0.06371429101230487 |
| Epoch chọn checkpoint theo val_loss | 30 | 36 |
| Accuracy tại best val_loss | 98.8406% | 98.6335% |
| Số ảnh validation sai tại best loss | 28 | khoảng 33 |
| Max validation accuracy | 98.9234% | 98.8820% |
| Epoch max validation accuracy | 25 | 42 |

Accuracy EXP-07 đọc từ CSV làm tròn 6 chữ số; counts 33 lỗi ở best-loss checkpoint và 27 lỗi ở max-accuracy epoch suy ra từ tỷ lệ đã làm tròn với N=2415. EXP-04 đối chiếu từ báo cáo/metadata freeze đã chốt; không chạy lại baseline. Val loss EXP-07 cao hơn 0.0113991 (21.79%); accuracy tại checkpoint chọn theo protocol thấp hơn khoảng 0.207 điểm phần trăm (~5 ảnh). Max accuracy EXP-07 cũng thấp hơn max EXP-04 khoảng một ảnh; không lấy epoch 42 thay cho best.pt epoch 36 chỉ vì accuracy cao hơn.

Train accuracy tại epoch 36 là 99.9468%, trong khi validation 98.6335%; kéo dài budget/lịch giảm LR trong run này chưa đem lại validation tốt hơn. Run dừng khi LR vẫn khoảng 0.000154982, trước cuối cosine cycle; đây là quan sát, không đủ để quy kết một nguyên nhân duy nhất hoặc kết luận 60 epoch luôn kém hơn từ một seed/run.

Tổng epoch_seconds trong CSV 981.1286 giây (~16.35 phút), trung bình 21.3289 giây/epoch; không coi đây là tổng wall-clock toàn runtime/setup. Hai checkpoint đều có kích thước 19.049.855 bytes và kiểm tra ZIP/CRC hợp lệ. SHA-256 best.pt `343bb2c3c3856bad0ca2d3b5265134df3a33bdbfab6763d6f218d97e096ce254`, last.pt `72725c258fca2bed34ad1de72d912e85ac66003516f95d51d733ed88ecc896f5`. Local thiếu torch nên không deserialize/load hoặc tuyên bố reload inference EXP-07 đã pass; không đọc pickle thủ công.

**Kết luận: giữ EXP-04, chưa thay checkpoint chính thức bằng EXP-07.** Notebook đã lưu outputs train/history và bảng validation; không có saved error. Hash config EXP-04 và 12 file final test khớp snapshot trước run; mọi source/outputs cell final EXP-04 giữ nguyên. Test Accuracy 98.9234%/Macro F1 98.9207%/26 lỗi vẫn thuộc EXP-04; không evaluate EXP-07 trên test. #45/#46 tiếp tục mở chờ TV01/review.

## Kết quả final test chính thức (`MNV-06`)

Đã nhận notebook `06_mobilenetv3 (4).ipynb` và toàn bộ 12 file trong `artifacts/metrics/mobilenetv3_final_test/`, đối chiếu ngày 15/12/2026. Notebook ghi final evaluator tại execution 4, đọc lại artifacts tại execution 12 sau bản vá metadata; không có error output trong bản bàn giao mới. Không chạy lại model/test hoặc thay đổi artifacts khi kiểm tra local.

### Provenance và tính nhất quán

- Checkpoint EXP-04 `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt`, epoch 30, seed 42; chọn trước test bằng validation loss `0.05231522272238896`, validation accuracy `0.9884057971014493`.
- Training source `98c5d17`; evaluation source `8757c47a4c5fc156a40b63e691b94478d6cf16dd`. Freeze receipt trước test `2026-12-15T07:11:38.789942+00:00`; metrics ghi `07:11:53 UTC` (14:11:53 UTC+7).
- Checkpoint SHA-256 `0327a5a5ef31410a7906af1a2bd720cdd75402dabcc42423cfd4daa9a030b73b` khớp giữa freeze receipt và handoff bundle. Local không có weights để hash/load độc lập; bằng chứng reload là outputs Colab và bundle.
- Dataset `etl7-hiragana46-clean-v1`, split digest `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`; release hashes trong freeze khớp metadata V1. Label order đủ 46 lớp Gojūon.
- Confusion matrix `46×46`, tổng `2415`, đường chéo `2389`; 26 sample ID sai duy nhất đều khớp nhãn/đường dẫn trong `test.csv`. Tính lại Accuracy/Macro P/R/F1 từ matrix khớp JSON tới sai số `1e-12`; 24 cặp nhầm có tổng count 26. Snapshot MobileNet trong thư mục comparison giống hệt các file chính thức.
- Metadata đọc lại ban đầu bị lỗi vì helper TV04 dùng `cuda_device_name` trong khi shared engine xuất `gpu_name`. Chỉ vá reader và reload module; giữ nguyên `frozen_run.json`, checksum helper trước test và các file kết quả. `device=null/None` ở stdout/bảng comparison là lỗi hiển thị metadata, không phải benchmark CPU. Không sửa shared module của TV03 trong task này.

### Chỉ số chất lượng (`test`, N=2415)

| Metric | Tỷ lệ 0–1 | Phần trăm |
|---|---:|---:|
| Accuracy | 0.9892339544513458 | 98.9234% |
| Macro Precision | 0.9893743859554793 | 98.9374% |
| Macro Recall | 0.9892014261374393 | 98.9201% |
| Macro F1 | 0.9892074779226007 | 98.9207% |

Đúng 2.389/2.415 ảnh, sai 26. Macro metrics trung bình đều đủ 46 lớp, zero-division=0; không có lớp thiếu support hoặc thiếu prediction. Có 27 lớp recall 100%; lớp `き` thấp nhất, đúng 49/52, recall 94.2308%.

### Cặp nhầm và phân tích ảnh sai

| Nhãn thật → dự đoán | Số lỗi | Support lớp thật | Tỷ lệ trong lớp thật |
|---|---:|---:|---:|
| `お → ま` | 2 | 52 | 3.8462% |
| `ゆ → け` | 2 | 52 | 3.8462% |
| `き → さ` | 1 | 52 | 1.9231% |
| `き → そ` | 1 | 52 | 1.9231% |
| `き → を` | 1 | 52 | 1.9231% |
| 19 cặp còn lại | mỗi cặp 1 | 52 hoặc 53 | 1.9231% hoặc 1.8868% |

Hai cặp lặp chiếm 4/26 lỗi (15.3846%). Riêng `き` có ba lỗi phân tán vào ba lớp khác nhau. `misclassified_samples.csv` giữ đủ 26 mẫu; gallery mặc định chỉ hiện 24/26 mẫu theo confidence giảm dần, không được xem là thiếu hai prediction.

Đã xem gallery thực tế: các mẫu `き` có biến thể nét ngang/nét cong; `る→ろ` có vòng nét cuối nhỏ; các mẫu `へ→つ`, `く→こ` có khác biệt góc cong; một số ảnh có nền nhiễu, nét mảnh hoặc tương phản thấp. Đây là mô tả định tính trên ảnh đã thấy, chưa chứng minh nguyên nhân riêng của từng lỗi hay lỗi nhãn. Hai mẫu confidence thấp nhất không nằm trong gallery 24 ảnh nên không suy đoán hình thái của chúng.

Có lỗi dự đoán confidence rất cao: mẫu `る→ろ` (`sample_id` bắt đầu `0bbcd7a340d9…`) có `pred_confidence=0.999997`. Confidence là softmax chưa hiệu chuẩn, không phải xác suất đúng đã được kiểm chứng. Không điều chỉnh checkpoint/preprocessing hoặc tuning sau khi xem test.

Confusion matrix PNG hiện thiếu glyph Hiragana do font DejaVu Sans, nhưng class index/romaji và JSON/CSV giữ đúng label order; gallery có nhãn index/romaji. Có thể dựng lại hình từ matrix đã lưu với font Nhật để trình bày, không cần evaluate lại.

## Benchmark và đối chiếu DenseNet-121

Nguồn: hai `benchmark.json` và `metrics.json` trong `artifacts/metrics/mobilenetv3_densenet121_final_inputs/{mobilenetv3,densenet121}/`; bảng `comparison/comparison_table.{json,csv,md}` đã có.

Đã đối chiếu cùng Tesla T4, Python `3.13.18`, PyTorch `2.14.1+cu130`, CUDA `13.0`, float32, input `(32,3,64,64)`, warmup 10/timed 50, CUDA synchronize, forward-only không gồm preprocessing/I/O. Khác ngày/runtime đo nên báo kết quả quan sát, không suy rộng tới mọi thiết bị hoặc coi đây là end-to-end latency.

| Chỉ số | MobileNetV3-Small | DenseNet-121 |
|---|---:|---:|
| Accuracy | 98.9234% | 99.6273% |
| Macro Precision | 98.9374% | 99.6339% |
| Macro Recall | 98.9201% | 99.6261% |
| Macro F1 | 98.9207% | 99.6264% |
| Sai / tổng mẫu | 26 / 2415 | 9 / 2415 |
| Tham số | 1,565,006 | 7,001,006 |
| Weights-only (MB theo schema benchmark) | 6.0980 | 27.2802 |
| Full checkpoint (MB) | 18.1674 | 81.0049 |
| Median forward latency (ms/batch, bs=32) | 6.7427 | 24.9852 |
| Mean / p95 latency (ms/batch) | 7.2826 / 10.3331 | 30.5059 / 71.9524 |
| Median latency chia theo ảnh (ms) | 0.2107 | 0.7808 |
| Throughput (ảnh/s) | 4745.84 | 1280.76 |
| Peak CUDA memory khi inference (MB) | 22.4502 | 57.1309 |

DenseNet hơn 0.7039 điểm phần trăm accuracy, ít hơn 17 lỗi. MobileNet có ít tham số hơn khoảng 4.47 lần, median latency thấp hơn khoảng 3.71 lần trong hai phép đo này và peak CUDA inference memory thấp hơn 60.70%. DenseNet có p95 timing cao; không coi một benchmark/một seed là bằng chứng tốc độ ổn định hoặc khác biệt accuracy có ý nghĩa thống kê.

Bảng CLI ghi hai model `ok`, ResNet/VGG `missing`; tên thiết bị hiển thị `None` do lookup key cũ, đã xác minh T4 trực tiếp từ benchmark gốc. Không dùng cờ comparability của bảng thay cho kiểm tra metadata thực. Chưa nhận `model_comparison.png` hoặc outputs chạy notebook 07 riêng; bảng CLI hai model đã có, không cần đánh giá lại test để vẽ thêm biểu đồ.

## Notebook và artifact bàn giao (`MNV-07`)

[Notebook MobileNetV3](../../notebooks/models/06_mobilenetv3.ipynb) đã cập nhật outputs thật từ bản `(4)`: history loss/accuracy, confusion matrix/gallery, metrics/benchmark, reload và comparison. Cell reload execution 13 khôi phục checkpoint đúng hash, ở eval mode, forward ảnh `train[0]` cho logits hữu hạn `(1,46)`, nhãn thật 0 và dự đoán `あ`. Không mở lại test loader khi reload.

- Checkpoint trên Drive: `artifacts/mobilenetv3/checkpoints/<RUN_ID>/best.pt`.
- History/config/metadata: `artifacts/mobilenetv3/logs/<RUN_ID>/{history.csv,resolved_config.yaml,run_metadata.json}`; `<RUN_ID>` là full ID EXP-04 ở phần provenance. Các file được hash trong bundle; bản local hiện chưa có weights/history để xác minh độc lập.
- Final bundle 12 file: `artifacts/metrics/mobilenetv3_final_test/{frozen_run.json,evaluate_stdout.txt,metrics.json,per_class_metrics.csv,confusion_matrix.json,confusion_matrix.csv,confusion_matrix.png,confused_pairs.csv,misclassified_samples.csv,error_gallery.png,benchmark.json,handoff_bundle.json}`.
- SHA-256 của `metrics.json`: `dc577b338fb12ad89b094fea09f63a684810d341c08cea83adc13efb1319c0ac`; `benchmark.json`: `3b6be1f8aff3b72181ba07ad03ffe732ffbc9dc1926bcb480c0bc97c244145c7`.
- MNV-06 đủ bằng chứng kỹ thuật để review. MNV-07 có notebook/reload/bundle thật, còn `integration_access_confirmation: pending TV01`. Chỉ nghiệm thu bàn giao sau khi TV01 xác nhận truy cập Drive, reviewer chấp thuận và PR được tích hợp; không tự đóng #45/#46 hoặc đổi Project.
- Bảo toàn kết quả final: không chạy lại preflight/evaluator. Cell đọc artifacts có thể chạy lại sau khi helper dùng đúng `gpu_name`; không sửa freeze receipt cho giống helper sau bản vá.

## Đối chiếu issue để đề xuất nghiệm thu (15/12/2026)

| Issue | Bằng chứng hiện có | Đề xuất / phần còn thiếu |
|---|---|---|
| #41 MNV-02 | Tests/model/config và 50 tests PyTorch pass T4 `98c5d17`; profile phía trên | Đề xuất reviewer nghiệm thu; đính kèm log T4 hiện có, không chạy lại training |
| #43 MNV-04 | Baseline `fd6b3af`, 13 epoch, best ep 8, run ID và bảng validation | Đề xuất đóng sau xác nhận checkpoint/history Drive đọc được; dependency registry của #42 vẫn cần ghi rõ |
| #44 MNV-05 | EXP-02/03 thật, bảng EXP-04..06b và quyết định bằng validation | Đề xuất reviewer nghiệm thu; giữ ghi chú EXP-04 thay nhiều yếu tố |
| #55 FINAL-01 | EDA/preprocessing notebook và dry-run local 16.100 ảnh được ghi ở handoff trước | Cần log/chart artifact hoặc outputs tái lập làm bằng chứng truy cập được; không xác nhận chỉ từ notebook không outputs |
| #42 MNV-03 | Shared train đã chạy; builder fallback hoạt động | Giữ mở: chưa build qua registry INT-01 |

Không đăng comment, đóng issue hoặc đổi Project trong phiên chuẩn bị này.

## So sánh tự dựng vs `torchvision` (cùng train từ đầu)

Theo [LIBRARY_COMPARISON_GUIDE.md](../LIBRARY_COMPARISON_GUIDE.md). Notebook: [06b_mobilenetv3_small_torchvision.ipynb](../../notebooks/models/06b_mobilenetv3_small_torchvision.ipynb), chỉ chế độ `weights=None`, cấu hình EXP-04 (AdamW lr 0.001, wd 0.0005, cosine `t_max=30`, `patience=8`, seed 42). Run torchvision chạy trên Colab Tesla T4, commit `fdc5a9e`, Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130. Kết quả lưu trên Drive nhóm tại `artifacts/metrics/mobilenetv3_small_torchvision_none_test/` (gồm `custom_vs_library.{json,md}`). Test của bản torchvision chỉ chạy một lần, sau khi đã chọn checkpoint theo min val_loss.

### Kết quả

| | Tự dựng (EXP-04, chính thức) | `torchvision` scratch |
|---|---:|---:|
| Run | `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744` | `mobilenetv3_small_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261219-0457` |
| Test accuracy | 98.9234% | 97.2671% |
| Macro P / R / F1 | 98.9374 / 98.9201 / 98.9207% | 97.3816 / 97.2653 / 97.2755% |
| Lỗi / 2.415 | 26 | 66 |
| Tham số / weights | 1.565.006 / 6,10 MB | 1.565.006 / 6,10 MB |
| Median latency T4 | 6.7427 ms | 5.53 ms |
| Epoch tốt nhất / epoch dừng | 30 / 30 (hết epoch) | 13 / 21 (early stop) |
| Best val_loss / val_acc tại best | 0.0523 / 98.84% | 0.0798 / 97.64% |

Chênh lệch (torchvision − tự dựng): accuracy −1.66 điểm %, macro F1 −1.65 điểm %, +40 lỗi. Cặp nhầm nhiều nhất của bản torchvision là は→ほ (5 lần); các cặp khác 1–2 lỗi. Kết quả test khớp với validation của từng run. Mỗi bên chỉ có một run với một seed.

### Phân tích nguyên nhân (kiểm chứng trên CPU, torch 2.14.1+cpu, torchvision 0.29.2+cpu)

1. **Kiến trúc và phép tính giống hệt nhau.** Chép trọng số bản tự dựng sang bản torchvision theo thứ tự (244 tensor, cùng shape): logits chênh tối đa 5,6e-16 (eval) và 8e-8 (train), gradient chênh tối đa 1,7e-7, tức chỉ là sai số số thực. Bảng 11 block, SE, HardSwish, BatchNorm `eps=1e-3, momentum=0.01`, dropout 0.2 trùng nhau. Engine train không đổi giữa `98c5d17` (run tự dựng) và `fdc5a9e` (run torchvision) ở `src/training`, `src/data`, `scripts/train.py`.
2. **Khởi tạo khác nhau dù cùng seed 42.** `src/models/library_models.py` dựng torchvision với head 1000 lớp rồi thay `classifier[3]` bằng `nn.Linear(1024, 46)` mới, nên lớp này nhận khởi tạo mặc định của PyTorch (weight std 0,018, bias tới ±0,031) thay vì N(0; 0,01) và bias 0 như bản tự dựng. Việc dựng head 1000 lớp cũng tiêu thụ thêm số ngẫu nhiên, nên mọi trọng số khác nhau ngay từ conv đầu tiên: hai run tương đương hai seed khác nhau.
3. **Early stopping cắt run torchvision giữa lịch cosine (yếu tố chính).** Bản tự dựng không có 8 epoch liền không cải thiện (lâu nhất 4 epoch, từ 10 đến 14) nên chạy đủ 30 epoch; phần cải thiện lớn nhất nằm ở giai đoạn lr thấp (epoch 22–30, lr < 2,1e-4): val_loss 0,075 → 0,052, val_acc 97,9% → 98,8%. Bản torchvision đạt best ở epoch 13, dao động ở epoch 14–21 (val_loss khoảng 0,09–0,16) và dừng ở epoch 21 khi lr còn 2,6e-4, không tới giai đoạn lr thấp. Ở epoch 17–21 bản tự dựng cũng chỉ có val_loss 0,066–0,080.
4. **Latency.** Bản tự dựng viết HardSwish/HardSigmoid bằng `relu6(x+3)/6` và phép nhân (nhiều kernel nhỏ); torchvision dùng `nn.Hardswish`/`nn.Hardsigmoid` gộp kernel. CPU batch 32: 33,4 ms (tự dựng) so với 31,0 ms (torchvision). Chỉ ảnh hưởng tốc độ, không ảnh hưởng độ chính xác.

### Kết luận

- Bản tự dựng tái hiện đúng MobileNetV3-Small của torchvision về kiến trúc và phép tính; khác biệt thật duy nhất ở phía model là khởi tạo head 46 lớp đúng theo bài báo (N(0; 0,01), bias 0). Bản torchvision nhanh hơn nhờ activation gộp kernel.
- Khoảng cách 1.66 điểm % không chứng minh bản tự dựng tốt hơn thư viện: nó đến từ khởi tạo khác (tương đương khác seed) và early stopping `patience=8` dừng run torchvision ở epoch 21 trong lịch cosine 30 epoch.
- Chưa kiểm chứng bằng thí nghiệm có đối chứng rằng chạy đủ 30 epoch sẽ thu hẹp khoảng cách. Nếu chạy thêm (ví dụ `patience` ≥ 30 hoặc nhiều seed), phải ghi quyết định trước, chỉ chọn checkpoint theo validation và báo cáo là thí nghiệm bổ sung, vì test của bản torchvision đã được dùng một lần.

### Thí nghiệm bổ sung: torchvision đủ 30 epoch (quyết định 19/12/2026, đã chạy)

Kiểm tra trực tiếp giả thuyết ở mục 3: chạy lại torchvision với đúng EXP-04 (seed 42, AdamW, cosine `t_max=30`) nhưng tắt early stopping (`--override training.early_stopping.enabled=false`, có test `test_exp04_override_disables_early_stopping_for_full_30_epoch_run`). Quyết định được ghi trước khi chạy (#161). Checkpoint chọn theo min val_loss; test chạy một lần cho đúng run này. Đây là thí nghiệm bổ sung: không thay EXP-04 chính thức, không chỉnh thêm cấu hình sau khi xem test. Notebook: mục 5 của 06b (Colab T4, commit `3df4b5e`). Kết quả trên Drive: `artifacts/metrics/mobilenetv3_small_torchvision_none_full30_test/`.

| | Tự dựng EXP-04 | torchvision (early stop) | torchvision đủ 30 epoch |
|---|---:|---:|---:|
| Run | `…adamw-cosine_s42_20261213-0744` | `…tv-scratch-exp04_s42_20261219-0457` | `…tv-scratch-exp04-full30_s42_20261219-0530` |
| Test accuracy | 98.9234% | 97.2671% | 98.0538% |
| Macro P / R / F1 | 98.9374 / 98.9201 / 98.9207% | 97.3816 / 97.2653 / 97.2755% | 98.0979 / 98.0501 / 98.0518% |
| Lỗi / 2.415 | 26 | 66 | 47 |
| Epoch tốt nhất / epoch dừng | 30 / 30 | 13 / 21 | 30 / 30 |
| Best val_loss / val_acc tại best | 0.0523 / 98.84% | 0.0798 / 97.64% | 0.0537 / 98.72% |
| Median latency T4 | 6.74 ms | 5.53 ms | 5.48 ms |

Nhận xét:

1. **Early stopping là nguyên nhân thật:** chạy đủ lịch cosine, khoảng cách test giảm từ −1.66 xuống −0.87 điểm % (lỗi chênh +40 → +21). Run mới cũng cải thiện mạnh ở giai đoạn lr thấp (val_loss 0.0759 ở epoch 17 → 0.0537 ở epoch 30) và đạt best ở epoch cuối, giống bản tự dựng.
2. **Trên validation hai bản gần như ngang nhau** (val_loss 0.0537 so với 0.0523; val_acc 98.72% so với 98.84%, lệch khoảng 3 ảnh), nhưng test lệch 21 ảnh. Phần chênh còn lại phù hợp với biến động giữa các lần train hơn là khác biệt kiến trúc (đã kiểm chứng hai bản tính toán như nhau).
3. **Cùng seed không tái lập được trên GPU:** run early stop và run full30 dùng cùng seed 42, cùng EXP-04 và engine, `deterministic: true`; cờ tắt early stopping không ảnh hưởng các epoch đầu. Dù vậy train_loss epoch 1 đã khác (1.3987 so với 1.3616) và val_loss epoch 13 là 0.0798 so với 0.0831. Muốn so hai cách cài đặt chắc chắn cần nhiều seed.
4. **Nhóm lỗi thay đổi:** cặp は→ほ (5 lần) của run early stop không còn; lỗi rải rác hơn, mỗi cặp nhiều nhất 2 lần (の→へ, ろ→ち, せ→や, わ→め).
5. **Tốc độ:** torchvision vẫn nhanh hơn khoảng 19% nhờ activation gộp kernel.

**Kết luận cho báo cáo:** cùng lịch train đủ 30 epoch, bản tự dựng và torchvision cho độ chính xác gần nhau (test 98.92% so với 98.05%, gần ngang trên validation); khoảng cách 1.66 điểm % ban đầu chủ yếu do early stopping. Bản tự dựng đúng về kiến trúc nhưng chậm hơn. Giới hạn: mỗi cấu hình một run; chưa chạy kiểm định McNemar (danh sách ảnh sai của torchvision chỉ có trên Drive); cần 2–3 seed mỗi bản để khẳng định phần chênh còn lại là biến động ngẫu nhiên.
