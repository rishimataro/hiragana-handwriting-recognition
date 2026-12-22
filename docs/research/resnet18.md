# Nghiên cứu ResNet-18 — TV01

## 1. Tổng quan ResNet-18

ResNet-18 là mạng tích chập sâu thuộc họ Residual Network gồm 18 tầng có trọng số (1 tầng conv stem + 16 tầng conv trong 8 `BasicBlock` thuộc 4 stage + 1 tầng `Linear` phân loại). Kiến trúc được tự triển khai hoàn toàn từ đầu trong `src/models/resnet18/` (`blocks.py`, `model.py`, `__init__.py`) cho bài toán nhận diện **46 ký tự Hiragana cơ bản** (`etl7-hiragana46-clean-v1`), không sử dụng pretrained weights hay `torchvision.models`.

## 2. Residual learning và `BasicBlock`

Thay vì học trực tiếp ánh xạ đích $H(x)$, mỗi khối residual học phần dư $F(x) = H(x) - x$, sau đó cộng với đường tắt $x$ để thu được $H(x) = F(x) + x$. Cơ chế này giúp gradient truyền trực tiếp qua đường tắt trong quá trình lan truyền ngược, giảm hiện tượng suy giảm gradient khi mạng sâu hơn.

Trong [src/models/resnet18/blocks.py](../../src/models/resnet18/blocks.py), `BasicBlock` gồm hai tầng tích chập `3×3` (`padding=1`, `bias=False`):

1. `Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)` → `BatchNorm2d(out_channels)` → `ReLU(inplace=True)`
2. `Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)` → `BatchNorm2d(out_channels)`
3. Cộng nhánh chính với `identity` → `ReLU(inplace=True)`

## 3. Identity shortcut và Projection shortcut

- **Identity shortcut (`downsample=None`):** dùng khi `stride == 1` và `in_channels == out_channels`; tensor đầu vào `x` được cộng thẳng vào đầu ra của `bn2` mà không thêm tham số.
- **Projection shortcut (`make_projection_shortcut`):** dùng tại block đầu tiên của các stage giảm chiều hoặc đổi số kênh (`stride != 1` hoặc `in_channels != out_channels`), gồm `Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)` → `BatchNorm2d(out_channels)` để đồng bộ cả số kênh lẫn kích thước không gian $(H, W)$ trước phép cộng.

## 4. Lý do chọn ResNet-18 cho nhận diện Hiragana

- **Độ sâu cân đối:** 18 tầng với 4 stage `[2, 2, 2, 2]` đủ khả năng trích xuất đặc trưng nét bút Hiragana (từ cạnh cục bộ đến cấu trúc ký tự) nhưng vẫn gọn hơn nhiều so với VGG-16 hoặc ResNet-50 khi huấn luyện trên Google Colab T4 GPU.
- **Tính ổn định khi train from scratch:** Kết nối residual kết hợp `BatchNorm2d` hỗ trợ hội tụ ổn định khi khởi tạo ngẫu nhiên từ đầu trên tập dữ liệu chữ viết tay 46 lớp (`11,270` ảnh train).
- **Vai trò đối sánh:** Là đại diện kiến trúc residual chuẩn để so sánh công bằng với VGG-16 (thuần tích chập sâu), DenseNet-121 (dense feature reuse) và MobileNetV3-Small (nhẹ/tối ưu chi phí).

## 5. Bảng kiến trúc từng stage (đầu vào `64×64×3`)

| Layer / Stage | Toán tử / Block | Kernel | Stride | Channels (`out`) | Số blocks | Output Tensor Shape (`B, C, H, W`) |
|---|---|---|---|---|---|---|
| Input | Ảnh RGB chuẩn hóa | — | — | `3` | — | `(B, 3, 64, 64)` |
| Stem (`conv1` + `bn1` + `relu`) | `Conv2d` + `BN` + `ReLU` | `7×7` (`pad=3`) | `2` | `64` | — | `(B, 64, 32, 32)` |
| Stem (`maxpool`) | `MaxPool2d` | `3×3` (`pad=1`) | `2` | `64` | — | `(B, 64, 16, 16)` |
| `layer1` | `BasicBlock` | `3×3` | `1` | `64` | `2` | `(B, 64, 16, 16)` |
| `layer2` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `128` | `2` | `(B, 128, 8, 8)` |
| `layer3` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `256` | `2` | `(B, 256, 4, 4)` |
| `layer4` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `512` | `2` | `(B, 512, 2, 2)` |
| `avgpool` + `flatten` | `AdaptiveAvgPool2d((1, 1))` | — | — | `512` | — | `(B, 512)` |
| `fc` | `Linear(512, 46)` | — | — | `46` | — | `(B, 46)` raw logits |

## 6. Số lượng tham số và bộ nhớ tham số đo thực tế

Kiểm tra trực tiếp bằng `count_parameters(build_model(num_classes=46))` trên CPU (`torch.float32`):

- **Total parameters:** `11,200,110`
- **Trainable parameters:** `11,200,110`
- **Non-trainable parameters:** `0`
- **Parameter memory footprint (`float32`):** `44,800,440 bytes` (`42.725 MiB`); cộng thêm `BatchNorm2d` buffers `38,560 bytes` (`37.656 KiB`). *(Lưu ý: đây là bộ nhớ tham số tĩnh của mô hình, khác với kích thước file checkpoint có optimizer state, bộ nhớ activation khi forward/backward và GPU peak memory khi train trên Colab T4 — các chỉ số runtime GPU sẽ đo thực tế ở bước `RES-03`/`RES-04`).*

## 7. Phương pháp Random Initialization

Toàn bộ trọng số được khởi tạo ngẫu nhiên khi dựng model (không nạp checkpoint hay pretrained weights):

- `Conv2d`: `kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")`, `bias=False`.
- `BatchNorm2d`: `weight = 1`, `bias = 0` (có tùy chọn `zero_init_residual=True` để đặt `bn2.weight = 0` ở cuối mỗi `BasicBlock`, mặc định `False`).
- `Linear`: `normal_(weight, mean=0.0, std=0.01)`, `bias = 0`.

## 8. Khác biệt giữa ResNet-18 gốc (ImageNet) và model của project

1. **Kích thước đầu vào & lớp phân loại:** mặc định nhận `(B, 3, 64, 64)` thay vì `224×224`, đầu ra `Linear(512, 46)` thay vì `1000` lớp ImageNet (`AdaptiveAvgPool2d((1, 1))` xử lý linh hoạt feature map `2×2` trước classifier).
2. **Kiểm tra hợp đồng đầu vào tại `forward()`:** xác thực tensor 4D `(B, C, H, W)`, khớp `in_channels` (mặc định `3`), và yêu cầu kích thước không gian `>= (32, 32)` để tránh feature map bị thu về `0` sau 5 lần giảm chiều (`/32`).
3. **Độc lập thư viện:** tự triển khai toàn bộ module/block bằng PyTorch thuần với lazy import `torch`, không gọi `torchvision.models`.

## 9. Lý do giữ Standard Stem cho Baseline

- Giữ nguyên stem chuẩn `7×7 stride=2` + `MaxPool 3×3 stride=2` giúp kiến trúc bám sát ResNet-18 kinh điển của He et al. (2016) cho lần chạy baseline (`RES-04`), không tự ý thay đổi cấu trúc trước khi có số đo thực nghiệm.
- Với ảnh `64×64`, 5 lần giảm chiều (`/2` tại `conv1`, `maxpool`, `layer2`, `layer3`, `layer4`) đưa feature map về `2×2` trước `AdaptiveAvgPool2d((1, 1))`, vẫn giữ được thông tin không gian dương mà không làm vỡ pipeline chuẩn.

## 10. Hạn chế tiềm năng của Standard Stem trên ảnh nhỏ

- Kernel `7×7 stride=2` kèm `MaxPool 3×3 stride=2` nén ngay kích thước ảnh từ `64×64` xuống `16×16` ở ngay phần stem, có thể làm mất một phần chi tiết nét mảnh của chữ Hiragana so với stem `3×3 stride=1` (thường dùng cho ảnh `32×32`/`64×64`).
- Chi phí tham số (`11.20M`) lớn hơn đáng kể so với `MobileNetV3-Small` (`1.57M`), cần theo dõi overfitting và mức tiêu thụ VRAM/thời gian epoch khi train trên Colab T4.

## 11. Model Input / Output Contract

- **Builder API:** `build_model(num_classes: int = 46, in_channels: int = 3, *, zero_init_residual: bool = False)` trong [src/models/resnet18/model.py](../../src/models/resnet18/model.py) (re-export qua `src/models/resnet18/__init__.py`).
- **Config:** [configs/models/resnet18.yaml](../../configs/models/resnet18.yaml) (`name: resnet18`, `variant: resnet18`, `weights: null`).
- **Input:** Tensor `torch.float32` dạng `(B, 3, H, W)` (mặc định `64×64`, `H >= 32`, `W >= 32`), hỗ trợ `batch_size=1` ở chế độ `eval()`.
- **Output:** Raw logits `torch.float32` dạng `(B, 46)`, **không** qua `Softmax`, dùng trực tiếp với `nn.CrossEntropyLoss`.

## 12. Tài liệu tham khảo

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. <https://arxiv.org/abs/1512.03385>

## 13. Kết quả kiểm chứng & thực nghiệm trên Google Colab Tesla T4 (`RES-02`..`RES-05`)

Tất cả các lần chạy dùng chung `etl7-hiragana46-clean-v1` (`11,270` train / `2,415` validation / `2,415` test, `split_digest_sha256=e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`, `seed=42`, Tesla T4 `14.56 GB`, PyTorch `2.14.1+cu130`, CUDA `13.0`). `RES-02`..`RES-04` (`EXP-00`, `EXP-01`) chạy trên source commit `c71b3c335d09a900857fe4dbc894124003c4877f`; `EXP-02` và `EXP-03` chạy trên source commit `80b2498ffc58e53e3025cfd224afcdd1d173021d`. Tuyệt đối không dùng tập `test` để train hoặc tuning.

### 13.1. Đo tài nguyên `RES-02` (`profile_smoke_step`, synthetic `batch_size=32`, `10` steps)

- **File log:** `artifacts/resnet18/logs/resnet18_profile_smoke_20261217-180150.json`
- **Total / Trainable parameters:** `11,200,110` / `11,200,110`
- **Total / Mean step time:** `0.778661s` / `0.077866s`
- **Peak CUDA memory allocated:** `259.745 MiB` (`torch.cuda.max_memory_allocated()`, bytes / 1024²)

### 13.2. Smoke (`EXP-00`), Baseline (`EXP-01` — `RES-04`) và Hyperparameter Experiments (`EXP-02`, `EXP-03` — `RES-05`)

Tất cả các thí nghiệm sử dụng `etl7-hiragana46-clean-v1`, `seed=42`, `batch_size=32`, `max_epochs=30`, optimizer `Adam`, `CrossEntropyLoss`, `early_stopping.patience=5`, chọn checkpoint theo `min val_loss`.

| Thí nghiệm | Cấu hình chính | Run ID | Stop / Epochs | Best Val Loss (@ep) | Val Acc tại Best Loss | Mốc Epoch 10 / 20 / 30 |
|---|---|---|---|---|---|---|
| `EXP-00` (`smoke-exp00`) | Adam `lr=0.001`, 1 epoch, `max_batches=4` | `resnet18_etl7-hiragana46-clean-v1_smoke-exp00_s42_20261217-1801` | `max_epochs` / `1` | `3.931738` (`ep 1`) | `0.00%` | — |
| `EXP-01` (`baseline`) | Adam `lr=0.001`, `wd=0`, aug OFF, `bs=32` | `resnet18_etl7-hiragana46-clean-v1_baseline_s42_20261217-1816` | `early_stop` / `12` | `0.044664` (`ep 7`) | `98.9234%` | `ep 10`: `val_loss=0.059923`, `val_acc=98.5507%`; `ep 20/30`: `N/A` *(dừng sớm tại `ep 12`)* |
| `EXP-02` (`lr-0p0003`) | Adam `lr=0.0003`, `wd=0`, aug OFF, `bs=32` | `resnet18_etl7-hiragana46-clean-v1_lr-0p0003_s42_20261217-1842` | `early_stop` / `22` | `0.025887` (`ep 17`) | `99.2961%` | `ep 10`: `val_loss=0.034859`, `val_acc=99.2133%`; `ep 20`: `val_loss=0.036979`, `val_acc=98.8820%`; `ep 30`: `N/A` *(dừng sớm tại `ep 22`)* |
| **`EXP-03` (`lr-0p0003-aug`)** | **Adam `lr=0.0003`, `wd=0`, aug ON, `bs=32`** | `resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852` | `early_stop` / `23` | **`0.019498` (`ep 18`)** | **`99.5859%`** | `ep 10`: `val_loss=0.054600`, `val_acc=98.6749%`; `ep 20`: `val_loss=0.331659`, `val_acc=91.8427%`; `ep 30`: `N/A` *(dừng sớm tại `ep 23`)* |

### 13.3. Phân tích Learning Rate, Augmentation & Chốt ứng viên cho `RES-06`

- **Ảnh hưởng của Learning Rate (`EXP-01` vs `EXP-02`):** Hạ `lr` từ `0.001` xuống `0.0003` giúp giảm `best_val_loss` từ `0.044664` (`ep 7`) xuống `0.025887` (`ep 17`) và tăng `val_accuracy` từ `98.9234%` lên `99.2961%`. Với `lr=0.0003`, quá trình tối ưu hội tụ ổn định hơn trước khi kích hoạt early stopping (`ep 22` so với `ep 12`).
- **Ảnh hưởng của Augmentation (`EXP-02` vs `EXP-03`):** Bật train-only label-preserving augmentation tiếp tục cải thiện `best_val_loss` từ `0.025887` xuống `0.019498` và nâng `val_accuracy` lên `99.5859%` tại `ep 18`.
- **Biến động validation & lý do dùng `best.pt` thay vì `last.pt`:** `EXP-03` xuất hiện dao động validation rõ rệt ở một số epoch (ví dụ `ep 20` có `val_loss=0.331659`, `val_acc=91.8427%` trước khi dừng sớm ở `ep 23`), có thể liên quan đến batch normalization statistics và biến thiên ngẫu nhiên khi train với augmentation. Việc khôi phục `best.pt` (lưu tại `ep 18`, nơi `val_loss` đạt cực tiểu `0.019498`) đảm bảo đánh giá đúng trạng thái tổng quát hóa tốt nhất theo protocol thay vì trạng thái bị dao động ở cuối run (`last.pt`).
- **Giới hạn thống kê:** Toàn bộ kết quả trên đo trên một seed cố định (`seed=42`); chưa có thực nghiệm đa seed nên chưa kết luận về độ ổn định phương sai giữa các seed khác nhau.
- **Run đóng băng cho Final Evaluation (`RES-06`):** `resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852` (`best.pt`, epoch `18`).

## 14. Đánh giá Final Test, Benchmark & Phân tích lỗi (`RES-06`)

### 14.1. Metadata & Provenance bản đóng băng

- **Run ID:** `resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852` (`best.pt`, epoch `18`)
- **Checkpoint SHA256:** `078acfe1ea89565719fbecca34feb831fee214a6551a0b060dde7e43bdb902df`
- **Training source commit:** `80b2498` | **Evaluation source commit:** `b5894e9ef9232c37e3314397cb7deafe5de78746`
- **Dataset:** `etl7-hiragana46-clean-v1` (`split=test`, `run_stage=final`, `n_samples=2415`, `num_classes=46`)
- **Split digest SHA256:** `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`
- **Label mapping SHA256:** `9ea20b1e3ab46f81ebb225bdb1556fa69f8b83c329a60a877c13a2f1c3494986`

### 14.2. Final Test Metrics (`schema_version=1`, `unit=ratio_0_1`)

| Metric | Giá trị (`ratio_0_1`) | Quy đổi (%) | Ghi chú |
|---|---:|---:|---|
| `accuracy` | `0.9929606625258799` | `99.2961%` | `2,398 / 2,415` mẫu đúng (`17` lỗi) |
| `macro_precision` | `0.9930936952277973` | `99.3094%` | Macro-averaged 46 lớp (`zero_division=0.0`) |
| `macro_recall` | `0.992924528301887` | `99.2925%` | Macro-averaged 46 lớp |
| `macro_f1` | `0.9929430378807659` | `99.2943%` | `22 / 46` lớp đạt `F1 = 1.0` |

### 14.3. Benchmark suy luận trên Google Colab Tesla T4 (`FP32`, `batch_size=32`)

Đo bằng `scripts.evaluate --run-benchmark` (`PyTorch 2.14.1+cu130`, `CUDA 13.0`, `input_shape=(32, 3, 64, 64)`, `warmup_runs=10`, `timed_runs=50`). Lưu ý: benchmark chỉ đo **forward pass** trên tensor GPU, không bao gồm chi phí đọc ảnh/preprocessing; trường `*_mb` trong `benchmark.json` dùng quy đổi `bytes / 1024²` (tức **MiB**).

| Chỉ số | Giá trị đo | Đơn vị / Ghi chú |
|---|---:|---|
| `total_parameters` / `trainable_parameters` | `11,200,110` / `11,200,110` | `non_trainable=0` |
| `checkpoint_file_bytes` / `checkpoint_file_mb` | `134,549,843` B / `128.3167` MiB | Full training checkpoint (`best.pt`) |
| `weights_only_bytes` / `weights_only_mb` | `44,879,115` B / `42.8001` MiB | State dict FP32 |
| `median_ms` / `mean_ms` / `min_ms` / `p95_ms` | `3.4659` / `4.8196` / `3.2934` / `7.1652` | ms / batch 32 ảnh |
| `median_ms_per_sample` | `0.1083` | ms / ảnh |
| `throughput_samples_per_sec` | `9232.69` | mẫu / giây |
| `peak_cuda_memory_mb` | `70.7769` | MiB (`max_memory_allocated`, forward-only) |

### 14.4. Phân tích lỗi (`17` mẫu sai trên `2,415` ảnh `test`)

- **Phân bố lỗi:** Ma trận nhầm lẫn `46×46` có tổng đúng `2,415`; có `17` mẫu dự đoán sai rơi vào `17` cặp nhầm lẫn có hướng khác nhau (mỗi cặp xuất hiện đúng `1` lần), cho thấy không có một cặp lỗi hệ thống lặp lại chi phối toàn bộ tập test.
- **Một số cặp tiêu biểu từ `misclassified_samples.csv`:**
  - `る (ru) → ろ (ro)` (`confidence=0.999735`): Hai ký tự chỉ khác nhau ở nét vòng khép ở đuôi dưới (`る` có vòng khép, `ろ` để mở). Khi nét viết tay khép hờ hoặc mảnh, hình dạng tổng thể rất gần nhau.
  - `く (ku) → こ (ko)` (`confidence=0.999477`): Nhầm giữa nét gập đơn và hai nét ngang ngắn khi góc nghiêng/độ mở nét biến thiên.
  - `と (to) → て (te)` (`confidence=0.987348`): Cả hai đều có phần thân cong phía dưới; khác biệt chủ yếu nằm ở nét xiên trên của `と`.
  - `き (ki) → ま (ma)` (`confidence=0.957492`): Cùng có hai nét ngang cắt trục dọc và phần bụng dưới; khi nét nối hoặc nét móc dưới viết liền/biến dạng dễ bị nhầm.
  - `の (no) → ぬ (nu)` (`confidence=0.936940`): `ぬ` có thêm nét cắt và vòng nhỏ ở đuôi so với nét xoắn đơn của `の`.
- **Lưu ý & Hạn chế:**
  - Giá trị `confidence` nêu trên là **uncalibrated softmax probability** (chỉ dùng để tham khảo thứ tự ưu tiên khi rà soát ảnh lỗi, không đại diện cho xác suất hiệu chuẩn thực tế).
  - Chưa thực hiện trích xuất/kiểm chứng feature map trung gian qua từng residual stage (`layer1`..`layer4`), do đó **không** quy kết skip connection hay stem `7×7` là nguyên nhân trực tiếp gây ra các lỗi cụ thể trên.

## 15. Bàn giao Model & Tái lập (`RES-07`)

- **Checkpoint đóng băng:** `checkpoints/resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852/best.pt` (`epoch=18`, `source_commit=80b2498`, `SHA256=078acfe1ea89565719fbecca34feb831fee214a6551a0b060dde7e43bdb902df`, lưu trên Drive nhóm qua `PATHS["model_artifacts"]`, không commit vào Git).
- **Artifact đánh giá & bàn giao chính thức:** `PATHS["metrics"]/resnet18_final_test/` gồm `frozen_run.json`, `metrics.json`, `benchmark.json`, `confusion_matrix.{json,csv,png}`, `per_class_metrics.csv`, `confused_pairs.csv`, `misclassified_samples.csv`, `error_gallery.png`, `evaluate_stdout.txt`, `handoff_bundle.json` (`status=created`), cùng hai ảnh sửa font trình bày `confusion_matrix_hiragana.png` và `error_gallery_hiragana.png`.
- **Kết quả kiểm tra reload & suy luận trên Colab T4 (`1215a5b`, `03_resnet18 (4).ipynb`):**
  - `model_key`: `resnet18` | `checkpoint_epoch`: `18` | `num_classes`: `46` | `output_shape`: `[1, 46]` | `logits_finite`: `true`.
  - Forward trong `model.eval()` + `torch.inference_mode()` trên 1 ảnh `train` (`sample_index=0`): `true_label=0 (あ)` → `predicted_label=0 (あ, romaji=a)`.
- **Tái lập & trạng thái bàn giao:** Sử dụng `notebooks/resnet18_final.py` (`export_resnet18_handoff` idempotent, `verify_resnet18_reload_and_train_inference`) trong [notebooks/models/03_resnet18.ipynb](../../notebooks/models/03_resnet18.ipynb). Quyền truy cập Drive nhóm của các thành viên nhận bàn giao (`@rishimataro`, `@Mintori09`, `@TruyenThanhhhh`) đang chờ xác nhận chéo trước khi đóng issue `#25`.

## 16. Đối chứng ResNet-18 Custom vs TorchVision Library (`torchvision.models.resnet18`)

### 16.1. Mục tiêu, môi trường & kiểm soát thực nghiệm

- **Mục tiêu:** Đối chứng công bằng giữa **ResNet-18 Custom** (`src/models/resnet18/`) và **TorchVision `torchvision.models.resnet18(weights=None)`** (`src/models/library_models.py`) trên cùng tập dữ liệu, cùng split, cùng seed, cùng cấu hình `EXP-03` tốt nhất của Custom và cùng pipeline `scripts/train_library.py` / `scripts/evaluate_library.py` ([docs/LIBRARY_COMPARISON_GUIDE.md](../LIBRARY_COMPARISON_GUIDE.md)).
- **Notebook Colab:** [notebooks/models/03b_resnet18_torchvision.ipynb](../../notebooks/models/03b_resnet18_torchvision.ipynb) (`--weights-mode none`, không dùng pretrained).
- **Môi trường thực tế trên Colab:** Source commit `74334d461fd922fbc1c2c850d6f3166d3dae67b9`, GPU **Tesla T4** (`14.56 GB` VRAM), `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `TorchVision 0.29.1+cu130`, `CUDA 13.0`, `FP32`, `seed=42`, `etl7-hiragana46-clean-v1` (`11,270 / 2,415 / 2,415`, `3×64×64`, `46` lớp).
- **Cấu hình `EXP-03` kiểm soát chung:** `batch_size=32`, `epochs=30`, `Adam(lr=0.0003, weight_decay=0.0)`, `CrossEntropyLoss`, `early_stopping.patience=5`, checkpoint theo `min val_loss`, train-only augmentation (`experiments/configs/resnet18_exp03_aug.yaml`).

### 16.2. Architecture Parity & Khác biệt khởi tạo

- **Kết quả `tv-parity-check` trên Colab (`PASS`):** Cả Custom và TorchVision (`weights_mode="none"`, `weights_arg=null`, `has_softmax=false`) đều có `11,200,110` tham số (`trainable=11,200,110`, `non_trainable=0`), logits shape `(2, 46)`, và `parameter_shapes_match=true`.
- **Khác biệt khởi tạo classifier (`fc`):** Custom khởi tạo `fc` bằng `normal_(0, 0.01)` và `bias=0`; bản TorchVision sau `_replace_classification_head` dùng khởi tạo mặc định của `nn.Linear` (`kaiming_uniform_`), đồng thời việc khởi tạo head 1000 lớp trước khi thay thế tiêu thụ thêm trạng thái RNG. Do đó, khớp số lượng/kích thước tham số **không** đồng nghĩa hai mô hình có cùng giá trị trọng số ban đầu hay dự đoán giống nhau.

### 16.3. Kết quả Training & Validation (`tv-scratch-exp03` — từ `history.csv`)

- **Run ID:** `resnet18_etl7-hiragana46-clean-v1_tv-scratch-exp03_s42_20261219-0531`
- **Trạng thái:** `completed` | **Stop reason:** `early_stop` (`last_epoch=9` / `max_epochs=30`)
- **Best checkpoint:** `best.pt` tại **`epoch=4`** (`best_val_loss=0.054883`, `val_accuracy=98.4265%`). *(Epoch 8 đạt `val_accuracy=98.7992%` nhưng `val_loss=0.057553 > 0.054883`, nên không chọn epoch 8 theo quy ước `min val_loss`.)*
- **Tổng thời gian epoch (`history.csv`):** `186.5581 s` (`9` epoch, trung bình `20.7287 s/epoch`; không bao gồm toàn bộ overhead của runtime và thao tác lưu checkpoint).

| Epoch | Train Loss | Train Accuracy | Val Loss | Val Accuracy | LR | Epoch Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.543094 | 87.4445% | 0.134166 | 95.8592% | 0.0003 | 41.3057 |
| 2 | 0.086516 | 97.7107% | 0.184399 | 94.7412% | 0.0003 | 16.7519 |
| 3 | 0.058393 | 98.3673% | 0.093821 | 97.4741% | 0.0003 | 18.3135 |
| **4** | **0.041821** | **98.8731%** | **0.054883** | **98.4265%** | **0.0003** | **17.7563** |
| 5 | 0.032757 | 98.9175% | 0.085865 | 97.4327% | 0.0003 | 18.3189 |
| 6 | 0.041927 | 98.8909% | 0.158278 | 95.4451% | 0.0003 | 19.7410 |
| 7 | 0.029639 | 99.1571% | 0.057406 | 98.2195% | 0.0003 | 18.3141 |
| 8 | 0.012347 | 99.6717% | 0.057553 | 98.7992% | 0.0003 | 18.5412 |
| 9 | 0.022531 | 99.3700% | 0.062311 | 98.4679% | 0.0003 | 17.5155 |

### 16.4. Kết quả Final Test, Benchmark & Phân tích lỗi (`best.pt` epoch `4`, `2,415` ảnh `test`)

- **Test metrics (`ratio_0_1`):** `accuracy=0.9805383022774327` (`98.0538%`, `2,368` đúng, `47` sai), `macro_precision=0.9811726682193348` (`98.1173%`), `macro_recall=0.9805010412065376` (`98.0501%`), `macro_f1=0.9805265905037688` (`98.0527%`).
- **Benchmark suy luận (`benchmark.json`, Tesla T4, `FP32`, `batch_size=32`, `input_shape=[32, 3, 64, 64]`, `warmup=10`, `timed=50`, `cuda_synchronized=true`, `forward_pass_only_excludes_preprocessing`, `measured_at_utc=2026-12-19T05:40:46.043796+00:00`):**
  - `checkpoint_file_bytes`: `134,549,843` B (`128.3167 MiB`) | `weights_only_bytes`: `44,879,115` B (`42.8001 MiB`)
  - `median_ms`: `7.3290` | `mean_ms`: `6.1796` | `min_ms`: `4.0317` | `p95_ms`: `7.8408` ms/batch
  - `median_ms_per_sample`: `0.2290` ms | `throughput_samples_per_sec`: `4366.22` samples/s | `peak_cuda_memory_mb`: `71.5894` MiB
- **Các cặp nhầm lẫn tiêu biểu (`confused_pairs.csv`):** `と (to) → て (te)` (`3`), `き (ki) → さ (sa)` (`2`), `さ (sa) → こ (ko)` (`2`), `ひ (hi) → か (ka)` (`2`), `む (mu) → お (o)` (`2`), `る (ru) → ろ (ro)` (`2`). Các cặp này đều có phần thân cong hoặc nét cắt tương đồng khi viết tay biến thiên, nhưng chưa có bằng chứng từ feature maps trung gian nên không khẳng định nguyên nhân nội tại của từng lỗi.

### 16.5. Bảng so sánh Custom vs TorchVision Library

| Metric | Custom (`EXP-03`, chính thức) | TorchVision Library (`tv-scratch-exp03`) |
|---|---:|---:|
| Run ID | `resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852` | `resnet18_etl7-hiragana46-clean-v1_tv-scratch-exp03_s42_20261219-0531` |
| Weights mode | `none` | `none` |
| Parameters | `11,200,110` | `11,200,110` |
| Checkpoint / Weights-only size (`MiB`) | `128.3167` / `42.8001` | `128.3167` / `42.8001` |
| Max epochs / Epochs trained / Best epoch | `30` / `23` / `18` | `30` / `9` / `4` |
| Tổng `epoch_seconds` / Trung bình mỗi epoch | `454.9538 s` / `19.7806 s/ep` | `186.5581 s` / `20.7287 s/ep` |
| Best validation loss | `0.019498` | `0.054883` |
| Validation accuracy at best epoch | `99.5859%` | `98.4265%` |
| Test Accuracy | `99.2961%` | `98.0538%` |
| Macro Precision / Recall / F1 | `99.3094%` / `99.2925%` / `99.2943%` | `98.1173%` / `98.0501%` / `98.0527%` |
| Correct / Incorrect predictions | `2,398` / `17` | `2,368` / `47` |
| Latency `median` / `mean` / `p95` (`ms/batch`) | `3.4659` / `4.8196` / `7.1652` | `7.3290` / `6.1796` / `7.8408` |
| `median_ms_per_sample` / `throughput` (`samples/s`) | `0.1083` / `9232.69` | `0.2290` / `4366.22` |
| `peak_cuda_memory_mb` (forward-only, `MiB`) | `70.7769` | `71.5894` |

- **Tổng hợp từ `custom_vs_library.md`:** `comparison_type=scratch_custom_vs_library`, `strictly_comparable_under_scratch_contract=True`; **Delta (`Library − Custom`):** Accuracy `-1.24 pp`, Macro F1 `-1.24 pp`, Errors `+30` (Custom giảm khoảng `63.83%` số lỗi so với Library trong lần chạy này).
- **Artifacts trên Drive nhóm:** Checkpoints/logs tại `artifacts/resnet18_torchvision/`; báo cáo và hình đánh giá (`metrics.json`, `per_class_metrics.csv`, `confusion_matrix.{csv,json,png}`, `confused_pairs.csv`, `misclassified_samples.csv`, `error_gallery.png`, `benchmark.json`, `custom_vs_library.{json,md}`) tại `artifacts/metrics/resnet18_torchvision_none_test/`.

### 16.6. Nhận xét & Giới hạn thực nghiệm

- ResNet-18 Custom đạt Test Accuracy cao hơn khoảng `1.24` điểm phần trăm so với TorchVision Library trong điều kiện thực nghiệm hiện tại, cho thấy phiên bản tự triển khai hoạt động hiệu quả và đạt architecture parity về cấu trúc đã kiểm tra.
- Về thời gian huấn luyện (`epoch_seconds` trong `history.csv`), Custom có tổng `454.9538 s` trên `23` epoch (`19.7806 s/epoch`), còn Library có tổng `186.5581 s` trên `9` epoch (`20.7287 s/epoch`). Không kết luận Library huấn luyện nhanh hơn chỉ dựa trên tổng thời gian khi số epoch chạy khác nhau (`9` vs `23`).
- Sự khác biệt về độ chính xác có thể liên quan đến khởi tạo trọng số (lớp `fc` và trạng thái RNG), quỹ đạo tối ưu và việc early stopping dừng bản Library ở epoch `9` (so với `23` của Custom); hiện chưa đủ bằng chứng để xác định yếu tố nào là nguyên nhân trực tiếp.
- Do mới thực nghiệm với một seed (`seed=42`), không kết luận Custom luôn vượt trội hơn Library, và không quy kết khác biệt inference latency (`3.4659` vs `7.3290 ms/batch` median) do chất lượng kiến trúc hay implementation khi chưa thực hiện benchmark lặp lại có kiểm soát giữa các phiên Colab.

## 17. Thực nghiệm bổ sung `EXP-04` — `AdamW` + `CosineAnnealingLR` (chỉ validation, chờ kết quả Colab)

### 17.1. Lý do thực hiện & phạm vi

- **Bối cảnh:** `DenseNet-121` và `MobileNetV3-Small` đều đã khảo sát cấu hình `EXP-04` (`AdamW` + `CosineAnnealingLR` + `patience=8`), trong khi `ResNet-18 Custom` trước đó mới dừng ở `EXP-03` (`Adam` + không scheduler + `patience=5`).
- **Mục tiêu:** Kiểm tra xem tổ hợp `AdamW` (`lr=0.001`, `weight_decay=0.0005`) + `CosineAnnealingLR` (`T_max=30`, `eta_min=1e-5`) + `patience=8` có cải thiện `validation loss` so với `EXP-03` chính thức trên **ResNet-18 Custom** (`src/models/resnet18/`) hay không.
- **Lưu ý khoa học:** `EXP-04` thay đổi đồng thời optimizer, learning rate, weight decay, scheduler và early stopping patience; đây là thực nghiệm cấu hình kết hợp, **không** phải ablation từng yếu tố.
- **Phạm vi hiện tại:** Chỉ thực hiện trên **ResNet-18 Custom** và chỉ train/validation (`exp04_validation`). **Chưa** chạy `Final Test` cho `EXP-04` và **chưa** chỉnh sửa/chạy lại notebook `TorchVision Library` (`03b_resnet18_torchvision.ipynb`).

### 17.2. Đối chiếu cấu hình `EXP-03` với `EXP-04`

| Tham số | `EXP-03` (Chính thức hiện tại) | `EXP-04` (Bổ sung — `experiments/configs/resnet18_exp04_adamw_cosine.yaml`) |
|---|---|---|
| Variant | `lr-0p0003-aug` | `adamw-cosine` |
| Optimizer | `Adam` | `AdamW` |
| Learning rate | `0.0003` | `0.001` |
| Weight decay | `0.0` | `0.0005` |
| Scheduler | `none` | `cosine` (`T_max=30`, `eta_min=0.00001`) |
| Early stopping patience | `5` | `8` (`monitor=val_loss`, `mode=min`, `min_delta=0.0`) |
| Max epochs / Batch size / Seed | `30` / `32` / `42` | `30` / `32` / `42` |
| Train-only augmentation | `true` | `true` |
| Loss / Label smoothing | `CrossEntropyLoss` / `0.0` | `CrossEntropyLoss` / `0.0` |
| Dataset & Split | `etl7-hiragana46-clean-v1` (`11,270 / 2,415 / 2,415`) | `etl7-hiragana46-clean-v1` (`11,270 / 2,415 / 2,415`) |

### 17.3. Tiêu chí lựa chọn & bảo toàn kết quả cũ

- **Tiêu chí chính:** Chỉ so sánh bằng tập `validation` theo **`min val_loss`** (tham chiếu `EXP-03`: `best_val_loss=0.019498` tại epoch `18`, `val_accuracy=99.5859%`). Ghi thêm `val_accuracy` tại best epoch và `max val_accuracy`.
- **Bảo toàn artifact cũ:** `EXP-04` lưu tách biệt trong `artifacts/resnet18/exp04_validation/{checkpoints,logs}/<run_id>/`, tuyệt đối không ghi đè `EXP-00`..`EXP-03`, `artifacts/metrics/resnet18_final_test/` hay kết quả đối chứng `Library`.
- **Trạng thái hiện tại (`EXP-04`):** Đã hoàn thành trên Google Colab Tesla T4 (xem mục 17.4).

### 17.4. Kết quả thực tế `EXP-04` trên Google Colab Tesla T4

- **Run ID:** `resnet18_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261222-1557`
- **Training source commit:** `cd839ad006289ab654f4e65c9c1667665ff5811f`
- **Status / Stop reason:** `completed` / `early_stop` (`16` epochs trained)
- **Best epoch / Best val loss:** epoch `8` / `0.02543446040509022` (`0.025434`)
- **Val accuracy tại best loss / Max val accuracy:** `99.4617%` / `99.4617%`
- **Thời gian train (`epoch_seconds`):** tổng `325.571 s`, trung bình `20.3482 s/epoch`
- **Artifacts root:** `artifacts/resnet18/exp04_validation/`
- **Kết luận `EXP-04`:** Chưa vượt qua `EXP-03` chính thức (`0.025434` > `0.019498`), giữ nguyên `EXP-03` làm checkpoint chính thức.

## 18. Thực nghiệm bổ sung `EXP-04b` — Khảo sát Initial LR (`0.0003`) trên `AdamW` + `CosineAnnealingLR`

### 18.1. Lý do thực hiện & cấu hình

- **Lý do thực hiện:** `EXP-04` (`lr=0.001`) đạt `0.025434`, trong khi các thử nghiệm trước cho thấy `ResNet-18` hội tụ tốt hơn ở `lr=0.0003` (`EXP-02`: `0.025887`, `EXP-03`: `0.019498`) và `VGG-16` cũng sử dụng `lr=0.0003` với `AdamW + CosineAnnealingLR`.
- **Cấu hình (`experiments/configs/resnet18_exp04b_adamw_cosine_lr0003.yaml`, variant `adamw-cosine-lr0p0003`):** Chỉ thay đổi duy nhất `training.learning_rate` từ `0.001` xuống `0.0003` so với `EXP-04`; giữ nguyên `AdamW (weight_decay=0.0005)`, `CosineAnnealingLR (t_max=30, eta_min=0.00001)`, `patience=8`, `batch_size=32`, `epochs=30`, `seed=42`, `CrossEntropyLoss`, train-only augmentation (`±5°`, `5%` translate, scale `0.95–1.05`, không flip).

### 18.2. Kết quả Training & Validation thực tế trên Google Colab Tesla T4

- **Run ID:** `resnet18_etl7-hiragana46-clean-v1_adamw-cosine-lr0p0003_s42_20261222-1641`
- **Training source commit:** `37be5730ad72b494fead4aa1eb9f6116a3130a7d`
- **GPU / Dataset / Seed:** Tesla T4 / `etl7-hiragana46-clean-v1` / `42`
- **Status / Stop reason:** `completed` / `max_epochs` (`30` epochs trained)
- **Best epoch (`min val_loss`):** epoch `27` (`best_val_loss=0.016266296190463006`, `val_accuracy=99.4617%`)
- **Maximum validation accuracy:** `99.5445%` tại epoch `28`
- **Thời gian train (`epoch_seconds`):** tổng `604.3047 s`, trung bình `20.1435 s/epoch`
- **Validation milestones:**
  - Epoch `1`: `val_loss=0.134682`, `val_accuracy=96.3561%`
  - Epoch `10`: `val_loss=0.065211`, `val_accuracy=98.0538%`
  - Epoch `20`: `val_loss=0.017735`, `val_accuracy=99.4617%`
  - Epoch `30`: `val_loss=0.017572`, `val_accuracy=99.5031%`
- **Đối chiếu validation:** `EXP-04b` giảm `best_val_loss` khoảng **`16.57%`** so với `EXP-03` (`0.019498`) và **`36.05%`** so với `EXP-04` (`0.025434`). Dù `EXP-03` có `val_accuracy` tại best epoch cao hơn (`99.5859%` vs `99.4617%`), `EXP-04b` được chọn làm ứng viên đánh giá test bổ sung theo đúng tiêu chí **`min val_loss`** đã chốt trước.

### 18.3. Kết quả Đánh giá Test & Benchmark bổ sung (`resnet18_exp04b_final_test/`)

- **Checkpoint đóng băng:** `best.pt` epoch `27` (`SHA256=b4d711aca0b9db8d258f20ac333fa2cbf346ae2b7e3e514a33854501623adf65`), training source commit `37be5730ad72b494fead4aa1eb9f6116a3130a7d`, evaluation source commit `2f2dfe4b1c1a2c449d2eebc52782b2ef88b60a0c`.
- **Thư mục output tách biệt:** `PATHS["metrics"]/resnet18_exp04b_final_test/` (`2,415` ảnh `test`, `46` lớp, Tesla T4, `FP32`, `batch_size=32`, `warmup=10`, `timed=50`). **Bảo toàn nguyên vẹn** `resnet18_final_test/` (`EXP-03` lịch sử), `handoff_bundle.json` cũ và kết quả `Custom vs Library` (`EXP-03`).
- **Lưu ý phương pháp:** Kết quả test `EXP-04b` là **đánh giá test bổ sung** sau khi kết quả test `EXP-03` đã được xem; `EXP-04b` được chọn trước khi chạy test theo đúng tiêu chí `min val_loss`. Toàn bộ kết quả đo trên một seed (`seed=42`).

#### Bảng tổng hợp thực nghiệm `EXP-01`..`EXP-04b` (ResNet-18 Custom, `etl7-hiragana46-clean-v1`, `seed=42`)

| Thí nghiệm | Optimizer / Scheduler | LR / WD | Aug | Epochs / Best Ep | Best Val Loss | Val Acc @ Best | Max Val Acc |
|---|---|---|---|---:|---:|---:|---:|
| `EXP-01` (`baseline`) | `Adam` / `none` | `0.001` / `0.0` | OFF | `12` / `7` | `0.044664` | `98.9234%` | `98.9234%` |
| `EXP-02` (`lr-0p0003`) | `Adam` / `none` | `0.0003` / `0.0` | OFF | `22` / `17` | `0.025887` | `99.2961%` | `99.2961%` |
| `EXP-03` (`lr-0p0003-aug`, lịch sử) | `Adam` / `none` | `0.0003` / `0.0` | ON | `23` / `18` | `0.019498` | `99.5859%` | `99.5859%` |
| `EXP-04` (`adamw-cosine`) | `AdamW` / `cosine` | `0.001` / `0.0005` | ON | `16` / `8` | `0.025434` | `99.4617%` | `99.4617%` |
| **`EXP-04b` (`adamw-cosine-lr0p0003`, chọn mới)** | **`AdamW` / `cosine`** | **`0.0003` / `0.0005`** | **ON** | **`30` / `27`** | **`0.016266`** | **`99.4617%`** | **`99.5445%` (`ep 28`)** |

#### Đối chiếu Test Metrics & Benchmark (`EXP-03` vs `EXP-04b`)

| Chỉ số | `EXP-03` (lịch sử) | `EXP-04b` (chính thức mới) |
|---|---:|---:|
| Run ID | `…lr-0p0003-aug_s42_20261217-1852` | `…adamw-cosine-lr0p0003_s42_20261222-1641` |
| Correct / Error (`2,415` mẫu) | `2,398` / `17` | `2,400` / `15` |
| Test Accuracy | `99.2961%` | `99.3789%` |
| Macro Precision / Recall / F1 | `99.3094%` / `99.2925%` / `99.2943%` | `99.3846%` / `99.3769%` / `99.3748%` |
| Parameters | `11,200,110` | `11,200,110` |
| Checkpoint / Weights-only (`MiB`) | `128.3167` / `42.8001` | `128.3171` / `42.8001` |
| Latency `median` / `mean` / `p95` (`ms/batch`) | `3.4659` / `4.8196` / `7.1652` | `5.8444` / `6.7803` / `10.1480` |
| Throughput (`samples/s`) | `9232.69` | `5475.34` |
| Peak CUDA memory (`MiB`) | `70.7769` | `71.5894` |

- **Phân tích lựa chọn:** `AdamW + CosineAnnealingLR` với `lr=0.0003` (`EXP-04b`) giúp giảm `val_loss` ổn định qua đủ `30` epoch (`0.016266` tại epoch `27`, tốt hơn `EXP-04` `lr=0.001` vốn dừng sớm ở epoch `16` với `0.025434` và tốt hơn `EXP-03` `0.019498`). Trên tập test, `EXP-04b` tăng Accuracy (`99.3789%` vs `99.2961%`, giảm `2` lỗi) và Macro F1 (`99.3748%` vs `99.2943%`). Dù benchmark latency đo được trên `EXP-04b` cao hơn (`5.8444` vs `3.4659 ms/batch`), không suy diễn optimizer hoặc scheduler trực tiếp làm chậm inference vì hai lần benchmark chạy ở hai phiên Colab khác nhau và đều đo cùng kiến trúc `11,200,110` tham số.
- **Bước tiếp theo cho Library:** Đã hoàn thành huấn luyện, đánh giá test và benchmark cho `TorchVision Library` theo đúng cấu hình `EXP-04b` (xem mục 19 bên dưới); giữ nguyên bảng đối chứng `EXP-03` ở mục 16 dưới dạng lịch sử.

## 19. Đối chứng ResNet-18 Custom vs TorchVision Library (`EXP-04b`)

### 19.1. Môi trường, cấu hình & Architecture Parity

- **Notebook & Commit:** [notebooks/models/03b_resnet18_torchvision.ipynb](../../notebooks/models/03b_resnet18_torchvision.ipynb), source commit `1e523c49f70ae11083bfea8678663a90f8d78149`.
- **Môi trường Colab:** Tesla T4 (`Python`, `PyTorch 2.14.1+cu130`, `TorchVision 0.29.1+cu130`, `CUDA 13.0`), `etl7-hiragana46-clean-v1` (`11,270 / 2,415 / 2,415`, `split_digest_sha256=e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`, `seed=42`).
- **Cấu hình đối chứng chung (`EXP-04b`):** `AdamW (lr=0.0003, weight_decay=0.0005)`, `CosineAnnealingLR (T_max=30, eta_min=0.00001)`, `patience=8`, `batch_size=32`, `epochs=30`, `CrossEntropyLoss (label_smoothing=0.0)`, train-only augmentation (`±5°`, `5%` translate, scale `0.95–1.05`, không flip), `weights=None` (train from scratch).
- **Architecture Parity:** Cả hai mô hình đều có `11,200,110` tham số, `parameter_shapes_match=true`, logits shape `(2, 46)`. Khác biệt duy nhất ở khởi tạo classifier `fc` (`normal_(0, 0.01)` ở Custom vs `kaiming_uniform_` mặc định ở TorchVision) và trạng thái RNG.

### 19.2. Kết quả Training, Final Test & Benchmark (`tv-scratch-exp04b`)

- **Run ID:** `resnet18_etl7-hiragana46-clean-v1_tv-scratch-exp04b_s42_20261222-1830`
- **Training:** `status=completed`, `stop_reason=max_epochs` (`30` epochs, tổng `588.4046 s`), `best_epoch=29`, `best_val_loss=0.016881083050707436`, `val_accuracy@best=99.5031%`, `max_val_accuracy=99.5031%`.
- **Final Test (`2,415` mẫu, `epoch=29`):** `Accuracy=0.9942028985507246` (`99.4203%`, `2,401` đúng / `14` sai), `Macro Precision=0.9942555087985284` (`99.4256%`), `Macro Recall=0.9941787089038937` (`99.4179%`), `Macro F1=0.9941857272007298` (`99.4186%`).
- **Benchmark (`Tesla T4`, `FP32`, `batch_size=32`, `warmup=10`, `timed=50`, `cuda_synchronized=true`, `forward_pass_only_excludes_preprocessing`):**
  - `checkpoint_file_bytes`: `134,550,163` B (`128.3170 MiB`) | `weights_only_bytes`: `44,879,115` B (`42.8001 MiB`)
  - `median_ms`: `5.3541` | `mean_ms`: `5.7646` | `min_ms`: `4.4122` | `p95_ms`: `9.1651` ms/batch
  - `median_ms_per_sample`: `0.1673` ms | `throughput_samples_per_sec`: `5976.73` samples/s | `peak_cuda_memory_mb`: `71.5894` MiB
- **Artifacts:** `artifacts/metrics/resnet18_torchvision_exp04b_test/` (`comparison_type=scratch_custom_vs_library`, `strictly_comparable_under_scratch_contract=true`, `warnings=[]`).

### 19.3. Bảng đối chứng Custom `EXP-04b` vs Library `EXP-04b`

| Metric | Custom `EXP-04b` | Library `EXP-04b` |
|---|---:|---:|
| Epochs trained / Best epoch | `30` / `27` | `30` / `29` |
| Best validation loss | `0.016266` | `0.016881` |
| Val accuracy tại best epoch | `99.4617%` | `99.5031%` |
| Maximum val accuracy | `99.5445%` | `99.5031%` |
| Test Accuracy | `99.3789%` | `99.4203%` |
| Macro Precision / Recall / F1 | `99.3846%` / `99.3769%` / `99.3748%` | `99.4256%` / `99.4179%` / `99.4186%` |
| Correct predictions / Errors | `2,400` / `15` | `2,401` / `14` |
| Total `epoch_seconds` | `604.3047` | `588.4046` |
| Parameters | `11,200,110` | `11,200,110` |
| Checkpoint / Weights-only (`MiB`) | `128.3171` / `42.8001` | `128.3170` / `42.8001` |
| Latency `median` / `mean` / `p95` (`ms/batch`) | `5.8444` / `6.7803` / `10.1480` | `5.3541` / `5.7646` / `9.1651` |
| Throughput (`samples/s`) | `5475.34` | `5976.73` |
| Peak CUDA memory (`MiB`) | `71.5894` | `71.5894` |

- **Nhận xét & Giới hạn:** Hai mô hình có cùng kiến trúc tương ứng, số tham số (`11,200,110`) và điều kiện huấn luyện (`EXP-04b`). Bản Custom đạt `best_val_loss` thấp hơn (`0.016266` vs `0.016881`), trong khi bản Library đạt `Test Accuracy` cao hơn `0.0414` điểm phần trăm (`14` lỗi vs `15` lỗi), `Macro F1` cao hơn `0.0438` điểm phần trăm và `median latency` thấp hơn `8.39%` trong lần đo này. Khác biệt khởi tạo classification head và trạng thái RNG có thể góp phần tạo chênh lệch, nhưng chưa kết luận ý nghĩa thống kê trên một seed (`seed=42`). Cấu hình Custom giữ nguyên lựa chọn `EXP-04b` theo `min val_loss`, không chọn lại dựa trên test accuracy của Library.

### 19.4. Trạng thái Migration & Bàn giao Custom (`EXP-04b`)

- **Drive Migration:** Đã hoàn tất (`status=migrated`, `entry_count=4`, `conflicts=[]`, toàn bộ 12 file khớp kích thước và SHA256); `EXP-04` và `EXP-04b` đã nằm trong `artifacts/resnet18/{checkpoints,logs}/`.
- **Reload & Handoff:** Reload thành công `best.pt` epoch `27` (`SHA256=b4d711aca0b9db8d258f20ac333fa2cbf346ae2b7e3e514a33854501623adf65`), `output_shape=[1, 46]`, `logits_finite=true`, dự đoán đúng ký tự `あ` trên mẫu `train`; `handoff_bundle.json` đã tạo tại `artifacts/metrics/resnet18_exp04b_final_test/handoff_bundle.json`. Giữ nguyên `frozen_run.json` và `metrics.json` lịch sử.
