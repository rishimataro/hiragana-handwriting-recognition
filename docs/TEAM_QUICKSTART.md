# Hướng dẫn nhanh cho thành viên: Lấy Dataset & Bắt đầu làm Model

Tài liệu ngắn gọn giúp 4 thành viên lấy đúng bộ dữ liệu dùng chung và bắt đầu code, train model theo phân công trên `main`.

---

## 1. Phân công nhiệm vụ & file của từng người

| Thành viên | GitHub | Model phụ trách | Thư mục code & config riêng | Notebook riêng | Nhiệm vụ chung |
|---|---|---|---|---|---|
| **TV01** | `@nguyenthuylinh05` | **ResNet-18** | `src/models/resnet18/`, [resnet18.yaml](../configs/models/resnet18.yaml) | [03_resnet18.ipynb](../notebooks/models/03_resnet18.ipynb) | Registry (`INT-01`), Inference/Demo (`INT-02..06`), `ENV-02` |
| **TV02** | `@Mintori09` | **VGG-16** | `src/models/vgg16/`, [vgg16.yaml](../configs/models/vgg16.yaml) | [04_vgg16.ipynb](../notebooks/models/04_vgg16.ipynb) | Review shared training |
| **TV03** | `@TruyenThanhhhh` | **DenseNet-121** | `src/models/densenet121/`, [densenet121.yaml](../configs/models/densenet121.yaml) | [05_densenet121.ipynb](../notebooks/models/05_densenet121.ipynb) | Evaluation & Model Comparison (`EVAL-01..06`), `ENV-01` |
| **TV04** | `@rishimataro` | **MobileNetV3-Small** | `src/models/mobilenetv3/` *(đã xong `MNV-01`)*, [mobilenetv3_small.yaml](../configs/models/mobilenetv3_small.yaml) | [06_mobilenetv3.ipynb](../notebooks/models/06_mobilenetv3.ipynb) | Data pipeline *(đã xong)*, Shared training (`TRAIN-01..06`, *đã xong*) |

**Nguyên tắc sở hữu:** chỉ sửa file trong thư mục model, notebook, tài liệu nghiên cứu và issue của mình. Không sửa `src/models/registry.py` hoặc code model của thành viên khác khi chưa thống nhất.

---

## 2. Bước 1: Lấy Dataset & Thiết lập môi trường trên Google Colab (khuyên dùng)

Nhóm đã đóng gói sẵn [notebooks/environment_setup.py](../notebooks/environment_setup.py). Chỉ cần chạy đoạn code dưới đây ở đầu notebook Colab (bật **Runtime → Change runtime type → T4 GPU**):

```python
!wget -q -O /tmp/environment_setup.py \
  https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py

import importlib.util

spec = importlib.util.spec_from_file_location("environment_setup", "/tmp/environment_setup.py")
environment_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment_setup)

# Đổi model_name theo đúng phần của bạn:
# "resnet18" | "vgg16" | "densenet121" | "mobilenetv3"
env = environment_setup.setup_environment(
    model_name="resnet18",
    repo_dir="/content/hiragana-handwriting-recognition",
    require_team_drive=True,
)
PATHS = env["paths"]
```

**Hàm này tự động làm hết các việc sau:**
1. Mount Google Drive và kết nối vào thư mục nhóm **`Bài tập nhóm`** (tự tạo shortcut nếu Drive bạn chưa có; cần Gmail đã được cấp quyền Editor).
2. Thiết lập checkout code riêng trên SSD Colab (`PATHS["repo_dir"]`), giữ `Archive.zip` và bản sạch `etl7_hiragana46_clean_v1.zip` trên Drive.
3. Giải nén bộ ảnh sạch (`16.100` ảnh, `46` lớp) ra ổ SSD tốc độ cao của Colab tại `PATHS["clean_dir"]` (`/content/.etl7_cache/etl7_hiragana46_clean_v1`) để train nhanh và không bị rớt file.

Sau đó chạy 1 lệnh kiểm tra dataset & PyTorch batch:

```python
%cd {PATHS["repo_dir"]}
!python -m src.data.release_validation --verify-all-images --data-root "{PATHS['clean_dir']}" --backend torch
```

---

## 3. Nếu phát triển code trên máy cá nhân (Local)

```powershell
git clone https://github.com/rishimataro/hiragana-handwriting-recognition.git
cd hiragana-handwriting-recognition
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

- Chỉ dùng máy cá nhân để viết code và chạy test nhẹ; không tự tải hay xử lý lại dataset bằng tay nếu đã có trên Drive nhóm.
- Không commit `data/raw/`, `data/processed/`, checkpoints/weights hoặc secrets. Notebook được giữ execution outputs hợp lệ; kiểm tra secrets và kích thước trước khi bàn giao.

---

## 4. Quy ước chung bắt buộc cho cả 4 model

1. **Dataset & tiền xử lý giống nhau:** dùng chung bộ sạch `etl7-hiragana46-clean-v1`, ánh xạ nhãn [label_mapping.json](../data/manifests/label_mapping.json) (`0..45`), ảnh `(B, 3, 64, 64)` `BCHW`, chuẩn hóa `mean=std=[0.5, 0.5, 0.5]` và 3 file chia sẵn [train.csv](../data/manifests/train.csv) (`11.270`), [validation.csv](../data/manifests/validation.csv) (`2.415`), [test.csv](../data/manifests/test.csv) (`2.415`) với `seed=42`. **Tuyệt đối không** tự chia lại dữ liệu và **không** dùng `test.csv` để tune hyperparameter hay chọn checkpoint.
2. **Train từ đầu (`weights=None` — bắt buộc):** tất cả model khởi tạo ngẫu nhiên và train from scratch; nếu dùng Torchvision phải đặt `weights=None`. Trong `configs/models/*.yaml` giữ `weights: null`.
3. **Đúng contract đầu vào / đầu ra:**
   - Input `(B, 3, 64, 64)` (`float32`), nhãn `torch.long` trong `0..45`.
   - Output: raw logits `(B, 46)`, **không** thêm `Softmax` ở cuối `forward()`.
   - API bắt buộc trong `src/models/<ten_model>/model.py`: `build_model(num_classes: int = 46)`.
4. **Hàm loss (`CrossEntropyLoss` ở bước khởi đầu):** mặc định cả 4 model dùng chung `CrossEntropyLoss` ([configs/base.yaml](../configs/base.yaml)). Nếu về sau từng model muốn chỉnh thêm (như `label_smoothing` hoặc `class_weights`) để cải thiện accuracy thì vẫn được, nhưng phải mở hỗ trợ tương ứng trong config/training, ghi rõ vào cấu hình riêng của model/experiment và báo cáo minh bạch sự khác biệt. *(Lưu ý: hiện `configs/models/*.yaml` chỉ cho phép 3 trường `name`, `variant`, `weights`, nên mọi run baseline giữ nguyên `CrossEntropyLoss` mặc định).*
5. **Metric đánh giá cuối giống nhau trên tập test:** cả 4 model chấm điểm so sánh cuối bằng cùng công thức **Accuracy**, **Macro F1** và **Confusion Matrix** trên `test.csv` ([configs/base.yaml](../configs/base.yaml)). Bộ đánh giá chung `src/evaluation/*`, [evaluate.py](../scripts/evaluate.py), [compare_models.py](../scripts/compare_models.py) đã tích hợp qua PR #110. Chỉ final test một lần sau khi freeze bằng validation; khi so sánh, ưu tiên `--metrics` tường minh cho từng run chính thức để tránh lẫn validation/test.

---

## 5. Quy trình 4 bước triển khai Model của bạn

### Bước 1: Code kiến trúc model (`RES-01` / `VGG-01` / `DEN-01`)
- Viết code vào `src/models/<ten_model>/model.py` (và `blocks.py` nếu cần).
- Có thể tham khảo mẫu đã hoàn thiện tại [src/models/mobilenetv3/model.py](../src/models/mobilenetv3/model.py) và [docs/research/mobilenetv3.md](research/mobilenetv3.md).
- Cập nhật ghi chú kiến trúc, bảng layer/shape và khác biệt (nếu có) vào file `docs/research/<ten_model>.md` của bạn.

### Bước 2: Viết test kiểm tra model (`*-02`)
- Kiểm tra forward với batch giả `(B, 3, 64, 64)` trả về đúng shape `(B, 46)`, không NaN/Inf, backward có gradient, không dùng pretrained.
- Chạy trên Colab hoặc môi trường có PyTorch.

### Bước 3: Chạy thử & train baseline bằng Shared Training Engine (`*-03..04`)
Pipeline huấn luyện dùng chung (`src/training/*`, [scripts/train.py](../scripts/train.py)) đã hoàn thiện, tự lo vòng lặp train/validate, lưu `best.pt`/`last.pt`, `history.csv`, early stopping và resume.

Chạy thử 1 epoch với 4 batch để kiểm tra thông đường:
```bash
python -m scripts.train \
  --model-config configs/models/<ten_config>.yaml \
  --data-root "{PATHS['clean_dir']}" \
  --output-root "{PATHS['model_artifacts']}" \
  --epochs 1 \
  --max-batches 4
```

Chạy baseline đầy đủ (dùng cấu hình mặc định `seed=42`, `30` epochs, `lr=0.001` trong [configs/base.yaml](../configs/base.yaml)):
```bash
python -m scripts.train \
  --model-config configs/models/<ten_config>.yaml \
  --data-root "{PATHS['clean_dir']}" \
  --output-root "{PATHS['model_artifacts']}" \
  --variant baseline
```

### Bước 4: Làm thực nghiệm & trình bày trên Notebook (`*-05..07`)
- Dùng notebook riêng của bạn (`notebooks/models/03..06_*.ipynb`), thay đổi từng yếu tố (`epochs`, `learning_rate`, `augmentation` qua `--override`), lưu log/checkpoint vào `PATHS["model_artifacts"]` trên Drive.
- Nếu muốn bật augmentation (`train_only`): thêm `--override dataset.augmentation.enabled=true`.

---

## 6. Quy trình Git khi làm xong từng task

Mỗi task tạo **1 nhánh riêng** từ `develop` (không code trực tiếp trên `main` hoặc `develop`):

```powershell
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/<task-id>-<mo-ta-ngan>
```

Trước khi commit, chạy bộ kiểm tra:

```powershell
python scripts/check_scaffold.py
python -m ruff check .
python -m pytest
```

*Lưu ý nếu lưu `.ipynb` trực tiếp từ Colab:* có thể giữ nguyên cell outputs kết quả chạy (CI đã cho phép lưu execution outputs), nhưng cần kiểm tra không chứa token/secrets hoặc ảnh dữ liệu thô quá lớn, đồng thời ưu tiên **Save a copy in GitHub** vào **feature branch** rồi mở Pull Request vào **`develop`** (ghi `Refs #<số-issue>` trong phần mô tả PR; tránh lưu đè trực tiếp lên `main`). Xem chi tiết tại [GIT_WORKFLOW.md](GIT_WORKFLOW.md).
