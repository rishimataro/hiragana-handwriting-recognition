# Hiragana Handwriting Recognition

Dự án Học máy của nhóm bốn thành viên: nghiên cứu, xây dựng và so sánh các mô hình học sâu nhận diện chữ Hiragana từ ảnh viết tay. Bài toán là supervised learning, multiclass image classification; nguồn dữ liệu là ETL Character Database. Nguồn PNG có 48 mã `JIS X 0201`; DATA-02 đã xác minh codebook, lọc đúng 46 Hiragana cơ bản (`16.100` ảnh, `350` ảnh/lớp) và xuất `data/manifests/label_mapping.json` theo contract 46 lớp (`0–45`).

**Trạng thái:** đã có module setup Colab dùng chung, phần nhập/kiểm chứng nguồn PNG (DATA-01), làm sạch/ánh xạ nhãn 46 lớp (DATA-02), EDA (DATA-03), tiền xử lý dùng chung `src/data/preprocessing.py` (DATA-04), bộ split cố định `train/validation/test` `70/15/15` (`seed=42`, DATA-05), train-only augmentation `src/data/augmentation.py` (DATA-06) và `src/data/dataset.py` + `src/data/dataloader.py` (DATA-07, PR #76 đã MERGED vào `develop`). Bốn kiến trúc, training, evaluation và inference còn skeleton. Chưa huấn luyện hoặc có kết quả thực nghiệm. Cấu hình mặc định là đề xuất khởi đầu, không phải hyperparameter tối ưu.

## Mục tiêu và phạm vi

- Huấn luyện tối thiểu hai mô hình để so sánh; nhóm dự kiến thực hiện cả bốn mô hình.
- Train from scratch, tuyệt đối không dùng pretrained weights hoặc transfer learning.
- Thu thập hợp lệ, làm sạch, trực quan hóa dữ liệu; thực nghiệm epoch, learning rate và augmentation.
- Lưu checkpoint, đánh giá công bằng, tải lại mô hình và dự đoán ảnh mới.
- Trình bày thuật toán, biểu đồ, kết quả và đóng góp thành viên trên Google Colab.

Phiên khởi tạo chỉ tổ chức repository và tài liệu; không triển khai website/backend hay pipeline hoàn chỉnh.

## Thành viên và mô hình

| Thành viên | Mô hình sở hữu | Trách nhiệm |
|---|---|---|
| TV01 - Linh ([@nguyenthuylinh05](https://github.com/nguyenthuylinh05)) | ResNet-18 | Model, integration/inference/demo và ENV-02 |
| TV02 ([@Mintori09](https://github.com/Mintori09)) | VGG-16 | Model và shared training/checkpoint |
| TV03 - Truyền ([@TruyenThanhhhh](https://github.com/TruyenThanhhhh)) | DenseNet-121 | Model, evaluation/comparison và ENV-01 |
| TV04 ([@rishimataro](https://github.com/rishimataro)) | MobileNetV3-Small | Model và dataset/data pipeline |

Mỗi owner phụ trách nghiên cứu, code, thực nghiệm, đánh giá và báo cáo model của mình. Shared modules theo phân công issue đã duyệt trong [quy trình nhóm](docs/TEAM_WORKFLOW.md); không chỉnh module thành viên khác khi chưa phối hợp.

## Kiến trúc tổng thể

```mermaid
flowchart LR
    A[ETL raw] --> B[Parser và kiểm tra dữ liệu]
    B --> C[Mapping và manifest dùng chung]
    C --> D[Dataset và DataLoader]
    X[Configuration] --> D
    D --> E[Training Engine]
    M[Model Registry: bốn kiến trúc] --> E
    X --> E
    E --> F[Checkpoint và lịch sử]
    F --> G[Evaluation và Comparison]
    F --> H[Inference]
    G --> I[Notebook và báo cáo]
```

Data Contract: tensor `(B, 3, 64, 64)` theo mặc định; ảnh grayscale được nhân thành ba kênh; label `torch.long`, giá trị `0–45`; seed `42`. Kích thước ảnh cho phép thay đổi qua cấu hình. Mỗi model nhận tensor và trả logits `(B, 46)`, không thêm Softmax trước CrossEntropyLoss. Tất cả sử dụng chung dataset version, label mapping và split; notebook mô hình không tự chia dữ liệu.

## Technology Stack

Python (đề xuất 3.11 trở lên), PyTorch, Torchvision, NumPy, pandas, Pillow, OpenCV headless, Matplotlib, Seaborn, scikit-learn, PyYAML và tqdm. Phát triển bằng VS Code, huấn luyện trên Google Colab GPU, quản lý bằng Git/GitHub; dataset và artifact nằm ở local hoặc Google Drive. Kiểm tra bằng pytest, pytest-cov và Ruff.

Dependencies chưa khóa phiên bản: cần xác nhận cặp torch/torchvision tương thích Python và CUDA của Colab rồi ghi environment thực tế. Không cài package toàn cục. Xem [hướng dẫn Colab](docs/COLAB_GUIDE.md).

## Cấu trúc thư mục

```text
configs/       # Cấu hình chung, dữ liệu và từng mô hình
data/          # raw, processed, manifests; dữ liệu lớn không commit
src/
  data/        # ETL, preprocessing, augmentation, split, dataloader
  models/      # Registry và bốn module độc lập
  training/    # Trainer, optimizer, scheduler, checkpoint, early stopping
  evaluation/  # Metrics, confusion matrix, error analysis, benchmark
  inference/   # Predictor
  utils/       # Config, seed, log, device, visualization
scripts/       # Entry point chuẩn bị dữ liệu, train, evaluate, compare, predict
notebooks/     # Colab EDA, preprocessing, mô hình, so sánh, demo, báo cáo
experiments/   # Quy ước và cấu hình thực nghiệm có thể tái lập
artifacts/     # Checkpoints, models, metrics, figures, logs; không commit output lớn
tests/         # Các bộ test nghiệp vụ chưa triển khai, đánh dấu skip
docs/          # Đặc tả, kiến trúc, protocol, workflow, backlog, nghiên cứu
demo/          # Phạm vi demo inference tương lai
.github/       # Issue templates, PR template và CI
```

## Clone và thiết lập local

```powershell
git clone git@github.com:rishimataro/hiragana-handwriting-recognition.git
cd hiragana-handwriting-recognition
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Nếu không cấu hình SSH, dùng `https://github.com/rishimataro/hiragana-handwriting-recognition.git`. Trên Linux/macOS: `python3 -m venv .venv`, sau đó `source .venv/bin/activate`. Kiểm tra hướng dẫn cài PyTorch chính thức trước khi cài dependencies để chọn CPU/CUDA phù hợp. Các lệnh trên dành cho người dùng, không có môi trường nào đã được tự động cài trong phiên khởi tạo.

Từ repository root, chạy `python -m scripts.prepare_dataset --help` để nhập dataset PNG theo [hướng dẫn DATA-01](docs/DATA_ACQUISITION.md). Các CLI train/evaluate/predict vẫn là skeleton, thực thi báo chưa triển khai. Các bước kiểm tra và giới hạn được ghi trong [HANDOFF.md](HANDOFF.md).

Sau khi có Python và dependencies kiểm tra, chạy `python scripts/check_scaffold.py` để kiểm tra AST Python, YAML, TOML, notebook JSON, liên kết nội bộ và cấu hình contract. Đây là kiểm tra tính toàn vẹn repository, không xác nhận pipeline hoạt động. CI scaffold chưa được chạy trên GitHub trong phiên này; chưa đo coverage.

## Google Colab và Google Drive

Các liên kết dưới trỏ tới `main`; chỉ sử dụng được sau khi các notebook đã được push lên GitHub:

| Notebook | Mở trên Colab |
|---|---|
| Thiết lập môi trường (module Python import chung) | [`notebooks/environment_setup.py`](notebooks/environment_setup.py) |
| EDA | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/01_dataset_eda.ipynb) |
| Preprocessing | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/02_preprocessing.ipynb) |
| ResNet-18 | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/models/03_resnet18.ipynb) |
| VGG-16 | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/models/04_vgg16.ipynb) |
| DenseNet-121 | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/models/05_densenet121.ipynb) |
| MobileNetV3-Small | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/models/06_mobilenetv3.ipynb) |
| So sánh | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/07_model_comparison.ipynb) |
| Inference | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/08_inference_demo.ipynb) |
| Báo cáo | [Open in Colab](https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/main/notebooks/09_final_report.ipynb) |

Clone mã nguồn vào runtime Colab, chuyển working directory về root rồi thiết lập dependencies sau khi kiểm tra phiên bản sẵn có. Mount Google Drive bằng giao diện Colab khi cần; không lưu token hay credentials trong notebook. Drive chứa `data/` và `artifacts/` theo cấu trúc repository. Sao chép dữ liệu cần dùng sang ổ runtime để giảm I/O, định kỳ lưu checkpoint về Drive. Runtime tạm thời có thể mất dữ liệu; xem [COLAB_GUIDE.md](docs/COLAB_GUIDE.md).

## Dataset và thực nghiệm

Dataset PNG ETL7 đã có tại `data/raw/`: 16.800 ảnh, 48 mã thư mục. DATA-01 giữ toàn bộ mã và pixels nguồn, xuất acquisition manifest, checksum và error log; không tự tạo mapping 0–45 hoặc writer ID. Cần bổ sung provenance/chuyển đổi nguồn và xác nhận điều kiện sử dụng; không commit raw/processed, ảnh mẫu hạn chế phân phối hoặc checkpoint. `pending-etl-subset` trong config là nhãn chờ dataset train được xác minh, không phải release. Đề xuất split theo người viết `70/15/15` và mean/std `0.5` vẫn cần EDA/xác nhận; nếu không có writer metadata, nhóm phải chốt phương án split có ghi giới hạn.

Label mapping và manifests chỉ tạo sau khi kiểm chứng nguồn; không có mapping giả. Augmentation chỉ áp dụng train; tuyệt đối không tuning bằng test set. Mỗi run cần config đã resolve, commit SHA, dataset/mapping/split hash và môi trường. Xem [đặc tả dataset](docs/DATASET_SPECIFICATION.md), [protocol thực nghiệm](docs/EXPERIMENT_PROTOCOL.md) và [experiments](experiments/README.md).

## Làm việc nhóm và bước tiếp theo

Nhóm dùng **feature/task → develop → main**: PR task có review/CI vào develop, mốc ổn định mới đưa vào main. Project đi theo **Ready → In progress → In review → Done**; Done cần đủ Acceptance Criteria và bằng chứng thực tế.

Đọc [Gitflow và lệnh thao tác](docs/GIT_WORKFLOW.md), [quy trình nhóm/phân công/handoff](docs/TEAM_WORKFLOW.md) và [CONTRIBUTING.md](CONTRIBUTING.md). Đã thêm CODEOWNERS và PR template trong repository; chúng chỉ có hiệu lực routing review sau khi được tích hợp vào base branch. Remote hiện chỉ có main; develop và branch protection cần admin áp dụng theo hướng dẫn, chưa được tự tạo/bật trong phiên viết quy trình.

Ưu tiên tiếp theo: xác nhận ETL subset và quyền sử dụng; hoàn thiện mapping/split chung; triển khai Data Pipeline bằng test trước; triển khai shared engine; sau đó tích hợp model từng thành viên. Chi tiết: [BACKLOG.md](docs/BACKLOG.md), [đặc tả dự án](docs/PROJECT_SPECIFICATION.md), [kiến trúc](docs/ARCHITECTURE.md), [bàn giao](HANDOFF.md).

## Tài liệu nghiên cứu tham khảo

- [ETL Character Database — AIST](https://etlcdb.db.aist.go.jp/the-etl-character-database/): nguồn và điều kiện sử dụng cần kiểm tra trước khi thu thập.
- [ResNet — Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- [VGG — Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556).
- [DenseNet — Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993).
- [MobileNetV3 — Searching for MobileNetV3](https://arxiv.org/abs/1905.02244).
- [PyTorch](https://pytorch.org/get-started/locally/) và [Torchvision models](https://docs.pytorch.org/vision/stable/models.html): tham khảo API; khi triển khai phải dùng `weights=None`.
