# Báo cáo khởi tạo repository

Ngày 2026-12-12 (Asia/Saigon). 114 file dự án, không tính .git; 113 file untracked, .gitignore là file tracked đã sửa. CI rỗng có sẵn được điền nội dung; mọi file untracked khác được tạo mới. Không stage/commit/push.

## Cấu trúc thực tế

```text
hiragana-handwriting-recognition/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml
│   │   ├── experiment.yml
│   │   └── feature_request.yml
│   ├── workflows/
│   │   └── ci.yml
│   └── pull_request_template.md
├── artifacts/
│   ├── checkpoints/
│   │   └── .gitkeep
│   ├── figures/
│   │   └── .gitkeep
│   ├── logs/
│   │   └── .gitkeep
│   ├── metrics/
│   │   └── .gitkeep
│   └── models/
│       └── .gitkeep
├── configs/
│   ├── models/
│   │   ├── densenet121.yaml
│   │   ├── mobilenetv3_small.yaml
│   │   ├── resnet18.yaml
│   │   └── vgg16.yaml
│   ├── base.yaml
│   └── dataset.yaml
├── data/
│   ├── manifests/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   ├── raw/
│   │   └── .gitkeep
│   └── README.md
├── demo/
│   └── README.md
├── docs/
│   ├── decisions/
│   │   └── README.md
│   ├── research/
│   │   ├── densenet121.md
│   │   ├── mobilenetv3.md
│   │   ├── resnet18.md
│   │   └── vgg16.md
│   ├── superpowers/
│   │   └── plans/
│   │       └── 2026-12-12-repository-initialization.md
│   ├── ARCHITECTURE.md
│   ├── BACKLOG.md
│   ├── COLAB_GUIDE.md
│   ├── DATASET_SPECIFICATION.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── INITIALIZATION_REPORT.md
│   ├── PROJECT_SPECIFICATION.md
│   └── TEAM_WORKFLOW.md
├── experiments/
│   ├── configs/
│   │   └── .gitkeep
│   └── README.md
├── notebooks/
│   ├── models/
│   │   ├── 03_resnet18.ipynb
│   │   ├── 04_vgg16.ipynb
│   │   ├── 05_densenet121.ipynb
│   │   └── 06_mobilenetv3.ipynb
│   ├── 00_environment_setup.ipynb
│   ├── 01_dataset_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 07_model_comparison.ipynb
│   ├── 08_inference_demo.ipynb
│   └── 09_final_report.ipynb
├── scripts/
│   ├── __init__.py
│   ├── check_scaffold.py
│   ├── compare_models.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   └── train.py
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── augmentation.py
│   │   ├── dataloader.py
│   │   ├── dataset.py
│   │   ├── etl_parser.py
│   │   ├── preprocessing.py
│   │   └── split.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── benchmark.py
│   │   ├── confusion_matrix.py
│   │   ├── error_analysis.py
│   │   ├── evaluator.py
│   │   └── metrics.py
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py
│   ├── models/
│   │   ├── densenet121/
│   │   │   ├── __init__.py
│   │   │   ├── blocks.py
│   │   │   └── model.py
│   │   ├── mobilenetv3/
│   │   │   ├── __init__.py
│   │   │   ├── blocks.py
│   │   │   ├── layers.py
│   │   │   └── model.py
│   │   ├── resnet18/
│   │   │   ├── __init__.py
│   │   │   ├── blocks.py
│   │   │   └── model.py
│   │   ├── vgg16/
│   │   │   ├── __init__.py
│   │   │   └── model.py
│   │   ├── __init__.py
│   │   └── registry.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── checkpoint.py
│   │   ├── early_stopping.py
│   │   ├── optimizer.py
│   │   ├── scheduler.py
│   │   └── trainer.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── device.py
│   │   ├── logger.py
│   │   ├── seed.py
│   │   └── visualization.py
│   └── __init__.py
├── tests/
│   ├── __init__.py
│   ├── test_checkpoint.py
│   ├── test_dataset.py
│   ├── test_inference.py
│   ├── test_models.py
│   ├── test_preprocessing.py
│   └── test_training.py
├── .editorconfig
├── .env.example
├── .gitattributes
├── .gitignore
├── AGENTS.md
├── CONTRIBUTING.md
├── HANDOFF.md
├── pyproject.toml
├── README.md
├── requirements-dev.txt
└── requirements.txt
```

## File tạo/chỉnh sửa

- Chỉnh sửa: .gitignore (bổ sung, giữ quy tắc cũ).
- Điền nội dung file rỗng có sẵn: .github/workflows/ci.yml.
- Tạo mới: mọi đường dẫn trong cây trừ hai file trên. Danh sách này là inventory đầy đủ, không gồm dataset/checkpoint hoặc credentials.

## Kết quả kiểm tra local

| Kiểm tra | Kết quả |
|---|---|
| Cấu trúc, file và UTF-8/whitespace | 114 file, không lỗi phát hiện |
| YAML bằng js-yaml có sẵn trong VS Code extension | 10 file parse thành công |
| Notebook JSON/Jupyter v4, cell IDs, TODO, không outputs | 10 notebook hợp lệ theo kiểm tra cấu trúc; chưa chạy nbformat validator |
| Liên kết Markdown tương đối sau khi hoàn tất báo cáo | 38 liên kết, không đứt |
| Data/model contract và tổng tỷ lệ split | Đúng cấu hình khởi tạo |
| Git ignore | 7 đường dẫn giả lập bị ignore, 12 đường dẫn placeholder/metadata được phép |
| File lớn | Không có file dự án >5 MiB; không có dataset/checkpoint |
| Credentials | Không phát hiện mẫu token GitHub/AWS hoặc private key trong các file dự án; scan heuristic, không phải audit toàn diện |
| Review độc lập | Hai bất nhất manifest/Run ID đã sửa, không còn phát hiện mức cao qua đọc code |
| Python syntax, TOML parser, pytest, Ruff, coverage, dependency audit | Chưa chạy: máy chưa có Python/interpreter hoặc bộ công cụ tương ứng |
| CI/GPU/train/inference | Chưa chạy; pipeline là skeleton |

Không cài thư viện để thực hiện kiểm tra. git diff --check đã chạy trên tracked diff; Node quét thêm whitespace cho untracked files. Nguồn ETL, PyTorch/Torchvision và bốn paper đã được mở đối chiếu; không xác minh mọi URL online hay Colab chưa push.

## Trách nhiệm và mức hoàn thiện

Các docs/config/ignore/templates/dependency declarations đã hoàn thiện trong phạm vi khởi tạo. Tool check_scaffold và CI đã viết nhưng chưa chạy bằng Python. src và năm CLI nghiệp vụ, 10 notebook, sáu feature tests, research notes và demo còn skeleton/TODO; tests được skip rõ ràng. Xem [ARCHITECTURE](ARCHITECTURE.md) cho trách nhiệm từng module, [HANDOFF](../HANDOFF.md) cho quyết định, giới hạn và việc tiếp theo.

## Khác biệt so với cây đề xuất

- Thêm scripts/check_scaffold.py để tái kiểm tra syntax/config/notebook/liên kết khi có Python.
- Thêm docs/superpowers/plans/2026-12-12-repository-initialization.md và báo cáo này để lưu kế hoạch, inventory và bằng chứng.
- experiments/configs có .gitkeep để xuất hiện trên Git.
- Điền CI scaffold hiện có; không tạo service hoặc framework mới.
- Thêm pytest-cov để phục vụ đo coverage sau này; chưa áp ngưỡng như thể skeleton đã có test nghiệp vụ.
- Giữ nguyên mọi thư mục/file mục tiêu khác; không tạo project lồng nhau.

## Git status snapshot

```text
## main...origin/main
 M .gitignore
?? .editorconfig
?? .env.example
?? .gitattributes
?? .github/
?? AGENTS.md
?? CONTRIBUTING.md
?? HANDOFF.md
?? README.md
?? artifacts/
?? configs/
?? data/
?? demo/
?? docs/
?? experiments/
?? notebooks/
?? pyproject.toml
?? requirements-dev.txt
?? requirements.txt
?? scripts/
?? src/
?? tests/
```

Remote: git@github.com:rishimataro/hiragana-handwriting-recognition.git (fetch/push); main tracking origin/main theo trạng thái local. Chưa fetch hoặc kiểm chứng đồng bộ server. HEAD ban đầu eb2a0ef.

Trước push: hoàn thành kiểm tra Python đang pending, review toàn bộ untracked/diff, xác nhận branch/ownership với nhóm rồi stage/commit/push thủ công theo [HANDOFF](../HANDOFF.md).
