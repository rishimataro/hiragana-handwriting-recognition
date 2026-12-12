# Bàn giao khởi tạo repository

## Cập nhật quy trình Gitflow và nhóm ngày 12/12/2026

Đã xây dựng [GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md), cập nhật [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md), CONTRIBUTING, COLAB_GUIDE, README/AGENTS, PR template và `.github/CODEOWNERS`. Luồng chuẩn feature task → develop → main; Project Ready → In progress → In review → Done. Shared ownership đã theo issue pack, ENV-01 thuộc TruyenThanhhhh.

Tại thời điểm thiết kế Gitflow, remote chỉ có main, chưa protected, Project có các trạng thái như trên; chưa tạo develop, thay settings hoặc thay 65 issue. Người dùng sau đó đã yêu cầu commit/push/tạo PR: PR bootstrap DATA-01 + Gitflow sẽ vào main vì develop chưa tồn tại, cần CI/review và không tự merge. Sau merge, admin tạo develop từ main đã có workflow rồi áp dụng rules trong Gitflow. CODEOWNERS chỉ được GitHub dùng sau khi có trên base branch; PR vào develop không dựa auto-close bằng Closes.

DATA-01 và tài liệu staged từ trước được giữ nguyên. Khi commit sau này phải tách đúng file/hunk giữa DATA-01, import report và workflow; không stage toàn workspace. Tài liệu Colab đã chỉ rõ hạn chế bootstrap hiện pull main và cách dùng checkout/commit cùng hàm check/seed riêng, chưa sửa implementation setup của owner khác.

Trong lúc kiểm tra cuối, `docs/HIRAGANA_GITHUB_ISSUE_PACK_v1.0/` không còn trong working tree nhưng các file vẫn nằm trong index với trạng thái `AD` (staged add + unstaged delete). Đây là thay đổi ngoài phạm vi Gitflow; phiên này không xóa, restore hoặc unstage issue pack. Cần xác định ý định giữ/xóa trước khi chuẩn bị commit, không dùng `git add .` để vô tình stage cả phần này. Integrity check chỉ kiểm tra các file hiện tồn tại trên working tree, không chứng minh bản staged tương ứng đã đồng bộ.

## Cập nhật DATA-01 ngày 12/12/2026

Đã kéo `main` tới `28a8d7e` và thực hiện DATA-01 trên branch `feature/data-pipeline`. Dùng bộ PNG do người dùng cung cấp trong `data/raw`, không tải lại hoặc chạy bootstrap môi trường. Reader/CLI acquisition đã có implementation; không còn là skeleton đối với riêng nguồn PNG này. Các module model/training/evaluation/inference vẫn chưa triển khai.

Kết quả: 16.800/16.800 PNG hợp lệ, 48 mã nguồn × 350 ảnh, 0 lỗi decode, giữ nguyên pixels 64×63 grayscale và raw checksums. Output local tại `data/processed/etl7_png_snapshot_v1/`, có manifest/provenance/errors/preview/verification và được ignore. Tên folder là mã nhãn theo xác nhận người dùng; chưa tạo training class mapping hoặc writer IDs.

30 test thực pass, 6 suite cũ skip; coverage ba module mới 95,36%, Ruff/format và integrity checks đạt. Không sửa setup của TruyenThanhhhh, không huấn luyện, không commit/push hoặc đóng issue. Các file staged từ trước phiên giữ nguyên.

Đọc [DATA_ACQUISITION.md](docs/DATA_ACQUISITION.md) và [DATA01_IMPLEMENTATION_REPORT.md](docs/DATA01_IMPLEMENTATION_REPORT.md) trước khi tiếp tục. Việc tiếp theo là DATA-02: xác minh mapping và quyết định 46 lớp từ 48 mã nguồn, kiểm tra chất lượng/trùng ảnh. Converter, writer metadata và tài liệu nguồn/điều kiện sử dụng còn cần bổ sung; không fabricate. Các mục khởi tạo dưới đây là **snapshot lịch sử trước cập nhật này**, không phải trạng thái implementation mới nhất.

Ngày: 2026-12-12, timezone Asia/Saigon. Phạm vi: Project Initialization và Repository Scaffolding.

## Mục tiêu và trạng thái

Nghiên cứu so sánh ResNet-18 (TV01), VGG-16 (TV02), DenseNet-121 (TV03), MobileNetV3-Small (TV04) nhận diện 46 Hiragana cơ bản. Yêu cầu tối thiểu hai mô hình train from scratch, dùng chung data/training/evaluation protocol; mục tiêu nhóm là cả bốn.

Đã tạo cấu trúc, cấu hình, tài liệu tiếng Việt, issue/PR templates, CI scaffold và 10 notebook Jupyter hợp lệ. Không tải dataset, huấn luyện, cài thư viện, tạo branch, commit hoặc push. Không có model/pipeline hoạt động hay metrics thực nghiệm.

Xem [báo cáo khởi tạo](docs/INITIALIZATION_REPORT.md) để có cây thư mục và danh sách đầy đủ file tạo/chỉnh sửa.

## Đã hoàn thiện trong phạm vi khởi tạo

- README, CONTRIBUTING, AGENTS, đặc tả dự án/dataset/kiến trúc, protocol, workflow nhóm, Colab guide, backlog đủ 11 epic và notes nghiên cứu.
- Base/dataset/four-model YAML theo schema thống nhất; tất cả model `weights: null`.
- `.gitignore` được bổ sung, giữ nội dung cũ; `.gitattributes`, `.editorconfig`, `.env.example` chỉ có ví dụ đường dẫn.
- Requirements và pyproject có metadata/dependency/tool settings. Chưa lock hoặc kiểm chứng runtime compatibility.
- `scripts/check_scaffold.py`: công cụ kiểm tra AST Python, YAML, TOML, notebook và liên kết nội bộ, không gọi Torch hoặc đọc dataset.
- Workflow CI trước đây là file rỗng chưa tracked; đã điền kiểm tra compileall/check_scaffold/Ruff và chạy các suite tính năng hiện được skip. CI chưa chạy trên GitHub; workflow không phải training test.

## Những thành phần còn skeleton

Toàn bộ `src/` chưa triển khai nghiệp vụ. Bốn model có `build_model(num_classes=46)` và raise `NotImplementedError`. Các module khác chỉ có trách nhiệm, input/output và TODO. Registry chưa chọn được model; config loader chưa merge/validate config; `.env.example` chưa được tự động đọc.

Năm CLI `prepare_dataset/train/evaluate/compare_models/predict` chỉ hỗ trợ `--help`, thực thi còn báo `NotImplementedError`. Notebook chỉ có markdown mục tiêu, quy trình và TODO, chưa có code chạy hoặc outputs. Sáu test nghiệp vụ đánh dấu skip có lý do, chưa có unit/integration/E2E thực và chưa đo coverage. `demo/` chỉ là hướng dẫn phạm vi tương lai. Research notes là khung nghiên cứu có nguồn, chưa phải báo cáo thực nghiệm.

## Quyết định kỹ thuật

1. Giữ package `src` và cấu trúc yêu cầu, không thêm project lồng nhau hoặc framework dịch vụ.
2. Tách data/model/training/checkpoint/evaluation/inference/config/visualization; notebook chỉ điều phối, không sao chép engine hoặc tự split.
3. Contract chung: seed 42, 46 lớp, RGB từ grayscale lặp ba kênh, ảnh mặc định 64×64 cấu hình được, BCHW, label `torch.long` 0–45; output logits B×46.
4. `base.yaml` sở hữu dimensions/class count/hyperparameters; dataset config sở hữu paths/preprocessing/split; model config chỉ name/variant/weights. Dự kiến merge base → dataset → model → experiment bằng loader bất biến, hiện chưa triển khai.
5. Khởi tạo batch 32, epochs 30, LR 0.001, Adam, CrossEntropyLoss, best/last theo val_loss và checkpoint mỗi epoch. Đây là default scaffold, không phải cấu hình tối ưu.
6. Python tối thiểu đề xuất 3.11. Không pin Torch/Torchvision tùy ý; phải xác nhận cặp phiên bản, Python và CUDA theo môi trường thật rồi ghi environment theo nền tảng. Thêm pytest-cov vào dev để đo yêu cầu coverage ≥80% khi triển khai.
7. Dataset/weights/artifacts ở local/Drive, metadata nhỏ chỉ theo dõi khi quyền phân phối cho phép. Không thêm experiment tracker/service ngoài phạm vi.

## Cần nhóm xác nhận

- ETL subset, format, điều kiện dùng, 46 ký tự/mapping và writer IDs; `pending-etl-subset` không phải dataset release.
- Split writer-level 70/15/15 và normalization mean/std 0.5 từng kênh là đề xuất; xác minh EDA/polarity trước đóng băng.
- Owner shared modules, Git flow main/develop, ngân sách GPU, phiên bản dependency và chiến lược classifier VGG-16.
- Quyền truy cập thư mục Drive, lưu artifact, schema metadata/checkpoint và chính sách final test/multi-seed.

## Vấn đề đã gặp và cách xử lý

- Máy có launcher `py` nhưng không có Python interpreter; `python`, pytest và Ruff không có trên PATH. `uv` có entry nhưng không khởi chạy được. Không sửa/cài môi trường người dùng; các kiểm tra Python để pending.
- Không có YAML parser ở Node global; dùng `js-yaml` đã có trong extension Live Server của VS Code để parse YAML tại local, không cài package. Đây là công cụ kiểm tra phiên này, không phải dependency runtime của dự án.
- PowerShell pipe mặc định ASCII gây hỏng dấu trong lượt sinh file đầu; đã tạo lại toàn bộ file bị ảnh hưởng bằng UTF-8 và kiểm tra nội dung. Tài liệu được ghi UTF-8.
- Review độc lập tìm hai quy ước manifest/Run ID khác nhau; đã sửa `data/README.md` và `experiments/README.md` cho thống nhất.

## Kết quả kiểm tra

Đã chạy tại local bằng Node/Git: kiểm kê cấu trúc, parse 10 YAML, parse 10 notebook JSON/Jupyter v4 với cell IDs, không outputs; kiểm tra liên kết Markdown tương đối và data/model config contract; kiểm tra ignore/allowlist, file lớn, dấu hiệu credentials và whitespace. Số lượng và kết quả cuối trong [báo cáo](docs/INITIALIZATION_REPORT.md).

Đã đối chiếu nguồn ETL, tài liệu cài/compatibility Torchvision và bốn paper gốc. Không kiểm tra truy cập repository GitHub riêng tư hoặc các Colab links chưa push; các link Colab phụ thuộc notebook có trên `main`.

**Chưa chạy:** Python AST/compileall, TOML parser Python, pytest, Ruff, coverage, dependency audit, package build/install, CI trên GitHub, GPU hay training/inference. Lý do: chưa có Python local và chưa thiết lập dependencies; không tự cài trong phiên này. Không tuyên bố syntax Python, pipeline hoặc coverage đã đạt. Git diff check chỉ kiểm tra tracked diff; untracked files còn được scan whitespace bằng Node.

Sau khi người dùng thiết lập venv và công cụ phù hợp, chạy từ root:

```powershell
python scripts/check_scaffold.py
python -m compileall -q src scripts tests
python -m ruff check .
python -m ruff format --check .
python -m pytest -ra
# Khi đã có logic và test thực:
python -m pytest --cov=src --cov-report=term-missing --cov-fail-under=80
```

Sáu skip dự kiến không chứng minh chức năng chạy được. Không bỏ skip để tạo test giả; viết assertions thực ở giai đoạn RED.

## Tiếp tục ngay: Data Pipeline

1. Đọc README, AGENTS, PROJECT_SPECIFICATION, ARCHITECTURE, DATASET_SPECIFICATION, EXPERIMENT_PROTOCOL, BACKLOG và CONTRIBUTING.
2. Làm EP01-02: xác nhận ownership và môi trường CPU local/Colab GPU; ghi phiên bản thực tế riêng, không ghi credentials.
3. EP02-01: xác minh ETL subset/format, quyền dùng, source checksum và writer grouping; lập decision trước parser.
4. Viết fixture nhỏ hợp lệ/được phép chia sẻ và test parser đúng/hỏng trước implementation. Không download dataset trong test.
5. EDA lỗi/trùng/polarity/nhãn; raw bất biến. Chốt mapping 46 lớp và schema manifests theo đặc tả; lưu provenance/hashes.
6. Split theo writer sau làm sạch, trước augmentation; nếu thiếu writer ID thì dừng để nhóm chốt phương án thay thế và giới hạn. Không split riêng từng model.
7. Viết test preprocess/dataset/loader: shape, dtype, range, path traversal, ảnh lỗi, train-only augmentation, deterministic eval và chống leakage.

## Chuẩn bị model và engine

TV01–TV04 đọc research note tương ứng, giữ builder độc lập. Viết shape/gradient/class-count tests trước model implementation, dùng random initialization (`weights=None` khi dùng Torchvision). Kiểm chứng ảnh 64×64 và tài nguyên VGG trước full run; mọi thay đổi kiến trúc phải có rationale.

Training Lead triển khai config/seed/device/log rồi trainer/checkpoint best/last/resume bằng fixture. Chỉ tích hợp notebooks và train thật sau khi shared data contract được đóng băng. Không thêm Softmax trước CrossEntropyLoss, không dùng test để tuning hoặc chọn checkpoint.

## Git hiện tại và chuẩn bị commit/push

Branch `main`, upstream `origin/main`; HEAD ban đầu `eb2a0ef` (`Initial commit`). Remote fetch/push: `git@github.com:rishimataro/hiragana-handwriting-recognition.git`. Chưa fetch để kiểm tra trạng thái server, nên tracking local không chứng minh remote hiện tại đồng bộ.

`.gitignore` là file tracked được sửa. Các file scaffold còn lại là untracked, gồm CI vốn đã tồn tại rỗng trước phiên; chưa stage, commit, push hoặc tạo branch. Xem inventory đầy đủ trong báo cáo. Trước commit, đọc toàn bộ untracked files/diff, hoàn thành các kiểm tra Python đang pending và chốt nội dung PR với nhóm.

```powershell
git status --short --branch
git remote -v
git diff -- .gitignore
git ls-files --others --exclude-standard
# Tạo branch bàn giao nếu phù hợp quy ước nhóm:
git switch -c feature/project-initialization
git add .
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "chore: initialize hiragana research repository"
git push -u origin feature/project-initialization
```

Các lệnh commit/push chỉ là hướng dẫn cho người dùng, chưa được thực hiện. Không push vào main trực tiếp nếu nhóm chọn review qua PR.
