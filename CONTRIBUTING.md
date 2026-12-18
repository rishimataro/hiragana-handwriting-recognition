# Hướng dẫn đóng góp

Đọc [đặc tả](docs/PROJECT_SPECIFICATION.md), [kiến trúc](docs/ARCHITECTURE.md), [dataset contract](docs/DATASET_SPECIFICATION.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) và [AGENTS.md](AGENTS.md) trước khi triển khai.

## Git và Pull Request

Áp dụng Gitflow rút gọn: **feature/task → develop → main**. `main` giữ mốc ổn định, `develop` tích hợp. Một task chính cho mỗi feature branch, tên chữ thường có Task ID:

```text
feature/data-02-label-mapping
feature/train-01-loop
feature/res-01-architecture
feature/vgg-01-architecture
feature/den-01-architecture
feature/mnv-01-architecture
feature/int-02-inference
```

Commit theo `<type>: <task-id> <description>` với `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`; ví dụ `feat: DATA-02 add verified label mapping`. Không tạo sẵn toàn bộ branch hoặc đổi branch gợi ý trong issue pack chỉ để đồng bộ tên. Branch rộng đang có được giữ tới khi task hiện tại tích hợp.

PR task vào `develop`, tối thiểu một approval từ người khác author, CI đạt và thảo luận được giải quyết. Dùng `Refs #N`, không dựa vào auto-close issue khi merge vào develop. Squash feature PR; PR develop → main dùng merge commit sau kiểm thử mốc. Author không tự approve; người có quyền merge sau review theo quy trình nhóm.

Remote có `main` và `develop`; fetch và kiểm tra độ lệch trước khi tách nhánh. Trạng thái protection cần xác minh trên GitHub khi có nhiệm vụ cấu hình. Đọc phần chuyển đổi/admin trong [GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md) trước khi chạy lệnh; tài liệu/CODEOWNERS local chưa tự áp dụng settings GitHub. Không tự commit/push hoặc sửa quyền khi chưa được giao hành động đó.

## Bắt đầu nhanh

Sau khi admin tạo `origin/develop`, working tree phải sạch:

```powershell
git status --short --branch
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/data-02-label-mapping
```

Lần đầu chưa có local develop, thay `git switch develop` bằng `git switch --track origin/develop`. Stage đúng đường dẫn/hunk của task, đọc cả staged/unstaged diff; không dùng `git add .` nếu có thay đổi khác trong workspace. Hướng dẫn push, cập nhật branch, conflict, hotfix và release nằm trong [Gitflow](docs/GIT_WORKFLOW.md).

Nhận task và cập nhật Project theo **Ready → In progress → In review → Done** trong [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md). Không đổi owner/priority/deadline hoặc đóng task chưa được nghiệm thu.

## Quy ước Python và kiểm thử

Tên `snake_case` cho module/hàm, `PascalCase` cho class; docstring mô tả input/output, type hints cho public API. Hàm nhỏ, module một trách nhiệm; tránh dependency chéo giữa model. Ưu tiên trả object mới thay vì sửa cấu hình dùng chung tại chỗ. Đường dẫn/seed/device/hyperparameter lấy từ configuration; validate tại ranh giới dữ liệu và config. Không thêm tính năng ngoài phạm vi hoặc abstraction chưa có nhu cầu.

Triển khai chức năng theo RED → GREEN → refactor; test phải phát hiện lỗi thực tế. Mục tiêu coverage ít nhất 80% cho logic đã triển khai, gồm unit/integration và luồng E2E quan trọng khi tồn tại. Skeleton không được xem là hoàn thành chức năng; test nghiệp vụ chưa có phải skip với lý do cụ thể, không viết assert giả luôn pass. Không tuyên bố 80% khi chưa đo. Chạy từ root:

```powershell
python -m pytest
python -m ruff check .
python scripts/check_scaffold.py
git diff --check
# Format check theo file của PR, ví dụ DATA-01:
python -m ruff format --check src/data/etl_parser.py src/data/acquisition.py scripts/prepare_dataset.py
```

Chỉ chạy lệnh khi công cụ có sẵn trong môi trường dự án; ghi rõ kiểm tra bị thiếu. Không cài package toàn cục. Trước commit kiểm tra syntax/config/notebook, secret, file lớn và `git diff --check`; chỉ audit dependencies khi môi trường phù hợp đã được thiết lập, không tuyên bố audit đã chạy nếu chưa có công cụ.

CI hiện chạy CPU/fixture checks và coverage data bằng `python -m pytest --cov=src.data --cov-report=term-missing --cov-fail-under=80`. Với module mới, bổ sung test và mở rộng phạm vi coverage phù hợp; không coi mức data coverage là coverage toàn bộ training/model. Ruff format nên chạy theo các file thay đổi để tránh trộn reformat ngoài task vào PR.

## Sở hữu module dùng chung

TV01 `nguyenthuylinh05`: ResNet-18/integration/inference/ENV-02. TV02 `Mintori09`: VGG-16/training. TV03 `TruyenThanhhhh`: DenseNet-121/evaluation/ENV-01. TV04 `rishimataro`: MobileNetV3/data. Task ALL giữ đủ bốn thành viên. Chi tiết và reviewer dự phòng trong [TEAM_WORKFLOW.md](docs/TEAM_WORKFLOW.md).

Không tự ý sửa module thành viên khác. Shared API cần mô tả thay đổi và review các bên bị ảnh hưởng; CODEOWNERS chỉ giúp tìm owner, không cấp quyền hoặc thay thế review khác author. Cập nhật docs và test cùng PR; không tạo split/mapping riêng trong notebook.

## Thực nghiệm và bàn giao

Tên run: `<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>`; ví dụ tên minh họa `resnet18_etl-v1_baseline_s42_20261212-0900`, không phải run đã thực hiện. Không dùng `pending-etl-subset` cho kết quả chính thức. Ghi timezone của timestamp. Đặt cấu hình nhỏ trong `experiments/configs/`, output tại `artifacts/` hoặc Drive; không đưa ảnh hạn chế phân phối vào metadata.

Bàn giao run gồm config resolved, commit SHA, dependency/device info, dataset/mapping/split hash, seed, lịch sử train/validation, checkpoint best/last, tiêu chí chọn best, metrics/figures và đường dẫn lưu được cấp quyền đúng. Test set chỉ mở theo protocol đã chốt; không dùng để chọn mô hình, epoch hoặc preprocessing. Không commit weights hoặc checkpoint.

Lặp run cùng phút thêm suffix `-r02`, `-r03`, không ghi đè artifact cũ. Colab dùng checkout/commit rõ ràng; không pull hoặc đổi branch khi run đang chạy. Module setup hiện có pull main nên không gọi trên feature checkout có sửa đổi; theo [COLAB_GUIDE.md](docs/COLAB_GUIDE.md).

## Definition of Done

- Deliverable thực hiện đúng Acceptance Criteria trong backlog, không còn placeholder cho phần tuyên bố hoàn thành.
- Test liên quan đạt, kết quả coverage thực tế được ghi khi áp dụng; pipeline tích hợp được kiểm tra với dữ liệu fixture hợp lệ.
- Data/model contract nhất quán; không leakage, pretrained weights hoặc fake metrics.
- Không secrets, dataset hạn chế phân phối, file lớn hay notebook output nhạy cảm trong diff.
- Tài liệu, config, ownership và hướng dẫn tái lập được cập nhật; reviewer đã chấp thuận.
- Đã merge đúng branch và smoke tích hợp phù hợp; issue/Project chỉ Done sau khi AC được xác minh, không tự đóng do đã có PR một phần.
