# Hướng dẫn đóng góp

Đọc [đặc tả](docs/PROJECT_SPECIFICATION.md), [kiến trúc](docs/ARCHITECTURE.md), [dataset contract](docs/DATASET_SPECIFICATION.md), [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) và [AGENTS.md](AGENTS.md) trước khi triển khai.

## Git và Pull Request

`main` dành cho mốc ổn định; `develop` dành cho tích hợp. Nhóm cần xác nhận quy ước này; chỉ `main` hiện đã được kiểm tra trong phiên khởi tạo. Các branch dự kiến:

```text
feature/dataset-pipeline
feature/training-engine
feature/evaluation-engine
feature/resnet18
feature/vgg16
feature/densenet121
feature/mobilenetv3
feature/inference-demo
```

Không tự tạo/push toàn bộ branch. Khi bắt đầu task, đồng bộ branch gốc đã thống nhất rồi tạo feature branch có phạm vi rõ. Commit theo `<type>: <description>` với `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`.

PR vào `develop` sau khi nhóm thiết lập branch đó. Ghi vấn đề, thay đổi, contract bị ảnh hưởng, cách kiểm tra và kết quả thực tế; liên kết issue/backlog. Cần ít nhất một reviewer, chủ module tham gia khi sửa shared contract. Không tự merge; xử lý nhận xét, kiểm tra diff và CI trước khi tích hợp. Không commit/push tự động khi chưa được giao việc đó.

## Quy ước Python và kiểm thử

Tên `snake_case` cho module/hàm, `PascalCase` cho class; docstring mô tả input/output, type hints cho public API. Hàm nhỏ, module một trách nhiệm; tránh dependency chéo giữa model. Ưu tiên trả object mới thay vì sửa cấu hình dùng chung tại chỗ. Đường dẫn/seed/device/hyperparameter lấy từ configuration; validate tại ranh giới dữ liệu và config. Không thêm tính năng ngoài phạm vi hoặc abstraction chưa có nhu cầu.

Triển khai chức năng theo RED → GREEN → refactor; test phải phát hiện lỗi thực tế. Mục tiêu coverage ít nhất 80% cho logic đã triển khai, gồm unit/integration và luồng E2E quan trọng khi tồn tại. Skeleton không được xem là hoàn thành chức năng; test nghiệp vụ chưa có phải skip với lý do cụ thể, không viết assert giả luôn pass. Không tuyên bố 80% khi chưa đo. Chạy từ root:

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

Chỉ chạy lệnh khi công cụ có sẵn trong môi trường dự án; ghi rõ kiểm tra bị thiếu. Không cài package toàn cục. Trước commit kiểm tra syntax/config/notebook, secret, file lớn và `git diff --check`; chỉ audit dependencies khi môi trường phù hợp đã được thiết lập, không tuyên bố audit đã chạy nếu chưa có công cụ.

## Sở hữu module dùng chung

TV01–TV04 sở hữu thư mục model, config, notebook và research của mình. Không tự ý sửa module thành viên khác. Shared data/training/evaluation/inference/config cần owner được nhóm xác nhận, issue mô tả thay đổi giao diện và review bởi các bên bị ảnh hưởng. Cập nhật docs và test cùng PR; không tạo dataset split hay label mapping riêng trong notebook.

## Thực nghiệm và bàn giao

Tên run: `<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>`; ví dụ tên minh họa `resnet18_etl-v1_baseline_s42_20261212-0900`, không phải run đã thực hiện. Không dùng `pending-etl-subset` cho kết quả chính thức. Ghi timezone của timestamp. Đặt cấu hình nhỏ trong `experiments/configs/`, output tại `artifacts/` hoặc Drive; không đưa ảnh hạn chế phân phối vào metadata.

Bàn giao run gồm config resolved, commit SHA, dependency/device info, dataset/mapping/split hash, seed, lịch sử train/validation, checkpoint best/last, tiêu chí chọn best, metrics/figures và đường dẫn lưu được cấp quyền đúng. Test set chỉ mở theo protocol đã chốt; không dùng để chọn mô hình, epoch hoặc preprocessing. Không commit weights hoặc checkpoint.

## Definition of Done

- Deliverable thực hiện đúng Acceptance Criteria trong backlog, không còn placeholder cho phần tuyên bố hoàn thành.
- Test liên quan đạt, kết quả coverage thực tế được ghi khi áp dụng; pipeline tích hợp được kiểm tra với dữ liệu fixture hợp lệ.
- Data/model contract nhất quán; không leakage, pretrained weights hoặc fake metrics.
- Không secrets, dataset hạn chế phân phối, file lớn hay notebook output nhạy cảm trong diff.
- Tài liệu, config, ownership và hướng dẫn tái lập được cập nhật; reviewer đã chấp thuận.
