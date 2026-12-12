# Repository Initialization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Khởi tạo repository học thuật cho bốn mô hình Hiragana, không triển khai pipeline.

**Architecture:** Giữ cấu trúc `src` được yêu cầu; data, training, evaluation và inference dùng chung. Model độc lập qua `build_model(num_classes=46)`; mọi implementation hiện chỉ là skeleton.

**Tech Stack:** Python, PyTorch/Torchvision, YAML, Jupyter, GitHub Actions.

**Spec:** [PROJECT_SPECIFICATION.md](../../PROJECT_SPECIFICATION.md).

## Global Constraints

- 46 lớp, RGB 64×64 cấu hình được, BCHW, label torch.long 0–45, seed 42.
- Không pretrained, tải dataset, training, cài dependency, commit hay push.
- Giữ `.gitignore` hiện có và bổ sung; CI hiện là file rỗng chưa tracked.
- Chưa có Python local; chỉ báo cáo kiểm tra thực sự chạy được.

## Review Focus

- ETL subset chưa chốt: không tạo mapping hoặc manifest giả.
- Placeholder không được trả kết quả thành công giả; model/script thực thi báo chưa triển khai.
- Git ignore giữ metadata và .gitkeep nhưng loại dataset/weights/secrets.
- Notebook JSON hợp lệ, không output hoặc execution count giả.
- README và config phải phân biệt hợp đồng đã chốt với split/normalization đề xuất.

## Tasks

- [x] Tạo cấu hình và module skeleton theo cây yêu cầu; kiểm tra danh sách đường dẫn và model contract.
- [x] Tạo notebook markdown có mục tiêu, heading và TODO; parse JSON và kiểm tra output rỗng.
- [x] Tạo tài liệu, backlog 11 epic, hướng dẫn Colab/team; kiểm tra liên kết nội bộ.
- [x] Bổ sung ignore, dependency, CI và template; kiểm tra Git ignore và YAML bằng công cụ sẵn có.
- [x] Review độc lập, sửa vấn đề; tạo HANDOFF với kết quả và giới hạn kiểm tra.

Python syntax/TOML/pytest/Ruff/coverage chưa chạy vì không có Python; xem HANDOFF thay vì suy luận kết quả từ kiểm tra Node.

Các bước commit trong workflow chung được bỏ qua theo yêu cầu người dùng. Người dùng đã yêu cầu thực hiện ngay trong workspace; không cần một vòng duyệt kế hoạch riêng.
