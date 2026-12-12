# DATA-01 Local PNG Acquisition Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Nhập và kiểm chứng bộ PNG ETL7 đã có trong `data/raw` cho DATA-01 (#1), giữ nguồn bất biến và mã nhãn thư mục.

**Architecture:** Reader PNG và metadata trong `src/data/etl_parser.py`; acquisition/export trong `src/data/acquisition.py`; CLI mỏng trong `scripts/prepare_dataset.py`. Không sửa environment setup, model, label mapping, split hoặc training.

**Tech Stack:** Python >=3.11, Pillow, CSV/JSON/SHA256 thư viện chuẩn, pytest và Ruff.

**Spec:** [DATASET_SPECIFICATION.md](../../DATASET_SPECIFICATION.md); GitHub issue #1; người dùng xác nhận nguồn local/Drive và tên thư mục là mã nhãn Hiragana.

## Global Constraints

- Raw thực tế: 16.800 PNG, 48 thư mục mã, 64×63 grayscale; không có binary ETL trong nguồn được cung cấp.
- Giữ mọi mã nguồn, không lọc 48→46 ở DATA-01. Contract model vẫn là 46 lớp đến khi có quyết định nhóm.
- Không suy diễn writer ID hoặc original binary record từ tên PNG đánh số.
- Không tải dữ liệu thêm, không chạy bootstrap có side effects, không thay Python hệ thống.
- Giữ nguyên 68 tài liệu staged và các thay đổi người dùng; không commit/push.

## Review Focus

- PNG hỏng, sai mode/kích thước, tên nhãn sai cấu trúc: phải có lỗi kèm relative path, không âm thầm bỏ qua.
- Symlink/path escape và output trùng source: từ chối, không đọc ngoài raw hoặc ghi đè nguồn.
- Rerun: manifest/IDs/checksum ổn định; không ghi đè output hiện có.
- Thiếu writer/source conversion/license metadata: để null/pending, không fabricate.
- Đếm seen=decoded+errors và checksum nguồn trước/sau; báo lỗi CLI khác 0 khi có record lỗi.

## Task 1: PNG reader và contract tests

- [x] Viết test ảnh tự sinh bất đối xứng: mã thư mục được giữ nguyên, pixels 64×63 không đổi, ID/SHA ổn định.
- [x] Viết test corrupt PNG, RGB/sai kích thước, symlink, source code sai, input thiếu.
- [x] Chạy RED: `python -m pytest tests/test_etl_parser.py -q`; phải fail vì reader chưa có.
- [x] Triển khai reader PNG duy nhất cho định dạng nguồn thực tế; không đoán parser binary.
- [x] Chạy GREEN cho toàn bộ reader tests.

## Task 2: Acquisition và CLI

- [x] Viết integration/E2E bằng fixture nhỏ: CLI xuất PNG/CSV/provenance/errors/preview; raw không đổi, cùng input cho cùng manifest và checksum.
- [x] Viết test output tồn tại, output lồng raw, input rỗng và record hỏng: lỗi có ngữ cảnh và return code phù hợp.
- [x] Chạy RED trước implementation: `python -m pytest tests/test_prepare_dataset.py -q`.
- [x] Triển khai CLI explicit local source; source URL/version/usage note đi vào provenance, không có network hoặc labels 0–45 ở giai đoạn này.
- [x] Chạy GREEN, coverage trên module đã triển khai ≥80%, toàn bộ suite và Ruff.

## Task 3: Real-data verification và bàn giao

- [x] Chạy trên raw thật, inspect preview, đối chiếu 48 mã/16.800 record và checksum; artifacts không Git.
- [x] Cập nhật dataset docs và acquisition guide, ghi giới hạn nguồn là PNG đã chuyển đổi, writer metadata không có.
- [x] Review độc lập, xử lý lỗi quan trọng, cập nhật HANDOFF với lệnh/kết quả thực và việc DATA-02 tiếp theo.

Không đóng DATA-01 như đã nghiệm thu toàn bộ nếu provenance/chuyển đổi hoặc quyền sử dụng nguồn gốc còn thiếu. Không commit/push dù workflow skill chung có bước commit: yêu cầu Git trong phiên này chỉ là pull main và thực hiện task.
