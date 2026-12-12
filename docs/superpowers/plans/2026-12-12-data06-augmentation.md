# DATA-06 Train-Only Data Augmentation Implementation Plan

**Goal:** Triển khai augmentation bảo toàn nhãn (rotation `±5°`, translation `±5%`, zoom nhẹ `0.95–1.05`) chỉ áp dụng cho tập `train` khi cấu hình bật tại `src/data/augmentation.py` cho [DATA-06 #6](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/6) (owner `@rishimataro`).

**Architecture:** Một phép biến đổi affine đơn pha (single-pass inverse affine transform qua Pillow) giữ nguyên nền và cực tính (lấy median khung viền ngoài để điền biên, không tạo khung đen giả), chỉ dùng thư viện chuẩn + Pillow nên chạy đồng nhất trên CI nhẹ và Colab. Cấm cứng `horizontal_flip` và `vertical_flip`; mọi split `validation`, `test`, `inference` hoặc chế độ `enabled=False` (baseline `EXP-01`) luôn trả về bản sao bất biến deterministic.

## Checklist TDD (RED → GREEN)

- [x] Viết `tests/test_augmentation.py` kiểm tra chế độ on/off, deterministic trên `validation`/`val`/`test`/`inference`, affine nhẹ bảo toàn nền/nét trên `train`, cấm `horizontal_flip`/`vertical_flip`, đọc YAML không mutate dict gốc, `derive_sample_seed`/`make_worker_seed_fn`, và `render_augmentation_grid`.
- [x] Chạy `pytest tests/test_augmentation.py -q` quan sát **RED** (`11 failed`).
- [x] Triển khai `src/data/augmentation.py`, cập nhật `configs/dataset.yaml` (`scale_range: [0.95, 1.05]`), kiểm chứng thực tế trên 6 lớp nhiều nét (`あ`, `ぬ`, `め`, `ほ`, `を`, `ん`) và cập nhật docs/`HANDOFF.md`.
