# Báo cáo DATA-06 — Train-Only Data Augmentation

Ngày: 12/12/2026, Asia/Saigon (UTC+7). Task [DATA-06 #6](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/6), owner `@rishimataro`.

## 1. Phạm vi và thiết kế bảo toàn nhãn

- **Nhánh phát triển:** `feature/data-06-augmentation`, tách từ `develop` (`08b3159`).
- **Module triển khai:** `src/data/augmentation.py` (`AugmentationConfig`, `validate_augmentation_config`, `augmentation_config_from_dict`, `apply_augmentation`, `derive_sample_seed`, `make_worker_seed_fn`, `render_augmentation_grid`).
- **Cấu hình (`configs/dataset.yaml`):**
  - `scope: train_only`, `enabled: false` (mặc định tắt cho baseline EXP-01; chỉ bật trên `train` khi chạy thực nghiệm augmentation).
  - `rotation_degrees: 5` (`±5°`), `translate_fraction: [0.05, 0.05]` (`±5%`), `scale_range: [0.95, 1.05]` (zoom nhẹ).
  - `horizontal_flip: false`, `vertical_flip: false` — từ chối cấu hình bật lật ngang/dọc bằng `ValueError`.
- **An toàn ranh giới & nền:** dùng một phép biến đổi affine đơn pha (`Image.Transform.AFFINE`, `BILINEAR`) và điền biên bằng median khung viền ngoài thực tế của ảnh để không tạo viền đen nhân tạo. Mọi lời gọi trên `validation`, `val`, `test`, `inference` hoặc khi `enabled=False` luôn trả về bản sao nguyên vẹn deterministic.

## 2. Kiểm thử và kiểm chứng trực quan

- **TDD RED → GREEN:** Viết `tests/test_augmentation.py` trước khi viết code (`11 failed` ở RED), đạt GREEN với **`11 passed`**, coverage riêng `src/data/augmentation.py` = **`87.78%`**.
- **Kiểm chứng trực quan trên ảnh sạch ETL7:** Sinh lưới đối chiếu `artifacts/figures/data06/augmentation_grid.png` (ngoài Git) gồm 6 lớp nhiều nét (`あ 0xb1`, `ぬ 0xc7`, `め 0xd2`, `ほ 0xce`, `を 0xa6`, `ん 0xdd`) × 4 biến thể ngẫu nhiên cố định seed — toàn bộ nét chữ bảo toàn, không cắt mất nét biên và không biến dạng sang ký tự khác.
- **Quy tắc worker/seed cho `DATA-07`:** `make_worker_seed_fn(base_seed)` và `derive_sample_seed(base_seed, epoch, sample_index)` cung cấp cơ chế seed tái lập cho `DataLoader` nhiều worker.
