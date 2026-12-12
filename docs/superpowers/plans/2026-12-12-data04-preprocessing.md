# DATA-04 Shared Image Preprocessing Pipeline Plan

**Goal:** Triển khai module tiền xử lý ảnh xác định, dùng chung cho dataset (`DATA-07`) và inference (`INT-02`) tại `src/data/preprocessing.py` cho [DATA-04 #4](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/4) (owner `@rishimataro`).

**Architecture:** Chuẩn hóa ảnh bất kỳ (`L`, `RGB`, `RGBA`, `1`, `P`) qua một đường dẫn xác định duy nhất:
1. Validate kích thước/định dạng đầu vào (từ chối ảnh hỏng, rỗng, tương phản quá thấp hoặc kích thước bất thường).
2. Chuyển grayscale (`L`) và căn chỉnh polarity về `bright_foreground` (nền tối, nét sáng) dựa trên median khung viền ngoài.
3. Tìm bounding box nét chữ bằng ngưỡng Otsu có chặn cận dưới theo nền, crop giữ nguyên tỷ lệ khung hình trong hình vuông đệm `margin_ratio` dùng màu nền thực, rồi resize/pad về `image_size` cấu hình (mặc định `64×64`).
4. Nhân thành 3 kênh RGB giống hệt nhau `(3, H, W)` và chuẩn hóa `(x / 255.0 - mean[c]) / std[c]` (mặc định `mean=std=[0.5, 0.5, 0.5]`, hỗ trợ tính stats chỉ trên tập train qua `fit_train_channel_stats`).

Không áp dụng augmentation ngẫu nhiên trong preprocessing; không thay đổi `data/raw/` hoặc `data/processed/`. Toàn bộ lõi xử lý chỉ dùng Pillow + thư viện chuẩn (chạy đầy đủ trên CI không cần Torch) kèm cầu nối `preprocess_to_tensor(...)` xuất `torch.Tensor` `(3, H, W)` `torch.float32` khi PyTorch có sẵn.

## Checklist TDD (RED → GREEN)

- [x] Thay thế placeholder skip trong `tests/test_preprocessing.py` bằng test thật cho:
  - Output mặc định `(3, 64, 64)` hữu hạn, 3 kênh giống nhau từ grayscale, cấu hình kích thước tùy biến và determinism giữa hai lần gọi.
  - Chuẩn hóa polarity đảo nền (nét đen trên nền trắng → nét sáng trên nền tối giống ETL7).
  - Ảnh màu RGB/RGBA, ảnh nhỏ (`24×24`), ảnh lệch góc có giữ đúng tỷ lệ (không kéo méo nét).
  - Từ chối ảnh trắng/hằng, tương phản thấp, file hỏng CRC/non-image và kích thước bất thường (`< 8px` hoặc `> 4096px`).
  - Tính `fit_train_channel_stats` trên fixture train và sinh ảnh so sánh `before/after`.
- [x] Chạy `pytest tests/test_preprocessing.py -q` quan sát **RED** (`11 failed`).
- [x] Triển khai `src/data/preprocessing.py`, kiểm chứng thực tế trên 46 lớp thật + các trường hợp tổng hợp (nhỏ, lệch, màu, nền đảo), cập nhật `docs/DATA04_PREPROCESSING_REPORT.md` và `HANDOFF.md`.
