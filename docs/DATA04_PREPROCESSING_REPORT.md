# Báo cáo DATA-04 — Shared Image Preprocessing Pipeline

Ngày: 12/12/2026, Asia/Saigon (UTC+7). Task [DATA-04 #4](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/4), owner `@rishimataro`.

## 1. Phạm vi và thiết kế dùng chung

- **Nhánh phát triển:** `feature/data-04-preprocessing`, tách trực tiếp từ `develop` (`0895ce0`, đã chứa `DATA-01` và `DATA-02`).
- **Module triển khai:** `src/data/preprocessing.py` dùng chung cho `Dataset`/`DataLoader` (`DATA-07`) và `Predictor` (`INT-02`), đảm bảo cùng input + cùng `PreprocessingConfig` cho kết quả hoàn toàn xác định giữa train/val/test/inference.
- **Không phụ thuộc cứng PyTorch ở lõi ảnh:** toàn bộ kiểm tra đầu vào, chuẩn hóa polarity, tìm bounding box và resize bảo toàn tỷ lệ chạy bằng Pillow + thư viện chuẩn (phù hợp CI nhẹ); `preprocess_to_tensor(...)` chuyển thẳng sang `torch.Tensor` `(3, 64, 64)` `torch.float32` khi môi trường có PyTorch.

## 2. Quy tắc chuẩn hóa đã khóa cho toàn bộ pipeline

1. **Kiểm tra đầu vào (`load_image_for_preprocessing`):**
   - Hỗ trợ `"L"`, `"RGB"`, `"RGBA"` / `"LA"` (alpha composite lên nền trắng trước khi chuyển grayscale), `"1"`, `"P"`.
   - Từ chối file không tồn tại, ảnh hỏng/non-image, deception-bomb và kích thước bất thường ngoài `[8, 4096]` pixel.
2. **Chuẩn hóa polarity (`normalize_polarity`):**
   - Từ chối ảnh trắng/đen/hằng (`dynamic_range == 0`) hoặc tương phản quá thấp (`dynamic_range < 16`).
   - So sánh median khung viền ngoài 1-pixel với điểm giữa `(min + max) / 2`: tự động đảo màu khi ảnh đầu vào là chữ tối trên nền sáng (`bright_foreground` là chuẩn mục tiêu khớp ETL7).
3. **Crop theo nét, padding vuông và resize giữ tỷ lệ (`crop_and_pad_square_resize`):**
   - Tìm bounding box nét chữ bằng ngưỡng Otsu có cận dưới tách khỏi nền (`compute_foreground_bbox`).
   - Đệm `margin_ratio = 0.12` trên hình vuông cạnh `max(w, h) + 2*margin` (lấp bằng màu nền viền ngoài của ảnh đã căn polarity để tránh tạo khung tương phản sai khi nét chạm biên crop), sau đó resize `bilinear` về `(64, 64)` cấu hình — tuyệt đối không kéo méo tỷ lệ ký tự mảnh/hẹp (`い`, `し`) hay ký tự ngang (`へ`).
4. **Kênh & chuẩn hóa tensor (`preprocess_to_chw`, `preprocess_to_tensor`):**
   - Nhân thành 3 kênh RGB giống nhau `(3, 64, 64)`, quy đổi `[0, 1]` và chuẩn hóa `(x / 255.0 - mean[c]) / std[c]` với mặc định `mean = std = (0.5, 0.5, 0.5)` theo `configs/dataset.yaml`.
   - Tuyệt đối **không** áp dụng augmentation ngẫu nhiên trong preprocessing; hỗ trợ `fit_train_channel_stats(...)` chỉ nhận danh sách ảnh tập `train` sau `DATA-05`.

## 3. Kiểm chứng và bằng chứng thực tế

- **TDD RED → GREEN:** Viết `tests/test_preprocessing.py` trước khi triển khai, xác nhận `11 failed` (`AttributeError` ở RED), sau đó đạt GREEN.
- **Kết quả kiểm thử:** `tests/test_preprocessing.py` đạt **`12 passed, 0 warnings`**, coverage riêng `src/data/preprocessing.py` = **`92.49%`**; toàn bộ suite đạt **`60 passed, 5 skipped`**, coverage `src.data` = **`94.34%`** (`--cov-fail-under=80`).
- **Kiểm chứng trên dữ liệu thật & các ca biên:**
  - Chạy `preprocess_to_chw` trên đại diện cả `46` lớp sạch từ `data/processed/etl7_hiragana46_clean_v1/`: `100%` ra đúng shape `(3, 64, 64)`, hữu hạn trong `[-1.0, 0.8824]`, 3 kênh đồng nhất.
  - Sinh và kiểm tra trực quan `artifacts/figures/data04/before_after_examples.png` (ngoài Git) gồm: ảnh nhỏ `24×24`, ảnh lệch góc `160×120`, ảnh màu RGB nền sáng đảo ngược `180×140` và các mẫu thật ETL7 (`こ 0xba`, `い 0xb2`, `ぬ 0xc7`, `を 0xa6`).
