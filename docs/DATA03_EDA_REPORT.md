# Báo cáo DATA-03 — Exploratory Data Analysis (EDA) trên tập 46 Hiragana cơ bản

Ngày: 12/12/2026, Asia/Saigon (UTC+7). Task [DATA-03 #3](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/3), owner `@rishimataro`.

## 1. Phạm vi, nguồn đầu vào và khả năng tái lập

- **Nhánh phát triển:** `feature/data-03-eda`, đặt trực tiếp trên `origin/develop` mới nhất (`0895ce0cd24de85f8b31c5d9bde562ecf4d9b136`, sau khi PR [#67](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/67) của `DATA-02` được merge vào `develop` và PR [#68](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/68) đồng bộ `develop` sang `main` tại `63112f1`).
- **Nguồn đọc duy nhất:** `data/processed/etl7_hiragana46_clean_v1/clean_manifest.csv` (`clean_manifest_sha256 = 647eb4c7eb7612e63291f60be3b95ea4fcd7fc0ca5b14b14f0bad4e1cc0cfe2e`), `data/manifests/label_mapping.json` (`label_mapping_sha256 = 9ea20b1e3ab46f81ebb225bdb1556fa69f8b83c329a60a877c13a2f1c3494986`) và `cleaning_report.json` đi kèm. Không quét lại `data/raw/`, không chạy lại acquisition và không sửa bất kỳ dữ liệu nào.
- **Seed cố định:** `seed = 42` đọc trực tiếp từ `configs/base.yaml`.
- **Module & Notebook:** Logic tính toán/vẽ biểu đồ đặt trong `src/data/eda.py` (chỉ dùng thư viện chuẩn + Pillow nên chạy đồng nhất trên CI nhẹ lẫn Colab); `notebooks/01_dataset_eda.ipynb` gọi trực tiếp `run_clean_dataset_eda(...)`, tự tìm repository root mà không chứa đường dẫn cá nhân hay số liệu nhập tay.

## 2. Kết quả kiểm kê & phân bố 46 lớp

| Chỉ số EDA | Giá trị đo thực tế |
|---|---|
| Số dòng `clean_manifest.csv` (`manifest_row_count`) | **`16.100`** |
| Tổng số mẫu vẽ trên biểu đồ cột (`bar_chart_total_count`) | **`16.100`** (khớp 100% số dòng manifest sạch) |
| Số lớp mục tiêu / số lớp có dữ liệu | **`46` / `46`** (`00: あ (0xb1)` … `44: を (0xa6)`, `45: ん (0xdd)`) |
| Số mẫu mỗi lớp (`min` / `max` / `max - min`) | **`350` / `350` / `0`** |
| `imbalance_ratio` (`max / min`) | **`1.0000`** (`is_exact_balanced = true`) |
| Kích thước & mode ảnh | `100%` là **`64×63`**, grayscale **`L`** (`{'64x63': 16100}`, `{'L': 16100}`) |
| Thống kê đã loại từ `DATA-02` (`cleaning_report.json`) | `seen=16.800` → loại `700` ngoài phạm vi (`0xde`: 350, `0xdf`: 350); `corrupt=0`, `blank=0`, `low_contrast=0`, `pixel_duplicates=0`, `conflicts=0` |
| Độ phủ `writer_id` (`writer_coverage`) | **`0 / 16.100`** (`writer_metadata_available = false`, `unique_writers = 0`) |

## 3. Chất lượng nét, Polarity và Độ lệch trọng tâm

- **Polarity thực tế (`inferred_polarity`):** `bright_foreground_on_dark_background` — nền tối bốn góc trung bình **`54.512 / 255`** (`~0.214`), cường độ cực đại nét bút trung bình **`239.981 / 255`** (`~0.941`), cực tiểu trung bình **`0.046 / 255`**.
- **Mức lượng tử hóa xám:** Đúng **`16` mức rời rạc** `{0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240}` (bảo toàn lossless từ 4-bit M-Type gốc của ETL-7).
- **Thống kê cường độ mô tả toàn tập (chỉ dùng cho EDA):**
  - Thang `[0, 255]`: `mean = 52.2010`, `std = 44.2093`.
  - Thang `[0, 1]`: `mean = 0.2047`, `std = 0.1734`.
  - **Cảnh báo chống rò rỉ dữ liệu (Anti-leakage):** Các con số trên tính trên toàn bộ `16.100` ảnh sạch để mô tả phân phối; khi chuẩn hóa trong huấn luyện (`DATA-04` / `TRAIN`), nếu dùng thống kê thực nghiệm thay cho `[0.5, 0.5, 0.5]` thì **bắt buộc chỉ tính trên tập `train` sau bước `DATA-05`**, tuyệt đối không tính trên `validation`/`test`.
- **Tỷ lệ diện tích nét sáng (`fg_pixel_ratio_mean`):** Trung bình toàn tập **`7.16%`** diện tích ảnh; lớp nét mảnh/thưa nhất là **`#09 こ (ko, 0xba)` = `3.28%`** (tiếp theo `#01 い` = `3.30%`), lớp nét dày/phức tạp nhất là **`#22 ぬ (nu, 0xc7)` = `11.25%`** (tiếp theo `#00 あ` = `10.82%`).
- **Độ lệch trọng tâm nét (`offset_dx`, `offset_dy` so với tâm hình học `(31.5, 31.0)`):**
  - Biên độ lệch trung bình theo lớp: `|dx| <= 8.869 px` (lệch trái rõ ở `#21 に` `dx = -8.87`, `#01 い` `dx = -7.39`), `|dy| <= 11.081 px` (nhiều ký tự đặt thấp nhẹ về nửa dưới khung như `#09 こ` `dy = +11.08`, `#11 し` `dy = +11.00`, `#27 ふ` `dy = +10.10`, `#45 ん` `dy = +9.92`). Các biên chữ vẫn nằm gọn bên trong khung `64×63`.

## 4. Top 10 cặp lớp tương đồng / dễ nhầm nhất (Mean-Glyph Foreground Cosine Similarity)

| Hạng | Lớp A | Lớp B | Cosine Similarity (trừ nền) | Nhóm dễ nhầm ngữ nghĩa |
|---:|---|---|---:|---|
| 1 | `#25 は` (`ha`, `0xca`) | `#29 ほ` (`ho`, `0xce`) | **`0.9524`** | `ke_vs_ha_vs_ho` |
| 2 | `#22 ぬ` (`nu`, `0xc7`) | `#23 ね` (`ne`, `0xc8`) | **`0.9423`** | Cùng cấu trúc nét dọc + vòng xoắn phải |
| 3 | `#30 ま` (`ma`, `0xcf`) | `#37 よ` (`yo`, `0xd6`) | **`0.9074`** | Cùng trục dọc + nút thắt đáy |
| 4 | `#23 ね` (`ne`, `0xc8`) | `#43 わ` (`wa`, `0xdc`) | **`0.9055`** | `ne_vs_re_vs_wa` |
| 5 | `#41 れ` (`re`, `0xda`) | `#43 わ` (`wa`, `0xdc`) | **`0.9005`** | `ne_vs_re_vs_wa` |
| 6 | `#00 あ` (`a`, `0xb1`) | `#04 お` (`o`, `0xb5`) | **`0.8979`** | `a_vs_o` |
| 7 | `#22 ぬ` (`nu`, `0xc7`) | `#24 の` (`no`, `0xc9`) | **`0.8925`** | Cùng khung nét cong khép vòng |
| 8 | `#22 ぬ` (`nu`, `0xc7`) | `#33 め` (`me`, `0xd2`) | **`0.8864`** | `nu_vs_me` |
| 9 | `#06 き` (`ki`, `0xb7`) | `#10 さ` (`sa`, `0xbb`) | **`0.8723`** | `ki_vs_sa` |
| 10 | `#23 ね` (`ne`, `0xc8`) | `#41 れ` (`re`, `0xda`) | **`0.8672`** | `ne_vs_re_vs_wa` |

## 5. Hệ quả kỹ thuật cho `DATA-04..06` và `EVAL` (không dùng Test set để chọn phương pháp)

1. **`DATA-04` (Preprocessing):**
   - Khóa `polarity = bright_foreground_on_dark_background` (giữ nguyên cực tính gốc của ETL7 cho train/val/test; lưu ý ở `INT-02` inference nếu người dùng đưa ảnh nền trắng chữ đen từ giấy chụp/canvas thì cần bước chuẩn hóa cực tính tương ứng).
   - Chuyển `64×63` → `64×64` (resize bilinear/bicubic hoặc pad đối xứng 1 hàng đáy/đỉnh theo quyết định `DATA-04` thống nhất cho cả 4 model), nhân 3 kênh RGB `(3, 64, 64)` float32.
2. **`DATA-05` (Train / Validation / Test Split):**
   - Vì `writer_id` rỗng 100% trong nguồn PNG được cung cấp, không thể chia writer-group thật nếu không có binary ETL7 gốc. Nhóm cần xác nhận phương án **stratified split `70/15/15` với `seed=42`** (`245` train / `52` hoặc `53` val / `53` hoặc `52` test mỗi lớp, không giao nhau về `sample_id` và `pixel_sha256`), ghi rõ giới hạn thiếu writer metadata trong protocol và **đóng băng `test.csv` ngay khi tạo**.
3. **`DATA-06` (Augmentation — chỉ tập Train):**
   - Độ lệch tâm cực đại `~9–11 px` cho thấy biên an toàn đủ cho phép dịch chuyển nhỏ (`translate <= 5%`, tương đương `~3 px`) và xoay nhỏ (`+/- 5°`).
   - **Cấm tuyệt đối `horizontal_flip` và `vertical_flip`** vì toàn bộ 46 chữ Hiragana bất đối xứng gương (lật làm hỏng chữ hoặc biến dạng gần ký tự khác như `く/へ`, `さ/ち`).
4. **`EVAL` (Metrics & Error Analysis):**
   - Do 46 lớp cân bằng tuyệt đối (`350/lớp`), `Accuracy` và `Macro-Recall` tương đương trên tập cân bằng; tuy nhiên cần báo đầy đủ **`Accuracy`, `Macro-Precision`, `Macro-Recall`, `Macro-F1`, `Per-class F1`** và **`Confusion Matrix 46×46`** để đánh giá khả năng phân biệt các cụm tương đồng cao (`は/ほ`, `ぬ/ね/め/の`, `ね/れ/わ`, `あ/お`, `き/さ`).

## 6. Artifacts và Kiểm thử

- Artifacts thực tế sinh ra (ngoài Git theo `.gitignore`):
  - `artifacts/metrics/data03/eda_summary.json`
  - `artifacts/metrics/data03/per_class_eda_stats.csv`
  - `artifacts/figures/data03/class_distribution_bar.png`
  - `artifacts/figures/data03/representative_samples_grid.png`
  - `artifacts/figures/data03/class_mean_glyphs_grid.png`
  - `artifacts/figures/data03/confusable_pairs_grid.png`
- Kiểm thử tự động: **`51 passed, 6 skipped`**, coverage `src.data` = **`94.37%`** (`src/data/eda.py` đạt `93%`), toàn bộ 5 code cells trong `notebooks/01_dataset_eda.ipynb` đã chạy thực tế thành công từ đầu đến cuối; outputs trong file `.ipynb` được giữ trống để vượt qua `scripts/check_scaffold.py` và không đẩy ảnh ETL lên GitHub.
