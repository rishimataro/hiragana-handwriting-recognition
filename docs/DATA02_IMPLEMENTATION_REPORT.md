# Báo cáo DATA-02 — Làm sạch dữ liệu & Ánh xạ nhãn 46 Hiragana cơ bản

Ngày: 12/12/2026, Asia/Saigon (UTC+7). Task [DATA-02 #2](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/2), owner `@rishimataro`.

## 1. Gitflow và phạm vi thực hiện

- PR [#66](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/66) (`DATA-01` + Gitflow) đã được merge vào `origin/main` thành commit `a4b3afe58bbe37e20005429427f46a86832e2396`.
- Theo xác nhận của người dùng, đã tạo nhánh tích hợp `develop` từ `origin/main` (`a4b3afe`), push `origin/develop`, đồng bộ local `main` và tạo nhánh task `feature/data-02-label-mapping` từ `develop`.
- Thực thi theo quy trình TDD **RED → GREEN**: viết test trước trong `tests/test_label_mapping.py` và `tests/test_cleaning.py`, xác nhận RED, sau đó triển khai `src/data/label_mapping.py`, `src/data/cleaning.py` và chế độ `--mode clean` trong `scripts/prepare_dataset.py`.

## 2. Xác minh Codebook 48 mã thư mục (`JIS X 0201`) và hợp đồng Mapping

Không sử dụng `chr(int(code, 16))` (Latin-1). Bảng mã 48 thư mục nguồn trong `data/raw/` được xác minh khớp từ **ba nguồn độc lập**:

1. **Đặc tả AIST ETL-7 M-Type (2052-byte logical record):** Byte thứ 4 là mã ký tự 1-byte theo chuẩn **`JIS X 0201` (8-bit half-width kana)**; vùng ảnh 64×63 4-bit grayscale. Toàn bộ `16.800` PNG trong `data/raw/` chứa đúng 16 mức cường độ `{0, 16, 32, ..., 240}` (`4-bit × 16`).
2. **Cấu trúc chỉ số record gốc ETL7L + ETL7S:** Dãy tên file `000000.png..009599.png` (`48 × 200` = `9.600`, ETL7L) và `009600.png..016799.png` (`48 × 150` = `7.200`, ETL7S) xếp đúng thứ tự Gojūon của ETL-7: `0xb1` (`あ`) → … → `0xdc` (`わ`) → `0xa6` (`を`: `008800..008999`, `016200..016349`) → `0xdd` (`ん`) → `0xde` (`゛`) → `0xdf` (`゜`). Các chỉ số này là số thứ tự record tuần tự, **không phải `writer_id`**.
3. **Kiểm tra trực quan đa mẫu:** Đối chiếu `48 × 5 = 240` mẫu đầu–giữa–cuối, các mẫu cực trị và bảng đối chiếu 11 nhóm ký tự dễ nhầm (`spotcheck_confusable.png`, 25 lớp × 3 mẫu = 75 mẫu), khớp 100% chữ viết tay thực tế.

### Quyết định chuẩn hóa Mapping

- **Một đường dẫn duy nhất:** `data/manifests/label_mapping.json` (khớp `configs/dataset.yaml` và [DATASET_SPECIFICATION.md](DATASET_SPECIFICATION.md); chuẩn hóa thay cho tên gợi ý `class_names.json` trong body Issue #2 để không tồn tại hai nguồn mapping song song).
- **Thứ tự nhãn `0–45`:** `class_order = "gojuon"` (`0: あ (0xb1)` … `43: わ (0xdc)`, `44: を (0xa6)`, `45: ん (0xdd)`).
- **Loại trừ có kiểm toán:** `0xde` (`゛` dakuten, 350 ảnh) và `0xdf` (`゜` handakuten, 350 ảnh).

## 3. File đã triển khai / cập nhật

| Đường dẫn | Trách nhiệm |
|---|---|
| `src/data/label_mapping.py` | Codebook `JIS X 0201` bất biến, kiểm tra song ánh 46 Hiragana cơ bản ↔ `0..45`, serialize/load/validate `label_mapping.json` |
| `src/data/cleaning.py` | Lọc 46 lớp, kiểm tra ảnh hỏng/hằng/tương phản thấp, dedup theo `pixel_sha256`, cách ly xung đột nhãn xuyên lớp vào `isolated_conflicts.csv`, xuất report & `spotcheck_confusable.png` |
| `scripts/prepare_dataset.py` | Bổ sung `--mode {acquire,clean}` (mặc định `acquire` giữ nguyên hành vi DATA-01) |
| `data/manifests/label_mapping.json` | File ánh xạ chuẩn 46 lớp dùng chung cho toàn bộ mô hình (không chứa ảnh hay dữ liệu hạn chế phân phối) |
| `tests/test_label_mapping.py` | Unit tests cho song ánh, biên `0xa6 -> 44 (を)`, determinism, overwrite guard và từ chối schema sai |
| `tests/test_cleaning.py` | Integration & CLI E2E tests bằng fixture PNG tổng hợp (khác mức nén PNG cùng pixel, xung đột nhãn xuyên lớp, ảnh rỗng/hỏng, path overlap) |
| `.github/CODEOWNERS` | Bổ sung routing `@rishimataro` cho `data/manifests/` và hai file test mới |
| `docs/DATASET_SPECIFICATION.md`, `docs/ARCHITECTURE.md`, `docs/DATA_ACQUISITION.md`, `data/README.md`, `README.md`, `HANDOFF.md` | Đồng bộ kiến trúc, schema, lệnh tái lập và điểm dừng |
| `docs/superpowers/plans/2026-12-12-data02-cleaning-label-mapping.md` | Kế hoạch kỹ thuật và checklist DATA-02 đã thực hiện |

## 4. Kết quả kiểm thử và chất lượng mã

- Đã xác nhận **RED** trước khi viết module (`ImportError` trên `tests/test_label_mapping.py` và `tests/test_cleaning.py`).
- Toàn bộ test suite sau triển khai (**GREEN**): **`48 passed, 6 skipped`**.
- Coverage package `src.data` (`pytest --cov=src.data --cov-report=term-missing --cov-fail-under=80`): **`95.46%`** (`cleaning.py`: `97%`, `label_mapping.py`: `94%`, `acquisition.py`: `96%`, `etl_parser.py`: `94%`).
- `ruff check .`, `ruff format --check` trên các file Python của task, `compileall`, `scripts/check_scaffold.py` và `git diff --check` đều đạt.

## 5. Kết quả chạy trên dữ liệu thật (`16.800` ảnh)

Lệnh đã chạy:

```powershell
python -m scripts.prepare_dataset --mode clean --source data/raw --output data/processed/etl7_hiragana46_clean_v1 --mapping-output data/manifests/label_mapping.json --dataset-version etl7-hiragana46-clean-v1 --source-version team-etl7-png-20261212
```

| Chỉ số kiểm toán | Giá trị thực tế |
|---|---|
| `seen` (tổng PNG nguồn) | `16.800` (48 mã × 350) |
| `excluded_out_of_scope` | `700` (`0xde`: 350, `0xdf`: 350) |
| `unknown_source_label` | `0` |
| `corrupt_or_invalid` | `0` |
| `blank_or_constant` / `low_contrast (<16)` | `0` / `0` (`min dynamic range = 160`) |
| `same_class_pixel_duplicates_dropped` | `0` |
| `cross_class_pixel_conflicts_quarantined` | `0` (`isolated_conflicts.csv` rỗng) |
| `retained_clean` | **`16.100`** (`46` lớp × `350` ảnh/lớp cân bằng tuyệt đối) |
| `unique sample_id` / `unique pixel_sha256` | `16.100` / `16.100` |
| `writer_id` | Rỗng toàn bộ (`writer_metadata = "not_provided"`) |
| `data/raw` & `etl7_png_snapshot_v1` bất biến | Đã đối chiếu lại đủ `16.800` SHA256 nguồn (`0` thay đổi) |
| `spotcheck_confusable.png` | Đã sinh và kiểm tra trực quan 11 nhóm / 25 lớp dễ nhầm (3 mẫu đầu–giữa–cuối mỗi lớp) |
| `release_ready` | `true` (exit code `0`) |

Checksums thực tế:

```text
label_mapping_sha256             = 9ea20b1e3ab46f81ebb225bdb1556fa69f8b83c329a60a877c13a2f1c3494986
clean_manifest_sha256            = 647eb4c7eb7612e63291f60be3b95ea4fcd7fc0ca5b14b14f0bad4e1cc0cfe2e
in_scope_decoded_source_sha256   = 3225cfb1e6fe23b81f21dc90c0608d59bf65af15928b609c540e328d0a4a8c67
```

## 6. Giới hạn và bước tiếp theo

- `data/processed/etl7_hiragana46_clean_v1/` (gồm 16.100 ảnh PNG, `clean_manifest.csv`, `spotcheck_confusable.png`) nằm trong vùng Git-ignored theo quy định không commit dữ liệu/ảnh mẫu ETL lên GitHub; chỉ `data/manifests/label_mapping.json` (metadata bảng mã thuần túy) nằm trong phạm vi track của repository.
- Chưa tự đóng Issue `#2` hoặc chuyển Project sang `Done`: theo quy trình nhóm, cần commit/push nhánh `feature/data-02-label-mapping`, mở PR vào `develop` (`Refs #2`) và có ít nhất 1 reviewer khác author (`@TruyenThanhhhh`) nghiệm thu.
- Các task kế tiếp có thể bắt đầu sau khi PR DATA-02 sẵn sàng: `DATA-03 (#3)` (EDA trên bộ 16.100 ảnh sạch) và `DATA-04 (#4)` (shared preprocessing `64×63 L` → `64×64 RGB` tensor). Trước `DATA-05 (#5)` vẫn cần nhóm chốt phương án split do nguồn PNG không có `writer_id`.
