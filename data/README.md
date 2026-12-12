# Quản lý dữ liệu

- `raw/`: ETL gốc, tải thủ công theo điều kiện của AIST; không commit.
- `processed/`: ảnh đã làm sạch, không commit.
- `manifests/`: CSV/JSON nhỏ có thể theo dõi sau khi duyệt metadata và quyền phân phối.

Dataset PNG do người dùng cung cấp hiện có trong `raw/`: 16.800 ảnh, 48 thư mục mã nhãn (`JIS X 0201`), 64×63 grayscale. DATA-02 đã xác minh bảng mã 48 thư mục, lọc đúng 46 Hiragana cơ bản (`16.100` ảnh = `46 × 350`, loại `0xde` dakuten và `0xdf` handakuten), kiểm tra trùng theo decoded pixels (`0` trùng, `0` xung đột nhãn) và sinh `manifests/label_mapping.json` (thứ tự Gojūon `0–45`). DATA-05 đã tạo bộ split cố định `manifests/{train.csv,validation.csv,test.csv,split_report.json}` (`stratified` `70/15/15`, `seed=42`: `11.270 / 2.415 / 2.415`). DATA-08 đã đóng băng Shared Dataset V1 (`etl7-hiragana46-clean-v1`) với `manifests/dataset_v1_release.json` và lệnh kiểm chứng `python -m src.data.release_validation`. Đọc [DATA-01/02 CLI guide](../docs/DATA_ACQUISITION.md), [báo cáo DATA-02](../docs/DATA02_IMPLEMENTATION_REPORT.md), [báo cáo DATA-05](../docs/DATA05_SPLIT_REPORT.md), [báo cáo DATA-08](../docs/DATA08_SHARED_DATASET_V1_REPORT.md) và [đặc tả](../docs/DATASET_SPECIFICATION.md); không đoán format binary hoặc writer ID từ tên file.

`python -m scripts.prepare_dataset --help` hỗ trợ ba chế độ:
- `--mode acquire` (mặc định, DATA-01): nhập toàn bộ 48 mã PNG vào snapshot mới trong `processed/`, giữ nguyên pixel, acquisition manifest, checksum/provenance, error log và preview.
- `--mode clean` (DATA-02): lọc 46 Hiragana cơ bản sang thư mục sạch mới trong `processed/`, xuất `manifests/label_mapping.json`, `clean_manifest.csv`, `cleaning_report.json`, `isolated_conflicts.csv`, `rejected_records.jsonl` và `spotcheck_confusable.png`.
- `--mode split` (DATA-05): tạo `manifests/{train.csv,validation.csv,test.csv,split_report.json}` rời nhau theo cấu hình đã chốt.

CSV dự kiến: `sample_id,image_path,label,writer_id,source_record_id`; `image_path` tương đối với `dataset.directory`. Schema cần nhóm xác nhận theo đặc tả dataset. Ghi checksum ảnh trong metadata làm sạch để phát hiện trùng; giữ provenance khi loại ảnh lỗi/trùng. Không để cùng writer hoặc cùng ảnh xuất hiện giữa split. Nếu thiếu writer ID, dừng để thống nhất protocol thay thế có ghi giới hạn.

Không commit đường dẫn tuyệt đối, thông tin cá nhân, binary ETL hoặc dữ liệu hạn chế phân phối. Một phiên bản dataset phải gắn mapping hash, manifest hashes, parser version và tiêu chí làm sạch. Chỉ fit preprocessing thống kê trên train.
