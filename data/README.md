# Quản lý dữ liệu

- `raw/`: ETL gốc, tải thủ công theo điều kiện của AIST; không commit.
- `processed/`: ảnh đã làm sạch, không commit.
- `manifests/`: CSV/JSON nhỏ có thể theo dõi sau khi duyệt metadata và quyền phân phối.

Dataset PNG do người dùng cung cấp hiện có trong `raw/`: 16.800 ảnh, 48 thư mục mã nhãn, 64×63 grayscale. Tên folder là mã nhãn nguồn theo xác nhận người dùng. Chưa có mapping class index hoặc split thực. Đọc [DATA-01 acquisition guide](../docs/DATA_ACQUISITION.md) và [đặc tả](../docs/DATASET_SPECIFICATION.md); không đoán format binary hoặc writer ID từ tên file.

`python -m scripts.prepare_dataset --help` hiện có CLI nhập nguồn PNG vào snapshot mới trong `processed/`. Output có ảnh giữ nguyên pixel, acquisition manifest, checksum/provenance, error log và preview. Manifest acquisition giữ `source_label`; chưa thay thế schema train/validation/test bên dưới.

CSV dự kiến: `sample_id,image_path,label,writer_id,source_record_id`; `image_path` tương đối với `dataset.directory`. Schema cần nhóm xác nhận theo đặc tả dataset. Ghi checksum ảnh trong metadata làm sạch để phát hiện trùng; giữ provenance khi loại ảnh lỗi/trùng. Không để cùng writer hoặc cùng ảnh xuất hiện giữa split. Nếu thiếu writer ID, dừng để thống nhất protocol thay thế có ghi giới hạn.

Không commit đường dẫn tuyệt đối, thông tin cá nhân, binary ETL hoặc dữ liệu hạn chế phân phối. Một phiên bản dataset phải gắn mapping hash, manifest hashes, parser version và tiêu chí làm sạch. Chỉ fit preprocessing thống kê trên train.
