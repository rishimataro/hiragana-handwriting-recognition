# Quản lý dữ liệu

- `raw/`: ETL gốc, tải thủ công theo điều kiện của AIST; không commit.
- `processed/`: ảnh đã làm sạch, không commit.
- `manifests/`: CSV/JSON nhỏ có thể theo dõi sau khi duyệt metadata và quyền phân phối.

Chưa có dataset, mapping hoặc split thực. Đọc [đặc tả](../docs/DATASET_SPECIFICATION.md) trước khi viết parser. Không đoán format giữa các tập ETL. Chốt tập 46 ký tự và thứ tự nhãn cùng nhóm.

CSV dự kiến: `sample_id,image_path,label,writer_id,source_record_id`; `image_path` tương đối với `dataset.directory`. Schema cần nhóm xác nhận theo đặc tả dataset. Ghi checksum ảnh trong metadata làm sạch để phát hiện trùng; giữ provenance khi loại ảnh lỗi/trùng. Không để cùng writer hoặc cùng ảnh xuất hiện giữa split. Nếu thiếu writer ID, dừng để thống nhất protocol thay thế có ghi giới hạn.

Không commit đường dẫn tuyệt đối, thông tin cá nhân, binary ETL hoặc dữ liệu hạn chế phân phối. Một phiên bản dataset phải gắn mapping hash, manifest hashes, parser version và tiêu chí làm sạch. Chỉ fit preprocessing thống kê trên train.
