# Theo dõi thực nghiệm

Đặt override YAML nhỏ trong `configs/`; cấu hình cơ sở tại `../configs/`. Config loader chưa triển khai.

Run ID theo [CONTRIBUTING.md](../CONTRIBUTING.md): `<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>`, ví dụ `resnet18_etl-v1_lr-0p001_s42_20261212-0900`. Ghi timezone trong run metadata; variant mô tả baseline hoặc yếu tố thay đổi. Đây là ví dụ đặt tên, không phải run đã thực hiện hoặc dataset release đã có.

Mỗi run lưu resolved config, Git commit, environment, dataset version, mapping/split hashes, seed, device, thời gian, lịch sử train/validation và checkpoint best/last. Chỉ đổi một yếu tố khi khảo sát epochs, learning rate, augmentation; giữ baseline và ngân sách so sánh rõ ràng. Xem [protocol](../docs/EXPERIMENT_PROTOCOL.md).

Kết quả lớn ở Drive hoặc `artifacts/`, không Git. Bảng tổng hợp nhỏ đã duyệt có thể đặt tại `docs/research/`; không tạo kết quả giả. Test set chỉ được mở sau khi khóa lựa chọn bằng validation.
