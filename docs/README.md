# Bản đồ tài liệu

Trạng thái và điểm dừng hiện tại: [HANDOFF](../HANDOFF.md). Bảng task/owner/AC hiện hành nằm ở GitHub Issues/Project; [BACKLOG](BACKLOG.md) giữ snapshot thiết kế ban đầu, không dùng bảng Todo cũ để làm lại task đã hoàn thành.

| Cần làm gì | Tài liệu chính |
|---|---|
| Bắt đầu đóng góp | [README dự án](../README.md), [CONTRIBUTING](../CONTRIBUTING.md), [AGENTS](../AGENTS.md) |
| Branch, PR, review | [Git workflow](GIT_WORKFLOW.md), [Team workflow](TEAM_WORKFLOW.md) |
| Chạy Colab và dùng dataset | [Team quickstart](TEAM_QUICKSTART.md), [Colab guide](COLAB_GUIDE.md), [Data acquisition](DATA_ACQUISITION.md) |
| Readiness của bốn thành viên | [ENV-03: bằng chứng và xác minh còn thiếu](environment_readiness.md) |
| Hợp đồng và thiết kế | [Project specification](PROJECT_SPECIFICATION.md), [Architecture](ARCHITECTURE.md), [Dataset specification](DATASET_SPECIFICATION.md), [Experiment protocol](EXPERIMENT_PROTOCOL.md) |
| Nghiên cứu/kết quả từng model | [ResNet-18](research/resnet18.md), [VGG-16](research/vgg16.md), [DenseNet-121](research/densenet121.md), [MobileNetV3-Small](research/mobilenetv3.md) |
| Cấu hình/run | [Experiments](../experiments/README.md), [Decisions](decisions/README.md) |

## Bằng chứng lịch sử cần giữ

Các báo cáo DATA ghi checksum, kiểm tra fixture/dữ liệu thật và giới hạn nguồn tại thời điểm task, không phải hướng dẫn chạy hiện tại:

- [DATA-01 acquisition](DATA01_IMPLEMENTATION_REPORT.md), [DATA-02 cleaning/mapping](DATA02_IMPLEMENTATION_REPORT.md), [DATA-03 EDA](DATA03_EDA_REPORT.md), [DATA-04 preprocessing](DATA04_PREPROCESSING_REPORT.md).
- [DATA-05 split](DATA05_SPLIT_REPORT.md), [DATA-06 augmentation](DATA06_AUGMENTATION_REPORT.md), [DATA-07 loader](DATA07_DATASET_DATALOADER_REPORT.md), [DATA-08 release](DATA08_SHARED_DATASET_V1_REPORT.md).
- [ENV issue addendum audit](GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md): SHA nguồn import và quyết định owner đã duyệt.
- Kế hoạch triển khai tại `docs/superpowers/plans/`; đọc plan đúng task, không xem giới hạn môi trường cũ là trạng thái hiện tại.

Đã loại báo cáo inventory khởi tạo riêng vì trùng cây repository/lịch sử Git và không có liên kết đến từ tài liệu khác. Giữ nguyên vị trí các báo cáo còn được tham chiếu để tránh phá link và mất bằng chứng nghiệm thu.
