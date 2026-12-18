# Đặc tả dự án

## Bài toán

Hiragana Handwriting Recognition là supervised multiclass image classification cho 46 Hiragana cơ bản. Nhóm gồm bốn thành viên sử dụng PyTorch/Torchvision, VS Code, Google Colab GPU, GitHub và local/Google Drive. Nguồn PNG ETL7 được nhóm cung cấp; release `etl7-hiragana46-clean-v1` đã xác minh 46 lớp. Giới hạn provenance/điều kiện phân phối giữ tại [đặc tả dữ liệu](DATASET_SPECIFICATION.md).

## Mục tiêu học thuật

Huấn luyện tối thiểu hai mô hình để so sánh; kế hoạch nhóm là ResNet-18 (TV01), VGG-16 (TV02), DenseNet-121 (TV03), MobileNetV3-Small (TV04). Mỗi thành viên nghiên cứu thuật toán, triển khai kiến trúc, thực nghiệm, đánh giá và báo cáo mô hình của mình. Toàn bộ train from scratch; không pretrained weights/transfer learning.

Deliverable cuối gồm dữ liệu đã kiểm chứng và EDA, preprocessing/split chung, thực nghiệm epoch/learning rate/augmentation, checkpoint trong quá trình train, đánh giá và so sánh, save/load/inference ảnh mới, notebook Colab và báo cáo phân công rõ.

## Phạm vi khởi tạo ban đầu (lịch sử 12/12/2026)

Khởi tạo thư mục, cấu hình, placeholder Python, notebook hợp lệ, workflow nhóm, backlog và tài liệu bàn giao. Chưa triển khai parser, kiến trúc, training/evaluation/inference; không huấn luyện, tải toàn bộ dataset, phát triển web/backend, cài package toàn cục hoặc tự commit/push. Placeholder không được xem là tính năng hoàn thành.

### Cập nhật DATA-01

Người dùng đã cung cấp nguồn PNG ETL7 local/Drive. Đã triển khai reader và CLI acquisition giữ nguyên mã thư mục/pixels, checksum/provenance, manifest nguồn và error accounting. Nguồn PNG có 48 mã; contract model 46 lớp không tự thay đổi. Chưa mapping/split hoặc huấn luyện; xem [báo cáo DATA-01](DATA01_IMPLEMENTATION_REPORT.md) và [hướng dẫn acquisition](DATA_ACQUISITION.md).

## Contract và tiêu chí nghiệm thu

Mặc định ảnh 64×64, 3 kênh, tensor BCHW, labels `torch.long` trong `0–45`, seed 42. Mọi mô hình dùng chung dataset version, mapping, split và protocol đánh giá. Model xuất logits, không Softmax trước CrossEntropyLoss. Các giá trị này cấu hình được theo hợp đồng kiến trúc; thay đổi phải đồng bộ tài liệu và các run so sánh.

Scaffold nghiệm thu bằng cấu trúc đầy đủ, syntax Python/YAML/notebook hợp lệ, đường dẫn tài liệu tồn tại, ignore dữ liệu/weights/secrets nhưng giữ metadata an toàn, và báo kết quả kiểm tra thực tế trong `HANDOFF.md`. Pipeline chỉ nghiệm thu ở các epic triển khai tiếp theo.

## Trạng thái hiện tại và giới hạn

Ngày 15/12/2026: DATA-01..08, TRAIN-01..06, shared evaluation, MobileNetV3 và DenseNet đã triển khai; VGG architecture ở main chưa sync develop. ResNet/registry/inference chưa hoàn tất. Mapping Gojūon, release V1, split stratified 70/15/15 và normalization 0.5 đã chốt. Nguồn PNG thiếu writer identity; quyền phân phối/provenance nguồn vẫn phải được tôn trọng. Ngân sách GPU/protocol nhiều seed và nghiệm thu cuối theo từng issue, không mặc định đạt từ scaffold. Xem [dataset](DATASET_SPECIFICATION.md), [protocol](EXPERIMENT_PROTOCOL.md) và [backlog](BACKLOG.md).
