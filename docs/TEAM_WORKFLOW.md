# Quy trình nhóm

## Ownership

| Thành viên | Phạm vi sở hữu |
|---|---|
| TV01 | `src/models/resnet18/`, config ResNet-18, notebook và research tương ứng |
| TV02 | `src/models/vgg16/`, config VGG-16, notebook và research tương ứng |
| TV03 - Truyền ([@TruyenThanhhhh](https://github.com/TruyenThanhhhh)) | `src/models/densenet121/`, config DenseNet-121, notebook và research tương ứng |
| TV04 | `src/models/mobilenetv3/`, config MobileNetV3-Small, notebook và research tương ứng |

Vai trò Data Lead, Training Lead, Evaluation Lead, Integration/Report Lead cần nhóm gán cho TV01–TV04; chưa tự gán người chịu trách nhiệm module chung. Có thể kiêm nhiệm nhưng mỗi shared module phải có owner rõ trước triển khai.

## Nhịp phát triển

Lấy task từ [backlog](BACKLOG.md), ghi owner/dependency/Acceptance Criteria, làm trên feature branch. Chốt Data Contract trước triển khai song song model. Các branch `develop` và feature mới là quy ước, không được tự tạo/push hàng loạt. Xem [CONTRIBUTING.md](../CONTRIBUTING.md) để biết PR, review và Definition of Done.

Không chỉnh module người khác khi chưa phối hợp. Thay shared contract phải tạo issue, mô tả consumer bị ảnh hưởng, được owner/reviewer xác nhận và cập nhật docs/test cùng PR. Giải quyết conflict bằng hiểu thay đổi, không ghi đè máy móc.

## Handoff giữa thành viên

Data Lead bàn giao dataset release/mapping/manifests/hash và EDA; Training Lead bàn giao API, checkpoint schema và smoke test; model owner bàn giao builder theo contract cùng test shape và nghiên cứu; Evaluation Lead bàn giao metrics schema và protocol. Tất cả dùng chung pipeline, không copy logic training vào notebook.

Run được bàn giao bằng config + code SHA + environment + dataset hashes + artifact path và quyền truy cập phù hợp; không gửi token/credentials trong Git hay notebook. Nhóm thống nhất nơi lưu Drive và bản sao dự phòng. Không tuning test set.

## Tích hợp

Ưu tiên Data Pipeline → shared training/checkpoint → model đầu tiên → evaluation/inference → model thứ hai → mở rộng bốn model và báo cáo. Mỗi PR nhỏ, có kiểm tra thực tế và review. Ghi trạng thái skeleton rõ ràng; chỉ chuyển task Done sau khi đáp ứng Acceptance Criteria.
