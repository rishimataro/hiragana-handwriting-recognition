# Hướng dẫn AI Coding Agent

## Đọc trước khi làm việc

Đọc `README.md`, `HANDOFF.md`, `docs/GIT_WORKFLOW.md`, `docs/TEAM_WORKFLOW.md`, `docs/PROJECT_SPECIFICATION.md`, `docs/ARCHITECTURE.md`, `docs/DATASET_SPECIFICATION.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/BACKLOG.md`, `CONTRIBUTING.md` và tài liệu research tương ứng. Kiểm tra Git status và file hiện có; giữ nguyên thay đổi ngoài phạm vi. Không tự commit, push, download dataset lớn hoặc bắt đầu training khi chưa có yêu cầu.

## Tổng quan và kiến trúc

Dự án học thuật bốn thành viên so sánh ResNet-18, VGG-16, DenseNet-121 và MobileNetV3-Small trên 46 Hiragana cơ bản bằng PyTorch/Torchvision. Hiện là repository scaffold, không có model hoặc pipeline chạy hoàn chỉnh.

`src/data` sở hữu parser/preprocessing/augmentation/split/loader; `src/models` chỉ kiến trúc và registry; `src/training` sở hữu vòng lặp và checkpoint; `src/evaluation` sở hữu metrics/so sánh; `src/inference` dự đoán; `src/utils` hỗ trợ config/seed/log/device/visualization. `scripts` là entry points mỏng, notebook điều phối và trình bày, `configs` là cấu hình, `experiments` lưu thiết kế run, `artifacts` lưu output ngoài Git. Không import trực tiếp giữa các module model.

## Hợp đồng dữ liệu và mô hình

- Seed chung `42`, `num_classes=46`, ảnh mặc định `64×64`, ba kênh; grayscale nhân thành ba kênh, tensor `(B,C,H,W)`.
- Label `torch.long`, phạm vi `0–45`. Một dataset version, mapping và split cho tất cả mô hình.
- `pending-etl-subset` chỉ là giá trị chờ xác nhận; không tạo mapping/manifests giả.
- Split `70/15/15` theo writer và normalize mean/std `[0.5,0.5,0.5]` là đề xuất ban đầu, cần EDA và nhóm xác nhận.
- Mỗi model cung cấp `build_model(num_classes: int = 46)`, trả logits `(B,num_classes)` khi đã triển khai. Skeleton phải raise `NotImplementedError` rõ ràng.
- Train from scratch; không pretrained weights, transfer learning hoặc tải weights ngầm. Khi dùng Torchvision phải đặt `weights=None`.
- Không Softmax trước CrossEntropyLoss; không đưa training vào model; không hard-code dataset/checkpoint/device.

## Configuration và code

`configs/base.yaml` là nguồn cho seed, kích thước, số lớp và hyperparameter chung. `configs/dataset.yaml` là nguồn đường dẫn, preprocessing, augmentation và split. Config model chỉ chọn tên/variant/weights; không lặp tham số tạo xung đột. Các config chưa được loader triển khai, không mô tả CLI compose như đã chạy được.

Module Python cần docstring và TODO cụ thể. Type hints cho public API, validate đầu vào tại boundary, lỗi có ngữ cảnh; không nuốt exception, trả kết quả giả hoặc tạo thuật toán giả. Ưu tiên object mới thay vì mutate cấu hình dùng chung; tránh overengineering, code dư thừa và thay đổi kiến trúc không cần thiết. Không tự cài dependencies toàn cục hoặc thay đổi môi trường người dùng.

## Chống leakage và quản lý dữ liệu

Chọn ETL subset sau khi kiểm chứng quyền sử dụng, format, đủ 46 lớp và khả năng định danh người viết. Giữ provenance và checksum. Chia theo writer trước augmentation, kiểm tra trùng ảnh/source ID và giao nhau giữa split. Chỉ fit preprocessing/statistics trên train; augmentation train-only, không flip làm đổi ký tự. Không tự chia dataset trong từng notebook model.

Không dùng test set để tuning, early stopping, chọn checkpoint hoặc chọn augmentation. Đóng băng protocol trước final test; nếu thay protocol phải ghi decision và tái lập các run bị ảnh hưởng. Không commit raw/processed, weights/checkpoints, logs lớn hoặc credentials. Metadata nhỏ chỉ được commit khi không chứa dữ liệu bị hạn chế phân phối. Checkpoint phải ghi cấu hình, mapping, dataset/split version, seed và nguồn code; tải file đáng tin cậy, không vô điều kiện deserialize pickle từ nguồn lạ.

## Ownership và Git

TV01 sở hữu ResNet-18; TV02 VGG-16; TV03 DenseNet-121; TV04 MobileNetV3-Small. Không tự ý chỉnh module thành viên khác. Với shared module hoặc contract, xác nhận owner qua issue/task và phối hợp review. Cập nhật `docs/ARCHITECTURE.md`, dataset/protocol docs và decision khi thay kiến trúc. Không tạo thêm tài liệu trùng lặp khi vị trí hiện có phù hợp.

Theo `docs/GIT_WORKFLOW.md`: feature task → develop → main, một task chính mỗi branch, conventional commit có Task ID. Không code trực tiếp trên main/develop; không force push branch chung, không dùng `git add .` khi workspace có thay đổi khác. Giữ nguyên staged/unstaged/untracked của người dùng. PR vào develop dùng `Refs #N`, review khác author và CI phù hợp; không tự đóng issue/Done nếu chưa đủ AC. Không tự tạo tất cả branch, develop remote, rules hoặc sửa quyền nếu hành động đó chưa được giao rõ. Không sửa/xóa file đang có khi chưa hiểu mục đích.

Shared ownership theo issue đã duyệt trong `docs/TEAM_WORKFLOW.md`: data TV04, training TV02, evaluation TV03, integration/inference TV01; ENV-01 TV03, ENV-02 TV01, ENV-03 ALL. CODEOWNERS chỉ route review. Project hiện dùng Ready/In progress/In review/Done, không tự thêm trạng thái hoặc thay deadline. Colab phải dùng checkout/commit rõ; không chạy bootstrap có pull main trên feature checkout đang sửa.

## Kiểm thử và báo cáo

Viết test trước khi triển khai logic; unit, integration và E2E cho luồng quan trọng, mục tiêu coverage 80%+ cho code đã triển khai. Dùng fixture nhỏ hợp lệ, không tải dataset thật trong test. Không test giả luôn pass; phần chưa triển khai phải thể hiện bằng skip có lý do hoặc TODO. Báo kết quả kiểm tra thực tế và giới hạn, không nhận syntax-only là kiểm thử training thành công. Kiểm tra Python syntax, YAML, notebook JSON, local links, Git ignore, file lớn và secrets trước bàn giao. Không tuyên bố hoàn thành model/pipeline chỉ vì skeleton import được.
