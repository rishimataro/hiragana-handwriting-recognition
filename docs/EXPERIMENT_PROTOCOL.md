# Protocol thực nghiệm

## Trạng thái

Cập nhật 15/12/2026: dataset `etl7-hiragana46-clean-v1` và manifests V1 đã đóng băng; MobileNetV3-Small đã chọn EXP-04 bằng validation, DenseNet-121 đã có final test. Bằng chứng và cấu hình từng run ở [research MobileNetV3](research/mobilenetv3.md), [research DenseNet](research/densenet121.md) và [HANDOFF](../HANDOFF.md). Default config là điểm xuất phát; không thay protocol hoặc tuning sau khi xem test. Ngân sách GPU và protocol nhiều seed chưa được chốt cho toàn nhóm.

## So sánh công bằng

Tất cả mô hình train from scratch, không weights pretrained, dùng cùng dataset version, mapping, manifests, image size, preprocessing và tiêu chí đánh giá. Không tự chia dữ liệu trong notebook. Đóng băng test set trước khi chạy; validation dùng tuning, early stopping và chọn best checkpoint. Test chỉ dùng final evaluation theo protocol chốt trước, không dùng chọn kiến trúc/hyperparameter.

Chọn ít nhất hai mô hình hoàn chỉnh để đáp ứng yêu cầu; mục tiêu là cả bốn. So sánh dưới cùng budget epoch và báo thêm thời gian/GPU, số tham số, chi phí bộ nhớ nếu đo được. VGG-16 có thể nặng hơn; batch size thay đổi do giới hạn GPU phải được ghi và giải thích, không giấu khác biệt.

## Thiết kế thực nghiệm

1. Baseline cùng seed 42, config và split chung.
2. Thay epoch budget, giữ các yếu tố khác cố định.
3. Thay learning rate, giữ các yếu tố khác cố định.
4. So sánh augmentation bật/tắt hoặc mức độ được xác nhận, chỉ trên train.
5. Sau khi chọn bằng validation, đánh giá test theo kế hoạch; nếu đủ ngân sách dùng nhiều seed được định trước và báo mean/std.

Danh sách giá trị epoch/LR, số seed và ngân sách phải được duyệt trước run, chưa quy định như thông số tối ưu. Không lựa chọn run may mắn rồi chỉ công bố run đó. Ghi cả run lỗi, OOM, dừng sớm và lý do.

## Checkpoint và tái lập

Lưu `last` định kỳ và `best` theo validation metric cấu hình; chiều tối ưu/tiêu chí tie phải chốt trong implementation. Resume cần model/optimizer/scheduler state, epoch/global step, RNG state và early-stopping state phù hợp; checkpoint export inference cần model config/mapping/preprocessing. Lưu dữ liệu state cần thiết theo phiên bản schema và chỉ load checkpoint tin cậy.

Mỗi run có ID theo [CONTRIBUTING.md](../CONTRIBUTING.md), resolved config, commit SHA (ghi rõ working tree dirty), seed, phiên bản Python/torch/torchvision/CUDA, device, dataset/mapping/split hash, thời gian bắt đầu/kết thúc/timezone và đường dẫn artifact. Không hard-code Drive/GPU. Không commit weights; công bố metadata/kết quả nhỏ chỉ khi phù hợp quyền phân phối.

## Metrics và báo cáo

Đề xuất accuracy, macro precision/recall/F1, per-class metrics, confusion matrix, loss/accuracy curves, error analysis, parameter count và latency nếu cùng thiết bị/điều kiện đo. Lưu rõ class order và cách xử lý lớp không có prediction. Benchmark cần batch size, warmup, số lần đo và đồng bộ GPU; không so latency giữa thiết bị khác mà thiếu chú thích.

Bảng so sánh chứa model/run ID, config, dataset/split, validation selection và final test metrics. Notebook không có output giả; biểu đồ lấy từ artifact thực. Báo hạn chế dữ liệu/ngân sách và phân công thành viên, không suy diễn kết quả trước thực nghiệm.
