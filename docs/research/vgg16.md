# Nghiên cứu VGG-16 — TV02

## Nguồn

[Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556). Tham khảo convolution stack và classifier; không dùng pretrained weights.

## Mục tiêu và contract

TV02 sở hữu `src/models/vgg16/model.py`, config và notebook `04_vgg16.ipynb`. Builder `build_model(num_classes=46)` nhận BCHW ba kênh 64×64, trả logits `(B,46)`. Kiến trúc hiện là skeleton.

## TODO nghiên cứu

- Phân biệt VGG-16 gốc và biến thể có batch normalization; ghi lựa chọn rõ ràng.
- Tính kích thước feature map/classifier cho ảnh 64×64, chi phí bộ nhớ và số tham số.
- Mọi thay classifier/stem cần tài liệu rationale; không gọi biến thể tùy chỉnh là bản gốc mà không giải thích.
- Test shape và scratch initialization; tích hợp shared pipeline, không tự chia dữ liệu.
- Báo cáo thực nghiệm epoch/LR/augmentation, lỗi từng lớp và giới hạn GPU bằng kết quả thật.
