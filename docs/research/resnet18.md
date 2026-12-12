# Nghiên cứu ResNet-18 — TV01

## Nguồn

[Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). Tham khảo ý tưởng residual learning và cấu trúc ResNet-18; không tải pretrained weights.

## Mục tiêu và contract

TV01 phụ trách `src/models/resnet18/model.py`, `blocks.py`, config và notebook `03_resnet18.ipynb`. Cung cấp `build_model(num_classes=46)`, nhận ảnh BCHW ba kênh 64×64 mặc định, trả logits `(B,46)`. Model chưa được triển khai.

## TODO nghiên cứu

- Trình bày residual block, skip connection, luồng kích thước tensor và tham số.
- Quyết định stem phù hợp 64×64; nếu điều chỉnh kiến trúc phải ghi rõ khác biệt với bản gốc.
- Viết test shape, class count và không dùng pretrained weights trước triển khai.
- Tích hợp shared training/data; thực nghiệm epoch/LR/augmentation theo protocol chung.
- Ghi curves, per-class errors, checkpoint và chi phí tính toán từ kết quả thật.
