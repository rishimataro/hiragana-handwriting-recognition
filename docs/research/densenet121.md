# Nghiên cứu DenseNet-121 — TV03

## Nguồn

[Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993). Nghiên cứu dense connectivity, growth rate và transition; không pretrained weights.

## Mục tiêu và contract

TV03 sở hữu `src/models/densenet121/model.py`, `blocks.py`, config và notebook `05_densenet121.ipynb`. Builder `build_model(num_classes=46)` nhận BCHW ba kênh 64×64 và trả logits `(B,46)`; chưa triển khai.

## TODO nghiên cứu

- Trình bày dense block, concatenation, transition và kích thước tensor.
- Kiểm chứng cấu hình DenseNet-121 và ảnh hưởng stem/downsampling trên ảnh nhỏ.
- Đo số tham số/bộ nhớ khi có implementation; tài liệu hóa mọi thay đổi bản gốc.
- Viết test contract/scratch initialization rồi dùng chung data/training/evaluation.
- Thực nghiệm theo protocol, lưu checkpoint và phân tích lỗi thật.
