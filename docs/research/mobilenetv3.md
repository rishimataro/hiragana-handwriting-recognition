# Nghiên cứu MobileNetV3-Small — TV04

## Nguồn

[Searching for MobileNetV3](https://arxiv.org/abs/1905.02244). Nghiên cứu inverted residual, depthwise convolution, squeeze-and-excitation, h-swish/h-sigmoid; không pretrained weights.

## Mục tiêu và contract

TV04 sở hữu `src/models/mobilenetv3/model.py`, `blocks.py`, `layers.py`, config `mobilenetv3_small.yaml` và notebook `06_mobilenetv3.ipynb`. Giữ tên thư mục `mobilenetv3`, variant `small`; builder `build_model(num_classes=46)` nhận BCHW ba kênh 64×64, trả logits `(B,46)`. Chưa triển khai.

## TODO nghiên cứu

- Giải thích các block, activation, SE và thiết kế MobileNetV3-Small.
- Kiểm chứng kích thước feature map với 64×64, ghi rõ thay đổi nếu có.
- Test shape/scratch initialization trước implementation; không import model khác.
- Tích hợp pipeline chung, thực nghiệm epoch/LR/augmentation và checkpoint.
- Benchmark latency cùng thiết bị và điều kiện đo; chỉ công bố số đo thật, không suy từ số tham số.
