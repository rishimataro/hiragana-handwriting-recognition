# Nghiên cứu MobileNetV3-Small — TV04

## Nguồn

- [Searching for MobileNetV3 (Howard et al., 2019 — arXiv:1905.02244)](https://arxiv.org/abs/1905.02244), Table 2 (MobileNetV3-Small).
- Không sử dụng pretrained weights, transfer learning hay `torchvision.models`. Toàn bộ layer/block được tự cài đặt trong `src/models/mobilenetv3/` và khởi tạo ngẫu nhiên (`Kaiming normal` cho `Conv2d`, `ones/zeros` cho `BatchNorm2d`, `normal(0, 0.01)` cho `Linear`).

## Kiến trúc & Bảng Stage / Shape cho đầu vào `64×64×3`

Mặc định giữ nguyên 5 lần giảm chiều (`stride=2`), rất phù hợp với ảnh `64×64`: $64 \to 32 \to 16 \to 8 \to 4 \to 2 \to \text{GAP}(1 \times 1)$, không bị thoái hóa thành `1×1` trước global pooling.

| Stage | Toán tử / Block | Kernel | Exp | Out (`width_mult=1.0`) | SE | Activation | Stride | Output Shape (`B, C, H, W`) |
|---|---|---|---|---|---|---|---|---|
| Input | Ảnh RGB chuẩn hóa | — | — | 3 | — | — | — | `(B, 3, 64, 64)` |
| Stem | `ConvNormActivation` | `3×3` | — | 16 | No | `HardSwish` | 2 | `(B, 16, 32, 32)` |
| bneck 1 | `InvertedResidual` | `3×3` | 16 | 16 | Yes | `ReLU` | 2 | `(B, 16, 16, 16)` |
| bneck 2 | `InvertedResidual` | `3×3` | 72 | 24 | No | `ReLU` | 2 | `(B, 24, 8, 8)` |
| bneck 3 | `InvertedResidual` | `3×3` | 88 | 24 | No | `ReLU` | 1 | `(B, 24, 8, 8)` |
| bneck 4 | `InvertedResidual` | `5×5` | 96 | 40 | Yes | `HardSwish` | 2 | `(B, 40, 4, 4)` |
| bneck 5 | `InvertedResidual` | `5×5` | 240 | 40 | Yes | `HardSwish` | 1 | `(B, 40, 4, 4)` |
| bneck 6 | `InvertedResidual` | `5×5` | 240 | 40 | Yes | `HardSwish` | 1 | `(B, 40, 4, 4)` |
| bneck 7 | `InvertedResidual` | `5×5` | 120 | 48 | Yes | `HardSwish` | 1 | `(B, 48, 4, 4)` |
| bneck 8 | `InvertedResidual` | `5×5` | 144 | 48 | Yes | `HardSwish` | 1 | `(B, 48, 4, 4)` |
| bneck 9 | `InvertedResidual` | `5×5` | 288 | 96 | Yes | `HardSwish` | 2 | `(B, 96, 2, 2)` |
| bneck 10 | `InvertedResidual` | `5×5` | 576 | 96 | Yes | `HardSwish` | 1 | `(B, 96, 2, 2)` |
| bneck 11 | `InvertedResidual` | `5×5` | 576 | 96 | Yes | `HardSwish` | 1 | `(B, 96, 2, 2)` |
| Conv last | `ConvNormActivation` | `1×1` | — | 576 | No | `HardSwish` | 1 | `(B, 576, 2, 2)` |
| Pool + Flatten | `AdaptiveAvgPool2d(1)` | — | — | 576 | — | — | — | `(B, 576)` |
| Classifier | `Linear(576→1024)` + `HardSwish` + `Dropout(0.2)` + `Linear(1024→46)` | — | — | 46 | — | — | — | `(B, 46)` raw logits |

## Khác biệt so với bản gốc ImageNet (`224×224`, 1000 lớp)

1. Đầu vào mặc định `64×64×3` thay vì `224×224×3`; feature map trước `AdaptiveAvgPool2d(1)` là `2×2` thay vì `7×7`.
2. Lớp phân loại đầu ra `num_classes=46` (46 Hiragana cơ bản theo Gojūon mapping) với raw logits cho `nn.CrossEntropyLoss` (không dùng Softmax trong `forward`).
3. Hỗ trợ `width_mult` qua `make_divisible(..., 8)` (`configs/models/mobilenetv3_small.yaml`: `variant: mobilenet_v3_small`, `weights: null`).

## Trạng thái kiểm chứng

- Đã triển khai `src/models/mobilenetv3/{layers,blocks,model,__init__}.py` (`MNV-01`) và kiểm tra spec/validation/source invariants tại `tests/test_models.py`.
- Test PyTorch forward/backward (`test_mobilenetv3_forward_backward_scratch_contract`) đang chờ chạy trên môi trường có PyTorch (Google Colab GPU), do `.venv` local và CI không cài `torch`.
- Còn tiếp theo (`MNV-02..07`): kiểm chứng forward/backward trên Colab T4, tích hợp vào `notebooks/models/06_mobilenetv3.ipynb`, chạy `EXP-01` baseline và các thực nghiệm epoch/LR/augmentation/latency.
