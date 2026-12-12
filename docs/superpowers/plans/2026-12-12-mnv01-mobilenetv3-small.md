# Implementation Plan: MNV-01 MobileNetV3-Small Architecture

## Mục tiêu
Triển khai kiến trúc `MobileNetV3-Small` train from scratch (`MNV-01`, Issue `#40`) tại `src/models/mobilenetv3/` theo đúng hợp đồng `(B, 3, 64, 64)` -> raw logits `(B, 46)`, không pretrained weights, không `Softmax` trong `forward`.

## Thiết kế kiến trúc (Howard et al., 2019 — arXiv:1905.02244, Table 2)
1. **`src/models/mobilenetv3/layers.py`**:
   - `make_divisible(v, divisor=8, min_value=None)`
   - Tự cài `HardSigmoid`, `HardSwish`, `ConvNormActivation` (Conv2d + BatchNorm2d + activation) và `SqueezeExcitation` (GAP `1×1` -> `Conv 1×1` reduction ratio `4` + `ReLU` -> `Conv 1×1` + `HardSigmoid`).
2. **`src/models/mobilenetv3/blocks.py`**:
   - `InvertedResidualConfig` (chuẩn hóa channels theo `width_mult` và `make_divisible(..., 8)`).
   - `InvertedResidual`: optional `1×1` expansion (`ConvNormActivation`), depthwise `k×k` (`groups=expanded_channels`), optional `SqueezeExcitation`, linear `1×1` projection (`Conv2d + BatchNorm2d`), shortcut residual chỉ khi `stride == 1 and input_channels == out_channels`.
3. **`src/models/mobilenetv3/model.py` & `__init__.py`**:
   - Bảng cấu hình `MOBILENETV3_SMALL_SPEC` theo Table 2 (11 bneck blocks với `stride` tổng cộng `2^5 = 32`: `64×64 -> 32×32 -> 16×16 -> 8×8 -> 4×4 -> 2×2 -> GAP 1×1`).
   - Head: `Conv 1×1 (96 -> 576) + BN + h-swish` -> `AdaptiveAvgPool2d(1)` -> `Linear(576, 1024) + h-swish + Dropout(0.2) + Linear(1024, num_classes)`.
   - Khởi tạo trọng số ngẫu nhiên (`_initialize_weights()`), tuyệt đối không `weights` URL / `torchvision.models.mobilenet_v3_small`.
   - `build_model(num_classes: int = 46, *, width_mult: float = 1.0, dropout: float = 0.2, in_channels: int = 3)` và metadata pure-Python `get_architecture_spec()` chạy được cả khi thiếu `torch`.

## Thứ tự thực hiện (TDD)
1. Viết `tests/test_models.py` (RED) kiểm tra spec 64×64, validate tham số đầu vào, và (khi có `torch`) kiểm tra forward `(B, 46)`, gradient backward, không Softmax, không NaN, không tham số frozen/pretrained.
2. Triển khai `layers.py`, `blocks.py`, `model.py`, `__init__.py` đạt **GREEN**.
3. Cập nhật `docs/research/mobilenetv3.md` với bảng stage/shape `64×64` và chạy đầy đủ kiểm tra chất lượng.
