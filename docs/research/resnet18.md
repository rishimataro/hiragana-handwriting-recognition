# Nghiên cứu ResNet-18 — TV01

## 1. Tổng quan ResNet-18

ResNet-18 là mạng tích chập sâu thuộc họ Residual Network gồm 18 tầng có trọng số (1 tầng conv stem + 16 tầng conv trong 8 `BasicBlock` thuộc 4 stage + 1 tầng `Linear` phân loại). Kiến trúc được tự triển khai hoàn toàn từ đầu trong `src/models/resnet18/` (`blocks.py`, `model.py`, `__init__.py`) cho bài toán nhận diện **46 ký tự Hiragana cơ bản** (`etl7-hiragana46-clean-v1`), không sử dụng pretrained weights hay `torchvision.models`.

## 2. Residual learning và `BasicBlock`

Thay vì học trực tiếp ánh xạ đích $H(x)$, mỗi khối residual học phần dư $F(x) = H(x) - x$, sau đó cộng với đường tắt $x$ để thu được $H(x) = F(x) + x$. Cơ chế này giúp gradient truyền trực tiếp qua đường tắt trong quá trình lan truyền ngược, giảm hiện tượng suy giảm gradient khi mạng sâu hơn.

Trong [src/models/resnet18/blocks.py](../../src/models/resnet18/blocks.py), `BasicBlock` gồm hai tầng tích chập `3×3` (`padding=1`, `bias=False`):

1. `Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)` → `BatchNorm2d(out_channels)` → `ReLU(inplace=True)`
2. `Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)` → `BatchNorm2d(out_channels)`
3. Cộng nhánh chính với `identity` → `ReLU(inplace=True)`

## 3. Identity shortcut và Projection shortcut

- **Identity shortcut (`downsample=None`):** dùng khi `stride == 1` và `in_channels == out_channels`; tensor đầu vào `x` được cộng thẳng vào đầu ra của `bn2` mà không thêm tham số.
- **Projection shortcut (`make_projection_shortcut`):** dùng tại block đầu tiên của các stage giảm chiều hoặc đổi số kênh (`stride != 1` hoặc `in_channels != out_channels`), gồm `Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)` → `BatchNorm2d(out_channels)` để đồng bộ cả số kênh lẫn kích thước không gian $(H, W)$ trước phép cộng.

## 4. Lý do chọn ResNet-18 cho nhận diện Hiragana

- **Độ sâu cân đối:** 18 tầng với 4 stage `[2, 2, 2, 2]` đủ khả năng trích xuất đặc trưng nét bút Hiragana (từ cạnh cục bộ đến cấu trúc ký tự) nhưng vẫn gọn hơn nhiều so với VGG-16 hoặc ResNet-50 khi huấn luyện trên Google Colab T4 GPU.
- **Tính ổn định khi train from scratch:** Kết nối residual kết hợp `BatchNorm2d` hỗ trợ hội tụ ổn định khi khởi tạo ngẫu nhiên từ đầu trên tập dữ liệu chữ viết tay 46 lớp (`11,270` ảnh train).
- **Vai trò đối sánh:** Là đại diện kiến trúc residual chuẩn để so sánh công bằng với VGG-16 (thuần tích chập sâu), DenseNet-121 (dense feature reuse) và MobileNetV3-Small (nhẹ/tối ưu chi phí).

## 5. Bảng kiến trúc từng stage (đầu vào `64×64×3`)

| Layer / Stage | Toán tử / Block | Kernel | Stride | Channels (`out`) | Số blocks | Output Tensor Shape (`B, C, H, W`) |
|---|---|---|---|---|---|---|
| Input | Ảnh RGB chuẩn hóa | — | — | `3` | — | `(B, 3, 64, 64)` |
| Stem (`conv1` + `bn1` + `relu`) | `Conv2d` + `BN` + `ReLU` | `7×7` (`pad=3`) | `2` | `64` | — | `(B, 64, 32, 32)` |
| Stem (`maxpool`) | `MaxPool2d` | `3×3` (`pad=1`) | `2` | `64` | — | `(B, 64, 16, 16)` |
| `layer1` | `BasicBlock` | `3×3` | `1` | `64` | `2` | `(B, 64, 16, 16)` |
| `layer2` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `128` | `2` | `(B, 128, 8, 8)` |
| `layer3` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `256` | `2` | `(B, 256, 4, 4)` |
| `layer4` | `BasicBlock` (block 1 dùng projection) | `3×3` | `2` | `512` | `2` | `(B, 512, 2, 2)` |
| `avgpool` + `flatten` | `AdaptiveAvgPool2d((1, 1))` | — | — | `512` | — | `(B, 512)` |
| `fc` | `Linear(512, 46)` | — | — | `46` | — | `(B, 46)` raw logits |

## 6. Số lượng tham số và bộ nhớ tham số đo thực tế

Kiểm tra trực tiếp bằng `count_parameters(build_model(num_classes=46))` trên CPU (`torch.float32`):

- **Total parameters:** `11,200,110`
- **Trainable parameters:** `11,200,110`
- **Non-trainable parameters:** `0`
- **Parameter memory footprint (`float32`):** `44,800,440 bytes` (`42.725 MiB`); cộng thêm `BatchNorm2d` buffers `38,560 bytes` (`37.656 KiB`). *(Lưu ý: đây là bộ nhớ tham số tĩnh của mô hình, khác với kích thước file checkpoint có optimizer state, bộ nhớ activation khi forward/backward và GPU peak memory khi train trên Colab T4 — các chỉ số runtime GPU sẽ đo thực tế ở bước `RES-03`/`RES-04`).*

## 7. Phương pháp Random Initialization

Toàn bộ trọng số được khởi tạo ngẫu nhiên khi dựng model (không nạp checkpoint hay pretrained weights):

- `Conv2d`: `kaiming_normal_(weight, mode="fan_out", nonlinearity="relu")`, `bias=False`.
- `BatchNorm2d`: `weight = 1`, `bias = 0` (có tùy chọn `zero_init_residual=True` để đặt `bn2.weight = 0` ở cuối mỗi `BasicBlock`, mặc định `False`).
- `Linear`: `normal_(weight, mean=0.0, std=0.01)`, `bias = 0`.

## 8. Khác biệt giữa ResNet-18 gốc (ImageNet) và model của project

1. **Kích thước đầu vào & lớp phân loại:** mặc định nhận `(B, 3, 64, 64)` thay vì `224×224`, đầu ra `Linear(512, 46)` thay vì `1000` lớp ImageNet (`AdaptiveAvgPool2d((1, 1))` xử lý linh hoạt feature map `2×2` trước classifier).
2. **Kiểm tra hợp đồng đầu vào tại `forward()`:** xác thực tensor 4D `(B, C, H, W)`, khớp `in_channels` (mặc định `3`), và yêu cầu kích thước không gian `>= (32, 32)` để tránh feature map bị thu về `0` sau 5 lần giảm chiều (`/32`).
3. **Độc lập thư viện:** tự triển khai toàn bộ module/block bằng PyTorch thuần với lazy import `torch`, không gọi `torchvision.models`.

## 9. Lý do giữ Standard Stem cho Baseline

- Giữ nguyên stem chuẩn `7×7 stride=2` + `MaxPool 3×3 stride=2` giúp kiến trúc bám sát ResNet-18 kinh điển của He et al. (2016) cho lần chạy baseline (`RES-04`), không tự ý thay đổi cấu trúc trước khi có số đo thực nghiệm.
- Với ảnh `64×64`, 5 lần giảm chiều (`/2` tại `conv1`, `maxpool`, `layer2`, `layer3`, `layer4`) đưa feature map về `2×2` trước `AdaptiveAvgPool2d((1, 1))`, vẫn giữ được thông tin không gian dương mà không làm vỡ pipeline chuẩn.

## 10. Hạn chế tiềm năng của Standard Stem trên ảnh nhỏ

- Kernel `7×7 stride=2` kèm `MaxPool 3×3 stride=2` nén ngay kích thước ảnh từ `64×64` xuống `16×16` ở ngay phần stem, có thể làm mất một phần chi tiết nét mảnh của chữ Hiragana so với stem `3×3 stride=1` (thường dùng cho ảnh `32×32`/`64×64`).
- Chi phí tham số (`11.20M`) lớn hơn đáng kể so với `MobileNetV3-Small` (`1.57M`), cần theo dõi overfitting và mức tiêu thụ VRAM/thời gian epoch khi train trên Colab T4.

## 11. Model Input / Output Contract

- **Builder API:** `build_model(num_classes: int = 46, in_channels: int = 3, *, zero_init_residual: bool = False)` trong [src/models/resnet18/model.py](../../src/models/resnet18/model.py) (re-export qua `src/models/resnet18/__init__.py`).
- **Config:** [configs/models/resnet18.yaml](../../configs/models/resnet18.yaml) (`name: resnet18`, `variant: resnet18`, `weights: null`).
- **Input:** Tensor `torch.float32` dạng `(B, 3, H, W)` (mặc định `64×64`, `H >= 32`, `W >= 32`), hỗ trợ `batch_size=1` ở chế độ `eval()`.
- **Output:** Raw logits `torch.float32` dạng `(B, 46)`, **không** qua `Softmax`, dùng trực tiếp với `nn.CrossEntropyLoss`.

## 12. Tài liệu tham khảo

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. <https://arxiv.org/abs/1512.03385>
