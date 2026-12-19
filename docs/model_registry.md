# Shared Model Registry (`INT-01`)

## Mục đích

`src/models/registry.py` cung cấp một điểm truy cập thống nhất (single source of truth) để resolve và khởi tạo 4 kiến trúc nhận diện 46 chữ cái Hiragana từ đầu (**train from scratch**, `weights=None`, không tải pretrained weights):

- `resnet18`
- `vgg16`
- `densenet121`
- `mobilenetv3_small` *(hỗ trợ alias `mobilenetv3`)*

## Public API

```python
from src.models.registry import (
    CANONICAL_MODELS,
    build_model,
    get_model_builder,
    list_supported_models,
    normalize_model_name,
    register_model,
    resolve_model_builder,
)
```

- `build_model(name: str, num_classes: int = 46, **kwargs)`: kiểm tra tên model và `num_classes` (`int >= 1`, không nhận `bool`), lazy-load module tương ứng, gọi `build_model(num_classes=num_classes, **kwargs)` và trả về `torch.nn.Module` xuất raw logits `(B, num_classes)` (không `Softmax`).
- `resolve_model_builder(name: str)` *(alias `get_model_builder`)*: trả về callable `build_model` mà chưa khởi tạo model.
- `list_supported_models(include_aliases: bool = False)`: liệt kê danh sách canonical keys (và các alias nếu `include_aliases=True`).
- `register_model(name: str, builder: Callable, overwrite: bool = False)`: cho phép đăng ký builder mới/custom trong test hoặc mở rộng mà không cần sửa `scripts/train.py` hay `src/training/trainer.py`.

## Lazy Loading & Xử lý lỗi

- Import `src.models.registry` **không** eager-import cả 4 module model hay `torch`. Chỉ module của model được yêu cầu mới được import qua `importlib.import_module`.
- Model chưa triển khai trên một branch (ví dụ `NotImplementedError`) không làm hỏng việc import hoặc sử dụng các model đã hoàn thiện khác.
- Tên model không hợp lệ ném `ValueError` kèm danh sách các key và alias được hỗ trợ; `num_classes` không hợp lệ ném `ValueError`.

## Tích hợp với Training & Evaluation

- `scripts/train.py` (`resolve_model_builder`) và `scripts/evaluate.py` tự động gọi `src.models.registry.resolve_model_builder` khi có mặt, không làm thay đổi CLI flags, training loop, checkpoint schema hay metrics schema.

## Ví dụ sử dụng

```python
from src.models.registry import build_model

# Lưu ý: model phải đã được triển khai trên checkout hiện tại
model = build_model("densenet121", num_classes=46)
```

## Lệnh kiểm tra

```powershell
python -m pytest tests/test_model_registry.py -v
```
