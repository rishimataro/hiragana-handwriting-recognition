# Server suy luận cho app demo

Lớp FastAPI mỏng phục vụ [app Flutter](../flutter_app/README.md): `POST /predict` nhận một ảnh và chạy qua mọi model đã nạp.

Server **không** tự load checkpoint hay tiền xử lý ảnh. Hai việc đó thuộc INT-02 (`src/inference/predictor.py`, TV01). Khi chưa có INT-02, server vẫn khởi động được, nhưng `/predict` trả `503`.

## Chạy

Từ thư mục gốc repo:

```powershell
pip install -r demo/server/requirements.txt
$env:CHECKPOINT_DIR = "D:\checkpoints"   # chứa <model_key>/best.pt
uvicorn demo.server.app:app --port 8000
```

Model key: `densenet121`, `resnet18`, `mobilenetv3_small`, `vgg16`. Model nào thiếu `best.pt` sẽ bị bỏ qua, và server ghi cảnh báo vào log.

## API

- `GET /health` → `{"status": "ok", "models": [...]}`
- `POST /predict` (multipart): `image` (bắt buộc, ≤ 2 MB), `models` (tùy chọn, các key cách nhau bằng dấu phẩy), `top_k` (1..10, mặc định 5).
  Trả về `{"predictions": [{"model_key", "pred_id", "char", "romaji", "latency_ms", "topk": [{"id", "char", "score"}]}]}`.
  Lỗi: `422` (ảnh không đọc được, ảnh trống, `top_k` sai, model lạ), `413` (ảnh quá 2 MB), `503` (chưa nạp model).

`score` là softmax, chưa hiệu chỉnh. Server không lưu ảnh người dùng gửi lên.

## Hợp đồng cần từ INT-02

```python
from src.inference.predictor import load_predictor

predictor = load_predictor(model_key: str, checkpoint_path: Path)
predictor.predict(image: PIL.Image.Image, top_k: int) -> list[TopK]  # TopK(id, char, score), xếp giảm dần
```

`predict` phải tự chạy tiền xử lý DATA-04 (giống lúc đánh giá) và đọc checkpoint an toàn (`weights_only=True`). Nếu TV01 chọn interface khác, chỉ cần sửa `load_predictors()` trong `app.py`.

## Kiểm thử

```powershell
pip install -r demo/server/requirements.txt pytest httpx
pytest demo/server
```

Test dùng predictor giả, không cần torch hay checkpoint. CI của repo chỉ quét `tests/`, nên không chạy các test này.
