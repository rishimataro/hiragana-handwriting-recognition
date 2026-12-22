# Server suy luận cho app demo

Lớp FastAPI mỏng phục vụ [app Flutter](../flutter_app/README.md): `POST /predict` nhận một ảnh và chạy qua mọi model đã nạp.

Load checkpoint và tiền xử lý ảnh do INT-02 (`src/inference/predictor.py`) đảm nhận: dùng lại checkpoint loader TRAIN-03, registry INT-01, tiền xử lý DATA-04 và `label_mapping.json`, nên ảnh được xử lý giống hệt lúc đánh giá. Khi không có checkpoint nào, server vẫn khởi động được, nhưng `/predict` trả `503`.

## Chạy

Từ thư mục gốc repo:

```powershell
pip install -r requirements.txt -r demo/server/requirements.txt   # torch theo pytorch.org trước
# Mặc định đọc artifacts/demo_checkpoints/<model_key>/best.pt (đã bị .gitignore)
# $env:CHECKPOINT_DIR = "D:\checkpoints"
uvicorn demo.server.app:app --port 8000
```

Model key: `densenet121`, `resnet18`, `mobilenetv3_small`, `vgg16` và bản thư viện `<key>_torchvision` của từng model (checkpoint train từ đầu bằng `torchvision.models`, cần cài `torchvision`). Model nào thiếu `best.pt` sẽ bị bỏ qua, và server ghi cảnh báo vào log.

## API

- `GET /health` → `{"status": "ok", "models": [...]}`
- `POST /predict` (multipart): `image` (bắt buộc, ≤ 2 MB), `models` (tùy chọn, các key cách nhau bằng dấu phẩy), `top_k` (1..10, mặc định 5).
  Trả về `{"predictions": [{"model_key", "pred_id", "char", "romaji", "latency_ms", "topk": [{"id", "char", "score"}]}]}`.
  Lỗi: `422` (ảnh không đọc được, ảnh trống, `top_k` sai, model lạ), `413` (ảnh quá 2 MB), `503` (chưa nạp model).

`score` là softmax, chưa hiệu chỉnh. Server không lưu ảnh người dùng gửi lên.

## Checkpoint

Chép `best.pt` chính thức của từng model từ Drive nhóm vào `artifacts/demo_checkpoints/<model_key>/best.pt`. MobileNetV3 dùng run EXP-04, không dùng EXP-07.

Loader TRAIN-03 giải tuần tự hóa toàn bộ file (pickle, `weights_only=False`), nên chỉ nạp checkpoint do nhóm tạo. Loader kiểm tra `model_key` và `dataset_version` khớp với mapping, rồi nạp trọng số với `strict=True`; sai một trong hai thì server dừng khi khởi động thay vì chạy với model sai.

## Kiểm thử

```powershell
pip install -r demo/server/requirements.txt pytest httpx
pytest demo/server
```

Test dùng predictor giả, không cần torch hay checkpoint. CI của repo chỉ quét `tests/`, nên không chạy các test này.

## Chạy trên cloud (Modal)

Chạy từ gốc repository. Endpoint sau khi deploy là công khai; checkpoint nằm trong Volume riêng của workspace.

```powershell
.\.venv\Scripts\python.exe -m pip install modal
.\.venv\Scripts\modal.exe setup
.\.venv\Scripts\python.exe demo\server\slim_checkpoints.py
$env:PYTHONUTF8=1; Get-ChildItem artifacts\deploy_checkpoints -Directory | ForEach-Object { .\.venv\Scripts\modal.exe volume put --force hirara-checkpoints "$($_.FullName)\best.pt" "/$($_.Name)/best.pt" }
.\.venv\Scripts\modal.exe deploy demo\server\modal_app.py
```

Build app trỏ tới địa chỉ Modal in ra: `flutter build apk --release --dart-define=API_BASE_URL=https://<địa-chỉ>.modal.run`. Lần gọi đầu sau khi server ngủ sẽ chậm.
