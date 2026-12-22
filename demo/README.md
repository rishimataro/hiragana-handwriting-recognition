# Demo Hirara

Vẽ một chữ Hiragana và xem tám model (bốn tự dựng, bốn TorchVision) cùng nhận dạng.

- [server/](server/README.md): server suy luận FastAPI, dùng `src/inference/predictor.py` và preprocessing đã chốt; chạy trên máy cá nhân hoặc deploy lên Modal.
- [flutter_app/](flutter_app/README.md): app Flutter cho web và Android.

Notebook [08_inference_demo](../notebooks/08_inference_demo.ipynb) là phương án chạy không cần app.
