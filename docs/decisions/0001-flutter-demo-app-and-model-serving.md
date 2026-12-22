# 0001 — Ứng dụng demo Flutter và phục vụ bốn mô hình qua inference API

- **Trạng thái:** Proposed. TV04 đã triển khai (xem mục 11); nhóm chưa xác nhận.
- **Ngày:** 19/12/2026
- **Người đề xuất:** TV04 @rishimataro
- **Cần xác nhận:** TV01 @nguyenthuylinh05 (owner INT-02..06, FINAL-04), TV02, TV03
- **Liên quan:** INT-02 #50, INT-03 #51, INT-04 #52, INT-05 #53, INT-06 #54, FINAL-04 #58, FINAL-08 #62

## 1. Bối cảnh

Repo đã có bốn model train from scratch, registry dùng chung (INT-01) và preprocessing DATA-04. Preprocessing này tự đảo polarity về `bright_foreground`, crop theo nét bằng Otsu, đệm vuông `margin_ratio=0.12` và resize bilinear về 64×64. Kết quả test chính thức (split `test`, N=2.415) hiện có:

| Model | Accuracy | Macro F1 | Lỗi | Params | Weights (MB) | Median latency T4, batch 32 | Nguồn |
|---|---:|---:|---:|---:|---:|---:|---|
| DenseNet-121 | 99.6273% | 99.6264% | 9 | 7.001.006 | 27.28 | 24.99 ms | `artifacts/metrics/mobilenetv3_densenet121_final_inputs/densenet121/` |
| ResNet-18 | 99.2961% | 99.2943% | 17 | 11.200.110 | 42.80 | 3.47 ms | Mô tả PR #133 (Draft, chưa merge) |
| MobileNetV3-Small | 98.9234% | 98.9207% | 26 | 1.565.006 | 6.10 | 6.74 ms | `artifacts/metrics/mobilenetv3_final_test/` |
| VGG-16 | 98.80% | 98.80% | 29 | chưa có | chưa có | chưa có | `docs/tasks/VGG-06.md` |

Số của ResNet-18 và VGG-16 chưa có `metrics.json`/`benchmark.json` trong repo. App chỉ được hiển thị các số này sau khi owner cung cấp artifact gốc. Latency đo trên GPU T4 với batch 32, nên chỉ so sánh được giữa các model đo cùng điều kiện, không phải latency của một ảnh khi demo.

Backlog EP09-02 ghi “không web/backend trong phạm vi này”, còn INT-06 (Gradio) là P2 tùy chọn. Đề xuất này mở rộng phạm vi, nên cần nhóm đồng ý trước khi làm.

## 2. Quyết định đề xuất

Xây **app Flutter** (web và Android) làm giao diện demo. Ứng dụng gọi một **inference API Python** (FastAPI) đóng gói bốn model, triển khai trên một dịch vụ CPU miễn phí. Inference chạy ở server, dùng đúng `src.inference.predictor` (INT-02) và preprocessing DATA-04. Client không tự tiền xử lý ảnh.

```text
Flutter app (web/Android)
  ├─ vẽ hoặc tải ảnh → PNG thô
  └─ HTTPS JSON ──► FastAPI (demo/server/app.py)
                      ├─ src.data.preprocessing (DATA-04)
                      ├─ src.inference.predictor (INT-02) → registry (INT-01)
                      ├─ 4 file weights-only (tải lúc build, không có trong Git)
                      └─ đọc frozen metrics.json/benchmark.json của 4 model
```

### Lý do chọn

1. **Một nguồn sự thật cho preprocessing.** Tensor lúc demo trùng tensor lúc đánh giá; không phải viết lại Otsu/crop/resize bằng Dart.
2. **Không phải chuyển đổi model.** Không cần ONNX/TFLite cho cả bốn kiến trúc, không phải kiểm chứng độ lệch số học sau chuyển đổi.
3. **Tận dụng code đã có:** registry, predictor, `scripts/compare_models.py` (EVAL-05) đã gộp metrics thành `comparison_table.json`.
4. **Flutter build được cả web lẫn APK** từ một codebase, máy local đã có Flutter 3.35.6 / Dart 3.9.2.

### Phương án đã cân nhắc

| Phương án | Ưu điểm | Nhược điểm | Kết luận |
|---|---|---|---|
| A. Flutter + FastAPI (đề xuất) | Dùng lại preprocessing/predictor; bốn model cùng một interface | Cần hosting; cold start; phụ thuộc mạng | Chọn |
| B. On-device: ONNX/TFLite trong Flutter | Chạy offline; minh họa được ưu thế của MobileNet trên thiết bị | Phải viết lại preprocessing bằng Dart, chuyển đổi và kiểm chứng 4 model, VGG nặng | Chỉ làm thêm cho MobileNetV3 nếu còn thời gian |
| C. Chỉ Gradio (INT-06) | Nhanh, Python thuần | Không phải Flutter; giao diện so sánh hạn chế | Giữ làm phương án dự phòng của TV01 |

## 3. Chức năng demo

### Bắt buộc (MVP)

1. **Vẽ và nhận dạng:** canvas vẽ tay (chỉnh độ dày nét, Undo, Xóa); tải ảnh từ máy hoặc chụp bằng camera trên Android.
2. **So sánh bốn model trên cùng một ảnh:** mỗi model một thẻ kết quả, gồm:
   - ký tự dự đoán và romaji;
   - top-5 kèm điểm softmax, ghi rõ “điểm softmax, chưa hiệu chỉnh”;
   - thời gian suy luận server-side, CPU, batch 1;
   - huy hiệu “đồng thuận” khi cả 4 model cùng top-1.

Cập nhật 2026-12-19: bảng chỉ số chính thức và trang nguồn gốc đã bỏ khỏi app vì không phù hợp để báo cáo; số liệu chính thức chỉ trình bày trong báo cáo của từng model. App chỉ còn màn Vẽ và nhận dạng.

### Mở rộng (nếu còn thời gian)

5. **Chi tiết model:** lưới 46 ký tự theo Gojūon tô màu theo F1 từng lớp (`per_class_metrics.csv`), các cặp nhầm lẫn nhiều nhất (`confused_pairs.csv`).
6. **Chế độ luyện viết:** app đưa ra một ký tự, người dùng viết, cả bốn model chấm top-1. Hợp để trình diễn trên lớp.
7. **On-device MobileNetV3** (phương án B) để so sánh latency khi chạy offline với khi gọi server.

### Hai loại chỉ số phải tách bạch

| Loại | Nguồn | Ý nghĩa |
|---|---|---|
| Chỉ số chính thức | `metrics.json`, `benchmark.json` đã đóng băng, test N=2.415 | Dùng để so sánh và trình bày trong báo cáo |
| Chỉ số trực tiếp | Từng request khi demo | Chỉ minh họa; ảnh vẽ tay khác phân phối ETL7, không dùng làm accuracy |

## 4. Hợp đồng API (bản nháp)

| Endpoint | Mô tả |
|---|---|
| `GET /health` | Trạng thái, commit nguồn, danh sách model đã load |
| `GET /labels` | 46 nhãn: `id`, ký tự, romaji (từ `data/manifests/label_mapping.json`) |
| `GET /models` | Mỗi model: `model_key`, run ID, metrics và benchmark chính thức, trạng thái artifact (`ok` / `missing`) |
| `POST /predict` | Input: ảnh PNG/JPEG (multipart), `models` (mặc định cả 4), `top_k` (1–10, mặc định 5). Output: mỗi model có `pred_id`, `char`, `romaji`, `topk[{id,char,score}]`, `latency_ms`; lỗi ảnh rỗng/hỏng trả 422 với thông báo rõ |

Server giới hạn kích thước ảnh (ví dụ 2 MB) và định dạng, không lưu ảnh người dùng, không fallback sang model khác khi thiếu artifact (theo AC INT-02).

## 5. Triển khai

- **Server:** Docker image `python:3.13-slim` + torch CPU. Ứng viên: Hugging Face Spaces (Docker, CPU miễn phí) hoặc Render. Weights được export từ `best.pt` thành **state_dict weights-only**, load bằng `torch.load(..., weights_only=True)`; được đưa vào image lúc build từ kho riêng của nhóm, không commit vào Git.
- **Client:** Flutter web lên GitHub Pages / Firebase Hosting; Android build APK debug/release để demo trực tiếp.
- **Cấu hình:** URL API truyền qua `--dart-define=API_BASE_URL=...`, không hard-code.
- **Cấu trúc repo đề xuất:** `demo/server/` (FastAPI, Dockerfile, tests) và `demo/flutter_app/` (Flutter). Gói Flutter: `http`, `fl_chart`, `image_picker`; canvas vẽ bằng `CustomPainter` có sẵn.

## 6. Kiểm thử

- **Server:** pytest với model giả đăng ký qua `register_model`, ảnh fixture nhỏ tự tạo (không dùng ảnh ETL7). Kiểm tra schema `/predict`, top-k, lỗi ảnh rỗng/hỏng, artifact thiếu.
- **Flutter:** widget test với API mock (thẻ kết quả, bảng so sánh, trạng thái lỗi/đang tải); `flutter analyze`.
- **E2E smoke:** gọi API thật với 4 model trên vài ảnh vẽ tay; bằng chứng đưa vào FINAL-04.
- **CI:** thêm job `flutter analyze && flutter test` và pytest cho server, không làm thay đổi job scaffold hiện có.

## 7. Rủi ro và ràng buộc

| Rủi ro | Xử lý |
|---|---|
| **Giấy phép ETL7:** dữ liệu ETL bị hạn chế phân phối lại | Không đóng gói hay hiển thị ảnh ETL7 trong app/công khai; mẫu demo do nhóm tự vẽ |
| Ảnh vẽ tay khác phân phối dữ liệu train (độ dày nét, chống răng cưa) | Cho chỉnh độ dày nét; ghi chú trên UI; không dùng kết quả live làm accuracy |
| Cold start / RAM của gói hosting miễn phí với 4 model (~85 MB weights + torch) | Load tất cả model lúc khởi động; đo thời gian khởi động; cho phép chọn bớt model |
| Endpoint công khai | Không có dữ liệu cá nhân, không lưu ảnh, giới hạn kích thước/tần suất; chỉ công bố URL khi nhóm đồng ý (AC INT-06) |
| Trùng phạm vi với TV01 (INT-02..06, FINAL-04) | Cần phân công lại trước khi code (mục 8) |
| Số của ResNet-18/VGG-16 chưa có artifact chuẩn | Hiển thị `missing` cho đến khi owner bàn giao `metrics.json`/`benchmark.json` |

## 8. Việc cần nhóm quyết định

1. Có chấp nhận mở rộng phạm vi (backend + Flutter) so với EP09-02 không?
2. Phân công đề xuất: TV01 giữ INT-02 (predictor) và INT-04 (bốn artifact); TV04 làm server `demo/server` và app Flutter; TV02/TV03 bàn giao `metrics.json`, `benchmark.json`, `per_class_metrics.csv` và weights-only của VGG-16/DenseNet-121.
3. Chọn nơi hosting (Hugging Face Spaces hay Render) và nơi lưu weights riêng cho bước build.
4. Có làm chế độ luyện viết và on-device MobileNetV3 không.

## 9. Lộ trình (sau khi được duyệt)

1. INT-02 predictor merge vào develop (dependency bắt buộc).
2. `demo/server`: `/health`, `/labels`, `/models`, `/predict` + tests; export weights-only của 4 model.
3. `demo/flutter_app`: màn hình Vẽ và nhận dạng; widget tests.
4. Deploy server và web; smoke E2E 4 model; cập nhật FINAL-04.
5. Mở rộng: chi tiết model, luyện viết, on-device MobileNetV3.

## 10. Hệ quả nếu được chấp nhận

Cần cập nhật `docs/ARCHITECTURE.md` (thêm thư mục `demo/`), `docs/BACKLOG.md` (EP09-02), `requirements` của server và CI. Gradio (INT-06) trở thành phương án dự phòng.

## 11. Tình trạng triển khai (22/12/2026)

Những điểm khác với đề xuất ban đầu; khi hai phần mâu thuẫn, lấy mục này:

- App tên **Hirara**, một màn vẽ và nhận dạng, chạy tám model (bốn tự dựng, bốn TorchVision). Không hiển thị số liệu test, không có nút nhập địa chỉ server, chưa có tải ảnh.
- API gồm `GET /health` và `POST /predict`; chưa làm `/labels` và `/models`.
- Server deploy trên Modal (2 CPU, 4 GB RAM, tối đa một container), checkpoint nằm trong Volume riêng. Phương án dự phòng là chạy server trên laptop, app tự dò trong cùng Wi-Fi.
- Endpoint chưa có xác thực và giới hạn tần suất. Vì vậy APK trên GitHub Release chỉ dùng LAN; bản trỏ tới cloud gửi riêng cho nhóm.
- CI chưa chạy test của `demo/server` và Flutter; hiện chạy tay trước khi merge.
