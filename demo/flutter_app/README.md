# Hiragana 46 — app demo Flutter

App demo theo đề xuất 0001 (`docs/decisions/0001-flutter-demo-app-and-model-serving.md`, [PR #138](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/138)): vẽ một chữ Hiragana, gửi tới server suy luận để cả 4 model cùng đọc, và xem bảng so sánh số liệu test đã đóng băng.

## Ba màn hình

- **Vẽ:** ô vẽ có đường kẻ chữ thập, hoàn tác/xóa. Mỗi model có một thẻ: chữ đọc được, top-5 điểm softmax (chưa hiệu chỉnh) và latency CPU. Con dấu son chỉ hiện khi tất cả model cùng đọc ra một chữ.
- **So sánh:** accuracy cao nhất, ít tham số nhất, latency nhỏ nhất; biểu đồ số ảnh sai tính từ 0; bảng Accuracy, Macro P/R/F1, số lỗi, params, kích thước weights, latency T4. Ô thiếu dữ liệu hiện `—` kèm ghi chú.
- **Nguồn gốc:** phiên bản dataset, SHA-256 của split, run ID, epoch checkpoint và đường dẫn artifact của từng model.

## Chạy

Yêu cầu Flutter 3.35+ (Dart 3.9+).

```powershell
cd demo/flutter_app
flutter pub get
flutter run -d chrome --dart-define=API_BASE_URL=http://localhost:8000
```

Build web tĩnh (đầu ra nằm ở `build/web`):

```powershell
flutter build web --release --dart-define=API_BASE_URL=https://<server>
```

Khi chưa có server suy luận, màn Vẽ báo không kết nối được. Màn So sánh và Nguồn gốc vẫn chạy được vì dùng số liệu đóng gói sẵn.

## Số liệu chính thức

File `assets/metrics/official_metrics.json` được sinh từ artifacts, không gõ tay:

```powershell
python demo/flutter_app/tool/build_official_metrics.py
```

Chạy lệnh này từ thư mục gốc repo. Hiện file có DenseNet-121 và MobileNetV3-Small (đủ `metrics.json` và `benchmark.json`). VGG-16 chỉ có metrics lấy từ `docs/tasks/VGG-06.md`. ResNet-18 đang chờ bàn giao. Khi owner công bố artifacts, thêm đường dẫn vào script rồi chạy lại.

## Kiểm thử

```powershell
flutter analyze
flutter test
```

Test dùng `MockClient`, không gọi server thật. Test widget kiểm tra các luồng: chưa vẽ, có đồng thuận, không đồng thuận, lỗi server, màn So sánh và Nguồn gốc. `test/official_metrics_test.dart` kiểm tra file metrics nhất quán (đủ 4 model, cùng split, số lỗi khớp accuracy).

## Chưa có

- Server suy luận `POST /predict` (INT-02 predictor, TV01) và checkpoint trên server.
- Tải ảnh, bản Android (tạo lại bằng `flutter create --platforms android .`), chạy model trên thiết bị, lưới F1 theo 46 lớp, chế độ luyện viết.
