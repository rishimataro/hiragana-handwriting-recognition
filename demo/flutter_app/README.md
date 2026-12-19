# Hiragana 46 — app demo Flutter

App demo theo đề xuất 0001 (`docs/decisions/0001-flutter-demo-app-and-model-serving.md`): vẽ một chữ Hiragana, gửi tới [server suy luận](../server/README.md) để mọi model đang chạy cùng đọc.

## Màn hình

Chỉ có một màn Vẽ: ô vẽ có đường kẻ chữ thập, hoàn tác và xóa. Mỗi model có một thẻ gồm chữ đọc được, top-5 điểm softmax (chưa hiệu chỉnh) và latency CPU. Con dấu son chỉ hiện khi tất cả model cùng đọc ra một chữ. Thẻ xếp theo thứ tự cố định DenseNet-121, ResNet-18, MobileNetV3-Small, VGG-16; model nào server chưa nạp thì không có thẻ.

Số liệu test chính thức không nằm trong app; xem báo cáo của từng model.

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

Mở trên điện thoại cùng mạng Wi-Fi: build với `API_BASE_URL=http://<IP máy tính>:8000`, phục vụ `build/web` trên `0.0.0.0`, chạy server với `--host 0.0.0.0` và cho phép hai cổng qua Windows Firewall.

Khi chưa có server suy luận, màn Vẽ báo không kết nối được.

## Kiểm thử

```powershell
flutter analyze
flutter test
```

Test dùng `MockClient`, không gọi server thật. Test widget kiểm tra các luồng: chưa vẽ, có đồng thuận (kể cả thứ tự thẻ khi server trả lộn xộn), không đồng thuận, lỗi server.

## Chưa có

- Tải ảnh, bản Android (tạo lại bằng `flutter create --platforms android .`), chạy model trên thiết bị, chế độ luyện viết.
