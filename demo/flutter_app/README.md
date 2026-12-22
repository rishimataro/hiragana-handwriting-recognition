# Hirara — app demo Flutter

App demo theo đề xuất 0001 (`docs/decisions/0001-flutter-demo-app-and-model-serving.md`): vẽ một chữ Hiragana, gửi tới [server suy luận](../server/README.md) để mọi model đang chạy cùng đọc.

## Màn hình

Chỉ có một màn Vẽ: ô vẽ có đường kẻ chữ thập, hoàn tác, xóa. Kết quả gom thành bốn mục xổ xuống ResNet-18, DenseNet-121, MobileNetV3-Small, VGG-16; mỗi mục có model tự dựng và model thư viện (TorchVision), kèm chữ đọc được, top-5 và latency CPU. Model server chưa nạp ghi "Chưa khả dụng". Không cần nhập địa chỉ server: app gọi địa chỉ được đặt lúc build (`API_BASE_URL`, mặc định `localhost`); khi không nối được, app tự dò server cổng 8000 trong cùng mạng Wi-Fi (bản web dùng máy đang phát trang) rồi gửi lại. Nếu mạng có nhiều server cùng chạy, app lấy máy trả lời có địa chỉ đứng trước.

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

## Hai cách dùng trên điện thoại

| Bản APK | Server | Cách lấy |
|---|---|---|
| Bản cloud | Modal, dùng được qua 4G hoặc Wi-Fi bất kỳ | TV04 build với `API_BASE_URL` trỏ tới server Modal và gửi riêng cho nhóm |
| Bản LAN | Laptop chạy server trong cùng Wi-Fi | APK trên GitHub Release, hoặc tự build không cần tham số |

APK trên GitHub Release cố ý chỉ dùng LAN: endpoint cloud chưa có xác thực, nên không phát địa chỉ công khai. Không ghi địa chỉ đó vào repo, issue hay release. Cách deploy: [server/README.md](../server/README.md). Server cloud tự tắt khi không dùng, nên lần nhận dạng đầu tiên có thể mất khoảng 20 giây; hãy nhận dạng thử một lần trước khi trình diễn.

## Cài bản LAN trên điện thoại Android (cho thành viên)

Mỗi thành viên chạy server nhận dạng trên laptop của mình; điện thoại Android cài APK và gọi tới laptop qua cùng mạng Wi-Fi. Model chạy trên laptop (CPU), không chạy trên điện thoại.

### 1. Laptop: dựng môi trường và chép checkpoint (làm một lần)

1. Clone repo và tạo venv Python 3.11+ ở gốc repo:

   ```powershell
   git clone https://github.com/rishimataro/hiragana-handwriting-recognition.git
   cd hiragana-handwriting-recognition
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r demo/server/requirements.txt
   ```

2. Tải `best.pt` chính thức từ Drive nhóm (`Bài tập nhóm/hiragana-handwriting-recognition/artifacts/`) và đặt đúng tên thư mục:

   | Đặt vào | Lấy từ Drive |
   |---|---|
   | `artifacts/demo_checkpoints/densenet121/best.pt` | `densenet121/checkpoints/densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042/best.pt` |
   | `artifacts/demo_checkpoints/resnet18/best.pt` | `resnet18/checkpoints/resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852/best.pt` |
   | `artifacts/demo_checkpoints/mobilenetv3_small/best.pt` | `mobilenetv3/checkpoints/mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt` |
   | `artifacts/demo_checkpoints/vgg16/best.pt` | run `vgg16_exp04_adamw_cosine_s42` (hỏi TV02 hoặc TV04) |
   | `artifacts/demo_checkpoints/densenet121_torchvision/best.pt` | run `densenet121_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261219-0439` |
   | `artifacts/demo_checkpoints/resnet18_torchvision/best.pt` | run `resnet18_etl7-hiragana46-clean-v1_tv-scratch-exp03_s42_20261219-0531` |
   | `artifacts/demo_checkpoints/mobilenetv3_small_torchvision/best.pt` | run `mobilenetv3_small_etl7-hiragana46-clean-v1_tv-scratch-exp04-full30_s42_20261219-0530` |
   | `artifacts/demo_checkpoints/vgg16_torchvision/best.pt` | run `vgg16_etl7-hiragana46-clean-v1_tv-scratch-exp04_s42_20261219-0814` (hỏi TV02 hoặc TV04) |

   Chỉ dùng checkpoint của nhóm (loader giải tuần tự hóa toàn bộ file). Thư mục `artifacts/` không được commit.

### 2. Laptop: chạy server mỗi lần demo

1. Bắt laptop và điện thoại vào **cùng một mạng Wi-Fi** (không dùng mạng khách có chặn thiết bị nói chuyện với nhau).
2. Lấy IP của laptop: chạy `ipconfig`, xem dòng **IPv4 Address** của card Wi-Fi (ví dụ `192.168.1.23`).
3. Chạy server từ gốc repo:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn demo.server.app:app --host 0.0.0.0 --port 8000
   ```

4. Lần đầu Windows hỏi tường lửa: chọn cho phép **Private networks**. Kiểm tra trên trình duyệt điện thoại: mở `http://<IP>:8000/health`, phải thấy trong `models` đủ các key có checkpoint.

### 3. Điện thoại: tải và cài APK qua Wi-Fi

TV04 build APK một lần (`flutter build apk --release`, file `build/app/outputs/flutter-apk/app-release.apk`) và phát file cho nhóm theo một trong hai cách:

- **Qua Wi-Fi:** trên máy có file APK, chạy

  ```powershell
  .\.venv\Scripts\python.exe -m http.server 8765 --bind 0.0.0.0 --directory demo/flutter_app/build/app/outputs/flutter-apk
  ```

  rồi trên điện thoại mở Chrome tới `http://<IP máy đó>:8765/app-release.apk`.
- **Qua Drive nhóm:** tải `app-release.apk` từ Drive về điện thoại.

Cài: mở file vừa tải, cho phép **Cài ứng dụng không rõ nguồn gốc** cho Chrome/Files khi Android hỏi, rồi chọn Cài đặt. Play Protect có thể cảnh báo vì APK không qua Play Store và ký bằng khóa debug; chọn vẫn cài. Chỉ cài APK do nhóm phát.

### 4. Dùng app

1. Mở app **Hirara**. App tự tìm server trong cùng Wi-Fi khi nhận dạng lần đầu.
2. Vẽ một chữ, chạm **Nhận dạng**: mỗi model trả về chữ đọc được, top-5 và thời gian chạy.

### Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Không kết nối được server nhận dạng" | Server chưa chạy hoặc sai IP; kiểm tra `http://<IP>:8000/health` trên điện thoại. IP laptop đổi khi đổi mạng |
| `/health` không mở được từ điện thoại | Tường lửa Windows chặn cổng 8000 hoặc Wi-Fi tách thiết bị; cho phép Python qua tường lửa (Private) hoặc dùng hotspot điện thoại |
| `/health` trả `"models": []`, nhận dạng báo 503 | Thiếu `best.pt` hoặc sai tên thư mục ở bước 1.2; xem cảnh báo trong log server |
| Server dừng khi khởi động | Checkpoint không khớp model hoặc dataset; chép lại đúng file trong bảng trên |
| Không cài được APK | Bật cho phép cài từ nguồn không rõ cho ứng dụng đang mở file |

Build lại APK (cần Flutter và Android SDK): `cd demo/flutter_app; flutter build apk --release`. Bản LAN không cần `--dart-define`, vì app tự dò server; bản cloud thêm `--dart-define=API_BASE_URL=<địa chỉ server>`.

## Kiểm thử

```powershell
flutter analyze
flutter test
```

Test dùng `MockClient`, không gọi server thật. Test widget kiểm tra các luồng: chưa vẽ, có đồng thuận (kể cả thứ tự thẻ khi server trả lộn xộn), không đồng thuận, lỗi server, vẽ nét dọc không làm cuộn trang.

## Chưa có

- Tải ảnh, bản iOS, chạy model trên thiết bị, chế độ luyện viết, lưu địa chỉ server giữa các lần mở app.
