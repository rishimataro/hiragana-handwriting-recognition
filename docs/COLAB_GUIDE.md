# Hướng dẫn Google Colab

## Trạng thái

Notebook hiện là khung markdown TODO hợp lệ, chưa có code training. Liên kết Colab trong [README](../README.md) trỏ GitHub `main` và chỉ hoạt động sau khi push notebook. Không có output hoặc checkpoint thực nghiệm.

## Thiết lập runtime

1. Mở notebook setup, chọn runtime GPU bằng giao diện Colab khi tới giai đoạn huấn luyện.
2. Clone repository bằng URL công khai nếu phù hợp, không dán token vào notebook:

```python
!git clone https://github.com/rishimataro/hiragana-handwriting-recognition.git
%cd /content/hiragana-handwriting-recognition
```

3. Kiểm tra Python, `torch.__version__`, `torchvision.__version__`, CUDA/GPU sẵn có. Không mặc định Colab luôn có GPU hoặc cặp phiên bản mong muốn. Nếu repository private, dùng cơ chế xác thực được quản lý và không lưu credential vào output.
4. Xác nhận cặp torch/torchvision qua [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) và [bảng tương thích Torchvision](https://github.com/pytorch/vision#installation). Sau đó cài dependencies cần thiết vào runtime; tránh thay torch đang hoạt động chỉ vì yêu cầu unpinned.
5. Ghi environment thực tế và commit SHA vào run metadata. Từ notebook trong `notebooks/models/` vẫn chuyển working directory về repository root trước khi import `src` hoặc chạy `python -m scripts...`.

`requirements.txt`/`requirements-dev.txt` chưa khóa phiên bản; cặp CPU Windows và CUDA Colab có thể khác. Sau khi xác nhận môi trường, lưu danh sách phiên bản riêng cho mỗi nền tảng trong deliverable run; không tuyên bố compatibility đã được kiểm thử khi chưa làm.

## Google Drive và đường dẫn

Mount qua giao diện/SDK Colab khi người dùng đồng ý truy cập Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Đề xuất thư mục riêng `MyDrive/hiragana-handwriting-recognition/` chứa `data/raw`, `data/processed`, `data/manifests` và `artifacts/`. Đây là ví dụ, không phải đường dẫn đã tồn tại. Không hard-code đường dẫn này trong source; đưa đường dẫn runtime vào config khi config loader được triển khai.

Giữ raw bất biến. Sao chép processed cần dùng sang `/content` để giảm I/O, giữ manifests/mapping/version đồng bộ. Lưu checkpoint định kỳ về Drive và xác minh file hoàn tất trước khi ngắt runtime. Không đặt raw ETL, weights hoặc credentials vào thư mục Git để commit.

## Chạy nghiên cứu khi pipeline đã triển khai

Thứ tự: setup → EDA → preprocessing/manifests chung → notebook model → comparison → inference → final report. Mỗi notebook model chỉ dùng shared split và engine. `--help` hiện có thể mô tả CLI scaffold; lệnh thực thi pipeline còn `NotImplementedError`, chưa có quy trình train runnable.

Trước run kiểm tra dataset version/hash, mapping đủ 46 lớp, split không leakage, `weights=None`, config và dung lượng Drive. Sau run lưu resolved config, environment, metrics và checkpoint theo [protocol](EXPERIMENT_PROTOCOL.md). Không lưu output notebook chứa secrets hoặc ảnh bị hạn chế chia sẻ.
