# Hướng dẫn Google Colab

## Trạng thái

Nhóm đã có setup dùng chung, data/training/evaluation và kết quả Colab T4 của MobileNetV3/DenseNet. Trạng thái từng model, checkpoint và bằng chứng ở [HANDOFF](../HANDOFF.md); mức sẵn sàng của cả bốn thành viên được tổng hợp tại [ENV-03](environment_readiness.md), chưa mặc định hoàn tất từ một runtime chạy được. Liên kết Colab trong README thường mở bản trên `main`; dùng đúng SHA/branch của task, không lưu thẳng về main.

Gitflow và task/handoff theo [GIT_WORKFLOW.md](GIT_WORKFLOW.md), [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md). Mỗi runtime có môi trường riêng; cài thư viện trong notebook khác không tự cài cho runtime hiện tại.

## Thiết lập runtime

1. Chọn runtime CPU/GPU phù hợp bằng giao diện Colab; chuẩn bị môi trường theo ENV-01, không giả định GPU luôn sẵn.
2. Sau khi admin tạo develop, clone đúng branch nguồn vào thư mục runtime mới, không dán token vào notebook. Ví dụ tạo branch cho task MNV-02:

```python
!git clone --branch develop https://github.com/rishimataro/hiragana-handwriting-recognition.git /content/hiragana-work
%cd /content/hiragana-work
!git switch -c feature/mnv-02-config
```

Branch MNV-02 ở trên là ví dụ của TV04, không phải branch đã tạo. Nếu branch task đã có trên remote, clone `--branch feature/mnv-02-config` và bỏ lệnh `switch -c`. Nếu develop chưa được tạo, theo hướng dẫn chuyển đổi trong Gitflow; không tự đổi base hoặc tạo lại repo. Nếu thư mục runtime đích đã tồn tại, kiểm tra trạng thái/commit và dùng checkout mới nếu cần; không xóa checkout có việc chưa lưu.

3. Kiểm tra Python, `torch.__version__`, `torchvision.__version__`, CUDA/GPU sẵn có. Không mặc định Colab luôn có GPU hoặc cặp phiên bản mong muốn. Nếu repository private, dùng cơ chế xác thực được quản lý và không lưu credential vào output.
4. Xác nhận cặp torch/torchvision qua [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) và [bảng tương thích Torchvision](https://github.com/pytorch/vision#installation). Sau đó cài dependencies cần thiết vào runtime; tránh thay torch đang hoạt động chỉ vì yêu cầu unpinned.
5. Ghi environment thực tế và commit SHA vào run metadata. Từ notebook trong `notebooks/models/` vẫn chuyển working directory về repository root trước khi import `src` hoặc chạy `python -m scripts...`.

`requirements.txt`/`requirements-dev.txt` chưa khóa phiên bản; cặp CPU Windows và CUDA Colab có thể khác. Sau khi xác nhận môi trường, lưu danh sách phiên bản riêng cho mỗi nền tảng trong deliverable run; không tuyên bố compatibility đã được kiểm thử khi chưa làm.

## Dùng setup chung trên feature branch

Module hiện tại có `setup_repo_and_packages()` gọi `git pull origin main` trên checkout đã tồn tại; `setup_environment()` còn có thể cài package, mount Drive và tải dataset mặc định. Không gọi các hàm điều phối đó trên feature checkout đang chỉnh sửa hoặc run đã khóa commit, vì có thể thay đổi nguồn ngoài ý muốn.

Sau khi đã chọn checkout đúng branch và thiết lập dependencies bằng quy trình ENV-01, có thể gọi riêng các bước kiểm tra/seed không pull Git hoặc tải dữ liệu:

```python
from notebooks.environment_setup import check_hardware, seed_everything

hardware = check_hardware()
seed_everything(42)
```

Import từ repository root `/content/hiragana-work`. Không tải lại module setup từ `raw.../main` khi muốn kiểm chứng phiên bản code trên feature/commit khác; dùng file của chính checkout đang chạy. Nếu cần thay đổi bootstrap để hỗ trợ Gitflow, phối hợp owner ENV-01/02 qua PR, không tự sửa trong notebook mỗi người.

## Lưu code và notebook

- File `.py` sửa trong checkout: stage đúng file task, kiểm tra diff, commit/push feature theo quyền được giao, mở PR vào develop.
- Notebook đang mở trong giao diện Colab không tự thuộc checkout vừa clone. Dùng Save a copy in GitHub và chọn đúng repository, feature branch, đường dẫn `notebooks/...`; hoặc tải `.ipynb` về rồi đặt đúng đường dẫn trong checkout trước khi stage.
- Kiểm tra diff và outputs trước PR; không để token, dữ liệu hạn chế phân phối hoặc logs/results giả trong notebook.
- Tránh vừa Save to GitHub vừa sửa cùng notebook qua Git CLI trong một thời điểm. Sau khi lưu từ giao diện, checkout local có thể cũ hơn remote; fetch/đối chiếu rồi cập nhật khi sạch, không force push.

## Khóa commit cho một run

Run chính thức dùng commit đã thống nhất, working tree sạch và config/mapping/split đúng version. Sau khi chọn đúng commit trên checkout dành riêng cho run, có thể tách khỏi branch để tránh cập nhật nhầm:

```python
!git status --short
# Chỉ tiếp tục nếu không còn thay đổi chưa commit:
!git switch --detach
!git rev-parse HEAD
```

Ghi SHA in ra vào metadata của run. Không pull, checkout hoặc sửa source trong lúc training; muốn thử code mới thì dừng/chốt run cũ hoặc dùng checkout/runtime khác. Không tạo kết quả chính thức từ commit scaffold chưa có pipeline; đây là quy trình cho khi tính năng tương ứng đã được triển khai.

## Google Drive và đường dẫn

Mount qua giao diện/SDK Colab khi người dùng đồng ý truy cập Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Đề xuất thư mục riêng `MyDrive/hiragana-handwriting-recognition/` chứa `data/raw`, `data/processed`, `data/manifests` và `artifacts/`. Đây là ví dụ, không phải đường dẫn đã tồn tại. Không hard-code đường dẫn này trong source; đưa đường dẫn runtime vào config khi config loader được triển khai.

Giữ raw bất biến. Sao chép processed cần dùng sang `/content` để giảm I/O, giữ manifests/mapping/version đồng bộ. Lưu checkpoint định kỳ về Drive và xác minh file hoàn tất trước khi ngắt runtime. Không đặt raw ETL, weights hoặc credentials vào thư mục Git để commit.

## Chạy nghiên cứu khi pipeline đã triển khai

Thứ tự: setup → EDA → preprocessing/manifests chung → notebook model → comparison → inference → final report. Mỗi notebook model chỉ dùng shared split và engine. `scripts.train`, `scripts.evaluate` và `scripts.compare_models` đã triển khai; inference/registry và một số model còn chờ owner. Không chạy lại EDA, full training hoặc final test chỉ để xác minh ENV-03; dùng synthetic preflight và artifact probe riêng theo báo cáo readiness.

Trước run kiểm tra dataset version/hash, mapping đủ 46 lớp, split không leakage, `weights=None`, config và dung lượng Drive. Sau run lưu resolved config, environment, metrics và checkpoint theo [protocol](EXPERIMENT_PROTOCOL.md). Không lưu output notebook chứa secrets hoặc ảnh bị hạn chế chia sẻ.
