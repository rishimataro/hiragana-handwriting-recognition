# Quy trình GitHub–Colab & Lưu trữ Bền vững (`ENV-02`)

Tài liệu chuẩn cho cả 4 thành viên (`TV01`–`TV04`) khi phát triển, kiểm thử và huấn luyện các mô hình (`resnet18`, `vgg16`, `densenet121`, `mobilenetv3_small`) trên **Google Colab** kết hợp **Google Drive** và **GitHub**.

---

## 1. Phân tách Source Code, Dataset và Artifacts

| Thành phần | Vị trí trên Colab Runtime / Drive | Lưu bền vững? | Ghi chú |
|---|---|---|---|
| **Source code (Git repo)** | `/content/hiragana-handwriting-recognition` *(SSD runtime-local)* | Không (đồng bộ qua GitHub) | **Không** clone/pull Git chung trong thư mục Drive nhóm để tránh xung đột `.git` giữa các thành viên |
| **Dataset nén (`etl7_hiragana46_clean_v1.zip`)** | `<team_drive_root>/data/processed/etl7_hiragana46_clean_v1.zip` | Có (trên Drive) | Bản sạch dùng chung (`DATA-08`); không sửa đổi, không commit |
| **Dataset giải nén (cache đọc nhanh)** | `/content/.etl7_cache/etl7_hiragana46_clean_v1` *(SSD runtime-local)* | Không (giải nén lại từ zip khi runtime mới) | Tránh nghẽn I/O và rớt file của Google Drive FUSE |
| **Frozen manifests & mapping** | `data/manifests/{train,validation,test}.csv`, `label_mapping.json`, `dataset_v1_release.json` | Có (trong Git) | Dùng chung cho cả 4 mô hình (`11,270 / 2,415 / 2,415`, 46 lớp) |
| **Artifacts theo từng mô hình** | `<team_drive_root>/artifacts/<model_key>/` | Có (trên Drive) | Cô lập theo `<model_key>` (`resnet18`, `vgg16`, `densenet121`, `mobilenetv3_small`) |

---

## 2. Quy trình Checkout Source từ GitHub trên Colab

1. **Bật GPU trước khi chạy:** `Runtime → Change runtime type → T4 GPU`.
2. **Clone đúng branch/commit vào SSD runtime-local (`/content`):**

```bash
git clone --branch <feature-branch> https://github.com/rishimataro/hiragana-handwriting-recognition.git /content/hiragana-handwriting-recognition
cd /content/hiragana-handwriting-recognition
# Nếu cần khóa chính xác commit SHA:
git checkout <commit-sha>
git rev-parse HEAD
```

3. **Lưu ý an toàn:**
   - **Không** chạy `setup_repo_and_packages()` với `pull_main=True` trên checkout đang chạy feature branch (vì hàm này có thể `git pull origin main` làm thay đổi nguồn ngoài ý muốn).
   - **Không** nhúng Personal Access Token (PAT) hoặc mật khẩu vào URL clone hay cell output.
   - Ghi lại `git rev-parse HEAD` vào metadata của mọi lần chạy.

---

## 3. Mount Google Drive & Cấu hình `data_root` / `output_root`

- Thư mục nhóm dùng chung: **`Bài tập nhóm`** (chứa `<team_drive_root> = .../Bài tập nhóm/hiragana-handwriting-recognition`).
- Trong notebook, sử dụng biến cấu hình tương đối theo `<team_drive_root>` (không hard-code đường dẫn máy cá nhân Windows hoặc Drive cá nhân của thành viên khác):
  - `DATA_ROOT = "/content/.etl7_cache/etl7_hiragana46_clean_v1"`
  - `OUTPUT_ROOT = f"{DRIVE_ROOT}/artifacts/<model_key>"`
- **Tạo `run_id` duy nhất (TRAIN-04 / `src/utils/logger.py`):** mọi run qua `scripts/train.py` tự động sinh `run_id` theo quy ước `<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>` (kèm `-r02` nếu trùng), đảm bảo không ghi đè giữa các lần chạy hoặc giữa thành viên.

---

## 4. Kiểm tra Dataset & Bảo mật / Giấy phép

- Trước khi train trên Colab, luôn xác minh Dataset V1 bằng entry point dùng chung:

```bash
python -m src.data.release_validation --verify-all-images --data-root "/content/.etl7_cache/etl7_hiragana46_clean_v1" --backend torch
```

- **Giấy phép & quyền dữ liệu (`DATA-01` / `DATA-08`):** không phân phối công khai raw/processed PNGs lên GitHub; giữ nguyên `.gitignore` (đã chặn `data/raw/**`, `data/processed/**`, `artifacts/**`, `*.pt`, `*.pth`, `.env`, credentials). Kiểm tra bằng `git status --short` và `git check-ignore -v <path>` trước khi commit.

---

## 5. Kiểm thử Bền vững qua Runtime Reset (2 Runtime) & Khôi phục

Để chứng minh Drive thực sự lưu bền vững khi Colab reset runtime:

1. **Runtime A:** Mount Drive, ghi 1 file probe nhỏ vào `<OUTPUT_ROOT>/logs/probe_<timestamp>.json`, in đường dẫn tuyệt đối và SHA256.
2. **Runtime B (sau `Runtime → Disconnect and delete runtime` hoặc mở runtime mới):** Mount Drive lại, đọc đúng đường dẫn probe từ Runtime A, tính lại SHA256 và đối chiếu khớp 100%. *(Đọc lại trong cùng một runtime không phải bằng chứng bền vững qua reset.)*
3. **Khôi phục training khi bị ngắt (`TRAIN-05`):**
   - Mount lại Drive, checkout đúng `<commit-sha>`, chuẩn bị lại cache `/content/.etl7_cache/...`, rồi chạy tiếp từ `last.pt`:

```bash
python -u -m scripts.train \
  --model-config configs/models/<model>.yaml \
  --data-root "/content/.etl7_cache/etl7_hiragana46_clean_v1" \
  --output-root "<DRIVE_ROOT>/artifacts/<model_key>" \
  --resume "<DRIVE_ROOT>/artifacts/<model_key>/checkpoints/<run_id>/last.pt"
```

---

## 6. Trạng thái kiểm chứng

- Tài liệu và cấu trúc quy trình được đối chiếu với `DATA-08`, `TRAIN-03`, `INT-02` và `notebooks/environment_setup.py`.
- **Colab actual runtime persistence verification:** **PENDING** (cần thực thi 2-runtime probe test trực tiếp trên Google Colab với Drive nhóm).
