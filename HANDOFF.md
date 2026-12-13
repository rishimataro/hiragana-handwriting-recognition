# HANDOFF — Bàn giao dự án Hiragana Handwriting Recognition

Cập nhật ngày 13/12/2026 (~15:47 UTC+7, Asia/Saigon) trên nhánh `docs/mnv05-select-exp04-results` (tách từ `develop` `8ac2a78`, đồng bộ với `main` `98c5d17`).
Workspace: `E:/SEM7/03_HOCMAY/hiragana-handwriting-recognition`.
Bản `HANDOFF.md` này ghi nhận đầy đủ kết quả chạy thực tế mới nhất trên Google Colab T4 GPU (`98c5d17`) cho `TRAIN-01..06`, `MNV-01..05` (`EXP-00..06b`), quyết định chốt **`EXP-04`** cho `MobileNetV3-Small`, trạng thái `FINAL-01` và các blocker còn lại từ thành viên khác.

> **Độ tin cậy thông tin:** **Xác minh** = đọc trực tiếp file/code/Git/GitHub hoặc chạy lệnh ở phiên hiện tại; **Lịch sử** = ghi nhận có bằng chứng ở phiên trước; **Đề xuất/chờ** = chưa chốt hoặc còn thiếu xác nhận thực tế.

---

## 1. Tổng quan dự án

- **Tên & mục tiêu:** *Hiragana Handwriting Recognition* — dự án Học máy học thuật bốn thành viên: nghiên cứu, xây dựng, huấn luyện **from scratch** (tuyệt đối không pretrained weights / transfer learning) và so sánh 4 kiến trúc CNN (`ResNet-18`, `VGG-16`, `DenseNet-121`, `MobileNetV3-Small`) cho bài toán phân loại đa lớp ảnh chữ viết tay Hiragana (46 lớp cơ bản).
- **Phạm vi:** pipeline dữ liệu tái lập trên bộ PNG ETL-7 do nhóm cung cấp (`16.800` ảnh gốc, `48` mã `JIS X 0201` → lọc còn `16.100` ảnh sạch thuộc `46` lớp Hiragana cơ bản, `350` ảnh/lớp), module huấn luyện dùng chung, đánh giá/so sánh mô hình, inference demo và báo cáo trên Google Colab. Không có web backend hay database.
- **Công nghệ & kiến trúc:**
  - Stack: Python `>=3.11`, PyTorch/Torchvision (`weights=None`), Pillow, PyYAML, Ruff, Pytest/Coverage; môi trường Colab GPU + Google Drive nhóm (`Bài tập nhóm`).
  - Kiến trúc modular: `src/data/` (ETL/cleaning/EDA/preprocessing/split/augmentation/dataset/dataloader/release validation), `src/models/` (4 model độc lập + `registry.py`, không import chéo giữa model), `src/training/`, `src/evaluation/`, `src/inference/`, `src/utils/`, `scripts/` (CLI mỏng), `configs/`, `notebooks/`, `artifacts/` (ngoài Git).
- **Giai đoạn phát triển hiện tại:** đã hoàn tất và merge lên cả `develop` (`8ac2a78`) và `main` (`98c5d17`) toàn bộ **EP01 (`DATA-01..08`, #1–#8 `CLOSED`)**, **shared training pipeline (`TRAIN-01..06`, #9–#14 `CLOSED`)**, **MobileNetV3-Small (`MNV-01`, #40 `CLOSED`; `MNV-02..05` có bằng chứng Colab GPU)**, hỗ trợ `training.label_smoothing`, cấu hình thực nghiệm `EXP-01..06`, báo cáo preprocessing `FINAL-01 (#55)` (`notebooks/02_preprocessing.ipynb`), và hướng dẫn nhóm (`docs/TEAM_QUICKSTART.md`). Trên Google Colab Tesla T4 (`98c5d17`), **`50/50` test PyTorch pass (`20.19s`)** và **`EXP-04`** (`AdamW + Cosine + patience=8 + aug mặc định`, `bs=32`, `label_smoothing=0.0`) đã được chọn làm cấu hình chuẩn cho MobileNetV3-Small với **`best_val_loss = 0.052315`**, **`val_acc = 98.84%`** (`ep 30`, đỉnh **`98.92%`** tại `ep 25`). Các module `src/models/{resnet18,vgg16,densenet121}/*`, `src/models/registry.py`, `src/evaluation/*`, `src/inference/*` hiện vẫn là skeleton.
- **Hợp đồng dữ liệu & ràng buộc cố định:**
  - `num_classes=46` (thứ tự Gojūon `0..45`: `0: あ (0xb1)` … `43: わ (0xdc)`, `44: を (0xa6)`, `45: ん (0xdd)` trong `data/manifests/label_mapping.json`).
  - Tensor đầu vào `(B, 3, 64, 64)` (`BCHW`), float32, ảnh `bright_foreground`, grayscale nhân 3 kênh, `mean=std=[0.5, 0.5, 0.5]`; nhãn `torch.long` trong `0..45`; `seed=42`.
  - Split cố định `stratified` `70/15/15` (`train: 11.270`, `validation: 2.415`, `test: 2.415`, `0` leakage); không dùng `test` để tuning/early stopping/chọn checkpoint; không chia lại dataset trong model notebook.
  - Không Softmax trước `CrossEntropyLoss`; không tải weights ngầm; không commit raw/processed PNGs, weights hay credentials lên Git.

---

## 2. Trạng thái phiên làm việc

- **Mục tiêu phiên làm việc vừa qua:** hoàn tất toàn bộ pipeline dữ liệu từ `DATA-04` đến `DATA-08` (#4–#8), đồng bộ PR `develop ↔ main` và chuẩn hóa `notebooks/environment_setup.py` theo phản hồi thực tế trên Colab để lưu code/data/artifacts bền vững trên Google Drive.
- **Đã hoàn thành (đã merge vào `develop` và `main`):**
  - `DATA-04 (#4)` (`src/data/preprocessing.py`, PR #71 / #74): chuẩn hóa polarity `bright_foreground`, crop bbox Otsu giữ tỷ lệ (`margin_ratio=0.12`), resize `64×64` RGB và tensor `(3, 64, 64)`.
  - `DATA-05 (#5)` (`src/data/split.py`, PR #72 / #74): xuất `data/manifests/{train.csv,validation.csv,test.csv,split_report.json}` (`11.270 / 2.415 / 2.415`, `0` leakage, `46/46` lớp).
  - `DATA-06 (#6)` (`src/data/augmentation.py`, PR #73 / #77): augmentation `train_only` (`rotation_degrees: 5`, `translate_fraction: [0.05, 0.05]`, `scale_range: [0.95, 1.05]`, cấm flip, mặc định `enabled: false`).
  - `DATA-07 (#7)` (`src/data/dataset.py`, `src/data/dataloader.py`, PR #76 / #77): `HiraganaManifestDataset`, `DeterministicDataLoader` và cầu nối PyTorch `Dataset`/`DataLoader` khi có `torch`, chặn `image_transform` trên `val`/`test`.
  - `DATA-08 (#8)` (`src/data/release_validation.py`, `data/manifests/dataset_v1_release.json`, `configs/dataset.yaml`, PR #79 / #80): đóng băng `etl7-hiragana46-clean-v1`, lưu 5 SHA-256 checksums và kiểm chứng `16.100/16.100` PNG sạch trên đĩa.
  - `ENV-01` (`notebooks/environment_setup.py`, `tests/test_environment_setup.py`, PR #81–#88): mount Drive trước, gộp chung `repo_dir == drive_root`, hỗ trợ `git init` + `checkout` vào thư mục đã có sẵn `data/`/`artifacts/`, lưu bản sạch `data/processed/etl7_hiragana46_clean_v1.zip` lên Drive và bung ra SSD nhanh (`/content/.etl7_cache`) để tránh Drive FUSE rớt file.
  - Dọn output Colab & import lint chặn CI trên `main` (`notebooks/01_dataset_eda.ipynb`, `notebooks/models/05_densenet121.ipynb` ở PR #75/#78; `notebooks/models/06_mobilenetv3.ipynb` ở PR #89/#90).
- **Đã hoàn thành & merge lên `develop` (`8ac2a78`) và `main` (`98c5d17`):**
  - `TRAIN-01..06 (#9–#14, CLOSED)` (`PR #91` / `#93` / `#99` / `#100` / `#104` / `#105`): shared training engine, config/seed/device/logger (`StreamHandler` realtime), checkpoint & resume, CLI `scripts/train.py`, `cache_preprocessed`, và hỗ trợ tùy chọn `training.label_smoothing` (mặc định `0.0`).
  - `MNV-01 (#40, CLOSED)` & `MNV-02..05 (#41–#44)` (`PR #92` / `#97` / `#98` / `#101` / `#102` / `#104` / `#105`): kiến trúc `MobileNetV3Small` (`1,565,006` params), `profile_smoke_step`, `tests/test_{models,mobilenetv3}.py`, `experiments/configs/mobilenetv3_exp01..06*.yaml`, `notebooks/models/06_mobilenetv3.ipynb`.
  - `FINAL-01 (#55)` (`PR #101` / `#102` / `#103`): `notebooks/02_preprocessing.ipynb` (minh họa before/after tiền xử lý & `train_only` augmentation, kiểm tra metadata & DataLoader contract; đã dry-run trên `16.100` PNG local) và sửa fixture `test_fit_and_smoke_cli_with_synthetic_data` trong `tests/test_training.py`.
  - `docs/TEAM_QUICKSTART.md` (`PR #94` / `#95` / `#96`).
  - **Bằng chứng Colab T4 GPU thực tế (`98c5d17`, Python `3.13.18`, PyTorch `2.14.1+cu130`, `SEED=42`):**
    - `release_validation --backend torch`: `16.100/16.100` PNG sạch, `0` overlap (`fd6b3af` và `98c5d17`).
    - `pytest` (4 file PyTorch): **`50 passed in 20.19s`** (`0 failed`, `0 skipped` — `test_models.py`, `test_mobilenetv3.py`, `test_training.py`, `test_checkpoint.py`).
    - `MNV-02`: `1,565,006` params, `mean_step_seconds = 0.237281s` (`batch=32`), `peak_cuda_memory_mb = 103.471 MB`.
    - `MNV-03..05` (`EXP-00..06b`):
      - `EXP-01` (`lr=0.001`, aug off, `fd6b3af` `16:39`): `best_val_loss=0.111854` (`ep 8/13`), `val_acc=96.81%` (`max 97.06%@ep13`); đợt cũ `15:14`: `0.083399` (`ep 14/19`), `val_acc=97.85%`.
      - `EXP-02` (`lr=0.0003`, aug off, `fd6b3af` `16:43`): `0.169204` (`ep 7/12`), `val_acc=94.74%`.
      - `EXP-03` (`lr=0.0003` + aug, `16:47`): `0.138357` (`ep 19/24`), `val_acc=96.15%`; `EXP-03` (`lr=0.001` + aug, `17:11`): `0.100468` (`ep 15/20`), `val_acc=97.14%`.
      - **`EXP-04` (Đã chọn — `adamw-cosine`, `98c5d17` `07:44`):** `AdamW (lr=0.001, wd=0.0005) + CosineAnnealingLR + patience=8 + aug mặc định`, chạy đủ `30` epochs, **`best_val_loss=0.052315` (`ep 30`)**, **`val_acc=98.84%`**, **`max_val_acc=98.92%@ep25`**.
      - `EXP-05` (`adamw-cosine-aug8`, `07:55`): aug `8°/0.08/[0.92,1.08]`, `30` epochs, `best_val_loss=0.059200` (`ep 30`), `val_acc=98.39%`.
      - `EXP-06` (`adamw-cosine-ls005`, `08:06`): `EXP-04` + `label_smoothing=0.05` (`bs=32`), `30` epochs, `best_val_loss=0.420283` (`ep 24`), `val_acc=98.88%`, `max_val_acc=98.96%@ep28`.
      - `EXP-06b` (`adamw-cosine-ls005-bs64`, `08:17`): `batch_size=64`, `30` epochs, `best_val_loss=0.444506` (`ep 30`), `val_acc=98.14%` (`max 98.22%@ep19`).
  - **Quyết định chọn model MobileNetV3-Small:** Chốt **`EXP-04`** (`mobilenetv3_exp04_adamw_cosine.yaml`, run `..._adamw-cosine_s42_20261213-0744`) vì giữ nguyên `CrossEntropyLoss` (`label_smoothing=0.0`) và `batch_size=32` đồng nhất 100% với tiêu chuẩn so sánh chung của nhóm, đồng thời đạt `val_acc` gần tương đương `EXP-06` (chênh `1/2,415` ảnh validation).
- **Đang thực hiện (working tree trên `docs/mnv05-select-exp04-results`):**
  - Ghi nhận kết quả `EXP-01..06b` và quyết định chọn `EXP-04` vào `docs/research/mobilenetv3.md` và `HANDOFF.md`.
- **Chưa bắt đầu / chờ dependency:** `RES-01..07`, `VGG-01..07`, `DEN-01..07`, `INT-01..06`, `EVAL-01..06`, `MNV-06..07` (chặn bởi `EVAL-01..03` và `INT-01`/`INT-02`), và `FINAL-02..08`.
- **Điểm dừng chính xác hiện tại:** đang đứng trên nhánh `docs/mnv05-select-exp04-results` (tách từ `develop` `8ac2a78`, `main` đang ở `98c5d17`); `0` PR đang mở trên GitHub.

---

## 3. Các thay đổi đã thực hiện (đã tích hợp lên `develop` `d38fae6` & `main` `09a1383`)

| Đường dẫn | Mục đích & nội dung chính | PR / Commit |
|---|---|---|
| `src/data/preprocessing.py`, `tests/test_preprocessing.py`, `docs/DATA04_PREPROCESSING_REPORT.md` | Tiền xử lý deterministic `DATA-04` (`PreprocessingConfig`, `preprocess_to_rgb_image`, `preprocess_to_chw`, `preprocess_to_tensor`, `fit_train_channel_stats`) | PR #71 (`788c017`), PR #74 |
| `src/data/split.py`, `scripts/prepare_dataset.py`, `tests/test_split.py`, `docs/DATA05_SPLIT_REPORT.md` | Chia `stratified` `70/15/15` (`seed=42`) & xuất `data/manifests/{train.csv,validation.csv,test.csv,split_report.json}` | PR #72 (`956b9cc`), PR #74 |
| `src/data/augmentation.py`, `tests/test_augmentation.py`, `docs/DATA06_AUGMENTATION_REPORT.md` | Train-only augmentation (`AugmentationConfig`, `apply_augmentation`, cấm flip, thêm `scale_range: [0.95, 1.05]`) | PR #73 (`2354f3f`), PR #77 |
| `src/data/dataset.py`, `src/data/dataloader.py`, `tests/test_dataset.py`, `docs/DATA07_DATASET_DATALOADER_REPORT.md` | `HiraganaManifestDataset`, `DeterministicDataLoader`, `build_dataloaders_from_configs`, `inspect_loader_batch`, kiểm tra path/ảnh/label | PR #76 (`7390ae2`), PR #77 |
| `src/data/release_validation.py`, `data/manifests/dataset_v1_release.json`, `configs/dataset.yaml`, `docs/DATA08_SHARED_DATASET_V1_REPORT.md` | Đóng băng Dataset V1 (`etl7-hiragana46-clean-v1`, `polarity: bright_foreground`), SHA-256 digests, integration & tamper tests | PR #79 (`06b6247`), PR #80 |
| `notebooks/environment_setup.py`, `tests/test_environment_setup.py` | Gộp 1 `<drive_root>`, hỗ trợ `git init` vào thư mục đã có `data/`, đóng gói `etl7_hiragana46_clean_v1.zip` trên Drive + cache SSD, chặn Zip Slip | PR #81, #83, #85, #87 (`caedfe0`), #88 |
| `notebooks/01_dataset_eda.ipynb`, `notebooks/models/05_densenet121.ipynb`, `notebooks/models/06_mobilenetv3.ipynb` | Dọn Colab execution outputs & lỗi Ruff import để pass `scripts/check_scaffold.py` và `ruff check .` trên `main`/`develop` | PR #75, #78, #89, #90 |
| `README.md`, `data/README.md`, `docs/ARCHITECTURE.md`, `docs/DATASET_SPECIFICATION.md`, `docs/superpowers/plans/2026-12-12-data04..08*.md` | Cập nhật kiến trúc, đặc tả, kế hoạch TDD và báo cáo bàn giao EP01 | PR #71–#80 |
| `TRAIN-01..06` | `src/training/*`, `src/utils/{config,seed,device,logger}.py`, `scripts/train.py`, `tests/test_{training,checkpoint}.py` | Shared training engine, config composer, seed/device/logger, checkpoint & resume, early stopping, CLI `scripts/train.py` | PR #91 / #93 (`0da756a`) |
| `MNV-01` | `src/models/mobilenetv3/*`, `tests/test_models.py`, `docs/research/mobilenetv3.md`, `docs/ARCHITECTURE.md` | MobileNetV3-Small tự cài từ đầu (`weights=None`, không Softmax, `build_model(46)`), bảng stage `64×64` | PR #92 / #93 (`0da756a`) |
| `TEAM_QUICKSTART` | `docs/TEAM_QUICKSTART.md` | Hướng dẫn nhanh cho 4 thành viên lấy dataset qua Colab và code/train theo phân công | PR #94 / #95 (`0da756a`) |
| `MNV-02` | `src/models/mobilenetv3/{__init__,model}.py`, `tests/test_mobilenetv3.py`, `experiments/configs/mobilenetv3_exp01..03.yaml`, `notebooks/models/06_mobilenetv3.ipynb` | `count_parameters`, `profile_smoke_step`, test `MNV-02`, YAML `EXP-01..03`, cell Colab `MNV-02..05` | PR #97 / #98 (`6ed2282`) |
| `TRAIN-06 fix` | `src/data/dataset.py`, `src/training/trainer.py`, `src/utils/logger.py`, `scripts/train.py`, `notebooks/models/06_mobilenetv3.ipynb` | Live Colab stdout logging (`StreamHandler`, `-u`), `cache_preprocessed` & `torch.frombuffer` | PR #99 / #100 (`6ed2282`) |
| `FINAL-01` (`PR #101`–`#103`) | `notebooks/02_preprocessing.ipynb`, `tests/test_training.py`, `notebooks/models/06_mobilenetv3.ipynb`, `HANDOFF.md` | Báo cáo dữ liệu/tiền xử lý/augmentation `FINAL-01 (#55)`, sửa fixture ảnh giả `test_training.py`, thêm cell `EXP-03 (lr=0.001)` | PR #101–#103 (`fd6b3af`) |
| `MNV-05 tuning` (`PR #104`–`#106`) | `src/utils/config.py`, `src/training/{__init__,optimizer,trainer}.py`, `experiments/configs/mobilenetv3_exp04..06*.yaml`, `notebooks/models/06_mobilenetv3.ipynb`, `tests/test_{training,mobilenetv3}.py` | Hỗ trợ tùy chọn `training.label_smoothing` (default `0.0`), cấu hình & notebook `EXP-04..06`, hiển thị `max_val_acc@ep` ở summary | PR #104–#106 (`98c5d17`) |
| `MNV-05 report` *(working tree)* | `docs/research/mobilenetv3.md`, `HANDOFF.md` | Tổng hợp bảng kết quả `EXP-00..06b` trên Colab T4 (`98c5d17`) và ghi nhận quyết định chọn `EXP-04` | Working tree `docs/mnv05-select-exp04-results` |

### Trạng thái Git & GitHub đã xác minh
- Local & remote `develop`: `8ac2a78` (`Merge pull request #106 from rishimataro/fix/sync-main-clear-nb-3`).
- Local & remote `main`: `98c5d17` (`Merge pull request #105 from rishimataro/develop`).
- Nhánh hiện tại: `docs/mnv05-select-exp04-results` (working tree chưa commit).
- Open PRs: `0`. Issues của `@rishimataro`: `#1..#14`, `#40` đã `CLOSED`; còn `OPEN`: `#41..#46` (`MNV-02..07`), `#55` (`FINAL-01`), `#59..#62` (`FINAL-05..08`), `#65` (`ENV-03`).
- Lưu ý branch local/remote cũ: các nhánh `feature/data-02..08`, `fix/env-01-*`, `hotfix/ci-*`, `chore/sync-*` vẫn còn ref cũ sau khi PR đã merge; không cần đụng nếu không dọn ref có chủ đích.
- Dữ liệu local (git-ignored) xác minh có sẵn tại `data/raw/` (`16.800` PNG), `data/processed/etl7_png_snapshot_v1/` (`16.800` PNG) và `data/processed/etl7_hiragana46_clean_v1/` (`16.100` PNG).

---

## 4. Vấn đề và giải pháp

| Vấn đề | Nguyên nhân / ảnh hưởng | Đã thử → kết quả | Giải pháp đã chọn / hướng tiếp theo |
|---|---|---|---|
| **PR `develop → main` fail CI `check_scaffold.py` & `ruff` (#74, #88)** | Các commit Colab trực tiếp lên `main` (`6121180`, `f617185`, `e712984`, `498f236`) để lại cell execution outputs và import format lỗi trong `.ipynb` | `develop` pass nhưng merge lên `main` fail; không force-merge đè CI | Tạo hotfix PR dọn `outputs`/`execution_count` + `ruff --fix` trên `main` (#75, #89) rồi mở PR sync `main → develop` (#78, #90) để `develop → main` sạch |
| **Colab lưu vào `/content` mất sau khi tắt runtime** | `DEFAULT_REPO_DIR`, `DEFAULT_LOCAL_ETL7_DIR`, `DEFAULT_LOCAL_ETL7_ZIP` trỏ vào `/content/...` và `setup_repo_and_packages` chạy trước mount Drive | Mất repo & dữ liệu sau mỗi session Colab | Mount Drive trước (`persist_to_drive=True`), gộp `repo_dir == drive_root` trên Drive (#81, #85) |
| **`prepare_dataset --mode clean` lỗi `Clean output already exists`** | `environment_setup.py` gọi `mkdir()` tạo sẵn thư mục rỗng `drive_clean`, trong khi `src/data/cleaning.py` cấm `output.exists()` | Cell `--mode clean` thất bại ngay lần chạy đầu | Bỏ `drive_clean`/`clean_dir` khỏi vòng `mkdir()` + test hồi quy (#83) |
| **Drive FUSE rớt/lệch sync với 16.800–32.900 PNG nhỏ (`39 lớp \| 2,100 PNG` → `['.gitkeep']`)** | `has_extracted_dirs` chỉ kiểm tra có ≥ 1 folder con nên bỏ qua giải nén khi cache Drive thiếu; Drive FUSE hay rớt/chậm với hàng chục nghìn file nhỏ rời | `Archive.zip` trên Drive đủ `16.800 / 48 lớp` nhưng `data/raw` trên Drive chỉ còn `['.gitkeep']` | **Phương án 1 (#87/#88):** giữ repo + `Archive.zip` + 1 file `etl7_hiragana46_clean_v1.zip` + `artifacts/` trên Drive; kiểm tra đủ count PNG và bung sang SSD (`/content/.etl7_cache`) khi chạy |
| **Không có `torch` / `numpy` trong `.venv` local & CI** | CI (`ci.yml`) và `.venv` chỉ cài Pillow, PyYAML, pytest, pytest-cov, Ruff | Test cần PyTorch bị skip tại local/CI (`test_torch_dataset_and_dataloader_contract`) | Giữ tách biệt contract test chạy được không cần Torch + nhánh PyTorch thật sẽ phải test trên Colab GPU / env có Torch |
| **Pytest Windows `WinError 5` ở temp/cache mặc định** | Quyền thư mục cache/temp trên máy Windows hiện tại | `pytest` mặc định có thể lỗi permission tạo basetemp | Dùng `-p no:cacheprovider --basetemp <thư mục mới trong artifacts/logs hoặc scratch>` |
| **Chưa có `writer_id` trong nguồn PNG ETL-7** | Bộ PNG được cung cấp thiếu header `writer_id` | Không thể chia group theo người viết | Chốt `stratified` `70/15/15` (`seed=42`) theo `DATA-05`; không tự suy writer ID từ tên file |

**Không nên lặp lại:**
- Không dùng `git clone` thẳng vào `<drive_root>` khi đã tồn tại `data/`/`artifacts/`; dùng flow `git init` + `fetch` + `checkout -f -B` đã cài sẵn.
- Không giải nén `16.800` + `16.100` PNG rời rạc trực tiếp lên `/content/drive` qua Drive FUSE.
- Không lưu trực tiếp file `.ipynb` từ Colab lên `main` khi chưa kiểm tra `ruff` hoặc có chứa secrets/token/ảnh dữ liệu thô quá lớn (lưu outputs kết quả chạy hợp lệ hiện đã được phép qua `scripts/check_scaffold.py`).
- Không dùng `chr(int(code, 16))` cho ánh xạ mã nhãn, không xóa/ghi đè `data/raw/`.

---

## 5. Các quyết định kỹ thuật quan trọng

1. **Canonical 46 lớp & Gojūon mapping:** `data/manifests/label_mapping.json` (`0: あ (0xb1)` … `44: を (0xa6)`, `45: ん (0xdd)`), loại `0xde` (`゛`) và `0xdf` (`゜`), giữ cố định cho mọi model & inference.
2. **Tiền xử lý dùng chung (`src/data/preprocessing.py`):** tự động đảo polarity về `bright_foreground`, crop bbox Otsu có `margin_ratio=0.12` giữ tỷ lệ, pad vuông + resize `64×64` RGB 3 kênh, chuẩn hóa `mean=std=(0.5, 0.5, 0.5)` ra `(3, 64, 64)`.
3. **Split & chống leakage (`src/data/split.py`):** `stratified` `70/15/15` (`seed=42`, `11.270 / 2.415 / 2.415`), `split_digest_sha256 = e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`. Mọi model/notebook bắt buộc dùng đúng 3 CSV trong `data/manifests/`.
4. **Augmentation (`src/data/augmentation.py`):** `train_only`, xoay ±5°, dịch 5%, zoom `[0.95, 1.05]`, cấm hoàn toàn flip ngang/dọc; mặc định `enabled: false` cho baseline `EXP-01`.
5. **Dataset/Loader (`src/data/dataset.py`, `src/data/dataloader.py`):** hỗ trợ tự động PyTorch `Dataset`/`DataLoader` khi có `torch` và `DeterministicDataLoader` khi không có `torch`; `validation`/`test` khóa `shuffle=False`, `drop_last=False`, cấm truyền `image_transform`.
6. **Dataset V1 release (`configs/dataset.yaml` + `data/manifests/dataset_v1_release.json`):** đóng băng `version: etl7-hiragana46-clean-v1`, `subset: etl7-hiragana46`, `directory: data/processed/etl7_hiragana46_clean_v1`, `polarity: bright_foreground`, `normalization.status: confirmed`, kèm 5 SHA-256 checksums.
7. **Colab Drive persistence (`notebooks/environment_setup.py`):** hợp nhất `<drive_root>` (code + `data/manifests/` + `Archive.zip` + `etl7_hiragana46_clean_v1.zip` + `artifacts/`), bung PNG sang SSD cache để đọc nhanh & không mất file.
8. **Quyết định còn chờ cho giai đoạn model/training:** triển khai `src/models/*` tự viết block vs torchvision `weights=None` (cần bám mô tả từng issue, ví dụ `MNV-01` ưu tiên tự cài block inverted residual + SE trừ khi giảng viên cho phép thư viện), thiết kế chi tiết schema checkpoint & training loop (`TRAIN-01..06`, đã chuyển quyền thực thi cho `@rishimataro`), đồng bộ lại `.github/CODEOWNERS` / `docs/TEAM_WORKFLOW.md` nếu cần phản ánh chuyển giao `TRAIN-01..06`, và xác nhận log chạy PyTorch thực tế trên Colab của từng thành viên (`ENV-01..03`).

---

## 6. Tài liệu cần đọc trước khi tiếp tục (theo thứ tự ưu tiên)

| Ưu tiên | Đường dẫn | Mục đích & nội dung cần nắm |
|---|---|---|
| 1 | `AGENTS.md` | Quy tắc agent, hợp đồng 46 lớp `64×64` BCHW `weights=None`, ownership theo thành viên, chống leakage, cấm tự commit/push khi chưa giao |
| 2 | `HANDOFF.md` | Trạng thái thực tế, PR/commit đã merge, điểm dừng chính xác và việc cần làm ngay |
| 3 | `README.md` | Tổng quan dự án, cấu trúc thư mục, trạng thái mới nhất sau `DATA-08` |
| 4 | `docs/GIT_WORKFLOW.md`, `CONTRIBUTING.md` | Gitflow (`feature/*` → squash `develop` → merge commit `main`), conventional commits có Task ID, `Refs #N` |
| 5 | `docs/TEAM_WORKFLOW.md` | Phân công gốc (`TV04` data + MobileNetV3-Small, `TV02` training + VGG-16, `TV03` evaluation + DenseNet-121, `TV01` registry/inference + ResNet-18); **lưu ý cập nhật live GitHub:** `TRAIN-01..06` (#9–#14) đã chuyển assignee từ `@Mintori09` sang `@rishimataro` |
| 6 | `docs/PROJECT_SPECIFICATION.md`, `docs/ARCHITECTURE.md` | Kiến trúc modular, luồng phụ thuộc giữa `data`/`models`/`training`/`evaluation`/`inference`, không import chéo model |
| 7 | `docs/DATASET_SPECIFICATION.md`, `docs/DATA08_SHARED_DATASET_V1_REPORT.md` | Đặc tả Dataset V1, SHA-256 checksums, hướng dẫn truy cập cho 4 thành viên |
| 8 | `docs/EXPERIMENT_PROTOCOL.md`, `docs/COLAB_GUIDE.md` | Quy chuẩn chia run thực nghiệm (`EXP-01..`), chống leakage test set, quy tắc làm việc trên Colab |
| 9 | `configs/base.yaml`, `configs/dataset.yaml`, `configs/models/*.yaml` | Seed `42`, hợp đồng ảnh/nhãn, training/checkpoint defaults, cấu hình `mobilenetv3_small.yaml` (`weights: null`) |
| 10 | `src/data/{dataloader,dataset,augmentation,release_validation}.py`, `notebooks/environment_setup.py` | API dữ liệu & setup đã hoàn thiện để tích hợp với `src/models/` và `src/training/` |
| 11 | `src/training/{__init__,trainer,optimizer,scheduler,checkpoint,early_stopping}.py`, `src/utils/{config,seed,device,logger}.py`, `scripts/train.py`, `tests/test_{training,checkpoint}.py` | Skeleton pipeline huấn luyện dùng chung cho `TRAIN-01..06` (#9–#14, vừa giao `@rishimataro`) |
| 12 | `src/models/mobilenetv3/{__init__,blocks,layers,model}.py`, `src/models/registry.py`, `tests/test_models.py` | Skeleton kiến trúc `MNV-01` (#40, `@rishimataro`) và registry (`@nguyenthuylinh05`) |
| 13 | `docs/research/mobilenetv3.md`, `GITHUB_ISSUE_IMPORT_REPORT.md`, `docs/GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md` | Tham khảo nghiên cứu MobileNetV3-Small và bảng issue/assignee/dependency gốc (trước khi `#9–#14` chuyển sang `@rishimataro`) |
| 14 | `.github/workflows/ci.yml`, `.github/CODEOWNERS`, `pyproject.toml`, `scripts/check_scaffold.py` | Quy chuẩn Ruff (`E4,E7,E9,F,I`, line-length 100, py311), kiểm tra JSON/secret cho notebook (cho phép giữ outputs chạy thật), CODEOWNERS review routing |

*Lưu ý:* `CLAUDE.md` và thư mục `docs/HIRAGANA_GITHUB_ISSUE_PACK_v1.0/` không tồn tại trong repo local; dùng `GITHUB_ISSUE_IMPORT_REPORT.md`, `docs/GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md` và GitHub Issues trực tiếp để tra cứu.

---

## 7. Quy trình làm việc

1. **Tiếp nhận & kiểm tra trước:** đọc issue mục tiêu trên GitHub (`gh issue view <N>`), xác minh `git status --short --branch`, nhánh `develop`/`main` và các file liên quan. Không code đè sang module thuộc owner khác nếu chưa thống nhất qua issue/review.
2. **Lập kế hoạch:** với task phức tạp, viết ngắn gọn plan vào `docs/superpowers/plans/YYYY-MM-DD-<task-slug>.md` trước khi viết code.
3. **Phát triển theo TDD:** viết unit/contract test thất bại trước (**RED**), triển khai tối thiểu đạt chuẩn (**GREEN**), refactor sạch không trùng lặp logic; validate boundary input, tạo config object mới thay vì mutate dict dùng chung.
4. **Kiểm thử & kiểm tra chất lượng:** chạy `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest` (với PyTorch tests: ghi rõ đã chạy trên môi trường có `torch` hay bị skip ở `.venv`/CI), `git diff --check`. Mục tiêu coverage ≥ 80% cho code đã triển khai.
5. **Quản lý Git:** luôn tách nhánh mới từ `develop` mới nhất (`feature/<task-id>-<slug>` hoặc `fix/...`), **không** code trực tiếp trên `main`/`develop`, **không** dùng `git add .`, **không** commit data/checkpoints/weights/secrets (notebook `.ipynb` được phép giữ cell outputs kết quả chạy thật sau khi kiểm tra không chứa secrets hoặc dữ liệu nhạy cảm); chỉ commit, push hoặc merge khi người dùng yêu cầu rõ.
6. **Không tự ý thao tác ngoài phạm vi:** không tự đóng Issue, không sửa trạng thái Project, không đổi branch protection hay permissions trên GitHub nếu chưa được giao.

---

## 8. Danh sách công việc tiếp theo (rút gọn theo dependency & ownership)

| Task ID / Issue | Owner | Trạng thái | Priority | Dependency | Module / File liên quan | Mục tiêu & AC / DoD chính |
|---|---|---|---|---|---|---|
| `ENV-01`, `ENV-02`, `ENV-03` (#63, #64, #65) | TV03, TV01, ALL | `OPEN` | P0 | `ENV-01`/`02` → `ENV-03` | `notebooks/environment_setup.py`, `docs/COLAB_GUIDE.md`, `docs/environment.md` | Test bản `09a1383` trên Colab T4 GPU thật; lưu log provenance đủ 4 thành viên + xác nhận batch `release_validation --backend torch` |
| `TRAIN-01..06` (#9–#14) | `@rishimataro` *(chuyển từ `@Mintori09`)* | `CLOSED` | P0 | `DATA-07`, `DATA-08` | `src/training/*`, `src/utils/{config,seed,device,logger}.py`, `scripts/train.py`, `tests/test_{training,checkpoint}.py` | Hoàn tất & merge lên `main`; pass `50/50` test PyTorch trên Colab T4 (`98c5d17`), hỗ trợ cả `training.label_smoothing` |
| `MNV-01` (#40) | TV04 (`@rishimataro`) | `CLOSED` | P0 | Không | `src/models/mobilenetv3/{blocks,layers,model}.py`, `tests/test_models.py` | Kiến trúc MobileNetV3-Small (`weights=None`, không Softmax, `(B, 46)`) đã merge & kiểm chứng |
| `MNV-02..05` (#41–#44) | TV04 (`@rishimataro`) | `OPEN` *(đủ bằng chứng, chờ sync `INT-01` / đóng issue)* | P0 | `TRAIN-01..06`, `INT-01` (cho registry ở `#42`) | `experiments/configs/mobilenetv3_exp01..06*.yaml`, `notebooks/models/06_mobilenetv3.ipynb`, `docs/research/mobilenetv3.md` | Đã chạy đủ `EXP-00..06b` trên Colab T4 (`98c5d17`), chốt **`EXP-04`** (`val_loss=0.052315`, `val_acc=98.84%`, đỉnh `98.92%`); `#42` còn chờ `INT-01` ở `registry.py` |
| `RES-01..02`, `VGG-01..02`, `DEN-01..02` (#15–#16, #22–#23, #29–#30) | TV01, TV02, TV03 | `OPEN` | P0 | Không (mỗi architecture độc lập) | `src/models/{resnet18,vgg16,densenet121}/*`, `configs/models/*.yaml` | Implement & test từng kiến trúc scratch (`build_model(num_classes=46)`, logits `(B, 46)`) |
| `INT-01` (#21 / registry) | TV01 (`@nguyenthuylinh05`) | `OPEN` | P0 | `*-01` các model | `src/models/registry.py` | Factory ánh xạ tên model → `build_model`, từ chối tên lạ |
| `MNV-06..07` (#45–#46), `RES/VGG/DEN-03..07` | TV04, TV01–TV03 | `OPEN` | P0 | `RES/VGG/DEN-01/02` + `TRAIN-01..06` + `EVAL-*` | `notebooks/models/*.ipynb`, `experiments/` | Với TV01–TV03: tích hợp shared loop, baseline & tuning; với TV04: chờ `EVAL-01..03` để đánh giá `EXP-04` trên tập `test` (`#45`) và tổng hợp báo cáo (`#46`) |
| `EVAL-01..06` (#47–#49, …) | TV03 (`@TruyenThanhhhh`) | `OPEN` | P0 | Trained checkpoints | `src/evaluation/*`, `scripts/{evaluate,compare_models}.py`, `notebooks/07_model_comparison.ipynb` | Accuracy, macro P/R/F1, confusion matrix, benchmark 4 model |
| `INT-02..06` (#50–#54) | TV01 (`@nguyenthuylinh05`) | `OPEN` | P0 | Trained checkpoints + `preprocessing.py` | `src/inference/predictor.py`, `scripts/predict.py`, `demo/`, `notebooks/08_inference_demo.ipynb` | Load checkpoint + mapping, predict ảnh mới, Gradio demo |
| `FINAL-01..08` (#55–#62) | TV04..TV01, ALL | `OPEN` | P0 | Các phase trước | `notebooks/09_final_report.ipynb`, `docs/` | Báo cáo dữ liệu (`FINAL-01` thuộc TV04), training, so sánh, demo, notebook & thuyết trình tổng hợp |

---

## 9. Hành động tiếp theo ngay lập tức

1. **Rà soát & merge cập nhật tài liệu `docs/mnv05-select-exp04-results` → `develop` → `main` (Refs #44)** khi người dùng yêu cầu; cân nhắc đóng các issue đã đủ bằng chứng (`#41`, `#43`, `#44`, và `#55` nếu đã chạy xác nhận Colab hoặc đủ dry-run local theo thỏa thuận nhóm).
2. **Chờ đồng bộ từ thành viên khác để tiếp tục phần bị chặn của `@rishimataro`:**
   - `INT-01` (`src/models/registry.py`, `@nguyenthuylinh05`) để hoàn tất phần registry lookup của `MNV-03` (#42).
   - `EVAL-01..03` (`src/evaluation/*`, `@TruyenThanhhhh`) và `INT-01`/`INT-02` để dùng checkpoint đã chọn **`EXP-04`** (`mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt`) đánh giá chính thức 1 lần trên tập `test` (`MNV-06` #45) và xuất báo cáo `MNV-07` (#46).
3. **Chuẩn bị phần tổng kết cuối kỳ (`FINAL-05..08`):** chỉ triển khai sau khi có kết quả đánh giá ít nhất 2–4 mô hình và pipeline inference (`EVAL-*`, `INT-*`).

---

## 10. Quy trình sau khi hoàn thành một task

1. Đối chiếu toàn bộ yêu cầu và Acceptance Criteria trong GitHub Issue tương ứng (không tự đánh dấu Done khi thiếu bằng chứng thực tế).
2. Chạy đầy đủ kiểm tra liên quan: `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest` + coverage đúng scope, `git diff --check`.
3. Kiểm tra hồi quy và tác động chéo tới module khác (đặc biệt hợp đồng `(B, 3, 64, 64)` / `num_classes=46` / `torch.long`).
4. Rà soát diff để đảm bảo không có file thừa, debug print, đường dẫn tuyệt đối, credentials hoặc artifact lớn.
5. Cập nhật tài liệu kiến trúc/báo cáo liên quan (`docs/ARCHITECTURE.md`, báo cáo task nếu có).
6. Chỉ khi được người dùng giao rõ mới stage tường minh theo file, commit theo format `<type>: <TASK-ID> <mô tả>`, push nhánh `feature/*` và mở PR vào `develop` với `Refs #N`.
7. Cập nhật `HANDOFF.md` phản ánh điểm dừng và số liệu xác minh mới nhất.
8. Xác định rõ task kế tiếp hoặc blocker (ví dụ thiếu Torch ở CI/local) trước khi kết thúc hoặc chuyển tiếp.

---

## 11. Các lưu ý và rủi ro

- **Môi trường `.venv` local & CI chưa cài `torch` và `numpy`:** mọi code/test trong `src/models/` và `src/training/` nếu import `torch` ở top-level mà không kiểm tra `importlib.util.find_spec("torch")` sẽ làm `pytest` trong `.venv` và GitHub Actions CI (chỉ cài `ruff pyyaml pytest pytest-cov pillow`) bị lỗi collection.
- **Colab Drive ZIP (`PR #88`) đã được xác nhận thực tế trên T4 GPU:** cell `setup_environment()` giải nén `etl7_hiragana46_clean_v1.zip` sang SSD `/content/.etl7_cache` và `release_validation --backend torch` kiểm chứng đủ `16.100/16.100` PNG tại `fd6b3af` và `98c5d17`; hiện chỉ còn chờ log xác nhận Colab từ 3 thành viên còn lại (`ENV-03` #65).
- **Dùng chung thư mục `<drive_root>` trên Drive nhóm:** vì code Git + data nằm chung trong `Bài tập nhóm/hiragana-handwriting-recognition`, các thành viên chạy Colab từ `main` không nên checkout nhánh cá nhân hoặc sửa file code trực tiếp trong thư mục dùng chung của nhóm khi người khác đang chạy song song.
- **Lệch metadata ownership giữa live GitHub và tài liệu/CODEOWNERS:** trên live GitHub, 6 issue `TRAIN-01..06` (#9–#14) đã được chuyển assignee từ `@Mintori09` sang `@rishimataro` (và `Mintori09` còn giữ `VGG-01..07` + `FINAL-02` + shared), nhưng body cũ của issue #9–#14, `docs/TEAM_WORKFLOW.md` và `.github/CODEOWNERS` (dòng 30–36: `/src/training/`, `/src/utils/config.py`, `/src/utils/seed.py`, `/scripts/train.py`, `/tests/test_training.py`, `/tests/test_checkpoint.py`) vẫn ghi `@Mintori09` / TV02. Cần phối hợp `@Mintori09` review hoặc cập nhật `CODEOWNERS`/`TEAM_WORKFLOW.md` khi có thống nhất.
- **Technical debt lịch sử chưa ảnh hưởng ngay nhưng cần lưu ý:** một số notebook model khác (`03_resnet18.ipynb`, `04_vgg16.ipynb`, `05_densenet121.ipynb`) vẫn dùng `!wget -q -O environment_setup.py ...` cũ hoặc `setup_environment()` chưa truyền `model_name`; khi triển khai `RES-03`/`VGG-03`/`DEN-03` cần đồng bộ theo mẫu mới (`/tmp/environment_setup.py` + `model_name=...`, tương tự `06_mobilenetv3.ipynb`).
- **Branch protection trên GitHub:** cần admin cấu hình bảo vệ nhánh `main` và `develop` theo `docs/GIT_WORKFLOW.md` (hiện vẫn merge được trực tiếp nếu không bật rule).

---

## 12. Thông tin khôi phục môi trường làm việc

### Môi trường Local (Windows)
- Interpreter đã xác minh: `.venv/Scripts/python.exe` (Python `3.13.5`, Pillow `13.0.0`, pytest `9.2.0`, pytest-cov `7.1.0`, Ruff `0.17.7`, PyYAML `6.0.4`). CI dùng Ubuntu Python `3.11`.
- Lệnh kiểm tra nhanh tại repository root:

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
git status --short --branch
.venv/Scripts/python.exe scripts/check_scaffold.py
.venv/Scripts/python.exe -m compileall -q src scripts tests notebooks/environment_setup.py
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp "artifacts/logs/pytest-$([guid]::NewGuid().ToString('N'))" --cov=src.data --cov-report=term-missing --cov-fail-under=80
```

- Kết quả chạy xác minh gần nhất trên `.venv` (Python `3.13.5`, không có `torch`): `check_scaffold.py` pass (`150` files), `compileall` pass, `ruff check .` pass (`0` lỗi), `git diff --check` pass, `pytest` tổng hợp **`134 passed, 11 skipped`** (coverage **`89.98%`** cho `src.data`; `11` skip gồm các test PyTorch của `DATA-07`/`TRAIN`/`MNV` và 1 skeleton `test_inference.py`). Khi chạy trên Colab T4 (`98c5d17`, có PyTorch), 4 file test PyTorch (`test_models`, `test_mobilenetv3`, `test_training`, `test_checkpoint`) đạt **`50 passed in 20.19s`** (`0` skip).

### Môi trường Google Colab (PyTorch GPU + Drive nhóm)
```python
!wget -q -O /tmp/environment_setup.py \
  https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py

import importlib.util
spec = importlib.util.spec_from_file_location("environment_setup", "/tmp/environment_setup.py")
environment_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment_setup)

env = environment_setup.setup_environment(model_name="mobilenetv3", require_team_drive=True)
PATHS = env["paths"]
```
Sau đó kiểm chứng full Dataset V1 + batch PyTorch bằng:
```bash
!python -m src.data.release_validation --verify-all-images --data-root "{PATHS['clean_dir']}" --backend torch
```
