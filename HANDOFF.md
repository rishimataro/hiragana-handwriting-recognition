# HANDOFF — Bàn giao dự án Hiragana Handwriting Recognition

## Phiên xuất bản MNV — 15/12/2026

Người dùng đã yêu cầu tạo PR main → develop, commit/push các thay đổi MNV và mở PR vào develop.

- Đã mở Draft PR #115: https://github.com/rishimataro/hiragana-handwriting-recognition/pull/115 (main → develop). Nội dung chỉ 5 file VGG-01, +505/-8. Chưa merge: cần CI và review khác author theo Gitflow; không tự bỏ qua quy tắc review.
- CI PR #115: cả hai scaffold checks PASS; chưa có review khác author nên chưa merge. Audit `.venv` bằng pip-audit 2.10.1: không có known vulnerabilities.
- Đã push `feature/mnv-06-final-evaluation`, gồm `8757c47` (MNV code/docs) và `ffc5edf` (pin Colab). Draft PR #116 vào develop: https://github.com/rishimataro/hiragana-handwriting-recognition/pull/116 ; phụ thuộc #115 trước khi merge. Cả hai issue #45/#46 vẫn mở, chờ kết quả T4.
- Notebook chạy ngay trên Colab: https://colab.research.google.com/github/rishimataro/hiragana-handwriting-recognition/blob/ffc5edf/notebooks/models/06_mobilenetv3.ipynb . Code/helper checkout khóa tại full SHA `8757c47a4c5fc156a40b63e691b94478d6cf16dd`; runtime SSD đã có repo sẽ fetch trước checkout. Không cần tải helper bằng tay.
- Sau pin: 15 tests guard PASS, Ruff/check format/scaffold PASS. Full suite trước pin: 161 passed / 17 skipped. Hook pre-push không tìm pytest ở interpreter mặc định; bằng chứng test dùng `.venv` phía trên, không dựa vào hook.
- Nhánh MNV vẫn từ develop `ec6d7ad`, không trộn VGG vào diff. PR MNV phụ thuộc #115 cho việc đồng bộ nền, nhưng có thể mở notebook từ feature branch để chạy Colab trước merge.
- Kết quả local đã kiểm chứng: 161 passed / 17 skipped, coverage data + helper 90.02%; helper 91%. Chưa chạy test T4 chính thức, không đóng #45/#46.
- Đã commit code MNV tại `8757c47a4c5fc156a40b63e691b94478d6cf16dd`; notebook khóa code/bootstrap vào SHA này, có sẵn helper. Commit tiếp theo chỉ cập nhật pin và hướng dẫn Colab. Không Run all: chỉ setup/data validation và mục 6–8. Checkpoint training EXP-04 vẫn nguyên từ `98c5d17`.

Các mục bên dưới giữ bằng chứng và trạng thái trước lần commit/push này; mốc xuất bản và SHA cuối được bổ sung khi xác minh remote.

---

## 0. Điểm dừng mới — phiên MNV-06/MNV-07 ngày 15/12/2026

**Ưu tiên đọc mục này trước. Các mục 1–12 bên dưới giữ snapshot bàn giao đầu phiên, chưa phản ánh thay đổi local mới.** Giữ nguyên nội dung người dùng đã cập nhật; chưa commit/push.

- Đã fetch origin thành công (cần quyền ghi FETCH_HEAD). `origin/develop=ec6d7ad`, `origin/main=09169b6`; develop là ancestor của main, `0/9` commit riêng. Diff nội dung: 5 file VGG-16, +505/-8. Branch VGG-02 remote vẫn `a75e3fe`; không xóa nhánh DenseNet.
- `gh` trong sandbox lỗi HTTP 401; connector GitHub thay thế đã đọc #41–#46, #55. Sau đó chạy `gh pr list` với quyền đọc xác thực hiện có thành công, xác nhận 0 PR mở; không đổi credentials. Tất cả issue vừa đọc vẫn OPEN.
- Local đã tách `feature/mnv-06-final-evaluation` từ `origin/develop=ec6d7ad`, mang theo HANDOFF chưa commit. Không merge main vào develop vì chưa có xác nhận. Bản thay đổi TV04 không phụ thuộc VGG-01. Sync đề xuất: PR `chore: sync main VGG-01 back to develop`, head main/base develop, giữ nguyên 5 file của TV02; HANDOFF mới tích hợp cùng PR task sau review. Chưa tạo PR/commit/merge.
- Notebook `06_mobilenetv3.ipynb` mục 6–8 đã chuẩn bị final test EXP-04 một lần, preflight T4/hash/manifests/checkpoint epoch 30, freeze receipt trước CLI, chặn output đã tồn tại (kể cả lỗi), đọc kết quả không evaluate lại, history plots, reload trên ảnh train, bundle tham chiếu artifact + SHA-256 và so sánh hai model bằng metrics path tường minh.
- Helper riêng TV04: `notebooks/mobilenetv3_final.py`; tests `tests/test_mobilenetv3_final.py` (CPU, không tải torch/dataset). Không sửa model khác, registry, shared evaluation/inference, comparison notebook hay check_scaffold.
- **Chưa chạy final test/benchmark/reload T4 trong phiên này; chưa xác minh trực tiếp checkpoint/artifacts trên Drive. #45/#46 chưa hoàn tất.** Không training/tuning lại. Không điền số test giả hoặc dùng validation thay test.
- Cách chạy bản chưa push: mở notebook local trên Colab T4; setup checkout SSD riêng `/content/hiragana-handwriting-recognition`, khóa engine `ec6d7ad`, tải helper mới vào `notebooks/mobilenetv3_final.py` trong checkout. Chỉ chạy setup/data validation và mục 6–8; **không Run all các cell training cũ**. Sau PR, khóa SHA đã review chứa notebook/helper thay cho SHA cũ.
- Nếu final output đã tồn tại ở bất kỳ thư mục/runtime nào, đọc lại artifacts và điều tra attempt trước; không xóa marker hoặc đổi output để chạy lần hai. Guard không phải distributed lock Drive. Khi final CLI lỗi sau test (plot/benchmark), không tự chạy lại evaluator.
- Bundle reload so checkpoint SHA-256 với freeze receipt trước khi liên kết với metrics; xác minh model/run/epoch/seed/split và eval-forward ảnh train. TV01 còn phải xác nhận đọc được artifact; không tự gửi thông báo hoặc coi xác nhận pending là xong.
- So sánh: snapshot chỉ hai thư mục final tại `artifacts/metrics/mobilenetv3_densenet121_final_inputs`; dùng hai `--metrics`. Trong notebook 07 sau setup, gán bản sao `PATHS` có `metrics` trỏ snapshot này rồi chạy mục 2–4. Runtime mới phải khai báo lại đường dẫn bằng `Path(PATHS["metrics"]) / "mobilenetv3_densenet121_final_inputs"`. Không chạy evaluator ví dụ hoặc scan toàn bộ metrics root. Các model thiếu giữ `missing`.
- Research MobileNetV3 đã cập nhật dependency EVAL đã mở khóa, quy trình/chờ artifact test và bảng đối chiếu DenseNet, đánh giá AC issue. Đề xuất reviewer nghiệm thu #41/#44; #43 cần xác nhận checkpoint/history đọc được; #55 cần log/chart dry-run truy cập được; #42 giữ mở vì registry INT-01. Không đóng/comment issue hay đổi Project.
- Dọn docs: xóa `docs/INITIALIZATION_REPORT.md` vì inventory cũ trùng Git/HANDOFF, không có inbound link. Giữ DATA01..08 và ENV audit có hashes/bằng chứng riêng. Thêm `docs/README.md` điều hướng; sửa tuyên bố skeleton/remote/dataset lỗi thời trong README, CONTRIBUTING, quickstart, protocol, architecture và specification. Không dời hàng loạt file làm đứt link.
- Plan: `docs/superpowers/plans/2026-12-15-mnv06-final-evaluation.md`. Review độc lập đã phát hiện và sửa thiếu kiểm tra checkpoint bị thay sau test.

### Kiểm chứng phiên mới

- `check_scaffold.py`: PASS, 162 files (Python/YAML/notebook/local links/contract; thông báo “pipelines remain skeletons” là chuỗi cũ của checker, không phải kết luận tiến độ).
- `compileall` cho src/scripts/tests và hai helper notebook: PASS. `ruff check .`: PASS; cảnh báo quyền đọc ở các thư mục pytest cũ ngoài phạm vi. Format check 3 file code/notebook thay đổi: PASS. `ruff format --check .`: còn 6 file có format cũ ngoài phạm vi (`docs/COLAB_GUIDE.md`, notebooks 01/02/07 và model 03/04); không reformat file của thành viên khác.
- TDD guard mới: RED vì helper chưa tồn tại, GREEN 12 test ban đầu; sau review bổ sung hash/path và fixture dùng API metrics/CM thật, tổng 15 test mới pass.
- Full pytest cuối: **161 passed, 17 skipped in 138.97s**; coverage `src.data` + `notebooks.mobilenetv3_final` **90.02%**, helper mới **91%**. 16 skip thiếu torch, 1 inference skeleton; không phải kiểm chứng GPU/model/evaluator thực.
- Hai lần đầu full suite fail 2 test CLI do Windows cp1252: `PYTHONIOENCODING=utf-8` một mình chưa đủ vì subprocess text decoding; lần cuối thêm `PYTHONUTF8=1` cho cả parent/child thì pass toàn bộ. Không đổi môi trường hệ thống hoặc sửa DATA code đã hoàn tất.
- Lệnh kiểm thử cần dùng tại PowerShell: `$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'`, rồi `.\.venv\Scripts\pytest.exe -ra --cov=src.data --cov=notebooks.mobilenetv3_final --cov-report=term-missing --cov-fail-under=80 -o cache_dir=artifacts/logs/mnv06-pytest-cache-final --basetemp=artifacts/logs/mnv06-pytest-tmp-final`. Dọn đúng thư mục tạm đã tạo sau khi chạy; không xóa thư mục pytest cũ bị chặn quyền của phiên khác.
- `git diff --check`: PASS. Scan các file thay đổi/mới không thấy mẫu secret đã kiểm tra hoặc file >5 MiB; notebook mới không có outputs giả. Không có file staged; chưa commit/push/PR/merge/đóng issue. Review độc lập lại không còn HIGH/MED trong phần MNV.

Phần local cũ ở mục 12 là lịch sử. Local thiếu torch/numpy, nên các bước GPU ở notebook chỉ là mã chuẩn bị cho Colab.

### Việc tiếp theo

1. Xác nhận sync main → develop qua PR theo Gitflow khi được giao; fetch lại trước thao tác vì đồng đội có thể đã cập nhật.
2. Chạy đúng một final test EXP-04 trên T4 theo mục 6 của notebook; lưu JSON/CSV/PNG/stdout/frozen receipt, không tuning sau test.
3. Chạy mục 7–8, nhận outputs + `handoff_bundle.json` và comparison; cập nhật số thực/error analysis research, xác nhận TV01 truy cập, rồi mới review AC #45/#46.

---


Cập nhật ngày 15/12/2026 (~13:36 UTC+7, Asia/Saigon) trên nhánh `develop` (`ec6d7ad`, đồng bộ với `origin/develop` `ec6d7ad`; lưu ý `origin/main` đang ở `09169b6` vì PR #114 của `VGG-01` được merge thẳng vào `main`, chưa sync ngược về `develop`).
Workspace: `E:/SEM7/03_HOCMAY/hiragana-handwriting-recognition`.
Bản `HANDOFF.md` này tổng hợp toàn bộ trạng thái thực tế của mã nguồn, Git/GitHub và các kết quả Colab T4 GPU đã xác minh cho tới `2026-12-15` để phiên làm việc tiếp theo (bao gồm Claude AI / coding agent) có thể tiếp tục ngay mà không mất ngữ cảnh.

> **Độ tin cậy thông tin:** **Xác minh** = đọc trực tiếp file/code/Git/GitHub hoặc chạy lệnh ở phiên hiện tại (`2026-12-15`); **Lịch sử** = bằng chứng chạy Colab T4 GPU ở các phiên trước (`fd6b3af`, `98c5d17`, `PR #109`); **Đề xuất/chờ** = chưa chốt hoặc đang chờ thực hiện.

---

## 1. Tổng quan dự án

- **Tên & mục tiêu:** *Hiragana Handwriting Recognition* — dự án Học máy học thuật bốn thành viên: nghiên cứu, xây dựng, huấn luyện **from scratch** (tuyệt đối không pretrained weights / transfer learning) và so sánh 4 kiến trúc CNN (`ResNet-18`, `VGG-16`, `DenseNet-121`, `MobileNetV3-Small`) cho bài toán phân loại đa lớp ảnh chữ viết tay Hiragana (46 lớp cơ bản).
- **Phạm vi công việc:** pipeline dữ liệu tái lập trên bộ PNG ETL-7 (`16.800` ảnh gốc, `48` mã `JIS X 0201` → lọc sạch còn `16.100` ảnh thuộc `46` lớp Hiragana cơ bản, `350` ảnh/lớp), shared training engine, shared evaluation/benchmark/comparison engine, phân tích lỗi, inference demo và báo cáo trên Google Colab. Không có web backend hay database.
- **Công nghệ & kiến trúc:**
  - **Stack:** Python `>=3.11`, PyTorch / Torchvision (`weights=None`), Pillow, PyYAML, Ruff, Pytest / Pytest-cov; môi trường Google Colab T4 GPU + Google Drive nhóm (`Bài tập nhóm`).
  - **Kiến trúc modular:** `src/data/` (ETL/cleaning/EDA/preprocessing/split/augmentation/dataset/dataloader/release validation), `src/models/` (4 model độc lập + `registry.py`, cấm import chéo giữa model), `src/training/`, `src/evaluation/`, `src/inference/`, `src/utils/`, `scripts/` (CLI mỏng), `configs/`, `experiments/`, `notebooks/`, `artifacts/` (ngoài Git).
- **Giai đoạn phát triển hiện tại *(Xác minh)*:**
  - **Đã hoàn tất & merge vào cả `develop` và `main`:** toàn bộ **EP01 (`DATA-01..08`, #1–#8 `CLOSED`)**, **shared training engine (`TRAIN-01..06`, #9–#14 `CLOSED`)**, **MobileNetV3-Small (`MNV-01` #40 `CLOSED`, `MNV-02..05` đã chọn `EXP-04` trên Colab T4)**, **FINAL-01** (`notebooks/02_preprocessing.ipynb`), **CI cho phép lưu Colab notebook outputs** (`PR #111`/`#112`), **shared evaluation & comparison pipeline (`EVAL-01..06`, PR #110)** và **DenseNet-121 (`DEN-01..07`, PR #109)** đã hoàn tất tới đánh giá `test` (`99.63%`, `Macro F1 = 0.9963`).
  - **Đã merge thẳng vào `main` (`09169b6`), chưa sync về `develop`:** **`VGG-01` (#26 `CLOSED`, PR #114)** — `@Mintori09` đã triển khai `VGG-16` (`vgg16_bn_compact`) từ đầu; nhánh `origin/feature/vgg-02-configure-test-vgg16` (`a75e3fe`) đã có `docs/tasks/VGG-02.md` nhưng chưa mở PR.
  - **Còn là skeleton trên cả `develop` & `main`:** `ResNet-18` (`src/models/resnet18/*`, `#15..#20`, `#24..#25`), `src/models/registry.py` (`INT-01` `#17`), `src/inference/*` (`INT-02..06` `#50..#54`), `notebooks/08_inference_demo.ipynb`, `notebooks/09_final_report.ipynb`.
- **Yêu cầu & ràng buộc cố định:**
  - `num_classes=46` (thứ tự Gojūon `0..45`: `0: あ (0xb1)` … `43: わ (0xdc)`, `44: を (0xa6)`, `45: ん (0xdd)` trong `data/manifests/label_mapping.json`).
  - Tensor đầu vào `(B, 3, 64, 64)` (`BCHW`), `float32`, `polarity: bright_foreground`, grayscale nhân 3 kênh, chuẩn hóa `mean=std=[0.5, 0.5, 0.5]`; nhãn `torch.long` trong `0..45`; `seed=42`.
  - Split cố định `stratified` `70/15/15` (`train: 11.270`, `validation: 2.415`, `test: 2.415`, `0` leakage); không dùng `test` để tuning, early stopping hay chọn checkpoint; không chia lại dataset trong model notebook.
  - Train from scratch hoàn toàn (`weights=None`), không Softmax trước `CrossEntropyLoss`, không commit raw/processed PNGs, weights hay credentials lên Git.

---

## 2. Trạng thái phiên làm việc

- **Mục tiêu chuỗi phiên làm việc vừa qua (của `@rishimataro`):**
  1. Triển khai shared training pipeline (`TRAIN-01..06`) và kiến trúc + thực nghiệm `MobileNetV3-Small` (`MNV-01..05`).
  2. Hoàn thiện báo cáo preprocessing (`FINAL-01`) và hướng dẫn nhanh cho thành viên (`docs/TEAM_QUICKSTART.md`).
  3. Tinh chỉnh `MobileNetV3-Small` (`EXP-04..06`, thêm `training.label_smoothing`), chốt cấu hình chuẩn trên validation.
  4. Review, approve và tích hợp 2 PR lớn của `@TruyenThanhhhh` (`PR #109` DenseNet-121, `PR #110` Evaluation Pipeline), đồng thời sửa CI để cho phép lưu execution outputs của Colab notebook (`PR #111`/`#112`).
- **Đã hoàn thành *(Xác minh / Lịch sử)*:**
  - **`TRAIN-01..06` (#9–#14 `CLOSED`):** toàn bộ engine training/validation, `compose_config`, `label_smoothing`, `Adam`/`AdamW`/`SGD`, `StepLR`/`CosineAnnealingLR`, checkpoint atomic + resume, early stopping, live Colab stdout logging và `cache_preprocessed`.
  - **`MNV-01` (#40 `CLOSED`) & `MNV-02..05` (#41–#44 có đủ bằng chứng Colab T4):**
    - `MobileNetV3-Small` (`1,565,006` params, `0.237281 s/step`, `103.471 MB` peak train VRAM ở `bs=32`); `50/50` tests PyTorch pass trên Colab T4 (`98c5d17`).
    - Đã chạy `EXP-00..EXP-06b` và **chốt `EXP-04`** (`experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml`, run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744`): `AdamW (lr=0.001, wd=0.0005) + CosineAnnealingLR + patience=8 + aug mặc định`, `bs=32`, `label_smoothing=0.0` → **`best_val_loss = 0.052315`** (`ep 30`), **`val_acc = 98.84%`**, **`max_val_acc = 98.92%` (`ep 25`)**.
  - **`FINAL-01` (#55):** hoàn thiện `notebooks/02_preprocessing.ipynb` (đã dry-run local trên `16.100` PNG; chưa ghi kết quả chạy Colab riêng nếu cần).
  - **Workflow & CI (`PR #111`/`#112`):** cập nhật `scripts/check_scaffold.py` cho phép giữ `outputs` và `execution_count` trong `.ipynb`, bổ sung quét secrets/tokens bị lộ trong notebook và `tests/test_check_scaffold.py`.
  - **Tích hợp từ `@TruyenThanhhhh` (`PR #109`, `PR #110`):**
    - `EVAL-01..06` (`src/evaluation/*`, `scripts/{evaluate,compare_models}.py`, `notebooks/07_model_comparison.ipynb`, `tests/test_evaluation.py`).
    - `DEN-01..07` (`src/models/densenet121/*`, `7,001,006` params, `EXP-04` `val_acc=99.83%`, đánh giá `test` chính thức **`99.63%`**, `Macro F1 = 0.9963`, sai `9/2,415` ảnh, benchmark T4 `24.9852 ms/batch`, `57.1309 MB` inference VRAM / `442.912 MB` train VRAM).
  - **Từ `@Mintori09` (`PR #114` trực tiếp vào `main`):** `VGG-01` (`#26 CLOSED`, `src/models/vgg16/*`, `configs/models/vgg16.yaml`, `tests/test_vgg16.py`).
- **Đang thực hiện:**
  - Phiên hiện tại chỉ thực hiện tổng kết và cập nhật `HANDOFF.md` trên `develop` (`ec6d7ad`, working tree trước khi ghi `HANDOFF.md` là sạch, chỉ có thư mục `artifacts/logs/pytest-*` bị Git ignore).
- **Chưa bắt đầu / đang bị chặn:**
  - **`MNV-06` (#45) & `MNV-07` (#46) — SẴN SÀNG LÀM NGAY (vừa được mở khóa bởi PR #110):** chạy `scripts.evaluate` 1 lần duy nhất cho checkpoint `EXP-04` của MobileNetV3-Small trên `test.csv`, xuất error analysis, benchmark T4, cập nhật `docs/research/mobilenetv3.md` & so sánh với DenseNet-121 qua `07_model_comparison.ipynb`.
  - **`MNV-03` (#42 phần registry lookup):** `scripts/train.py` đã fallback trực tiếp qua `_MODEL_MODULE_MAP`, nhưng phần kết nối `src/models/registry.py` vẫn chờ **`INT-01` (#17)** của `@nguyenthuylinh05`.
  - **`RES-01..07` (#15–#20, #24–#25) & `INT-01..06` (#17, #50–#54):** thuộc `@nguyenthuylinh05`, chưa có PR/implementation.
  - **`VGG-02..07` (#27–#32):** `@Mintori09` đang ở nhánh `origin/feature/vgg-02-configure-test-vgg16`; chưa có `VGG-03..07`.
  - **`ENV-03` (#65):** `@rishimataro` và `@TruyenThanhhhh` đã có chạy Colab T4 thực tế; chờ xác nhận của `@nguyenthuylinh05` (`ENV-02`) và `@Mintori09`.
  - **`FINAL-02..08` (#56–#62):** chờ hoàn tất đủ các model/evaluation/inference.
- **Điểm dừng chính xác hiện tại *(Xác minh)*:**
  - Nhánh local: `develop` tại `ec6d7ad` (khớp `origin/develop` `ec6d7ad`), working tree chỉ sửa `HANDOFF.md` (chưa commit).
  - `origin/main` đang ở `09169b6` (chứa thêm `PR #114` `VGG-01` chưa sync về `develop`).
  - `Open PRs = 0`.

---

## 3. Các thay đổi đã thực hiện (đã tích hợp lên GitHub)

| Giai đoạn / PR | Đường dẫn chính | Mục đích & nội dung chính | Branch / Commit |
|---|---|---|---|
| `DATA-01..08` (PR #71–#80) | `src/data/*`, `scripts/{prepare_dataset.py,run_eda.py}`, `data/manifests/*`, `configs/dataset.yaml` | ETL, cleaning (`16.800 → 16.100`), EDA, preprocessing `64×64` RGB, stratified split `70/15/15`, train-only aug, Dataset/DataLoader, Dataset V1 SHA-256 | `develop` & `main` |
| `ENV-01` (PR #81–#90) | `notebooks/environment_setup.py`, `tests/test_environment_setup.py` | Mount Drive nhóm, gộp `repo_dir == drive_root`, đóng gói/bung `etl7_hiragana46_clean_v1.zip` sang SSD `/content/.etl7_cache` | `develop` & `main` |
| `TRAIN-01..06` (PR #91/#93/#99/#100) | `src/training/*`, `src/utils/{config,seed,device,logger}.py`, `scripts/train.py`, `tests/test_{training,checkpoint}.py` | Shared training/val loop, config composer, seed/device/logger (`StreamHandler`), checkpoint/resume, early stopping, `cache_preprocessed` | `develop` & `main` |
| `MNV-01..02` & `TEAM_QUICKSTART` (PR #92/#94–#98) | `src/models/mobilenetv3/*`, `tests/test_{models,mobilenetv3}.py`, `experiments/configs/mobilenetv3_exp01..03.yaml`, `docs/TEAM_QUICKSTART.md` | MobileNetV3-Small scratch (`1,565,006` params), `profile_smoke_step`, test & hướng dẫn 4 thành viên | `develop` & `main` |
| `FINAL-01` (PR #101–#103) | `notebooks/02_preprocessing.ipynb`, `tests/test_training.py` | Báo cáo dữ liệu/tiền xử lý & sửa fixture vẽ nét chữ trong `test_training.py` | `fd6b3af` (`main`) |
| `MNV-05` tuning & chọn `EXP-04` (PR #104–#108) | `src/utils/config.py`, `src/training/{__init__,optimizer,trainer}.py`, `experiments/configs/mobilenetv3_exp04..06*.yaml`, `notebooks/models/06_mobilenetv3.ipynb`, `docs/research/mobilenetv3.md`, `HANDOFF.md` | Thêm `training.label_smoothing` (mặc định `0.0`), chạy `EXP-04..06b` trên T4 (`98c5d17`), chốt `EXP-04` (`98.84%` / `98.92%`) | `67dd990` (`develop`), `160a0b5` (`main`) |
| `EVAL-01..06` (PR #110, PR #113) | `src/evaluation/{__init__,evaluator,metrics,confusion_matrix,error_analysis,benchmark,comparison}.py`, `scripts/{evaluate,compare_models}.py`, `notebooks/07_model_comparison.ipynb`, `tests/test_evaluation.py` | Shared evaluation pipeline, 46-class metrics, confusion matrix PNG/CSV/JSON, error gallery Pillow, benchmark latency/VRAM, bảng so sánh 4 model | `14e427e` (`develop`), `2da7f7b` (`main`) |
| `DEN-01..07` (PR #109, PR #113) | `src/models/densenet121/*`, `tests/test_densenet121.py`, `experiments/configs/densenet121_exp01..05*.yaml`, `notebooks/models/05_densenet121.ipynb`, `docs/research/densenet121.md` | DenseNet-121 scratch (`7,001,006` params), chạy `EXP-01..05` (`99.83%` val) & đánh giá `test` (`99.63%`) | `ec6d7ad` (`develop`), `2da7f7b` (`main`) |
| `CI Notebook Policy` (PR #111, PR #112) | `scripts/check_scaffold.py`, `tests/test_check_scaffold.py`, `docs/TEAM_QUICKSTART.md`, `HANDOFF.md` | Cho phép lưu Colab execution `outputs` và `execution_count` trong `.ipynb`, kiểm tra kiểu và chặn secrets | `48f37b7` (`develop`), `5c41c86` (`main`) |
| `VGG-01` (PR #114 — *chỉ mới ở `main`*) | `configs/models/vgg16.yaml`, `src/models/vgg16/{__init__,blocks,model}.py`, `tests/test_vgg16.py` | Kiến trúc `VGG-16` (`vgg16_bn_compact`) từ đầu; merge thẳng vào `main` | `09169b6` (`origin/main`, chưa vào `develop`) |

### Trạng thái Git & GitHub đã xác minh (`2026-12-15`)
- `origin/develop`: `ec6d7ad` (`HEAD` local đang đứng tại `develop` `ec6d7ad`).
- `origin/main`: `09169b6` (đi trước `develop` ở PR #114 `VGG-01`, và 3 commit dọn nhầm đường dẫn Colab `05ee00a..5f9381b` có diff ròng bằng 0).
- Remote feature branches chưa merge: `origin/feature/vgg-02-configure-test-vgg16` (`a75e3fe`), cùng một số ref nhánh cũ đã merge như `origin/feature/den-01-densenet121` (giữ tạm vì cell 2 của `05_densenet121.ipynb` checkout nhánh này).
- Open PRs: `0`.
- Issues `CLOSED` (`16` issues): `#1..#14` (`DATA-01..08`, `TRAIN-01..06`), `#26` (`VGG-01`), `#40` (`MNV-01`).
- Issues `OPEN` của `@rishimataro` (`11` issues): `#41` (`MNV-02`), `#42` (`MNV-03`), `#43` (`MNV-04`), `#44` (`MNV-05`), `#45` (`MNV-06`), `#46` (`MNV-07`), `#55` (`FINAL-01`), `#59..#62` (`FINAL-05..08`), `#65` (`ENV-03`).

---

## 4. Vấn đề và giải pháp

| Vấn đề | Nguyên nhân / ảnh hưởng | Đã thử → kết quả | Giải pháp đã chọn / hướng tiếp theo |
|---|---|---|---|
| **Colab lưu `.ipynb` có outputs bị CI chặn trước đây** | `scripts/check_scaffold.py` cũ chặn mọi cell có `outputs` hoặc `execution_count != null` | Trước đây phải dùng hotfix PR xóa outputs (#75, #89, #103, #106); user yêu cầu cho phép giữ phần chạy | **PR #111/#112:** bỏ rule ép xóa outputs trong `check_notebook()`, giữ kiểm tra Jupyter v4 schema + quét token/secrets + `tests/test_check_scaffold.py`. **Lưu ý:** vẫn phải kiểm tra `ruff check .` khi sửa code cell `.ipynb` |
| **`origin/main` đi trước `origin/develop` (`09169b6` vs `ec6d7ad`)** | PR #114 (`VGG-01`) của `@Mintori09` merge thẳng vào `main` bỏ qua `develop`, trước đó `5f9381b` cũng commit trực tiếp lên `main` | Nếu tách nhánh mới từ `develop` chưa sync thì thiếu `VGG-01`, và lúc `develop → main` dễ phát sinh xung đột/lệch | **Đề xuất:** mở PR sync `main → develop` (hoặc merge `origin/main` vào `develop` qua PR) trước khi tạo feature lớn mới; tuân thủ `feature/* → develop → main` |
| **Dao động `val_loss` ở nửa sau & sai lệch giữa 2 phiên chạy (`EXP-01..03`)** | Constant `lr=0.001` (`scheduler: none`) + `weight_decay=0.0` khiến mô hình nhảy quanh đáy loss; GPU non-determinism làm `15:14` vs `16:39` lệch ~1% | Thử giảm LR cố định `0.0003` (`EXP-02`) → plateau sớm (`94.74%`); thử `AdamW (wd=0.0005) + CosineAnnealingLR + patience=8` (`EXP-04`) | **`EXP-04`** giảm `val_loss` một nửa (`0.1005 → 0.052315`) và đạt `98.84%` (`max 98.92%`) rất mượt suốt 30 epoch; `EXP-06` (`label_smoothing=0.05`) đạt `98.88%`/`98.96%` (chênh 1/2,415 ảnh). Chốt `EXP-04` để giữ đồng nhất `CrossEntropyLoss` thuần |
| **Colab dùng chung `<drive_root>` gây conflict Git giữa nhiều thành viên** | Nhiều người cùng chạy Colab trực tiếp trên `drive_root` của Drive nhóm khi checkout branch khác nhau | `@TruyenThanhhhh` đề xuất pattern tốt trong `05_densenet121.ipynb` & `07_model_comparison.ipynb` | Truyền `repo_dir="/content/hiragana-handwriting-recognition"` trong `setup_environment()` để code Git chạy trên SSD `/content`, còn `clean_dir`/`artifacts/`/`metrics/` vẫn đọc/ghi vào Drive nhóm |
| **`05_densenet121.ipynb` checkout nhánh feature đã merge** | Cell `den-verify-data` chạy `!git checkout feature/den-01-densenet121` | Nếu xóa nhánh `feature/den-01-densenet121`, notebook trên `main` sẽ lỗi cell 2 | Tạm giữ nhánh remote `feature/den-01-densenet121`; nhắc `@TruyenThanhhhh` bỏ dòng checkout nhánh feature ở PR sau |
| **Edge-case nhỏ trong `src/evaluation/comparison.py` (`PR #110`)** | Khi `--metrics-dir` có nhiều run cùng model (vd `validation` + `test`), `rglob` ghi đè theo alphabet và `duplicate_warnings` chưa xuất ra `discrepancies` | Chưa sửa (giữ nguyên code teammate khi review) | Dùng `--metrics <path_chính_thức>` hoặc đặt tên thư mục sạch khi chạy `compare_models`; ghi chú `@TruyenThanhhhh` vá ở PR follow-up |
| **Không có `torch`/`numpy` trong `.venv` local & CI; `WinError 5` ở Windows temp** | `.venv` & CI chỉ cài `ruff pyyaml pytest pytest-cov pillow`; quyền thư mục temp/pytest_cache Windows bị chặn | Các test có `torch` skip ở local/CI (`17 skipped`); `pytest` mặc định lỗi temp | Truyền `-o cache_dir=... --basetemp=...` (hoặc `-p no:cacheprovider`) trỏ vào `artifacts/logs/` rồi xóa thư mục tạm sau khi chạy; chạy test PyTorch thật trên Colab T4 |
| **Drive FUSE rớt file nhỏ & lỗi `Clean output already exists`** | `prepare_dataset` fail nếu tạo sẵn thư mục, Drive FUSE chậm/rớt 16.100 PNG | Đóng gói `etl7_hiragana46_clean_v1.zip` trên Drive + bung sang SSD `/content/.etl7_cache` | Đã giải quyết hoàn toàn ở PR #83–#88; **không** giải nén hàng chục nghìn PNG rời trực tiếp lên `/content/drive` |

**Không nên lặp lại:**
- Không merge nhánh `feature/*` trực tiếp lên `main` bỏ qua `develop` như PR #114.
- Không `git clone` thẳng vào `<drive_root>` khi đã có `data/`/`artifacts/`; không giải nén PNG rời trực tiếp lên `/content/drive`.
- Không sửa trực tiếp module thuộc owner khác (`src/models/{resnet18,vgg16,densenet121}`, `src/models/registry.py`, `src/evaluation/*`, `src/inference/*`) khi chưa phối hợp qua issue/review.
- Không đánh dấu xong hoặc đóng issue nếu chưa có bằng chứng chạy thực tế (không coi syntax-only hoặc skipped PyTorch tests là pass nghiệp vụ).

---

## 5. Các quyết định kỹ thuật quan trọng

1. **Canonical 46 lớp & Gojūon mapping:** `data/manifests/label_mapping.json` (`0..45`), loại `0xde`/`0xdf`, cố định cho mọi model & evaluation/inference.
2. **Tiền xử lý & Split chung:** polarity `bright_foreground`, crop bbox Otsu (`margin_ratio=0.12`), resize `64×64` RGB, `mean=std=[0.5, 0.5, 0.5]`, `stratified` `70/15/15` (`11.270 / 2.415 / 2.415`, `seed=42`, `split_digest_sha256 = e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`).
3. **Training Contract & `label_smoothing`:** mặc định `loss: cross_entropy` (`label_smoothing: 0.0`) theo `configs/base.yaml`; hỗ trợ trường tùy chọn `training.label_smoothing` trong `[0.0, 1.0)` cho các model tự thử nghiệm (phải ghi rõ trong config và báo cáo).
4. **Chốt cấu hình `MobileNetV3-Small` (`EXP-04`):** chọn `experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml` (`AdamW lr=0.001, wd=0.0005, CosineAnnealingLR, patience=8, aug=true, bs=32, label_smoothing=0.0`) thay vì `EXP-06` (`label_smoothing=0.05`, chênh `1/2,415` ảnh val) để giữ đồng nhất 100% hàm loss mặc định với nhóm.
5. **Chính sách Colab notebook outputs (`PR #111`/`#112`):** cho phép giữ `outputs` và `execution_count` hợp lệ trong `.ipynb`, nhưng `scripts/check_scaffold.py` kiểm tra schema JSON v4 và chặn secret tokens; `ruff check .` vẫn kiểm tra code cell trong `.ipynb`.
6. **Quy ước báo cáo kết quả công bằng (`docs/TEAM_QUICKSTART.md` & `EVAL-01..06`):** dùng `scripts.evaluate` 1 lần duy nhất trên `test.csv` (`shuffle=False`, `drop_last=False`, no aug) sau khi đã chốt model bằng `validation`; bắt buộc báo `Accuracy`, `Macro Precision/Recall/F1` (chia đủ 46 lớp), `Confusion Matrix 46×46`, tham số, weights size và latency cùng phần cứng.
7. **Quyết định còn mở / cần nhóm phối hợp:**
   - Sync PR #114 (`VGG-01` trên `main`) ngược về `develop` để hai nhánh chính thống nhất.
   - Đóng các issue của `@rishimataro` đã đủ bằng chứng (`#41`, `#43`, `#44`, và `#55` nếu nhóm thống nhất; `#42` còn phần `registry.py` chờ `INT-01`).
   - Đồng bộ `.github/CODEOWNERS` và `docs/TEAM_WORKFLOW.md` nếu muốn cập nhật chính thức việc `TRAIN-01..06` đã chuyển từ `@Mintori09` sang `@rishimataro`.

---

## 6. Tài liệu cần đọc trước khi tiếp tục (theo thứ tự ưu tiên)

| Ưu tiên | Đường dẫn | Mục đích & nội dung cần nắm |
|---|---|---|
| 1 | `AGENTS.md` | Quy tắc agent, hợp đồng 46 lớp `64×64` BCHW `weights=None`, ownership, chống leakage, cấm tự commit/push/đóng issue |
| 2 | `HANDOFF.md` | File này — trạng thái live tính đến `2026-12-15`, PR #109–#114, checkpoint `EXP-04` và việc làm ngay (`MNV-06..07`) |
| 3 | `docs/GIT_WORKFLOW.md`, `CONTRIBUTING.md` | Gitflow (`feature/*` → squash `develop` → merge commit `main`), conventional commits + Task ID, `Refs #N` |
| 4 | `docs/TEAM_WORKFLOW.md`, `docs/TEAM_QUICKSTART.md` | Phân công 4 thành viên, rule đồng bộ loss/test/weights, lưu Colab outputs giữ kết quả & tránh đè `main` |
| 5 | `docs/EXPERIMENT_PROTOCOL.md`, `docs/ARCHITECTURE.md` | Giao thức đóng băng `test` trước final eval, quy ước benchmark cùng phần cứng, luồng phụ thuộc giữa modules |
| 6 | `configs/base.yaml`, `configs/dataset.yaml`, `configs/models/mobilenetv3_small.yaml`, `experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml` | Hợp đồng cấu hình chung và cấu hình `EXP-04` đã chốt của MobileNetV3-Small |
| 7 | `scripts/evaluate.py`, `scripts/compare_models.py`, `notebooks/07_model_comparison.ipynb` | CLI & notebook dùng chung (`EVAL-01..06`, mới merge từ PR #110) để chạy `MNV-06` & so sánh với DenseNet-121 |
| 8 | `docs/research/mobilenetv3.md`, `docs/research/densenet121.md` | Kết quả validation của MobileNetV3-Small (`EXP-04`: `98.84%`/`98.92%`) và mẫu báo cáo `test` + benchmark của DenseNet-121 (`99.63%`) |
| 9 | `notebooks/models/06_mobilenetv3.ipynb`, `notebooks/environment_setup.py` | Notebook thực nghiệm MobileNetV3-Small và helper mount Drive + SSD cache (`repo_dir`, `PATHS["metrics"]`) |
| 10 | `.github/workflows/ci.yml`, `.github/CODEOWNERS`, `pyproject.toml`, `scripts/check_scaffold.py` | CI checks (`compileall`, `check_scaffold.py`, `ruff check .`, `pytest --cov=src.data --cov-fail-under=80`), policy notebook mới |

---

## 7. Quy trình làm việc

1. **Tiếp nhận & kiểm tra trước:** xác minh `git fetch origin`, `git status --short --branch`, so sánh `origin/develop` vs `origin/main`, kiểm tra `gh pr list --state open` và `gh issue view <N>` trước khi code.
2. **Phân tách nhánh chuẩn Gitflow:** tách nhánh mới từ `develop` mới nhất (hoặc sync `main` vào `develop` trước nếu cần `VGG-01`); đặt tên `feature/<task-id>-<slug>` / `fix/...` / `docs/...`; **không** code hay push trực tiếp lên `main`/`develop`.
3. **Lập kế hoạch & TDD:** với task có logic mới, viết plan ngắn vào `docs/superpowers/plans/YYYY-MM-DD-<task-slug>.md`, viết test thất bại (**RED**) trước khi triển khai (**GREEN**) và refactor sạch; giữ nguyên mọi comment/docstring không liên quan.
4. **Bảo vệ ranh giới module:** không sửa code của TV01 (`resnet18`, `registry.py`, `inference/`), TV02 (`vgg16`), TV03 (`densenet121`, `evaluation/`) khi chưa thống nhất qua issue/PR.
5. **Kiểm thử & chất lượng trước bàn giao:** chạy `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest` (tách rõ test chạy được ở `.venv` vs test PyTorch chạy trên Colab T4), `git diff --check`.
6. **Quy trình Colab:** ưu tiên truyền `repo_dir="/content/hiragana-handwriting-recognition"` trong `setup_environment()` để tránh conflict `.git` trên Drive nhóm; notebook `.ipynb` được phép giữ cell outputs nhưng phải sạch tokens/credentials và pass `ruff check .`.
7. **Không tự ý thao tác ngoài phạm vi:** chỉ commit, push, mở PR, merge hoặc đóng GitHub Issue khi người dùng yêu cầu rõ.

---

## 8. Danh sách công việc tiếp theo (theo dependency & ownership)

| Task ID / Issue | Owner | Trạng thái | Priority | Dependency | Module / File liên quan | Hướng triển khai & Tiêu chí nghiệm thu (AC / DoD) |
|---|---|---|---|---|---|---|
| *(Repo Sync)* | `@rishimataro` / Team | `Cần sớm` | P0 | PR #114 đã ở `main` | `develop` ↔ `main` | Sync `origin/main` (`09169b6`, `VGG-01`) về `develop` qua PR để 2 nhánh chính không lệch nhau |
| **`MNV-06`** (#45) | TV04 (`@rishimataro`) | **`Ready` (vừa mở khóa)** | P0 | `EVAL-01..04` (đã merge PR #110), `EXP-04` (đã chốt) | `notebooks/models/06_mobilenetv3.ipynb`, `scripts/evaluate.py`, `docs/research/mobilenetv3.md` | Thêm cell chạy `python -m scripts.evaluate --checkpoint <EXP-04/best.pt> --model-config configs/models/mobilenetv3_small.yaml --split test --run-stage final --output-dir "{PATHS['metrics']}/mobilenetv3_final_test" --run-benchmark` trên Colab T4; kiểm tra `n_samples=2415`, lưu `metrics.json`, confusion matrix, error gallery, `benchmark.json` và phân tích lỗi thật |
| **`MNV-07`** (#46) | TV04 (`@rishimataro`) | **`Ready` sau `MNV-06`** | P0 | `MNV-06` (#45) | `docs/research/mobilenetv3.md`, `notebooks/models/06_mobilenetv3.ipynb`, `HANDOFF.md` | Hoàn thiện bảng kết quả `EXP-01..06` + `test` + latency/VRAM + error analysis + checkpoint/artifact paths trên Drive cho MobileNetV3-Small; cập nhật notebook sạch lint |
| `MNV-02..05` (#41–#44), `FINAL-01` (#55) | TV04 (`@rishimataro`) | `OPEN` *(đã có bằng chứng)* | P0 | Đối chiếu AC + `INT-01` (cho `#42`) | `src/models/mobilenetv3/*`, `notebooks/02_preprocessing.ipynb` | Rà soát & comment bằng chứng lên issue; đóng `#41`, `#43`, `#44`, `#55` (và `#42` sau khi `INT-01` hoàn tất) khi được người dùng duyệt |
| `ENV-03` (#65) | ALL | `OPEN` | P0 | `ENV-01`/`ENV-02` | `docs/environment.md`, Drive `logs/environment_setup_*.json` | Chờ `@nguyenthuylinh05` & `@Mintori09` xác nhận log Colab T4 GPU trên bản mới |
| `VGG-02..07` (#27–#32) | TV02 (`@Mintori09`) | `OPEN` (`VGG-02` đang có branch) | P0 | `VGG-01` (#26 `CLOSED`) | `src/models/vgg16/*`, `docs/tasks/VGG-02.md`, `notebooks/models/04_vgg16.ipynb` | Mở PR `VGG-02`, tích hợp `scripts/train.py`, chạy `EXP-01..`, đánh giá `test` qua `scripts.evaluate` |
| `RES-01..07` (#15–#20, #24–#25) | TV01 (`@nguyenthuylinh05`) | `OPEN` | P0 | Không (`RES-01` độc lập) | `src/models/resnet18/*`, `notebooks/models/03_resnet18.ipynb` | Implement ResNet-18 from scratch, tests, train baseline/experiments & `test` eval |
| `INT-01..06` (#17, #50–#54) | TV01 (`@nguyenthuylinh05`) | `OPEN` | P0 | `*-01` & trained checkpoints | `src/models/registry.py`, `src/inference/*`, `scripts/predict.py`, `demo/`, `notebooks/08_inference_demo.ipynb` | Factory `registry.py` (`INT-01`), load checkpoint/mapping & predict (`INT-02..05`), Gradio demo (`INT-06`) |
| `EVAL-01..06` (#21–#23, #47–#49) | TV03 (`@TruyenThanhhhh`) | `OPEN` *(code đã merge PR #110)* | P0 | Checkpoints từ ≥2–4 model cho bảng cuối | `src/evaluation/*`, `notebooks/07_model_comparison.ipynb` | Bổ sung fix nhỏ `comparison.py` (nếu cần), chạy `07_model_comparison.ipynb` khi có thêm model, đóng issue sau khi xác nhận đủ 2–4 model |
| `FINAL-02..08` (#56–#62) | TV02, TV03, TV01, ALL | `OPEN` | P0 | Hoàn tất các model, `EVAL-*`, `INT-*` | `notebooks/09_final_report.ipynb`, `docs/` | Tổng hợp báo cáo từng phần, E2E test (`FINAL-06`), chuẩn bị slide/demo (`FINAL-08`) |

---

## 9. Hành động tiếp theo ngay lập tức (phiên tiếp theo của `@rishimataro`)

1. **Xác minh lại trạng thái thực tế trước khi thao tác:**
   - Chạy `git fetch origin`, kiểm tra `git log --oneline -n 5 origin/main` vs `origin/develop`, kiểm tra `gh pr list --state open` (xem `@Mintori09` đã mở PR cho `VGG-02` hoặc `@nguyenthuylinh05` đã mở PR `RES-01`/`INT-01` chưa).
2. **Đọc các file mục tiêu cho `MNV-06` (#45) & `MNV-07` (#46):**
   - `gh issue view 45` và `gh issue view 46`
   - [scripts/evaluate.py](scripts/evaluate.py), [scripts/compare_models.py](scripts/compare_models.py), [notebooks/07_model_comparison.ipynb](notebooks/07_model_comparison.ipynb)
   - [notebooks/models/06_mobilenetv3.ipynb](notebooks/models/06_mobilenetv3.ipynb), [docs/research/mobilenetv3.md](docs/research/mobilenetv3.md), [docs/research/densenet121.md](docs/research/densenet121.md) (tham khảo cấu trúc báo cáo `test` + error analysis + benchmark).
3. **Chuẩn bị cell chạy `MNV-06` cho `MobileNetV3-Small` (trên nhánh mới tách từ `develop` mới nhất — nhớ hỏi sync `main` (`VGG-01`) vào `develop` nếu cần):**
   - Trong [notebooks/models/06_mobilenetv3.ipynb](notebooks/models/06_mobilenetv3.ipynb), bổ sung mục **6. Đánh giá chính thức trên tập Test & Benchmark (`MNV-06`)**:
     - Gợi ý cập nhật `setup_environment(..., repo_dir="/content/hiragana-handwriting-recognition")` (tránh xung đột `.git` trên Drive nhóm như mẫu `05_densenet121.ipynb`).
     - Thêm cell gọi:
       ```bash
       !python -m scripts.evaluate \
         --checkpoint "{PATHS['model_artifacts']}/checkpoints/mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744/best.pt" \
         --model-config configs/models/mobilenetv3_small.yaml \
         --data-root "{PATHS['clean_dir']}" \
         --split test \
         --run-stage final \
         --output-dir "{PATHS['metrics']}/mobilenetv3_final_test" \
         --run-benchmark
       ```
     - Kiểm tra trước xem file checkpoint `best.pt` của run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744` có tồn tại trên Drive nhóm không (và kiểm tra `PATHS["metrics"]` chưa có artifact cũ bị trùng cho `mobilenetv3_small`).
   - Sau khi người dùng chạy cell trên Colab T4 và gửi kết quả (hoặc lưu notebook mới có outputs hợp lệ), cập nhật `docs/research/mobilenetv3.md` (`MNV-07`) với số liệu `test` (`Accuracy`, `Macro P/R/F1`, top confused pairs, error analysis, `benchmark.json`) và chạy đối chiếu 2 model (`DenseNet-121` vs `MobileNetV3-Small`) qua `notebooks/07_model_comparison.ipynb`.
4. **Rủi ro & điều cần tránh:**
   - Tuyệt đối **chỉ chạy đánh giá tập `test` 1 lần duy nhất** trên checkpoint `EXP-04` đã chốt; không thử nhiều checkpoint rồi chọn cái cao nhất trên `test`.
   - Khi chạy `scripts.compare_models --metrics-dir "{PATHS['metrics']}"`, kiểm tra tránh để lẫn các thư mục `validation` test phụ cùng `model_key` trong `PATHS["metrics"]` (do edge-case ghi đè ở `comparison.py`).

---

## 10. Quy trình sau khi hoàn thành một task

1. Đối chiếu toàn bộ Acceptance Criteria trong GitHub Issue tương ứng (không tự đánh dấu Done nếu thiếu bằng chứng thật).
2. Chạy đầy đủ kiểm tra local: `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest` (với `--cov=src.data --cov-fail-under=80`), `git diff --check`.
3. Kiểm tra lỗi hồi quy tới module dùng chung (`src/data/`, `src/training/`, `src/evaluation/`) và hợp đồng `(B, 3, 64, 64)` / `num_classes=46` / `torch.long`.
4. Rà soát diff: không file thừa, không đường dẫn máy cá nhân, không secrets/tokens trong code hoặc outputs notebook, không weights/PNGs lớn.
5. Cập nhật tài liệu nghiên cứu/kiến trúc (`docs/research/*.md`, `docs/ARCHITECTURE.md`) và trạng thái thực tế vào `HANDOFF.md`.
6. Chỉ stage tường minh theo file, commit (`<type>: <TASK-ID> <mô tả>`, `Refs #N`), push, mở PR vào `develop` hoặc merge/đóng issue **khi người dùng yêu cầu rõ**.
7. Xác định rõ task kế tiếp hoặc blocker (ví dụ thiếu `torch` ở local, chờ `INT-01`/`RES-01`) trước khi kết thúc phiên.

---

## 11. Các lưu ý và rủi ro

- **`develop` và `main` đang lệch nhau tại `PR #114` (`VGG-01`):** `origin/main` (`09169b6`) đang có `src/models/vgg16/*` chưa có trên `origin/develop` (`ec6d7ad`). Nếu làm việc tiếp trên nhánh tách từ `develop` mà không sync trước, khi merge lên `main` dễ nhầm trạng thái code giữa 2 nhánh.
- **Nhánh `origin/feature/vgg-02-configure-test-vgg16` (`a75e3fe`) đã push lên remote nhưng chưa mở PR:** không tự ý đụng hoặc xóa nhánh này của `@Mintori09`.
- **Môi trường `.venv` local & CI không có `torch`/`numpy`:** GitHub Actions CI chỉ cài `ruff pyyaml pytest pytest-cov pillow`. Mọi code/test trong `src/models/`, `src/training/`, `src/evaluation/` nếu import `torch` trực tiếp ở top-level sẽ làm `pytest` ở CI/local gãy collection — phải dùng lazy import (`importlib.import_module("torch")`) và `pytest.importorskip("torch")` / `skipif`.
- **Lệch metadata ownership giữa live GitHub và tài liệu/CODEOWNERS:** `TRAIN-01..06` (#9–#14) đã hoàn tất và đóng dưới assignee `@rishimataro`, nhưng `.github/CODEOWNERS` và `docs/TEAM_WORKFLOW.md` vẫn ghi `@Mintori09` cho `src/training/` và `scripts/train.py`; giữ `@Mintori09` làm reviewer hoặc cập nhật đồng bộ khi cả nhóm thống nhất.
- **Technical debt ở các notebook chưa triển khai:** `03_resnet18.ipynb` và `04_vgg16.ipynb` vẫn giữ mẫu `!wget -q -O environment_setup.py ...` cũ; `05_densenet121.ipynb` vẫn có dòng `git checkout feature/den-01-densenet121` trong cell 2.
- **Branch protection:** nhánh `main` chưa khóa chặt trực tiếp (bằng chứng là `PR #114` và các commit Colab trước đây vẫn vào thẳng `main`), cần cẩn thận tuân thủ Gitflow thủ công.

---

## 12. Thông tin khôi phục môi trường làm việc

### Môi trường Local (Windows)
- Interpreter đã xác minh: `.venv/Scripts/python.exe` (Python `3.13.5`, Pillow `13.0.0`, pytest `9.2.0`, pytest-cov `7.1.0`, Ruff `0.17.7`, PyYAML `6.0.4`). CI dùng Ubuntu Python `3.11`.
- Lệnh kiểm tra chuẩn tại repository root (chú ý truyền `cache_dir` và `basetemp` vào `artifacts/logs/` để tránh `WinError 5` ở Windows temp mặc định, sau đó dọn thư mục tạm):

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
git fetch origin
git status --short --branch
.\.venv\Scripts\python.exe scripts/check_scaffold.py
.\.venv\Scripts\python.exe -m compileall -q src scripts tests notebooks/environment_setup.py
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -ra --cov=src.data --cov-report=term-missing --cov-fail-under=80 -o cache_dir=artifacts/logs/pytest-cache-tmp --basetemp=artifacts/logs/pytest-tmp
Remove-Item -Recurse -Force -ErrorAction SilentlyContinue artifacts/logs/pytest-cache-tmp, artifacts/logs/pytest-tmp
git diff --check
```

- **Kết quả chạy xác minh trực tiếp trên `develop` (`ec6d7ad`, `2026-12-15`):**
  - `check_scaffold.py`: PASS (`159` files).
  - `compileall`: PASS (`exit 0`).
  - `ruff check .`: PASS (`All checks passed!`).
  - `pytest`: **`146 passed, 17 skipped in 125.92s`**, coverage `src.data` = **`89.98%`** (`16` test skip do `.venv` thiếu `torch`, `1` test skip là skeleton `test_inference.py`).
  - Pytest với PyTorch thật được kiểm chứng trên Colab T4 (`98c5d17`): **`50 passed in 20.19s`** (`test_models`, `test_mobilenetv3`, `test_training`, `test_checkpoint`).

### Môi trường Google Colab (PyTorch GPU + Drive nhóm)
```python
!wget -q -O /tmp/environment_setup.py \
  https://raw.githubusercontent.com/rishimataro/hiragana-handwriting-recognition/main/notebooks/environment_setup.py

import importlib.util
spec = importlib.util.spec_from_file_location("environment_setup", "/tmp/environment_setup.py")
environment_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(environment_setup)

env = environment_setup.setup_environment(
    model_name="mobilenetv3",
    repo_dir="/content/hiragana-handwriting-recognition",
    require_team_drive=True,
)
PATHS = env["paths"]
```
Lưu ý: truyền `repo_dir="/content/hiragana-handwriting-recognition"` để code chạy trên SSD cục bộ (tránh conflict Git trên Drive nhóm), trong khi `PATHS["clean_dir"]`, `PATHS["model_artifacts"]` và `PATHS["metrics"]` vẫn liên kết đúng với Drive nhóm.
