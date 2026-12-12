# HANDOFF — Bàn giao dự án Hiragana Handwriting Recognition

Cập nhật ngày 12/12/2026 (~16:04 UTC+7, Asia/Saigon); PR [#71](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/71) (`DATA-04`) đã MERGED vào `develop` (`788c017`), PR [#74](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/74) (`develop` → `main`) đang OPEN nhưng CI chặn do `origin/main` có notebook chưa xóa output, và đã hoàn tất triển khai local `DATA-07 (#7)` trên `feature/data-07-dataset-loader`.
Workspace: `E:/SEM7/03_HOCMAY/hiragana-handwriting-recognition`.
File: `HANDOFF.md` ở repository root. Bản này ghi điểm dừng chính xác sau khi triển khai và kiểm chứng local `DATA-07 (#7)`.

## 1. Đọc ngay: điểm dừng chính xác

- **Gitflow & Branch hiện tại:**
  - `origin/main`: `40c5ad1` (có thêm 5 commit Colab/`ENV-01` trực tiếp trên `main`: `6121180`, `f617185`, `4afea3c`, `e712984`, `40c5ad1`).
  - `origin/develop` và local `develop`: `788c017` (PR #67 `DATA-02`, PR #69 `DATA-03`, PR #72 `DATA-05`, PR #71 `DATA-04` đều đã MERGED; CI push `48954997037` **SUCCESS**).
  - **PR #74 (`develop` → `main`, `DATA-04` + `DATA-05`):** [#74 — release: merge develop (DATA-04 and DATA-05) into main](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/74), `OPEN`, **blocker CI**: job `48955050602` fail tại `scripts/check_scaffold.py` vì `origin/main` có output chưa clear trong `notebooks/01_dataset_eda.ipynb` (`f617185`, 7 cell) và `notebooks/models/05_densenet121.ipynb` (`e712984`, 1 cell của TV03).
  - **PR #73 (`DATA-06`):** [#73 — feat: DATA-06 implement train-only label-preserving augmentation](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/73), `OPEN`, base `develop`, head `feature/data-06-augmentation` (`5ba3107`).
  - **Branch đang mở:** `feature/data-07-dataset-loader` (tách trực tiếp từ `develop` `788c017`). Toàn bộ thay đổi DATA-07 hiện ở working tree, **chưa commit/push**.
- **DATA-07 #7 (đã triển khai xong code, tests, docs & kiểm chứng 1 batch cho cả 3 split thật):**
  - Module mới: `src/data/dataset.py` (`ManifestRecord`, `DatasetConfig`, `load_split_manifest`, `HiraganaManifestDataset`) và `src/data/dataloader.py` (`DataLoaderConfig`, `DeterministicDataLoader`, `build_dataloader`, `build_dataloaders`, `build_dataloaders_from_configs`, `inspect_loader_batch`, CLI `python -m src.data.dataloader`).
  - Kiểm chứng thực tế: chạy `python -m src.data.dataloader` trên `data/processed/etl7_hiragana46_clean_v1` + `data/manifests/{train,validation,test}.csv` xác nhận batch `[32, 3, 64, 64]`, `has_nan=false`, `value_min=-1.0`, `value_max=0.882353`, `train` `shuffle=true` (`11.270`), `validation`/`test` `shuffle=false`, `drop_last=false` (`2.415`/`2.415`). Chi tiết tại [DATA07_DATASET_DATALOADER_REPORT.md](docs/DATA07_DATASET_DATALOADER_REPORT.md).
- **Task tiếp theo của `rishimataro`:** Quyết định xử lý blocker notebook output trên `main` (`PR #74`), commit/push `feature/data-07-dataset-loader` mở PR vào `develop` (`Refs #7`), và thực hiện `DATA-08 (#8)`.

Độ tin cậy: **Xác minh** = đã đọc code/files/Git/GitHub hoặc chạy lệnh; **Lịch sử** = bằng chứng phiên trước ghi rõ; **Người dùng xác nhận** không đồng nghĩa nghiệm thu tự động; **Đề xuất/chờ** không được coi là quyết định đã khóa.

## 2. Tổng quan dự án và contract

Hiragana Handwriting Recognition: dự án học máy cấp đại học, supervised multiclass image classification; nghiên cứu/so sánh ResNet-18, VGG-16, DenseNet-121, MobileNetV3-Small. Yêu cầu tối thiểu hai model thực sự train/so sánh, kế hoạch nhóm là cả bốn.

Stack: Python>=3.11, PyTorch/Torchvision, Pillow/NumPy và thư viện trong requirements; VS Code, Colab GPU, GitHub, local/Drive. Không có database, backend hoặc service phải khởi động. Gradio thuộc INT-06 tương lai, chưa triển khai.

Kiến trúc modular: `src/data` → shared training/evaluation; `src/models` chỉ architecture/registry; inference và utils tách riêng. Scripts điều phối, notebook gọi shared API/trình bày, configs quản lý thiết lập, experiments/configs lưu thiết kế run, artifacts ngoài Git. Không import trực tiếp giữa model modules.

Ràng buộc đã thống nhất:

- Train from scratch; Torchvision `weights=None`, không pretrained/transfer learning hoặc tải weights ngầm.
- Contract model: 46 lớp, seed42, RGB từ grayscale lặp ba kênh, 64×64 configurable, BCHW, target torch.long 0–45, logits B×46. Không Softmax trước CrossEntropyLoss.
- Raw thực có 48 mã, 64×63/L: khác training contract. Không tự đổi model thành48, resize raw hoặc coi acquisition manifest là train manifest.
- Chung version/mapping/split/protocol. Không tuning/early stopping/chọn checkpoint bằng test; không tự split trong model notebook.
- Writer split70/15/15 và normalize mean/std0.5 là đề xuất chưa khóa. Thiếu writer metadata thì không tuyên bố split writer-level.
- Base config sở hữu dimensions/classes/seed/training defaults; dataset config sở hữu paths/preprocessing/split; model config chỉ name/variant/weights. Config loader chưa triển khai.

## 3. Thành viên và backlog thực tế

| Role | GitHub chính xác | Model | Shared ownership |
|---|---|---|---|
| TV01 | nguyenthuylinh05 | ResNet-18 | Registry/integration/inference/demo, ENV-02 |
| TV02 | Mintori09 | VGG-16 | Training/config/checkpoint/resume |
| TV03 | TruyenThanhhhh | DenseNet-121 | Evaluation/comparison, ENV-01 |
| TV04 | rishimataro | MobileNetV3-Small | Dataset/data pipeline, báo cáo dữ liệu |

Không dùng display name Thuylinh0307 thay username TV01 hoặc biến thể thiếu ký tự TruyenThanhhhh. ENV-03 và FINAL-05..08 giữ đủ bốn assignee.

- Repo: https://github.com/rishimataro/hiragana-handwriting-recognition
- Remote: `git@github.com:rishimataro/hiragana-handwriting-recognition.git` (fetch/push).
- Project: https://github.com/users/rishimataro/projects/1 — 65 item.
- Đã import đúng65 issue #1–65: 62 task gốc +3 ENV. Tổng62 P0/2 P1/1 P2; 9 Epic gốc +EP00 Environment. PR#66 không tính vào65 issue.
- Đã giữ title/body nguyên văn, chỉ thêm username/reference thật; ENV-01 đổi TV02→TV03 theo yêu cầu. Ba ENV có2 dependency và19 Unblocks; lượt ENV không sửa62 issue gốc.
- 65 issue hiện OPEN. Project dùng Ready/In progress/In review/Done. Initial status Todo trong body là lịch sử import; không phản ánh state live.

| Task | Issue | Live snapshot | Implementation / điểm cần lưu ý |
|---|---|---|---|
| DATA-01 | #1 | OPEN; In progress | PR #66 đã MERGED (`a4b3afe`), snapshot local khớp 100% hash; chờ provenance gốc & xác nhận review nhóm |
| DATA-02 | #2 | OPEN; In progress | PR [#67](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/67) (`8cb18bd`) đã MERGED vào `develop` & `main`; giữ Issue mở chờ nghiệm thu nhóm |
| DATA-03 | #3 | OPEN; In progress | PR [#69](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/69) (`8676363`) đã MERGED vào `develop` (`08b3159`) & `main` (`f617185`) |
| DATA-04 | #4 | OPEN; In progress | PR [#71](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/71) đã MERGED vào `develop` (`788c017`); chờ PR [#74](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/74) lên `main` |
| DATA-05 | #5 | OPEN; In progress | PR [#72](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/72) đã MERGED vào `develop` (`956b9cc`); `train/validation/test.csv` (`11.270/2.415/2.415`) đã sinh |
| DATA-06 | #6 | OPEN; In progress | PR [#73](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/73) (`5ba3107`) đang OPEN vào `develop` |
| DATA-07 | #7 | OPEN; Todo | Đã triển khai `src/data/dataset.py`, `src/data/dataloader.py`, `tests/test_dataset.py`, [DATA07_DATASET_DATALOADER_REPORT.md](docs/DATA07_DATASET_DATALOADER_REPORT.md) trên `feature/data-07-dataset-loader` (chưa commit/push) |
| ENV-01 | #63 | OPEN; Ready | User xác nhận `@TruyenThanhhhh` đã thiết lập xong (`notebooks/environment_setup.py` có trên `main`); không làm lại, chỉ đối chiếu log runtime với owner |
| ENV-02 | #64 | OPEN; Ready | TV01 (`@nguyenthuylinh05`); docs có nhưng chưa có log xác minh storage/runtime đầy đủ |
| ENV-03 | #65 | OPEN; Ready | ALL; chờ bảng/log preflight thực tế của đủ bốn thành viên để xác nhận Done |

Không tự đổi owner/priority/deadline/state để khớp diễn giải của agent. Nguồn tra cứu: `GITHUB_ISSUE_IMPORT_REPORT.md`, `docs/GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md` và live issues. `docs/BACKLOG.md` là backlog khởi tạo11 Epic, không thay thế65 task đã duyệt. Không reimport.

## 4. Đã làm và phần chưa làm

Đã hoàn thành trong phạm vi tương ứng, không làm lại:

1. Scaffold/config/contracts/docs/templates/CI/ignore; commit `0260b3e` đã push main.
2. Import62 issue, thêm ENV01/02/03, gán đúng assignees/lịch/labels/Project; đã đọc lại độc lập.
3. Pull main từ0260b3e tới28a8d7e, nhận setup và Colab changes của TruyenThanhhhh.
4. DATA-01 cho PNG do user cung cấp: reader, export/acquisition, CLI, tests, provenance/checksum/errors/preview và kiểm chứng dữ liệu thật.
5. Gitflow/quy trình nhóm/CODEOWNERS/PR template/Colab guide, giữ phân công đã duyệt.
6. Commit riêng25 file thành92e435e (`feat: DATA-01 add PNG acquisition and team Gitflow`), push `feature/data-pipeline`; PR#66 vào `main` đã CI SUCCESS và đã được `rishimataro` merge thành `a4b3afe` trên `origin/main` lúc `13:45:59+07:00` ngày 12/12/2026.
7. Tạo và push `origin/develop` từ `origin/main` (`a4b3afe`), hoàn tất DATA-02 thành commit `8cb18bd` trên `feature/data-02-label-mapping` và mở PR [#67](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/67) vào `develop` (`Refs #2`, MERGED).
8. Hoàn tất DATA-03 (`8676363`, PR [#69](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/69) MERGED vào `develop` `08b3159` & PR #70 lên `main` `f617185`).
9. Hoàn tất DATA-04 (`baedf58`, PR [#71](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/71) MERGED vào `develop` `788c017`).
10. Hoàn tất DATA-05 (`d2bfca1`, PR [#72](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/72) MERGED vào `develop` `956b9cc`), sinh `data/manifests/{train.csv,validation.csv,test.csv,split_report.json}` (`11.270 / 2.415 / 2.415`, `0` leakage).
11. Hoàn tất DATA-06 (`5ba3107`, PR [#73](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/73) OPEN vào `develop`).
12. Tạo nhánh `feature/data-07-dataset-loader` từ `develop` (`788c017`), triển khai TDD RED→GREEN cho `src/data/dataset.py`, `src/data/dataloader.py`, `tests/test_dataset.py` và [DATA07_DATASET_DATALOADER_REPORT.md](docs/DATA07_DATASET_DATALOADER_REPORT.md), kiểm chứng batch thật trên cả 3 split.

Skeleton vẫn còn:

- `src/data/augmentation.py` đã mở ở PR #73 chờ merge vào `develop` (cả `src/data/` đã triển khai DATA-01..07 trên các PR/branch tương ứng).
- `src/models/registry.py` chưa factory; bốn builder raise NotImplementedError, blocks/layers chưa triển khai.
- `src/training/*`, `src/evaluation/*`, `src/inference/predictor.py`, `src/utils/*`: chưa shared pipeline nghiệp vụ.
- `scripts/{train,evaluate,compare_models,predict}.py`: help có, execution chưa triển khai.
- Đã có `data/manifests/{label_mapping.json,train.csv,validation.csv,test.csv,split_report.json}`; chưa có training checkpoints, metrics hoặc inference thật.
- Hiện có9 notebook ipynb; một số model notebook có bootstrap, không có model/training hoàn chỉnh. Không khôi phục notebook setup cũ.

## 5. Nguồn dữ liệu, API và artifacts

User cung cấp `data/raw/`, xác nhận tên folder là mã nhãn Hiragana. Drive nhóm: https://drive.google.com/drive/folders/1ZBxG4LImxsg-wUIt6VsGNOjrUZbhJciG . Metadata đã thấy Archive.zip ID `1XZWR-a34y95PcSG2WWJFVEsh4uoUTKCx`, 24.045.984 byte, trùng setup module. Không download lại ZIP; không có checksum ZIP đã kiểm chứng.

Local có16.800 PNG,48 folder `0xa6`, `0xb1`…`0xdf`,350 ảnh/mã,64×63 grayscale L. Giữ pixels/polarity/mã nguồn; không clean/split/normalize ở DATA-01. Version `team-etl7-png-20261212` là snapshot nhóm, chưa dataset train release.

### API thật

```python
# src/data/etl_parser.py
read_png_record(path, source_root, *, max_bytes=16 * 1024 * 1024) -> PNGRecord
# src/data/acquisition.py
acquire_png_dataset(source, output, *, source_url, source_version, usage_note) -> dict
# src/data/label_mapping.py
build_etl7_hiragana_mapping(*, dataset_version, source_version) -> LabelMapping
write_label_mapping(mapping, path, *, overwrite=False) -> str
load_label_mapping(path, *, expected_num_classes=46) -> LabelMapping
# src/data/cleaning.py
clean_png_dataset(source, output, *, mapping_output, dataset_version, source_version, min_dynamic_range=16, overwrite_mapping=False, require_complete_classes=True) -> dict
```

PNGRecord frozen: sample_id, source_label, source_record_id, sha256, width/height/mode, pixels bytes, writer_id=None. Reader verify PNG/CRC/shape/mode, giới hạn bytes, chặn symlink/path escape. Không phải binary M-type parser; nguồn được cung cấp không có binary ETL.

CLI `python -m scripts.prepare_dataset`: hỗ trợ `--mode acquire` (mặc định DATA-01) và `--mode clean` (DATA-02). Exit0 nếu không lỗi / `release_ready=true`; 1 nếu có record lỗi, thiếu lớp hoặc xung đột nhãn bị cách ly; 2 nếu tham số/path không hợp lệ. Output phải mới, không overlap raw. Không overwrite/xóa snapshot để chạy lại.

### Snapshot hiện tại

`data/processed/etl7_png_snapshot_v1/` chứa images/<source_label>/<sample_id>.png, manifest.csv, summary.json, provenance.json, errors.jsonl rỗng, preview.png, verification.json.

Schema CSV: `sample_id,image_path,source_label,source_record_id,writer_id,width,height,mode,sha256,source_sha256`.

image_path relative từ snapshot root; source_record_id là PNG path relative trong raw, không phải binary offset. Writer rỗng toàn bộ, không suy từ số tên PNG. sha256 là output file hash; source_sha256 là original PNG bytes hash. ID=SHA256 của source_record_id+NUL+source_sha256.

| Kiểm tra | Kết quả |
|---|---|
| Seen / decoded / lỗi | 16.800 /16.800 /0 |
| Mã nguồn /IDs | 48 mã,16.800 IDs unique |
| Hash check hiện tại | Đọc lại16.800 raw +16.800 export; tất cả khớp manifest |
| Pixel/trực quan lịch sử | Một mẫu/mã, đủ48 mã bằng pixels source/output; đã xem contact sheet |
| Manifest hiện tại |16.800 dòng, hash khớp summary |

```text
source_snapshot_sha256 = f1b57a26294fe919a0fe9724ff7437899bec74b97891bf680ae7eeae98031888
manifest_sha256 = 584fd317376feaf6bbe5c8363042b26a2363b670df24a1f0611865ba480086b2
```

Fingerprint=SHA256 UTF-8 JSON compact sorted [[relative_source_path,source_sha256],...], chỉ records decode thành công; complete khi errors=0. Reproducibility đã test cùng môi trường, chưa kiểm chứng encoder/Pillow version khác.

Raw/processed/artifacts đều ignored, không có trên GitHub/clone mới. Không commit ảnh/preview/manifest lớn. Không rerun acquisition chỉ để tái tạo việc đã xong.

## 6. Danh sách thay đổi/file lịch sử

Scaffold ban đầu đủ file được ghi ở `docs/INITIALIZATION_REPORT.md` (snapshot lịch sử, không phải cây hiện tại). Không coi placeholders đã hoàn thành.

Thay đổi main trước DATA-01: commit859f5cc xóa `notebooks/00_environment_setup.ipynb`, thay bằng `notebooks/environment_setup.py`306 dòng. `notebooks/models/03_resnet18.ipynb`, `04_vgg16.ipynb`, `06_mobilenetv3.ipynb` thêm bootstrap; DenseNet vẫn markdown. README và TEAM_WORKFLOW sửa mô tả người/setup. Main trước feature là28a8d7e, TruyenThanhhhh, 12:34:57+07 ngày12/12/2026, Created using Colab, sửa ResNet notebook.

### Đúng25 file trong commit92e435e

| Đường dẫn | Loại | Mục đích |
|---|---|---|
| `.github/CODEOWNERS` | Tạo | Route reviewer theo owner |
| `.github/pull_request_template.md` | Sửa | Task/base/evidence/dependency/artifact/review checklist |
| `.github/workflows/ci.yml` | Sửa | Pillow/pytest-cov, coverage data>=80% |
| `AGENTS.md` | Sửa | Gitflow/shared owners/Colab/giới hạn tự động hóa |
| `CONTRIBUTING.md` | Sửa | Branch/commit/PR/review/DoD |
| `GITHUB_ISSUE_IMPORT_REPORT.md` | Tạo |62 task→issue/URL/owner/lịch và thống kê |
| `HANDOFF.md` | Sửa | Bàn giao trước push; phiên này thay bằng bản hiện tại |
| `README.md` | Sửa | DATA-01/usernames/workflow |
| `data/README.md` | Sửa | Nguồn PNG và acquisition manifest |
| `docs/ARCHITECTURE.md` | Sửa | Reader/export responsibilities |
| `docs/BACKLOG.md` | Sửa | Nguồn task chuẩn và DATA-01 |
| `docs/COLAB_GUIDE.md` | Sửa | Feature checkout/commit/setup limitations |
| `docs/DATA01_IMPLEMENTATION_REPORT.md` | Tạo | Code/test/data evidence và giới hạn |
| `docs/DATASET_SPECIFICATION.md` | Sửa | PNG/raw labels/acquisition vs training schema |
| `docs/DATA_ACQUISITION.md` | Tạo | CLI/schema/hash/provenance |
| `docs/GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md` | Tạo |3 ENV issue, override ENV-01 |
| `docs/GIT_WORKFLOW.md` | Tạo | Gitflow/merge/release/hotfix/bootstrap |
| `docs/PROJECT_SPECIFICATION.md` | Sửa | Scaffold ban đầu vs DATA-01 |
| `docs/TEAM_WORKFLOW.md` | Sửa | Owner/reviewer/task/handoff/Colab/ML |
| `docs/superpowers/plans/2026-12-12-data01-local-png.md` | Tạo | Plan DATA-01 đã thực hiện |
| `scripts/prepare_dataset.py` | Sửa | CLI acquisition thật |
| `src/data/acquisition.py` | Tạo | Export snapshot/metadata/errors/preview |
| `src/data/etl_parser.py` | Sửa | Reader PNG thay placeholder |
| `tests/test_etl_parser.py` | Tạo | Reader boundaries/regressions |
| `tests/test_prepare_dataset.py` | Tạo | Integration/CLI E2E |

Không đổi model/training API chưa triển khai hoặc database schema (không có database). Base/dataset configs vẫn là scaffold; không coi loader/merge config đã hoạt động.

### File pack đã không còn local

67 file issue pack từng AD (staged add, working tree deleted). Commit --only chỉ đưa25 file, loại67 khỏi PR và giữ index lúc đó. Đọc lại hiện tại: index/working tree sạch, không AD; không biết thao tác ngoài phiên đã dọn ra sao, không tự restore.

Những đường dẫn không tồn tại local và không được commit vào feature:

- `docs/HIRAGANA_GITHUB_ISSUE_PACK_v1.0/`: JSON/CSV/body/prompt nguồn.
- `docs/HIRAGANA_ENVIRONMENT_ISSUE_ADDENDUM_v1.0.json` và `.md`.
- `CLAUDE.md` không tồn tại; không yêu cầu đọc như file có sẵn.

Không reimport vì mất nguồn local. Dùng báo cáo tracked và live GitHub; nếu cần pack, xin bản gốc/xác minh khôi phục riêng. TEMP scripts không phải kho nguồn bền vững.

## 7. Kiểm tra, CI và giới hạn bằng chứng

Đã chạy trực tiếp trên nhánh `feature/data-03-eda` sau khi triển khai DATA-03:

- Full pytest **`51 passed, 6 skipped`**; unit/integration/CLI E2E dùng fixture tổng hợp nhỏ, không cần Torch/dataset thật.
- `--cov=src.data --cov-report=term-missing --cov-fail-under=80`: **`94,37%`** branch+statement data logic (`cleaning.py`: `97%`, `acquisition.py`: `96%`, `etl_parser.py`: `94%`, `label_mapping.py`: `94%`, `eda.py`: `93%`). Module docstring 0 statement không tính là tính năng đã test.
- Ruff toàn repo (`ruff check .`), `ruff format --check` trên các file Python DATA-02/03, `compileall`, `scripts/check_scaffold.py` và `git diff --check` đều đạt.
- CI trên GitHub cho PR [#67](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/67) (`8cb18bd`, `feature/data-02-label-mapping` → `develop`) đã chạy **SUCCESS**.
- Kiểm chứng dữ liệu thật sau DATA-02 & DATA-03:
  - `16.800` ảnh `data/raw/` và `16.800` ảnh `etl7_png_snapshot_v1` bất biến 100% (`0` thay đổi SHA256).
  - `16.100` ảnh sạch trong `data/processed/etl7_hiragana46_clean_v1/` khớp 100% `sha256` & `pixel_sha256` trong `clean_manifest.csv`; chạy toàn bộ 5 code cells của `notebooks/01_dataset_eda.ipynb` thành công từ đầu đến cuối, sinh đủ 4 biểu đồ PNG + 2 file thống kê trong `artifacts/*/data03/`.
- Audit lịch sử trước commit DATA-01: `pip-audit --local` không known vulnerabilities trong venv; không thêm dependency mới ở DATA-02/03.

CI đúng SHA92e435e đã đọc lại SUCCESS:

- Push: https://github.com/rishimataro/hiragana-handwriting-recognition/actions/runs/48942383455
- PR: https://github.com/rishimataro/hiragana-handwriting-recognition/actions/runs/48942411929

Workflow Scaffold checks/job scaffold: Ubuntu Python3.11, ruff/pyyaml/pytest/pytest-cov/pillow, compileall, integrity, Ruff, CPU tests và data coverage. Không xác nhận GPU/full training/accuracy/package build/inference hoàn chỉnh.

Sáu skip là test_dataset, test_preprocessing, test_models, test_training, test_checkpoint, test_inference. Không bỏ skip để có pass giả; viết assertions thực ở RED khi bắt đầu module tương ứng.

## 8. Vấn đề, giải pháp, phương án không nên lặp lại

| Vấn đề | Nguyên nhân/ảnh hưởng | Đã thử → kết quả | Giải pháp / bước sau |
|---|---|---|---|
| Tưởng không có Python | Launcher/PATH không nhận managed interpreter, chặn test | py -0p rỗng; uv alias lỗi; uv binary thật tìm được3.13.5 | Dùng venv/uv binary; không cài global chỉ để sửa PATH |
| Tiếng Việt thành ? | PowerShell pipe ASCII làm hỏng doc | Lượt đầu lỗi, đã ghi lại UTF-8 | OutputEncoding UTF-8 hoặc ghi UTF-8 không BOM |
| gh401 trong sandbox | Keyring hạn chế context, không chứng minh token hỏng | Context có quyền đọc thành công | Dùng connector/CLI được phép; không logout/refresh vô cớ, không in token |
| GraphQL bị mất quote | Shell parsing làm query sai | gh -f lỗi; JSON stdin thành công | Truyền query/variables qua gh api graphql --input -, không shell-built secret |
| Project scope/status | Ban đầu thiếu scope; Todo sau đổi Ready | User cấp scope/chấp thuận Todo rồi chọn Ready | Đọc live trước mutation, không tự đổi credentials/fields |
| Issue list trễ sau POST | Eventual listing, rủi ro trùng | GET trực tiếp/đọc lại thấy đủ issue | Không POST lại trước khi kiểm tra Task ID/number |
| PNG CRC SyntaxError | Pillow verify không chỉ ném OSError | Regression RED, wrap source context, GREEN | Giữ CRC/error-accounting tests |
| Path .. bypass overlap | Lexical compare khác canonical root, có thể chạm raw | RED tạo output sai; resolve canonical sửa GREEN | Giữ boundary tests, không overwrite/source overlap |
| CI thiếu Pillow | Test mới import PIL, CI cũ chỉ scaffold tools | Review phát hiện, thêm Pillow/pytest-cov, CI xanh | CI giữ nhẹ, mở rộng đúng tính năng mới |
| Pytest WinError5/cache | Temp/cache không truy cập ở một context | Fixture setup lỗi; fresh basetemp+no cache chạy đạt | Dùng lệnh phục hồi, không sửa assertions để che lỗi môi trường |
| Strict freshness main | Release merge commit tạo ancestry khác dù diff rỗng | Review chỉ ra mâu thuẫn, docs sửa | Strict develop nếu cần; main vẫn CI/PR/approval nhưng không strict freshness trong luồng này |
| Pack AD/mất source | Thay đổi ngoài phạm vi, stage-all nguy hiểm | --only commit25, giữ67; hiện clean | Không tự restore/reimport; cảnh báo AD cũ không còn là blocker live |
| Thiếu writer/converter | Chỉ PNG đã chuyển đổi, ảnh hưởng provenance/split | User xác nhận folder labels, không binary metadata | Bổ sung nguồn/codebook/terms; writer null, không suy từ index |
| Handoff quá dài qua shell | Windows command-line limit lỗi206 | Một lệnh ghi dài không chạy, file chưa đổi | Ghi Markdown UTF-8 theo phần, không lặp lệnh vượt giới hạn |

Technical debt setup: `notebooks/environment_setup.py` pull origin main trên checkout có sẵn trước target_commit; defaults install/mount/download=True; extract ZIP không explicit file-count/uncompressed-size policy; provenance tên chung có thể overwrite. Không gọi setup_environment mặc định trên feature/run checkout. Theo COLAB_GUIDE dùng checkout đúng và gọi riêng check_hardware/seed_everything nếu phù hợp; sửa setup phải phối hợp owner ENV. Không gọi extractall là Zip Slip đã chứng minh.

Đã kiểm chứng chỉ đọc trong phiên chuẩn bị DATA-02: codebook `JIS X 0201` 48 mã (`0xa6`=`を`, `0xb1..0xdd`=`あ..ん`, `0xde`=`゛`, `0xdf`=`゜`), `16.800` unique PNG byte hashes, `16.800` unique decoded-pixel hashes (`0` trùng pixel, `0` xung đột nhãn), `0` ảnh rỗng/hỏng (`min dynamic range = 160`, đúng 16 mức xám 4-bit×16 `0..240`), số lượng sau lọc dấu phụ là `16.100` (`46 × 350`).
Chưa kiểm chứng: writer leakage thực tế (vì nguồn thiếu writer metadata), GPU quota/throughput, Torch/Torchvision/CUDA compatibility, smoke bốn model/resume/inference. Venv PNG không phải môi trường training hoàn chỉnh.

## 9. Quyết định giữ nguyên và phần còn chờ

Giữ nguyên modular/src, không web/backend, scratch/common mapping-split-protocol, raw bất biến, acquisition không cleaning/split, CLI không network, labels không suy Unicode bằng `chr(int(code, 16))`, không writer/header giả (dãy số `000000..016799` trong tên PNG là chỉ số tuần tự ETL7L `48×200` + ETL7S `48×150`, tuyệt đối không phải writer ID). Gitflow `feature → develop → main`, ngoại lệ bootstrap #66 → `main` đã kết thúc sau merge `a4b3afe`; không auto-close DATA-01.

Lý do: bám PNG local thật, giảm tác động thừa và giữ so sánh công bằng. Đã cân nhắc binary parser/download lại nhưng không phù hợp input user cung cấp; không triển khai decoder giả không verify. Không tái tạo notebook setup vì main đã thay bằng module.

Đã chốt và triển khai xong trong DATA-02 ([báo cáo DATA-02](docs/DATA02_IMPLEMENTATION_REPORT.md), [kế hoạch DATA-02](docs/superpowers/plans/2026-12-12-data02-cleaning-label-mapping.md)):
- Tạo và push `origin/develop` từ `origin/main` (`a4b3afe`), làm việc trên `feature/data-02-label-mapping`.
- Codebook 48 mã `JIS X 0201` → giữ 46 Hiragana cơ bản (`0xa6`, `0xb1..0xdd`), loại 2 dấu phụ (`0xde` dakuten `゛`: 350 ảnh, `0xdf` handakuten `゜`: 350 ảnh) → còn `16.100` ảnh sạch (`46 × 350`).
- Khóa **một đường dẫn mapping duy nhất** `data/manifests/label_mapping.json` (khớp `configs/dataset.yaml`, thay tên gợi ý `class_names.json` trong Issue #2) và thứ tự **Gojūon (`class_order = "gojuon"`)** `0: あ (0xb1) .. 43: わ (0xdc), 44: を (0xa6), 45: ん (0xdd)`.

Còn chờ xác nhận / thực hiện ở các bước tiếp theo:
1. Commit/push nhánh `feature/data-02-label-mapping` và mở PR vào `develop` (`Refs #2`, reviewer `@TruyenThanhhhh`).
2. Admin bật branch protection trên GitHub cho `main` và `develop` theo [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md).
3. Converter/original source/terms cho DATA-01 (#1); writer IDs hoặc phương án split thay thế có ghi giới hạn trước DATA-05 (#5); polarity/normalization ở DATA-03/04; `val.csv` backlog vs `validation.csv` config; dependency lock Windows/Colab và log nghiệm thu `ENV-01..03` (#63..#65).

Chọn một mapping schema/nguồn duy nhất, cập nhật consumer/config/docs theo task; không tạo hai mapping khác nhau để làm vừa tên. Không tự đổi owner/deadline/priority hoặc contract46.

## 10. Thứ tự tài liệu cần đọc

| Ưu tiên | Đường dẫn | Mục đích |
|---|---|---|
| 1 | `AGENTS.md`, `HANDOFF.md` | Ràng buộc/trạng thái thật; AGENTS tổng quan scaffold không có nghĩa DATA-01/02 còn placeholder |
| 2 | `docs/DATA02_IMPLEMENTATION_REPORT.md`, `docs/superpowers/plans/2026-12-12-data02-cleaning-label-mapping.md` | Bằng chứng thực thi DATA-02, codebook JIS X 0201, checksums 16.100 ảnh sạch và bộ test TDD |
| 3 | `README.md` | Cấu trúc/model/setup/links |
| 4 | `docs/GIT_WORKFLOW.md`, `CONTRIBUTING.md` | Branch/PR/commit/review/bootstrap; đoạn trạng thái trước push/merge là lịch sử |
| 5 | `docs/TEAM_WORKFLOW.md` | Owner/reviewer/Ready→Done/Colab/handoff |
| 6 | `docs/PROJECT_SPECIFICATION.md`, `docs/ARCHITECTURE.md` | Scope/boundaries; phần khởi tạo là lịch sử |
| 7 | `docs/DATASET_SPECIFICATION.md`, `docs/DATA_ACQUISITION.md` | Source/schema/hashes, CLI `--mode acquire|clean`, no writer inference |
| 8 | `docs/DATA01_IMPLEMENTATION_REPORT.md` | Evidence DATA-01; PR #66 đã merge `a4b3afe` |
| 9 | `GITHUB_ISSUE_IMPORT_REPORT.md`, `docs/GITHUB_ENVIRONMENT_ISSUE_ADDENDUM_REPORT.md`, live#1/#2/#63..65 | AC/assignment/dependency; không yêu cầu JSON/CSV mất local |
| 10 | `docs/BACKLOG.md`, `docs/superpowers/plans/2026-12-12-data01-local-png.md` | Backlog ban đầu/plan DATA-01 đã thực hiện, không làm lại |
| 11 | `src/data/{etl_parser,acquisition,label_mapping,cleaning}.py`, `scripts/prepare_dataset.py`, bốn file test data | API/boundaries/error/tests đã triển khai |
| 12 | `configs/base.yaml`, `configs/dataset.yaml`, `configs/models/*.yaml`, `data/manifests/label_mapping.json` | Contract, canonical 46-class mapping, weights null |
| 13 | `docs/EXPERIMENT_PROTOCOL.md`, `docs/COLAB_GUIDE.md`, `notebooks/environment_setup.py` | Validation/test/runs, setup side effects |
| 14 | `requirements*.txt`, `pyproject.toml`, CI/CODEOWNERS/PR template trong `.github/` | Dependencies/test scope/routing |
| 15 | `docs/decisions/README.md`, `docs/research/*.md` | Decision/research |

Không có server API/database schema cần đọc. Không giả định agents/skills/hooks của ECC plugin là source dự án.

## 11. Checklist công việc còn lại theo dependency

Các ID là issue đã có, không tạo issue mới từ bảng này. Priority và dependency đã đọc lại từ GitHub. DoD chung: AC có evidence, test/review phù hợp, tích hợp đúng đích nếu có code, docs/handoff cập nhật; không bỏ qua blocker bắt buộc.

| ID / owner / ưu tiên | Trạng thái | Mục tiêu / dependency | File/module và hướng triển khai | Acceptance Criteria / DoD riêng |
|---|---|---|---|---|
| DATA-01 #1 /TV04/P0 | PR #66 đã MERGED (`a4b3afe`), Issue OPEN / In progress | Nghiệm thu nguồn PNG; không dependency task | Report/provenance/snapshot; bổ sung nguồn/converter/terms và xác nhận reviewer | Verify code/data và giới hạn, reviewer xác nhận; không tự đóng khi còn thiếu provenance |
| DATA-02 #2 /TV04/P0 | PR [#67](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/67) OPEN vào `develop` (`8cb18bd`, CI SUCCESS) | Clean/mapping; DATA-01 | `src/data/label_mapping.py`, `src/data/cleaning.py`, `data/manifests/label_mapping.json`, `tests/test_{label_mapping,cleaning}.py` | Đã đạt đủ AC kỹ thuật; chờ thành viên khác author review & squash-merge vào `develop` trước khi Done |
| DATA-03 #3 /TV04/P0 | Code/tests/notebook/figures hoàn tất trên `feature/data-03-eda`; chờ commit/PR | EDA; DATA-01,02 | `src/data/eda.py`, `tests/test_eda.py`, `notebooks/01_dataset_eda.ipynb`, [DATA03_EDA_REPORT.md](docs/DATA03_EDA_REPORT.md) | Tổng cột biểu đồ = `16.100` dòng manifest sạch, đủ 46 lớp (`seed=42`), nhận xét polarity/nét/cặp dễ nhầm dựa trên dữ liệu thật; cần PR + review trước khi Done |
| DATA-04 #4 /TV04/P0 | Project In progress; sẵn sàng bắt đầu tiếp theo | Preprocess; DATA-02 | `src/data/preprocessing.py`, `tests/test_preprocessing.py`; raw bất biến | Polarity `bright_foreground_on_dark_background`, resize/pad `64×63 → 64×64`, RGB 3 kênh, tensor float32/normalization thống nhất train/eval/inference |
| DATA-05 #5 /TV04/P0 | Project In progress; chặn writer/protocol | Shared split; DATA-02,04 | `src/data/split.py`, manifests/config; không đoán writer | Seed42 tái lập, không duplicate/writer leakage, hashes/class coverage, protocol/tỷ lệ được xác nhận |
| DATA-06 #6 /TV04/P0 | Skeleton | Augmentation; DATA-04,05 | `src/data/augmentation.py`, tests/preview | Train-only/bảo toàn nhãn; không flip hoặc random val/test; config/evidence |
| DATA-07 #7 /TV04/P0 | Skeleton | Dataset/loader; DATA-04,05 | `src/data/dataset.py`, `dataloader.py`, tests | BCHW/long/range, seed workers/shuffle train, path/image errors; không split trong notebook |
| DATA-08 #8 /TV04/P0 | Chưa bắt đầu | Shared dataset V1; DATA-03,05,06,07 | Config/mapping/manifests/docs/integration fixture | Đóng băng version/hashes/API, provenance; bên nhận kiểm tra được |
| ENV01/02/03 #63..65 /TV03,TV01,ALL/P0 | User báo ENV01 xong, live Ready | Đối chiếu evidence với owners (`@TruyenThanhhhh`, `@nguyenthuylinh05`), không làm lại ENV-01; ENV03 cần ENV01/02 | Setup/Colab guide/preflight logs | Log runtime/package/device/storage từng người và blockers; không auto-Done |

TRAIN-01..06, RES/VGG/DEN/MNV-01..07, EVAL-01..06, INT-01..06, FINAL-01..08 tiếp tục theo issue gốc/owner; không làm thay người khác vì thấy skeleton. Có thể research/test/API song song, chưa nghiệm thu trước dependency. Sau data, rishimataro còn MNV tasks, nhưng chưa full train khi pipeline/dataset chưa sẵn.

Việc Gitflow admin còn lại: cấu hình branch protection trên GitHub cho `main` và `develop` theo [docs/GIT_WORKFLOW.md](docs/GIT_WORKFLOW.md) (PR + 1 approval khác author + check `scaffold`, chống force push; không bật strict freshness trên `main`, có thể bật trên `develop`).

## 12. Hành động tiếp theo từ điểm dừng hiện tại

1. Xử lý blocker CI ở PR [#74](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/74) (`develop` → `main`): clear cell outputs trên `notebooks/01_dataset_eda.ipynb` (`f617185`) và phối hợp TV03 (`@TruyenThanhhhh`) đối với `notebooks/models/05_densenet121.ipynb` (`e712984`) để merge `DATA-04` + `DATA-05` lên `main`.
2. Khi được giao commit/push `DATA-07 (#7)`: stage tường minh `src/data/dataset.py`, `src/data/dataloader.py`, `tests/test_dataset.py`, docs và `HANDOFF.md`, commit `feat: DATA-07 implement PyTorch Dataset and DataLoader` và mở PR vào `develop` (`Refs #7`).
3. Hoàn tất `DATA-08 (#8)` sau khi `PR #73` (`DATA-06`) và `DATA-07` được merge vào `develop`.

Lệnh chỉ đọc kiểm tra nhanh trạng thái hiện tại:

```powershell
git status --short --branch
git ls-remote --heads origin
.venv/Scripts/python.exe scripts/check_scaffold.py
.venv/Scripts/python.exe -m ruff check .
```

Chỉ fetch/pull/switch khi hiểu rõ thay đổi chưa commit và được giao thao tác branch. Không reset/clean/stash-drop để tạo trạng thái sạch giả.

## 13. Quy trình làm việc và sau mỗi task

Kế thừa GIT_WORKFLOW/TEAM_WORKFLOW/CONTRIBUTING, không lập quy trình mâu thuẫn:

1. Nhận đúng Task ID/owner/scope, đọc AC/dependency/diff. Tìm trong repo/connected sources trước hỏi thông tin thiếu.
2. Plan trước thay đổi phức tạp, agent chuyên trách khi công cụ/chỉ dẫn áp dụng yêu cầu. Giao ownership rõ, nhắc không revert người khác. Nếu thiếu công cụ, báo giới hạn; không giả có review độc lập.
3. TDD RED→GREEN→refactor, object mới thay mutate config chung. Không abstraction/code dư hoặc test giả cho tài liệu.
4. Rà AC, unit/integration/E2E fixture, toàn suite/lint/integrity/coverage đúng scope. Phân biệt CPU/GPU/full training; ghi errors/skips/phần chưa chạy.
5. Review correctness/security, sửa CRITICAL/HIGH; regression, diff ngoài scope, secrets/data/file lớn. Trước commit audit dependencies thực có công cụ và đọc staged diff.
6. Cập nhật docs/evidence/handoff; task status chỉ theo bằng chứng và quyền giao. Không đổi owner/lịch/priority hoặc Done khi còn AC bắt buộc.
7. Khi được phép: stage từng file/hunk, conventional commit có Task ID, push feature/PR đúng base. Không git add . gộp userfiles, không auto-merge/force push/sửa quyền.
8. Nêu điểm dừng/task kế tiếp; tiếp tục nếu trong scope đã giao, không cần xác nhận khác. Phiên bàn giao hiện tại không commit/push hoặc làm task còn lại.

Công cụ dùng được: PowerShell/Git/gh, Python venv, uv binary thật, pytest/pytest-cov/Ruff/PyYAML/Pillow; Drive connector chỉ đọc và web xác minh nguồn. Skill phù hợp nếu có: writing-plans, test-driven-development, systematic-debugging, verification-before-completion. Không giả Anigravity có cùng plugin/skill. `.codex/config.toml`/`.agents/skills` chưa xác minh có trong repo, không tự copy global ECC config vào project.

## 14. Khôi phục môi trường và kiểm tra

Venv `.venv/Scripts/python.exe` hiện có Python3.13.5; Pillow13.0.0, pytest9.2.0, pytest-cov7.1.0, Coverage7.18.0, Ruff0.17.7, PyYAML6.0.4, pip-audit2.10.1. Torch/Torchvision/NumPy chưa cài trong venv PNG này. CI Python3.11. Đây là versions đã dùng kiểm chứng, không phải lock training.

Từ root, dùng venv hiện có:

```powershell
.venv/Scripts/python.exe --version
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe scripts/check_scaffold.py
.venv/Scripts/python.exe -m compileall -q src scripts tests notebooks/environment_setup.py
.venv/Scripts/python.exe -m scripts.prepare_dataset --help
```

Nếu PATH không có Python, binary đã xác minh:

- `C:/Users/NGOCTHAO/AppData/Roaming/uv/python/cpython-3.13.5-windows-x86_64-none/python.exe`.
- `C:/Users/NGOCTHAO/AppData/Local/Microsoft/WinGet/Packages/astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe/uv.exe`.

Máy nhận thiếu venv: kiểm tra interpreter Python>=3.11, tạo venv riêng rồi cài tối thiểu Pillow/PyYAML/pytest/pytest-cov/Ruff cho DATA-02. Full requirements-dev kéo cả Torch; chỉ cài khi cần và đã chọn cặp Torch/Torchvision theo ENV-01. Không sửa Python hệ thống/hạ Colab packages tùy tiện. Không database/service cần khởi động.

Nếu Temp/cache PermissionError, dùng thư mục mới mỗi lần:

```powershell
$handoffTestRoot = Join-Path (Get-Location) ('artifacts/logs/pytest-' + [guid]::NewGuid().ToString('N'))
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp $handoffTestRoot --cov=src.data --cov-report=term-missing --cov-fail-under=80 --tb=short
```

Đo CLI subprocess nếu ignored config còn có: `--cov --cov-config=artifacts/metrics/data01_coveragerc`. Clone mới thiếu file này dùng lệnh CI src.data, không tuyên bố đã đo CLI khi chưa cấu hình subprocess.

Acquisition nếu cần phải output mới, theo DATA_ACQUISITION.md; không rerun chỉ để tái tạo việc đã xong. `.env.example` chỉ mẫu HIRAGANA_DATA_ROOT/HIRAGANA_ARTIFACT_ROOT, chưa loader dotenv/env override; không cần credential thật trong repo.

Artifact ignored không đi theo Git. Snapshot/coverage/audit report/pr-preserved-index.json có local; `artifacts/logs/data01_validate_actual.py` và baseline `artifacts/metrics/data01_raw_before.json` đều đã xác minh tồn tại ở lần kiểm tra cuối. Baseline là bằng chứng local lịch sử, không được tự tạo lại rồi gọi là baseline trước acquisition. Trước chạy script cần kiểm tra file/quyền đọc còn có; clone mới không có chúng. Kiểm tra hiện tại có thể so source_sha256/export sha256 trong manifest và manifest hash trong summary.

## 15. Checklist bàn giao hiện tại

- Đã merge PR [#71](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/71) (`DATA-04`) vào `develop` (`788c017`) và mở PR [#74](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/74) (`develop` → `main`, đang bị CI chặn do output Colab trên `origin/main`).
- Đã hoàn tất triển khai và kiểm chứng `DATA-07 (#7)` (`src/data/dataset.py`, `src/data/dataloader.py`, `tests/test_dataset.py`, [DATA07_DATASET_DATALOADER_REPORT.md](docs/DATA07_DATASET_DATALOADER_REPORT.md)) trên `feature/data-07-dataset-loader` (chưa commit/push).
- Không tự force-merge PR #74 khi CI fail, không tự sửa notebook của TV03 trên `main`, không tự đóng Issue và không sửa trạng thái Project hay quyền GitHub.
- Đã chạy kiểm tra sau cùng: `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest --cov=src.data --cov-fail-under=80` và `git diff --check`.
