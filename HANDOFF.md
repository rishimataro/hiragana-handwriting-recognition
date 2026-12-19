# HANDOFF — Hiragana Handwriting Recognition | Claude AI · TV04

Phiên 15/12/2026 (Asia/Saigon) · @rishimataro · repo `E:\SEM7\03_HOCMAY\hiragana-handwriting-recognition`.
Mốc đối chiếu là SHA và nội dung GitHub bên dưới. **Đọc bản local trước khi đổi nhánh.** Các mục “đã kiểm tra” dựa trên file, Git hoặc GitHub. Số liệu Colab và test lịch sử đến từ các lần chạy trước. Ưu tiên và bước tiếp theo là đề xuất, không phải quyền thực hiện thao tác bên ngoài.

> **Điểm dừng** — Đã xuất bản báo cáo ENV-03 trong Draft PR [#120](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/120), cả hai kiểm tra CI pass. Issue [#65](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/65) còn mở. Việc đầu tiên là đối chiếu báo cáo TV02 mới trên develop với bảng nhóm (§4). **Giữ EXP-04. Test chính thức đã chạy một lần. Không Run all, không train/test lại, không merge vào main.**

> **Cập nhật 19/12/2026 — review/merge theo yêu cầu người dùng.** TV04 approve và **squash** [#121](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/121) RES-01/02 vào develop (`77db181`, push CI pass), rồi approve và **merge commit** [#128](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/128) develop → main (`dafc6cb`). Main giờ chứa VGG-02..07, FINAL-02, ENV-03 (TV02) và ResNet-18. Kiểm chứng: worktree tạm develop+#121+main, venv scratch torch 2.14.1+cpu, `pytest` 177 passed, 1 skipped (`test_inference`), bỏ qua `test_check_scaffold.py` vì Python 3.10 thiếu `tomllib` (scaffold check pass bằng `.venv`). Ruff pass trừ 4 lỗi import-sort có sẵn tại `notebooks/models/06_mobilenetv3.ipynb` cell 22/25/26/28 trên main (commit Colab `6163da1`), làm check PR #128 đỏ. **Đã mở hotfix [#134](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/134)** `hotfix/mnv-ci-notebook-ruff` → main: chỉ sửa 7 dòng source (+3/−4), gồm sắp lại dòng trống giữa các nhóm import và thêm `noqa: E402` cho cell 25; outputs/format giữ nguyên. Theo yêu cầu người dùng đã merge #134 vào main (`86eba7b`, CI pass, không có approve vì TV04 là author), rồi chuyển #115 sang ready và merge commit main → develop (`3c558c9`, CI PR và push develop đều pass). Nội dung develop giờ trùng main. **Hệ quả:** #116, #118, #120 (TV04) conflict tại `notebooks/models/06_mobilenetv3.ipynb` giữa bản Colab `6163da1` trên develop và bản trên nhánh; #133 (TV01) conflict `docs/research/resnet18.md` và `tests/test_resnet18.py` do #121 đã squash. **Đã gỡ conflict TV04 (19/12):** bản notebook của nhánh chính là bản Colab `6163da1`, chỉ sửa thêm cell 25 và có thêm cell kết quả, nên giữ bản của nhánh. Đã merge develop vào #116 (`6441654`), #116 vào #118 (`2cb581c`) và #118 vào #120 (`94c1d40`); local `docs/env-03-readiness` đã fast-forward lên `94c1d40`, ba file sửa local giữ nguyên. Cả ba PR MERGEABLE/CLEAN, CI pass. Torch 3.10 scratch: 182 passed (bỏ `test_check_scaffold` và `test_mobilenetv3_final` vì cần Python 3.11: `tomllib`, `hashlib.file_digest`). #133 (TV01) vẫn conflict `docs/research/resnet18.md`, `tests/test_resnet18.py`, để TV01 rebase. Branch `hotfix/mnv-ci-notebook-ruff` còn trên remote.

> **Đã phát hành MNV/ENV-03 lên main (19/12, theo yêu cầu người dùng).** Squash vào develop: #116 → `73dc3b8`, #118 → `7790331`, #120 → `6857dd2`. Sau mỗi lần squash, các PR phía sau conflict; đã merge develop vào chúng bằng chiến lược `-s ours` sau khi xác minh cây file của develop trùng nội dung nhánh trước, nên nội dung nhánh không đổi. Release PR [#135](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/135) develop → main merge commit `be5ee2f`, CI pass; cây main trùng develop. PR do TV04 tự merge, không có approve của thành viên khác. Issue #44, #45, #46, #65 vẫn OPEN. Local `docs/env-03-readiness` đã fast-forward lên `01f9f67`; ba file local chưa commit vẫn giữ nguyên, **kết quả EXP-07 thực tế vẫn chưa xuất bản**. Đã ghi trong review #128 ba điểm docs VGG cần TV02 làm rõ (run đóng băng 1758 khác run chọn 1720; EXP-04 “Selected” sau test; YAML EXP-04 thiếu experiment). Chưa merge #122 INT-01 và Draft #133 RES-03..07, chưa đóng issue nào. #115 main → develop vẫn mở.

## 1. Dự án và hợp đồng cố định

Dự án học máy bốn người so sánh độ chính xác, lỗi và chi phí suy luận của bốn CNN phân loại 46 chữ Hiragana viết tay. Đang tổng hợp bằng chứng, tích hợp mô hình và chuẩn bị báo cáo/demo. Không coi mô tả “scaffold” cũ là trạng thái của tất cả module.

- Python, PyTorch/Torchvision, Pillow, YAML, pytest, Ruff, notebook Colab T4 và Drive nhóm. Luồng: `src/data/` → `src/models/` → `src/training/` → `src/evaluation/` và `src/inference/`. `src/utils/` hỗ trợ cấu hình, seed, device và log. CLI mỏng trong `scripts/`, notebook điều phối. File CSV/JSON và checkpoint, không có database, dịch vụ API hoặc migration cần khởi động.
- TV04 data/MobileNetV3-Small. TV01 @nguyenthuylinh05 ResNet-18, registry, inference, ENV-02. TV02 @Mintori09 VGG-16 và reviewer training theo CODEOWNERS dù TV04 đã làm các issue TRAIN. TV03 @TruyenThanhhhh DenseNet-121, evaluation, ENV-01. ENV-03 thuộc ALL. Không sửa module của owner khác khi chưa phối hợp.
- ETL7 PNG 16.800 ảnh → `etl7-hiragana46-clean-v1`, 16.100 ảnh, 350/lớp. `data/manifests/label_mapping.json` theo Gojūon 0–45. `train.csv`, `validation.csv`, `test.csv` cùng thư mục lần lượt 11.270 / 2.415 / 2.415. Stratified 70/15/15, seed 42. Không đủ định danh writer để khẳng định các tập tách biệt người viết. Không chia lại, fit trên train và chỉ augment train.
- Grayscale lặp 3 kênh, bright_foreground, float32 BCHW (B,3,64,64), mean và std đều [0.5,0.5,0.5], nhãn torch.long. `build_model(num_classes=46)`, weights=None, train from scratch, trả logits (B,46), không Softmax trước CrossEntropyLoss. Không import chéo model. Chọn best.pt theo min val_loss. Không tuning bằng test.

## 2. Git và phạm vi bàn giao đã kiểm tra

- `docs/env-03-readiness` = `origin/docs/env-03-readiness` = `9c48f0354ea2a9f9063669d7fcc7bd8b1d983ba5`. Không staged. Ba file tracked sửa local: **`HANDOFF.md`** (kết quả EXP-07 và bản tổng hợp này), **`docs/research/mobilenetv3.md`** (phân tích EXP-07), **`notebooks/models/06_mobilenetv3.ipynb`** (outputs setup + mục 9 và kết luận). Hai file sau chưa đưa kết quả mới vào PR #118. Không reset, restore, clean, tự stash hay stage cả ba theo nhánh ENV.
- `artifacts/logs/pytest-*/` cũ có cảnh báo quyền, một số hiện `??` khi chạy Git với quyền rộng hơn. Không xóa hoặc stage. Backup trước khi tách nhánh ở `artifacts/logs/env03-preserved-exp07-results/`, hash trước phát hành ở `artifacts/logs/env03-publish-preserved.json`. Backup cũ không bao gồm bản bàn giao này.
- Sau fetch, `origin/develop=680250a`, `origin/main=6163da1`. Số commit riêng develop/main = 16/2, develop/HEAD = 24/6, merge-base develop/HEAD = `ec6d7ad`. Nhánh local không tự có file mới trên develop. Dùng `git show origin/develop:<path>`.
- PR mở của TV04 hướng develop: Draft [#116](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/116) `feature/mnv-06-final-evaluation` @ `62c6122` → Draft [#118](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/118) `feature/mnv-05-exp07-validation` @ `fb0e45c` → Draft #120 @ `9c48f03`. Mũi tên chỉ quan hệ kế thừa commit. **Chỉ commit cuối là 4 file docs, diff PR #120 còn cả #116/#118**. Trước tích hợp cần thống nhất thứ tự hoặc tách riêng docs, kiểm tra lại diff và CI sau squash. Không mặc định cần merge EXP-07 để dùng báo cáo.
- Draft #115 main → develop và #128 develop → main cùng mở. VGG đã có trên develop. `git diff --name-only origin/develop...origin/main` tại snapshot chỉ còn notebook 06 do commit Colab `6163da1`. So cả hai chiều và các output trước bất kỳ sync nào, không ghi đè kết quả hoặc tự merge.
- Develop đã có VGG, báo cáo VGG-06/07, FINAL-02 (#127) và ENV-03 của TV02 (#129, `73a3dba`). #117/#119 không còn trong danh sách mở. PR đang mở vào develop của TV01: #121 RES-01/02, #122 INT-01, #123 ENV-02, Draft #133 RES-03..07. Có PR chưa chứng minh đã tích hợp hay đủ AC.

## 3. Mục tiêu, tiến độ và bằng chứng

Mục tiêu ban đầu là đồng bộ nền qua PR, hoàn thiện MNV-06/07 và dọn tài liệu. Sau đó người dùng yêu cầu thử EXP-07 chỉ trên validation, quyết định giữ EXP-04 và chuyển sang ENV-03. Đã mở PR đồng bộ, chưa merge. Các phần sau đã có implementation, không làm lại:

- DATA-01..08 #1–8, TRAIN-01..06 #9–14 và MNV-01 #40 đã đóng. Đã có pipeline dữ liệu V1, trainer/checkpoint, MNV-02..05, FINAL-01, CI notebook (#111/#112), EVAL-01..06 (#110), DEN-01..07 (#109). Còn issue mở dù đã có code. Không viết lại `scripts/check_scaffold.py`.
- MNV-06/07: đã nhận output Colab bản (4), sửa reader, xác minh 12 artifacts, reload và so sánh CLI hai model. #45/#46 mở chờ TV01 và review. Chưa có bằng chứng riêng cho output notebook 07 hoặc hình model_comparison.png trong bộ này.
- EXP-07: đã nhận bản (5), đối chiếu 46 epoch, LR cosine, config và metadata, chỉ nhập outputs liên quan. Đã dừng nghiên cứu nhánh này. Chưa có yêu cầu xuất bản phần kết quả mới.
- ENV-03: báo cáo tổng hợp đã push, chưa nghiệm thu đủ bốn người. **Bản trên #120 ghi TV02 pending và #117/#119 mở đã cũ.** Phiên bàn giao chỉ thay HANDOFF, chưa sửa báo cáo nhóm.

### Kết quả cần giữ

| Validation, seed 42 | EXP-04 chính thức | EXP-07 thăm dò |
|---|---:|---:|
| Epoch tốt nhất theo loss | 30 | 36 |
| Min val_loss | 0.05231522 | 0.06371429 |
| Accuracy tại epoch đó | 98.8406% | 98.6335% |
| Max val accuracy | 98.9234% (25) | 98.8820% (42) |

EXP-04 dùng AdamW lr 0.001, wd 0.0005, cosine, batch 32, smoothing 0.0 để giữ loss chung thay vì EXP-06 có smoothing. EXP-07 chỉ đổi trần epoch và T_max thành 60, patience 10 ngoài metadata/output. Dừng đúng epoch 46 sau 10 epoch không cải thiện. Loss tăng 21,79%, accuracy tại best loss giảm khoảng 0,207 điểm %, tương đương thêm khoảng 5 lỗi validation. Một seed không cho phép suy rộng. Không chọn lại epoch 42, không test EXP-07.

- EXP-04 run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744`. Train `98c5d17`, đánh giá `8757c47`. Drive `artifacts/mobilenetv3/checkpoints/<run_id>/best.pt`, SHA-256 theo freeze/bundle `0327a5a5ef31410a7906af1a2bd720cdd75402dabcc42423cfd4daa9a030b73b`. Split digest `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`. Colab đã reload CPU train[0], logits hữu hạn (1,46), dự đoán あ. Không suy ra TV01 đã có quyền.
- **Test EXP-04** 2.389/2.415 đúng, 26 lỗi, accuracy 98.9234%, macro P/R/F1 98.9374% / 98.9201% / 98.9207%. Đã tính lại từ CM 46×46, khớp tới 1e-12. 24 cặp nhầm có hướng, お→ま và ゆ→け mỗi cặp 2, recall き 49/52. Gallery chỉ 24/26, PNG thiếu glyph Nhật, dùng CSV/JSON đủ nhãn, không tự suy ra sai nhãn.
- T4 float32 batch 32, warmup 10, đo 50 lần forward đồng bộ CUDA. 1.565.006 tham số, weights 6.098 MB, checkpoint 18.1674 MB, median 6.7427 ms/batch, peak 22.4502 MB. DenseNet-121 99.6273%, 9 lỗi, median 24.9852 ms, peak 57.1309 MB. Hai runtime khác ngày, chỉ mô tả kết quả quan sát.
- `artifacts/metrics/mobilenetv3_final_test/`: frozen_run.json, evaluate_stdout.txt, metrics.json, per_class_metrics.csv, confusion_matrix.json/.csv/.png, confused_pairs.csv, misclassified_samples.csv, error_gallery.png, benchmark.json, handoff_bundle.json. Đã đối chiếu lại cả 12 SHA-256 và YAML EXP-04 với `artifacts/logs/exp07-preserved-hashes.json` (13/13 khớp). Bundle vẫn ghi `pending TV01`. Bảng đối chiếu ở `artifacts/metrics/mobilenetv3_densenet121_final_inputs/`. Artifacts ngoài Git, không tự tạo lại nếu clone mới thiếu.
- EXP-07 run `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine-60ep_s42_20261215-0807`, engine `62c6122`. Trong `artifacts/mobilenetv3/exp07_validation/`, xem `logs/<run_id>/` (history.csv, resolved_config.yaml, run_metadata.json, train.log) và `checkpoints/<run_id>/` (best.pt, last.pt). ZIP/CRC hợp lệ, chưa deserialize local. SHA-256 best `343bb2c3c3856bad0ca2d3b5265134df3a33bdbfab6763d6f218d97e096ce254`, last `72725c258fca2bed34ad1de72d912e85ac66003516f95d51d733ed88ecc896f5`.

## 4. Bắt đầu phiên sau — ENV-03 #65, P0

Đọc mục 5, mở PowerShell tại repo. Trước khi sửa file, đối chiếu lại vì đồng đội đang cập nhật nhiều nhánh.

```powershell
git status --short --branch
git diff --stat
git diff --cached --stat
git fetch origin
git rev-list --left-right --count origin/develop...origin/main
git rev-list --left-right --count origin/develop...HEAD
git log -8 --oneline origin/develop
gh pr list --state open
gh pr view 120 --json baseRefName,headRefOid,isDraft,files,reviews,comments
gh pr checks 120
gh issue view 65 --json state,body,comments
gh issue view 63
gh issue view 64
git show origin/develop:docs/tasks/ENV-03.md
Get-Content docs/environment_readiness.md -Encoding UTF8
Get-ChildItem artifacts/logs -File -ErrorAction Stop | Where-Object Name -Match 'environment_setup|preflight'
```

1. Đối chiếu #129 với hàng TV02. TV02 tự báo **Pass** trên `49b7380`, Python 3.13.18, T4 15.360 MiB, CUDA, contract và train/eval. File chưa nêu bản torch/torchvision cụ thể, kết quả CPU riêng, probe ghi/đọc artifact nhỏ hoặc xác nhận đây là base chung. Ghi nhận bằng chứng của TV02, tách phần còn thiếu theo AC. Không biến “thiếu log” thành Fail hoặc chép lệnh test của VGG để chạy lại.
2. Kiểm tra cập nhật #123 (`docs/colab_workflow.md` trên nhánh PR), #63/#64, phản hồi nhóm và log đã cung cấp. TV01 cần log riêng. TV03 có báo cáo lịch sử 47 tests và T4. TV04 có output setup T4, train, reload CPU, chưa đủ preflight độc lập. Tìm `environment_setup_mobilenetv3.json` trên Drive nếu được cấp quyền. Không dùng runtime người này xác nhận thay người khác. Chưa xác minh nhóm chọn chung `49b7380` hay `62c6122`.
3. Nếu được giao tiếp tục báo cáo, chỉ cập nhật `docs/environment_readiness.md` theo nguồn mới và phần tiến độ HANDOFF. Khi đã thống nhất SHA, mỗi người dùng runtime mới, xác minh Git/import/versions, tiny forward/backward CPU và CUDA nếu có, contract và ghi/đọc tệp nhỏ trong vùng riêng. TV04 dùng ví dụ `profile_smoke_step` trong báo cáo, model mới và dữ liệu tổng hợp. Nếu GPU thiếu, ghi Not available và phương án kiểm tra lại. Không cần dataset đầy đủ.
4. Kết quả mong đợi là bảng bốn dòng có SHA, runtime, bằng chứng từng bước, Pass/Fail/Not available hoặc Pending khi thiếu nguồn, blocker kèm owner, cách tái hiện và kiểm tra lại. Nếu chưa có nguồn thì liệt kê thiếu gì, không tự gửi tin, đóng #65 hay giả lập xác nhận. Sau đó chỉ rà soát #45/#46 nếu thuộc phạm vi được giao.

## 5. Đọc theo thứ tự

Các đường dẫn tương đối thuộc checkout hiện tại trừ chỗ ghi rõ ref. Không thấy CLAUDE.md trong Git. Dùng hướng dẫn agent, skills và rules thực có của phiên, không giả định plugin đã cài.

| Mức | File và mục đích |
|---|---|
| 1 | `AGENTS.md` ranh giới agent, `README.md` tổng quan, `docs/README.md` mục lục, `CONTRIBUTING.md` quy ước code, `docs/GIT_WORKFLOW.md` branch/PR, `.github/CODEOWNERS` reviewer |
| 2 | `docs/TEAM_WORKFLOW.md` ownership, `docs/TEAM_QUICKSTART.md` thao tác nhóm, `docs/BACKLOG.md` ID/dependency. Đọc issue live để lấy AC và DoD |
| 3 | `docs/environment_readiness.md` bảng và smoke, `origin/develop:docs/tasks/ENV-03.md` TV02, `docs/COLAB_GUIDE.md` Drive, `notebooks/environment_setup.py` checkout/cache/paths, `tests/test_environment_setup.py` hành vi mong đợi |
| 4 | `docs/PROJECT_SPECIFICATION.md` yêu cầu, `docs/ARCHITECTURE.md` module, `docs/decisions/README.md` quy trình ADR, `docs/DATASET_SPECIFICATION.md` dữ liệu, `docs/EXPERIMENT_PROTOCOL.md` freeze và benchmark |
| 5 | `configs/base.yaml` defaults → `configs/dataset.yaml` transform/split → `configs/models/mobilenetv3_small.yaml` kiến trúc → `experiments/configs/mobilenetv3_exp04_adamw_cosine.yaml` lựa chọn chính thức. `data/manifests/dataset_v1_release.json` và `data/manifests/split_report.json` provenance và hash |
| 6 | `src/models/mobilenetv3/__init__.py` API, `src/models/mobilenetv3/model.py` model, `scripts/train.py` resolver, `src/models/registry.py` kiểm tra #122, `scripts/evaluate.py` schema đầu ra, `scripts/compare_models.py` tìm metrics, `src/evaluation/comparison.py` tổng hợp |
| 7 | `docs/research/mobilenetv3.md` kết quả thật, `docs/research/densenet121.md` đối chiếu, notebook 06 và helper mục 6 dưới đây, `notebooks/07_model_comparison.ipynb` biểu đồ, `notebooks/02_preprocessing.ipynb` FINAL-01, `origin/develop:docs/tasks/FINAL-02.md` phương pháp train |
| 8 | `requirements.txt` runtime, `requirements-dev.txt` dev, `pyproject.toml` lint/test, `.github/workflows/ci.yml` CI, `scripts/check_scaffold.py` kiểm tra links, notebook, secrets |

## 6. Danh mục thay đổi của phiên

So `ec6d7ad..9c48f03` có 20 đường dẫn, gồm cả thay đổi kế thừa. A thêm, M sửa, D xóa. Ba thay đổi local ở §2 trùng đường dẫn trong bảng.

| Trạng thái và file | Mục đích |
|---|---|
| M `HANDOFF.md` | Mốc bàn giao, thay chỉ dẫn cũ còn yêu cầu chạy test bằng trạng thái đã chạy |
| M `README.md`, `CONTRIBUTING.md` | Cập nhật tiến độ và quy tắc đóng góp |
| M `docs/ARCHITECTURE.md`, `docs/PROJECT_SPECIFICATION.md` | Kiến trúc đã triển khai và phạm vi hiện tại |
| M `docs/DATASET_SPECIFICATION.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/TEAM_QUICKSTART.md` | Dữ liệu V1, giao thức đánh giá và hướng dẫn nhóm |
| D `docs/INITIALIZATION_REPORT.md`, A `docs/README.md` | Bỏ inventory khởi tạo lỗi thời, tạo mục lục. Giữ báo cáo DATA và ENV có bằng chứng riêng |
| A `docs/superpowers/plans/2026-12-15-mnv06-final-evaluation.md`, `docs/superpowers/plans/2026-12-15-mnv05-exp07-validation.md` | Kế hoạch triển khai và TDD của từng đợt, không phải lệnh chạy lại |
| A `notebooks/mobilenetv3_final.py`, `tests/test_mobilenetv3_final.py` | reserve_final_run, verify_frozen_checkpoint, read_final_results, kiểm tra hash, identity, CM, GPU và ngăn chạy lặp |
| M `notebooks/models/06_mobilenetv3.ipynb`, `docs/research/mobilenetv3.md` | Mục 6 test đã khóa, 7 reload/bundle, 8 so sánh, 9 EXP-07. Báo cáo kết quả và giới hạn |
| A `experiments/configs/mobilenetv3_exp07_60epochs.yaml`, `tests/test_mobilenetv3_exp07.py` | Config riêng, kiểm tra đúng ba thay đổi, lệnh cách ly output, streaming và xử lý exit code |
| A `docs/environment_readiness.md`, M `docs/COLAB_GUIDE.md` | Tổng hợp ENV-03 và chỉnh mô tả Colab. Commit #120 còn sửa mục lục và HANDOFF |

Mốc #116: `8757c47` helper/guards → `ffc5edf` pin source đã push → `32a53e7` bàn giao → `62c6122` kết quả T4 và sửa GPU key. #118 thêm EXP-07, #120 chỉ commit tài liệu. Không thay API chung, trainer, evaluator, schema dữ liệu hoặc YAML EXP-04 trong chuỗi này.

## 7. Vấn đề, lựa chọn và rủi ro

| Mức / tình trạng | Nguyên nhân, điều đã thử và cách tiếp tục |
|---|---|
| Cao · đã sửa reader | Notebook (3) đọc lỗi vì dùng cuda_device_name, trong khi benchmark thật xuất device.gpu_name. Sửa helper và fixture, từ 1 fail/14 pass thành 15 pass. Bản (4) đọc được. Giữ nguyên helper_sha256 trong freeze. Setup hiện pin 62c6122 dù prose mục 6 còn ghi 8757c47 của lần đánh giá. Chỉ dùng recovery cho reader cũ, không patch artifact |
| Cao · nguy cơ mất tính độc lập | Thư mục final được tạo độc quyền trước evaluator, kể cả lần dở dang cũng chặn chạy lại. Nếu thiếu file, kiểm tra bản lưu, freeze và checksum. Không xóa thư mục, đổi output để vượt chặn hoặc chọn checkpoint theo 26 lỗi |
| Cao · so sánh | CLI quét rglob theo tên, nhiều run cùng model có thể ghi đè. Dùng thư mục riêng mỗi model đúng một kết quả final. Shared report có thể hiện device None do lookup sai key. Đã đối chiếu JSON gốc, chuyển TV03 nếu cần sửa. Bảng cũ thiếu RES/VGG chỉ phản ánh snapshot hai model |
| Cao · Git/Drive | Checkout trên Drive chung dễ xung đột .git. Ưu tiên SSD và SHA cụ thể. Tránh pull main tự động. Không xóa nhánh feature/den-01-densenet121 vì notebook 05 checkout nó. Giữ riêng thay đổi EXP-07 khi cập nhật ENV, kiểm tra từng hunk HANDOFF |
| Vừa · môi trường | Windows temp mặc định từng WinError 5, subprocess có lỗi encoding nếu chỉ đặt PYTHONIOENCODING. Dùng cả hai biến và temp mới ở §9. Local thiếu torch/numpy, CI nhẹ. Lazy import và skip có lý do, không tính skip là pass GPU |
| Vừa · giới hạn kiểm chứng | Synthetic smoke không chứng minh hiệu năng train. Benchmark batch 32 không đại diện latency tương tác một ảnh. Không có xác nhận quota GPU lần sau. Không tải weights lạ, không deserialize pickle không tin cậy, không đưa dữ liệu hạn chế, khóa, token hoặc log lớn vào Git |

## 8. Hàng đợi công việc

Ưu tiên đề xuất cho TV04, không đổi GitHub Project. Các issue sau còn mở tại lần kiểm tra. AC dưới đây tóm tắt điểm cần kiểm, đọc issue gốc trước nghiệm thu. DoD chung cho mọi dòng là có bằng chứng truy cập được, review khác tác giả, CI phù hợp và tích hợp theo Gitflow nếu có thay đổi. Không tự đóng issue.

| ID · ưu tiên · trạng thái | Phụ thuộc, file và hướng làm | AC → điều kiện kết thúc |
|---|---|---|
| ENV-03 #65 · P0 · thiếu xác nhận | ENV-01 #63, ENV-02 #64/#123. Đối chiếu hai báo cáo §4 trước, sau đó bổ sung log từng owner | Bốn runtime, CPU, GPU thực tế, probe và contract, blocker có owner → xác minh lại sau sửa, xử lý P0 trước training bị ảnh hưởng và review nhóm |
| MNV-06 #45 · P0 · chờ review | EVAL và EXP-04 đã có. Đọc metrics/CM, notebook 06, research và #116 | Đối chiếu 46 lớp, lỗi, benchmark, provenance → review bộ kết quả hiện có, giữ mở chờ TV01 theo yêu cầu |
| MNV-07 #46 · P0 · chờ TV01 | #45, notebook 06 mục 7, handoff_bundle.json, Drive | TV01 truy cập được best.pt đúng hash, config, history và mapping → ghi bằng chứng xác nhận thật, reviewer nghiệm thu reload và báo cáo |
| MNV-03 #42 · P0 · chờ INT-01 #17 | Theo dõi #122, registry và resolver train. Hiện có fallback trực tiếp | Kiểm tra lookup MobileNet và contract qua registry sau tích hợp → test tích hợp pass, không tự sửa registry |
| MNV-02 #41 · P1 · rà AC | MNV-01, config model, `tests/test_mobilenetv3.py` | Xác minh logits, gradient và smoke theo issue → reviewer chấp nhận bằng chứng |
| MNV-04 #43 · P1 · rà baseline | #42, notebook 06, log và checkpoint baseline | Đối chiếu run, seed, lịch sử train/val và khả năng truy cập → reviewer tái kiểm tra được |
| MNV-05 #44 · P1 · đã chọn EXP-04 | #43, research và configs. Phân biệt #118 với kết quả local | Bảng thí nghiệm và lý do chọn bằng validation → review, chờ chỉ định riêng trước khi xuất bản kết quả EXP-07 |
| FINAL-01 #55 · P1 · đã có notebook | DATA, `notebooks/01_dataset_eda.ipynb`, `notebooks/02_preprocessing.ipynb` | Kiểm tra chart/log, split, tiền xử lý và giới hạn writer → bằng chứng truy cập được và review |
| FINAL-02..04 #56–58 · P1 · phối hợp | #56 đã có tài liệu. TV03 đối chiếu EVAL-05/06 #48/49 và notebook 07, TV01 INT-02..06 #50–54 và `notebooks/08_inference_demo.ipynb` | Phương pháp, bốn kết quả cùng giao thức và demo load/predict → từng owner xác nhận. Không suy ra đủ từ tiêu đề PR |
| FINAL-05 #59 · P1 · chờ #55–58 | ALL, `notebooks/09_final_report.ipynb`, tích hợp các phần được duyệt | Notebook liên kết đúng nguồn và tái hiện báo cáo từ artifact → review tổng thể, không rerun test |
| FINAL-06 #60 → FINAL-07 #61 → FINAL-08 #62 · P2 · sau tích hợp | ALL, notebook 09, tests, demo và tài liệu. E2E → xử lý lỗi → chuẩn bị trình bày | Có log E2E, kiểm tra hồi quy, bản phát hành được duyệt và diễn tập demo theo từng issue → nhóm xác nhận từng bước |

## 9. Khôi phục và kiểm tra

- Repo root trên Windows, `.venv/Scripts/python.exe` Python 3.13.5. Nếu dựng mới, dùng venv riêng với Python 3.11+, chọn torch/torchvision tương thích CUDA trước rồi `python -m pip install -r requirements-dev.txt` (gồm requirements.txt, chưa lock). Không tự cài toàn cục. CI Ubuntu Python 3.11 chỉ cài ruff pyyaml pytest pytest-cov pillow.
- Colab từng ghi Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0. Đây là quan sát lịch sử. Nạp helper đúng SHA và kiểm tra tham số trước khi dùng `setup_environment(model_name="mobilenetv3", repo_dir="/content/hiragana-handwriting-recognition", require_team_drive=True, target_commit=...)`. Kiểm tra PATHS cho clean_dir, model_artifacts, metrics. ENV-03 dùng preflight nhẹ §4, tránh tự kéo dataset hay bootstrap notebook huấn luyện.
- Lệnh sau dành cho kiểm thử khi phát triển, không chạy training hay đánh giá test. Dùng thư mục mới vì pytest có thể làm trống basetemp.

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$run = [guid]::NewGuid().ToString('N')
$py = '.\.venv\Scripts\python.exe'
& $py scripts/check_scaffold.py
& $py -m compileall -q src scripts tests notebooks/environment_setup.py notebooks/mobilenetv3_final.py
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pytest -ra --cov=src.data --cov-report=term-missing --cov-fail-under=80 -o "cache_dir=artifacts/logs/cache-$run" "--basetemp=artifacts/logs/pytest-$run"
git diff --check
git diff --cached --check
```

Sau pytest chỉ dọn hai thư mục vừa tạo khi đã xác minh đường dẫn tuyệt đối thuộc artifacts/logs và đúng GUID. Không dùng wildcard xóa temp cũ.

**Phạm vi xác minh:** CI #120 được kiểm tra lại, scaffold 41s và 24s pass. Lịch sử #116 và #118 đều có hai check pass. Trước chỉnh streaming EXP-07, local 165 passed / 17 skipped, coverage src.data 89.98%. Sau chỉnh và nhập outputs, 5 tests EXP-07 pass. Helper final 15 tests pass, coverage 91.11%. Colab lịch sử tại 98c5d17 có 50 tests pass. Format toàn repo từng báo 6 file ngoài phạm vi (COLAB_GUIDE, notebook 01/02/07/03/04), format file code đã đổi pass. Không coi các số này là chạy lại trên develop mới hoặc kiểm thử GPU của ENV-03. Lượt bàn giao không chạy bộ pytest, train hay evaluator.

## 10. Quy trình cho phiên kế tiếp

1. Xác nhận yêu cầu, issue, AC, dependencies, owner và diff local. Giữ việc ngoài phạm vi. Với task mới dùng develop mới nhất và nhánh feature/, fix/ hoặc docs/ theo Git workflow sau khi bảo toàn local. Không code trực tiếp trên main/develop.
2. Lập kế hoạch, phân công theo hướng dẫn agent nếu có. Với logic mới, viết test thất bại → triển khai tối thiểu → refactor. Unit, integration và E2E phù hợp, fixture nhỏ, mục tiêu coverage ≥80%. Không viết test giả cho prose.
3. Trước bàn giao, đối chiếu từng AC, chạy kiểm tra §9 phù hợp và kiểm tra hồi quy module chung. Ghi rõ pass, fail, skip, giới hạn và môi trường. Rà diff, file thừa, secrets, links, YAML, JSON notebook v4, output và file lớn. Outputs và execution_count hợp lệ được phép lưu.
4. Review code và bảo mật, audit dependency trước commit. Cập nhật tài liệu hiện có, tiến độ, quyết định và HANDOFF. Tách bằng chứng local khỏi phần đã publish, không nhân bản báo cáo. Không đổi Project, deadline, quyền hoặc liên hệ thành viên nếu chưa được giao.
5. Chỉ khi được phép rõ ràng: stage từng file/hunk, kiểm tra staged diff, commit `<type>: <TASK-ID> <mô tả>` với `Refs #N`, push -u và Draft PR vào develop, kiểm tra CI đúng SHA, chờ reviewer khác author. Không force push, tự merge hoặc tự đóng issue. Chỉ tiếp tục task khác nếu thuộc phạm vi đã giao và không cần xác nhận mới.
