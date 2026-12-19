# HANDOFF — Hiragana Handwriting Recognition | Claude AI · TV04

Cập nhật 19/12/2026 (Asia/Saigon) · người dùng @rishimataro (TV04) · repo `E:\SEM7\03_HOCMAY\hiragana-handwriting-recognition` · GitHub `rishimataro/hiragana-handwriting-recognition`.

Quy ước trong file: **[Đã xác minh]** là đã kiểm tra bằng file, Git, GitHub hoặc chạy lệnh trong phiên 19/12. **[Lịch sử]** là kết quả các phiên trước, chưa chạy lại. **[Đề xuất]** là gợi ý, không phải quyền thao tác.

> **Điểm dừng hiện tại (19/12, cuối phiên)** — [Đã xác minh] `origin/main` = `c1f4119` (release #158), `origin/develop` = `aadd374`, cây file hai nhánh trùng nhau. Không còn nhánh tạm của phiên trên remote. Working tree sạch ngoài `.claude/` và `artifacts/logs/pytest-*` (không commit).
>
> - **So sánh MobileNetV3-Small tự dựng vs torchvision (cùng train từ đầu):** #150 (test parity, notebook 06b), #157 (kết quả + phân tích trong `docs/research/mobilenetv3.md`), #159 (đồng bộ bản notebook 06b chạy trên Colab mà người dùng lưu thẳng lên main, `f837d16`). Torchvision scratch: test 97.2671%, 66 lỗi (run `…tv-scratch-exp04_s42_20261219-0457`, commit `fdc5a9e`, kết quả trên Drive `artifacts/metrics/mobilenetv3_small_torchvision_none_test/`) so với EXP-04 tự dựng 98.9234%, 26 lỗi. Hai kiến trúc tính toán như nhau (kiểm chứng chép trọng số, chênh ≤1,7e-7); khoảng cách do khởi tạo khác (head 46 lớp torchvision dùng init mặc định PyTorch, chuỗi RNG lệch) và early stopping `patience=8` dừng run torchvision ở epoch 21/30 khi lr còn 2,6e-4. **Test của bản torchvision đã dùng một lần.**
> - **ENV-03 #65:** #155/#156 cập nhật `docs/environment_readiness.md` (TV01 Pending; TV02/TV03/TV04 Partial; chưa có common base SHA). Issue vẫn OPEN, chờ log preflight của từng owner.
> - **Thí nghiệm torchvision đủ 30 epoch đã chạy (19/12):** run `…tv-scratch-exp04-full30_s42_20261219-0530` (commit `3df4b5e`), test 98.0538%, 47 lỗi, best val_loss 0.0537 ở epoch 30; khoảng cách với bản tự dựng giảm từ −1.66 xuống −0.87 điểm %. Notebook 06b đã chạy (có output mục 5) và kết quả trong `docs/research/mobilenetv3.md`. Test của run này đã dùng một lần. Cùng seed 42 nhưng hai run torchvision khác nhau từ epoch 1 → train trên GPU không tái lập được.
> - **Việc tiếp theo (đề xuất, chưa quyết định):** nếu cần kết luận chắc chắn, chạy 2–3 seed cho cả hai bản (đủ 30 epoch) và báo cáo trung bình ± độ lệch; chạy McNemar giữa hai bản bằng `misclassified_samples.csv` trên Drive. Không chạy lại EXP-04 chính thức, không EXP-08.
> - **App Android cho thành viên (19/12, nhánh local `feature/demo-android-apk`, chưa commit):** người dùng chọn APK cài thật, mỗi thành viên tự chạy server. Đã tạo lại `demo/flutter_app/android/` (`com.hiragana46.hiragana_demo`, quyền INTERNET, `usesCleartextTraffic` cho server LAN http, ký khóa debug), thêm nút **Địa chỉ server** để nhập `http://<IP>:8000` trong app (một APK dùng chung cho mọi laptop; chưa lưu giữa các lần mở), hướng dẫn từng bước trong `demo/flutter_app/README.md`. `flutter test` 12/12, analyze sạch, APK release 43,6 MB build được; chưa thử trên điện thoại thật. APK không commit; phát qua Wi-Fi (`http.server`) hoặc Drive nhóm.
> - Lưu ý Git: "Save to GitHub" của Colab commit thẳng lên `main`; lần sau lưu vào nhánh feature rồi mở PR.
>
> **Điểm dừng cũ** — [Đã xác minh] `origin/develop` = `e68ac2a`, `origin/main` = `e21d99a` (merge commit của release #147), cây file hai nhánh trùng nhau. Local đang ở `develop`, khớp `origin/develop`, không có thay đổi tracked nào chưa commit. Phiên này đã đưa lên main: ResNet-18, VGG-16, MNV-05/06/07, ENV-03 (bản TV04), INT-01, ENV-02, INT-02 predictor, server FastAPI và app Flutter một màn hình. Demo đã nhận dạng thật bằng 3 checkpoint chính thức (DenseNet-121, ResNet-18, MobileNetV3-Small). **VGG-16 chưa đưa vào demo theo yêu cầu người dùng.** Chưa có task nào đang dở dang trong working tree.

## 1. Tổng quan dự án

- **Mục tiêu:** dự án học thuật bốn thành viên so sánh độ chính xác, lỗi và chi phí suy luận của bốn CNN PyTorch train from scratch trên 46 chữ Hiragana viết tay: ResNet-18, VGG-16, DenseNet-121, MobileNetV3-Small.
- **Giai đoạn:** các model đã train và đánh giá xong phần lớn. Hiện đang tích hợp (registry, inference, demo) và chuẩn bị báo cáo cuối (FINAL-01..08).
- **Công nghệ:** Python, PyTorch/Torchvision, Pillow, YAML, pytest, Ruff, notebook Colab T4 với Drive nhóm. Demo gồm FastAPI + uvicorn (`demo/server`) và Flutter web (`demo/flutter_app`, Flutter 3.35.6 / Dart 3.9.2). Không có database hay migration.
- **Kiến trúc:** `src/data` (parser, preprocessing DATA-04, split, loader) → `src/models` (kiến trúc và `registry.py`) → `src/training` (trainer, checkpoint TRAIN-03) → `src/evaluation` → `src/inference/predictor.py` (INT-02). `scripts/` là CLI mỏng, notebook điều phối. Artifacts nằm ngoài Git.
- **Ownership** (`docs/TEAM_WORKFLOW.md`):
  - TV01 @nguyenthuylinh05: ResNet-18, INT-01..06, ENV-02.
  - TV02 @Mintori09: VGG-16, reviewer training.
  - TV03 @TruyenThanhhhh: DenseNet-121, EVAL, ENV-01.
  - TV04 @rishimataro: data, MobileNetV3-Small.
  - ENV-03 thuộc cả nhóm. Không sửa module của owner khác khi chưa phối hợp.

### Hợp đồng cố định (không đổi)

- **Dataset:** `etl7-hiragana46-clean-v1`, 16.100 ảnh, 350 ảnh/lớp. Train/validation/test = 11.270 / 2.415 / 2.415, stratified 70/15/15, seed 42. Split digest `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`. Mapping ở `data/manifests/label_mapping.json`, thứ tự Gojūon 0–45. Không đủ định danh writer để khẳng định các tập tách biệt người viết.
- **Input:** float32 BCHW (B,3,64,64), grayscale lặp 3 kênh, bright_foreground, mean và std đều [0.5,0.5,0.5]. Label `torch.long` trong khoảng 0..45.
- **Model:** `build_model(num_classes=46)`, `weights=None`, trả raw logits (B,46), không Softmax trước CrossEntropyLoss.
- **Checkpoint và test:** chọn checkpoint theo min val_loss. Không dùng test để tuning hay chọn checkpoint. Test chính thức của mỗi model chỉ chạy một lần.

### Kết quả chính thức đã đóng băng [Lịch sử, artifacts đã đối chiếu SHA]

| Model | Run chính thức | Test accuracy | Số lỗi / 2.415 | Ghi chú |
|---|---|---:|---:|---|
| DenseNet-121 | `densenet121_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-1042` | 99.6273% | 9 | Median 24.9852 ms/batch 32 trên T4. Repo không lưu SHA checkpoint |
| MobileNetV3-Small | EXP-04 `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine_s42_20261213-0744` | 98.9234% | 26 | Macro P/R/F1 98.9374 / 98.9201 / 98.9207%. 1.565.006 tham số, median 6.7427 ms, peak 22.4502 MB. SHA `0327a5a5…b73b` |
| ResNet-18 | `resnet18_etl7-hiragana46-clean-v1_lr-0p0003-aug_s42_20261217-1852` | xem `artifacts/metrics/resnet18_final_test/` | — | SHA `078acfe1…02df` theo `frozen_run.json` |
| VGG-16 | do TV02 công bố trong `docs/tasks/VGG-06.md` | 98.80% (lịch sử) | 29 | Có ba điểm tài liệu cần TV02 làm rõ (§4) |

EXP-07 của MobileNetV3 (`…adamw-cosine-60ep_s42_20261215-0807`) chỉ chạy trên validation, có best val_loss 0.06371429, kém hơn EXP-04 (0.05231522). **Không test EXP-07, không thay checkpoint chính thức.**

## 2. Trạng thái phiên 19/12

**Mục tiêu ban đầu:** tiếp tục ENV-03 (#65). Người dùng đổi hướng sang review/merge PR lên main, sau đó dựng app demo Flutter và deploy model.

### Đã hoàn thành [Đã xác minh trên GitHub]

| Thứ tự | Việc | Kết quả |
|---|---|---|
| 1 | Review và merge ResNet-18 RES-01/02 [#121](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/121), release [#128](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/128) | Squash `77db181`, main `dafc6cb` |
| 2 | Hotfix ruff notebook 06 [#134](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/134), đồng bộ main về develop [#115](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/115) | `86eba7b`, `3c558c9` |
| 3 | Gỡ conflict và merge MNV-06/07 #116, EXP-07 #118, ENV-03 #120, release #135 | Squash `73dc3b8`, `7790331`, `6857dd2`; main `be5ee2f` |
| 4 | Commit kết quả EXP-07 thật và HANDOFF [#136](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/136); merge INT-01 #122 và ENV-02 #123; release #137 | `f4428f5`, `6090113`, `861505f`; main `c13a85f` |
| 5 | Đề xuất demo Flutter (decision 0001) [#138](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/138), release #142 | `c11b18a`, main `2297716` |
| 6 | App Flutter web [#140](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/140), release #141 | `40f4c0a`, main `cdd7b64` |
| 7 | Server FastAPI mỏng [#143](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/143), release #144 | `282acc9`, main `357075c` |
| 8 | INT-02 predictor, nối server với 3 checkpoint, app chỉ còn màn Vẽ [#146](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/146), release #147 | `e68ac2a`, main `e21d99a` |

Gần như mọi PR trên đều do TV04 tạo và tự merge theo yêu cầu của người dùng, **không có review của thành viên khác**. Repo không bật branch protection. Riêng #133 (RES-03..07) do TV01 tự merge.

### Đang làm

Không có. Working tree sạch, chỉ còn các file untracked ở §3.

### Chưa bắt đầu, bị chặn hoặc tạm hoãn

- **ENV-03 #65:** chặn vì thiếu xác nhận runtime của TV01 và TV03. Báo cáo `docs/environment_readiness.md` chưa phản ánh báo cáo của TV02 (`docs/tasks/ENV-03.md`, #129).
- **MNV-06 #45, MNV-07 #46:** chờ TV01 xác nhận quyền truy cập Drive và review.
- **Đưa VGG-16 vào demo:** tạm hoãn theo yêu cầu người dùng cho đến khi TV02 hoàn tất model.
- **Deploy công khai** (HF Spaces/Render): chưa làm. Demo hiện chỉ chạy trong mạng LAN.
- **Cài app iOS:** không làm được vì máy Windows không có Xcode. Dùng bản web qua Safari, "Thêm vào màn hình chính".

## 3. Thay đổi đã thực hiện và trạng thái Git

### File đã thêm, sửa hoặc xóa trong phiên (đã ở main)

| Trạng thái · đường dẫn | Mục đích |
|---|---|
| M `notebooks/models/06_mobilenetv3.ipynb` | Sửa 4 lỗi ruff (cell 22/25/26/28). Thêm outputs EXP-07 |
| M `docs/research/mobilenetv3.md` | Bảng so sánh EXP-04 và EXP-07, kết luận giữ EXP-04 |
| A `docs/decisions/0001-flutter-demo-app-and-model-serving.md` | Đề xuất kiến trúc demo, trạng thái *Proposed*. Mục 3 có ghi chú 19/12: đã bỏ bảng chỉ số và trang nguồn gốc |
| A `demo/flutter_app/` | App Flutter web một màn hình (xem §5) |
| A `demo/__init__.py`, `demo/server/__init__.py` | Cho phép import `demo.server.app` |
| A `demo/server/app.py` | `create_app(predictors)`, `GET /health`, `POST /predict`. Xử lý lỗi 413/422/503, CORS `*`. `load_predictors()` đọc `CHECKPOINT_DIR` (mặc định `artifacts/demo_checkpoints`)/`<key>/best.pt`. `MODEL_KEYS` = densenet121, resnet18, mobilenetv3_small (**không có vgg16**) |
| A `demo/server/test_app.py` | 11 test, dùng predictor giả |
| A `demo/server/README.md`, `demo/server/requirements.txt` | Cách chạy, API, checkpoint. Dependencies fastapi, uvicorn, python-multipart, pillow |
| M `src/inference/predictor.py` | INT-02: `load_predictor(model_key, path, *, mapping_path, device, model_builder)` và `Predictor.predict(image, top_k) -> list[TopK(id, char, score)]`. Dùng lại `load_checkpoint`/`restore_checkpoint_into` (TRAIN-03), `resolve_model_builder` (INT-01), `PreprocessingConfig`/`preprocess_to_tensor` (DATA-04), `load_label_mapping` |
| M `tests/test_inference.py` | Thay test giữ chỗ bằng 11 test dùng checkpoint nhỏ tự tạo |
| D `demo/flutter_app/lib/src/screens/compare_screen.dart`, `provenance_screen.dart`, `assets/metrics/official_metrics.json`, `tool/build_official_metrics.py`, `test/official_metrics_test.dart` | Bỏ tab So sánh và Nguồn gốc theo yêu cầu "không phù hợp để báo cáo" |
| M `HANDOFF.md` | File này |

API bị ảnh hưởng: `src/inference` (public API mới). Không đổi trainer, evaluator, registry, schema dữ liệu hay YAML EXP-04.

### Git hiện tại [Đã xác minh]

- Branch `develop` = `origin/develop` = `e68ac2a`. `origin/main` = `e21d99a`. Cây file hai nhánh trùng nhau.
- Không có thay đổi tracked chưa commit, ngoài chính `HANDOFF.md` sau lượt cập nhật này.
- File untracked, **không phải do agent tạo và không được commit**:
  - `notebooks/models/06_mobilenetv3_torchvision_compare.ipynb`, `scripts/compare_torchvision_mobilenetv3.py`, `tests/test_torchvision_comparison.py`: so sánh MobileNetV3 tự viết với torchvision. Không thuộc PR #148, chủ sở hữu chưa rõ.
  - `.claude/`: chứa `launch.json` cho preview (serve `demo/flutter_app/build/web` ở `0.0.0.0:8765`), không commit.
  - `artifacts/logs/pytest-*`: không xóa, không stage.
- Artifacts local ngoài Git:
  - `artifacts/demo_checkpoints/{densenet121,resnet18,mobilenetv3_small}/best.pt` là **hard link** tới checkpoint chính thức trong `artifacts/<model>/checkpoints/<run_id>/best.pt`.
  - Thư mục `artifacts/<model>/checkpoints/` chứa nhiều run thử nghiệm. Chỉ dùng đúng các run ghi ở §1.
- PR đang mở (TV03):
  - [#145](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/145) DEN-06/07 → develop.
  - [#148](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/148) torchvision library template → **main**, sai Gitflow, đáng ra phải vào develop.
- Remote branch đã merge nhưng chưa xóa: `hotfix/mnv-ci-notebook-ruff`, `feature/demo-flutter-app`, `docs/demo-flutter-proposal`, `feature/demo-inference-server`, `feature/inference-deployment`, `feature/mnv-05-exp07-results`, … **Không xóa `feature/den-01-densenet121`**, vì notebook DenseNet còn checkout nhánh này.

## 4. Vấn đề và giải pháp

| Vấn đề | Nguyên nhân, đã thử và kết quả | Giải pháp và hướng tiếp theo |
|---|---|---|
| CI main đỏ do ruff trong notebook 06 (đã giải quyết) | Commit Colab `6163da1` có import chưa sắp xếp. Chạy `ruff --fix` ghi lại toàn bộ JSON (diff hơn 4.000 dòng), **không dùng cách này** | Sửa tay đúng 7 dòng source (#134) |
| Chuỗi PR squash gây conflict dây chuyền (đã giải quyết) | Squash #116 làm #118/#120 conflict | Xác minh cây file develop trùng nhánh trước, rồi `git merge -s ours`. Không rebase, không force-push |
| `.gitignore` gốc dòng `lib/` bỏ qua code Flutter (đã giải quyết) | Mẫu ignore cho Python | Thêm `!/lib/` vào `demo/flutter_app/.gitignore`. Không sửa `.gitignore` gốc |
| Lỡ gộp file staged vào commit (đã giải quyết) | `git rm` để file ở trạng thái staged, rồi `git commit` gom cả vào | Chưa push nên `reset --soft HEAD~1`, bỏ stage, commit lại. **Luôn xem `git diff --cached --name-only` trước khi commit** |
| Khung trình duyệt trong app chặn request sang cổng 8000 (`ERR_BLOCKED_BY_CLIENT`) | Giới hạn của khung xem, không phải lỗi app. curl và CORS đều đúng | Kiểm thử E2E bằng Playwright (`mcp__plugin_playwright_*`). File chụp màn hình phải lưu trong repo (`.playwright-mcp/`), xóa sau khi xong |
| Python `python -` trên Windows treo | `python` là stub của Microsoft Store | Dùng `.venv/Scripts/python.exe` hoặc venv tạm |
| Test Python 3.10 fail (`tomllib`, `hashlib.file_digest`) | Venv tạm là Python 3.10. Các test `test_check_scaffold`, `test_mobilenetv3_final`, `test_resnet18` (2 test) cần Python 3.11+ | Lỗi môi trường, không phải hồi quy. Cần venv Python 3.11+ có torch để chạy đủ |
| **Chưa giải quyết:** CI không chạy test có torch, test `demo/server` hay Flutter | CI chỉ cài ruff, pyyaml, pytest, pillow. `testpaths = ["tests"]` | [Đề xuất] thêm job CI riêng, cần nhóm đồng ý vì sửa `.github/workflows/ci.yml` dùng chung |
| **Chưa giải quyết:** checkpoint DenseNet không có SHA trong repo | `densenet121_final_test` không ghi `checkpoint_sha256` | Nhờ TV03 cung cấp SHA. Hiện chọn run theo `run_id` trong metrics chính thức |
| **Chưa giải quyết:** `load_checkpoint` dùng `weights_only=False` | Có sẵn trong TRAIN-03, cần để đọc metadata | Chỉ nạp checkpoint do nhóm tạo. Không nhận file từ nguồn lạ |
| **Chưa giải quyết:** issue #54 có tiêu đề "Gradio Interface" | Demo đã làm bằng Flutter + FastAPI theo decision 0001, vẫn ở trạng thái *Proposed* | Cần TV01 và nhóm xác nhận đổi phạm vi INT-06/FINAL-04 |
| **Chưa giải quyết:** tài liệu VGG (ghi trong review #128) | Run đóng băng `…1758` khác run chọn `…1720`. EXP-04 được ghi "Selected" sau khi đã test. YAML EXP-04 thiếu block `experiment` | Để TV02 làm rõ |

## 5. Quyết định kỹ thuật

| Quyết định | Lý do | Phương án đã cân nhắc |
|---|---|---|
| Giữ EXP-04 làm MobileNetV3 chính thức | Val loss thấp nhất; EXP-07 kém hơn | EXP-07, chọn theo max accuracy (bị loại vì dùng test để chọn) |
| Demo dùng Flutter web gọi FastAPI, model chạy CPU trên server | Server dùng lại đúng preprocessing DATA-04, không phải viết lại bằng Dart hay chuyển sang ONNX/TFLite | On-device TFLite (để mở rộng sau), Gradio (tiêu đề #54) |
| INT-02 nằm trong `src/inference/predictor.py`, người dùng chọn "Làm luôn INT-02" | Người dùng quyết định dù INT-02 thuộc TV01. PR có ghi nhờ TV01 review | Adapter trong `demo/server` |
| Server không fallback sang model khác; lỗi tiền xử lý trả 422 | Tránh trả kết quả sai mà người dùng không biết | — |
| Chưa nạp VGG-16 | Người dùng yêu cầu, model chưa xong | — |
| App chỉ còn màn Vẽ; thứ tự thẻ cố định DenseNet → ResNet → MobileNetV3 → VGG | Người dùng cho rằng tab So sánh và Nguồn gốc không phù hợp để báo cáo. Số liệu chính thức chỉ nằm trong báo cáo model | — |
| Bỏ tải ảnh và nền tảng Android | Chế độ ponytail ultra, demo chỉ cần vẽ tay trên web | Tạo lại bằng `flutter create --platforms android .` |
| Giao diện theo skill unslop | Tông giấy ô luyện chữ, mực sumi, con dấu son chỉ hiện khi các model đồng thuận | — |

**Cần người dùng hoặc nhóm xác nhận:** chuyển decision 0001 từ *Proposed* sang *Accepted*; đổi phạm vi #54 từ Gradio sang Flutter; nơi deploy công khai; khi nào đưa VGG vào demo; ai sở hữu các file so sánh torchvision chưa được track.

## 6. Tài liệu cần đọc trước

| Thứ tự | File | Cần nắm |
|---|---|---|
| 1 | `AGENTS.md` | Ranh giới agent, ownership, cấm pretrained, TDD, không commit, push hay merge khi chưa được yêu cầu |
| 2 | `HANDOFF.md` (file này) | Trạng thái và điểm dừng |
| 3 | `docs/GIT_WORKFLOW.md`, `docs/TEAM_WORKFLOW.md`, `CONTRIBUTING.md`, `.github/CODEOWNERS` | Gitflow feature → develop (squash) → main (release, merge commit), `Refs #N`, owner |
| 4 | `docs/BACKLOG.md` và issue live (`gh issue view N`) | AC và DoD thật của từng task |
| 5 | `docs/decisions/0001-flutter-demo-app-and-model-serving.md` | Phạm vi demo, hợp đồng API, rủi ro |
| 6 | `demo/server/README.md`, `demo/flutter_app/README.md` | Cách chạy và kiểm thử demo |
| 7 | `src/inference/predictor.py`, `demo/server/app.py`, `demo/flutter_app/lib/src/screens/draw_screen.dart`, `demo/flutter_app/lib/src/data/api_client.dart` | Code demo hiện tại |
| 8 | `src/training/checkpoint.py`, `src/models/registry.py`, `src/data/preprocessing.py`, `src/data/label_mapping.py` | Các module INT-02 dùng lại |
| 9 | `docs/environment_readiness.md`, `docs/tasks/ENV-03.md` (TV02), `docs/COLAB_GUIDE.md`, `docs/colab_workflow.md` | Khi tiếp tục ENV-03 |
| 10 | `docs/PROJECT_SPECIFICATION.md`, `docs/ARCHITECTURE.md`, `docs/DATASET_SPECIFICATION.md`, `docs/EXPERIMENT_PROTOCOL.md`, `docs/research/mobilenetv3.md` | Hợp đồng dữ liệu và giao thức đánh giá |
| 11 | `pyproject.toml`, `requirements*.txt`, `.github/workflows/ci.yml`, `scripts/check_scaffold.py` | Lint, test, CI |

Không có `CLAUDE.md` trong repo.

## 7. Quy trình làm việc

1. **Tiếp nhận:** đọc issue live (AC, owner, dependency). Kiểm tra `git status` và giữ nguyên thay đổi của người dùng. Nếu task thuộc owner khác, hỏi người dùng trước (đã có tiền lệ dùng AskUserQuestion cho INT-02).
2. **Kế hoạch:** với thay đổi nhiều bước, liệt kê file bị ảnh hưởng. Chế độ ponytail ultra đang bật: chọn thay đổi nhỏ nhất đủ yêu cầu, phản biện phần không cần thiết, cuối câu trả lời nêu phần đã bỏ qua và rủi ro.
3. **Code:** TDD, viết test thất bại trước. Dùng lại code có sẵn. Không pretrained, không Softmax trong model. UI theo hướng unslop đã chốt.
4. **Kiểm thử:** xem §12. Báo đúng số pass/fail/skip và môi trường. Không coi skip hay mock là đã kiểm thử GPU hay training.
5. **Review chất lượng:** rà diff, secrets, file lớn, notebook JSON, links (`check_scaffold`).
6. **Tài liệu:** cập nhật README hoặc decision hiện có. Không tạo tài liệu trùng lặp.
7. **Git:**
   - Chỉ làm khi người dùng yêu cầu.
   - Tạo nhánh `feature/…` từ `origin/develop` mới nhất và `git branch --unset-upstream`. Stage từng file, **không `git add .`**, kiểm tra `git diff --cached --name-only`.
   - Commit theo dạng `<type>(<scope>): [TASK-ID] mô tả`, có `Refs #N` và dòng `Co-Authored-By`.
   - Mở PR vào develop. Khi được yêu cầu merge: squash vào develop, chờ CI develop pass, mở release PR develop → main, chờ check pass, merge commit, rồi cập nhật local `develop`/`main`.
8. **Không tự ý làm:** đóng issue; force-push; rebase nhánh chung; xóa remote branch (nhất là `feature/den-01-densenet121`); đổi GitHub Project hay deadline; gửi tin cho thành viên; chạy lại test chính thức, train, EXP-08; sửa `frozen_run.json` hay artifacts test; Run all notebook MobileNetV3; đưa checkpoint, dataset hay token vào Git.

## 8. Danh sách công việc tiếp theo

| ID · ưu tiên · trạng thái | Phụ thuộc · file | Hướng làm | AC → DoD |
|---|---|---|---|
| ENV-03 #65 · P0 · bị chặn | #63, #64. `docs/environment_readiness.md`, `docs/tasks/ENV-03.md` | Đưa bằng chứng TV02 (Pass trên `49b7380`, Python 3.13.18, T4 15.360 MiB) vào bảng, tách phần còn thiếu theo AC. Liệt kê cụ thể log cần từ TV01, TV03 | Bảng bốn dòng: SHA, Python/torch/torchvision, CPU/CUDA smoke, contract, đọc/ghi artifact, blocker có owner → review nhóm, issue vẫn mở cho đến khi đủ |
| INT-06 #54 / FINAL-04 #58 · P1 · chờ xác nhận | TV01. Decision 0001, `demo/` | Xin xác nhận phạm vi Flutter. Viết hướng dẫn chạy demo cho báo cáo. [Đề xuất] deploy server lên HF Spaces/Render (cần RAM cho 3 model) và web tĩnh | Demo chạy được với các model chính thức, có hướng dẫn tái hiện → TV01 review |
| Demo VGG-16 · P2 · tạm hoãn | TV02 hoàn tất VGG | Thêm `"vgg16"` vào `MODEL_KEYS` trong `demo/server/app.py`, cập nhật README, tạo hard link checkpoint chính thức | `/health` liệt kê 4 model, test pass → chỉ làm khi người dùng yêu cầu |
| INT-02 #50 · P1 · chờ review | TV01 | Đã ở main. Nhờ TV01 review interface, xử lý góp ý nếu có | TV01 chấp nhận → TV01 hoặc người dùng đóng issue |
| CI cho torch, demo, Flutter · P2 · đề xuất | Owner CI. `.github/workflows/ci.yml` | Thêm job tùy chọn: cài torch CPU, chạy `tests/test_inference.py`, `demo/server`; job Flutter chạy `flutter analyze`, `flutter test` | Job xanh trên PR → cần nhóm đồng ý trước khi sửa CI dùng chung |
| MNV-06 #45 / MNV-07 #46 · P0 · chờ TV01 | Drive, `handoff_bundle.json` | TV01 xác nhận truy cập `best.pt` đúng hash | Có bằng chứng truy cập thật → reviewer nghiệm thu |
| MNV-03 #42 · P1 · sẵn sàng kiểm tra | INT-01 đã merge (`6090113`) | Xác minh lookup MobileNet qua registry, contract và test tích hợp | Test tích hợp pass → reviewer chấp nhận |
| MNV-02 #41, MNV-04 #43, MNV-05 #44 · P1 · rà AC | Notebook 06, `docs/research/mobilenetv3.md` | Đối chiếu AC với bằng chứng có sẵn, không chạy lại | Reviewer tái kiểm tra được |
| FINAL-01 #55 · P1 · rà soát | Notebook 01/02 | Kiểm tra chart, split, tiền xử lý, giới hạn writer | Bằng chứng truy cập được, có review |
| FINAL-05 #59 → FINAL-06..08 #60–62 · P2 | #55–58 | Tích hợp notebook 09, E2E, sửa lỗi, diễn tập trình bày | Nhóm xác nhận từng bước |
| Review PR TV03 #145, #148 · P2 | TV03 | #148 nhắm main, cần đề nghị TV03 đổi base sang develop. Không tự sửa | Chỉ khi người dùng yêu cầu |
| Dọn remote branch đã merge · P3 | — | Liệt kê và xin phép người dùng. Không xóa `feature/den-01-densenet121` | Người dùng duyệt danh sách |

## 9. Hành động ngay khi mở phiên mới

1. Xác minh repo bằng các lệnh dưới. Nếu `origin/develop` khác `e68ac2a`, đọc các commit mới trước khi làm gì khác.

```powershell
git status --short --branch
git fetch origin
git log -5 --oneline origin/develop
git log -3 --oneline origin/main
git diff --stat origin/develop origin/main
gh pr list --state open
gh issue view 65 --json state,comments
gh issue view 54 --json state,comments
gh issue view 50 --json state,comments
```

2. Hỏi người dùng muốn tiếp tục hướng nào nếu prompt chưa nói rõ:
   - (a) ENV-03 #65 (P0, task của TV04);
   - (b) hoàn thiện demo và deploy cho FINAL-04;
   - (c) rà AC các issue MNV.
3. Nếu chọn ENV-03:
   - Đọc `git show origin/develop:docs/tasks/ENV-03.md` (đã có trên develop), `docs/environment_readiness.md` và các comment của #65.
   - Cập nhật bảng trên nhánh `docs/env-03-…` mới.
   - Đánh dấu Pass, Fail, Not available, Pending theo đúng nguồn, không xác nhận thay người khác.
   - Kết quả mong đợi: một diff tài liệu cùng danh sách log còn thiếu theo từng người.
4. Nếu chọn demo: khởi động theo §12, kiểm tra `/health` có đủ 3 model, thử E2E bằng Playwright. Nếu đổi mạng, build lại web với IP LAN mới.

Lưu ý: không chạy lại đánh giá test; không đưa VGG vào khi chưa được yêu cầu; không commit ba file torchvision chưa được track.

## 10. Sau khi xong mỗi task

1. Đối chiếu AC và yêu cầu của người dùng.
2. Chạy test, lint và build phù hợp (§12).
3. Kiểm tra hồi quy ở module dùng chung (registry, preprocessing, checkpoint).
4. Rà diff, loại bỏ file và thay đổi thừa.
5. Cập nhật README, decision và trạng thái task.
6. Commit hoặc push chỉ khi người dùng cho phép, theo §7.
7. Cập nhật `HANDOFF.md` nếu có thay đổi quan trọng.
8. Chỉ chuyển sang task kế tiếp nếu nằm trong phạm vi đã giao.

## 11. Lưu ý và rủi ro

- **Chưa có review của người khác** cho phần lớn PR đã merge trong phiên. TV01 cần review INT-02 và demo.
- **Kiểm thử chưa đủ:**
  - CI không chạy test torch, server hay Flutter.
  - Bộ test đầy đủ chưa chạy trên Python 3.11+ có torch ở máy local.
  - Kết quả thử bằng chữ in font (10/10) và vẽ tay (し) chỉ là thử nhanh, **không phải số đo độ chính xác**. Ảnh vẽ tay khác phân phối ETL7.
- **Hiệu năng:** DenseNet trên CPU mất khoảng 200–640 ms cho một ảnh, ResNet và MobileNet khoảng 40–90 ms. Server nạp cả 3 model vào RAM (checkpoint 82 + 129 + 19 MB).
- **Bảo mật:**
  - Checkpoint được deserialize toàn phần (`weights_only=False`), nên chỉ dùng file của nhóm.
  - CORS mở `*` cho demo, không có xác thực.
  - Server không lưu ảnh người dùng gửi lên.
- **Giả định chưa kiểm chứng:**
  - Checkpoint DenseNet đúng run chính thức, vì chưa có SHA để đối chiếu.
  - `resolved_config` của các run khác có `data_contract` và `normalization`. Cả 3 checkpoint hiện tại đều đọc được.
- **Thiếu từ người dùng hoặc nhóm:** xác nhận decision 0001 và phạm vi #54, nơi deploy, thời điểm đưa VGG vào, chủ sở hữu các file torchvision chưa được track.
- **Bản web build sẵn** dùng `API_BASE_URL=http://192.168.68.51:8000`. IP này thay đổi theo mạng.

## 12. Khôi phục môi trường

- **Python:** `.venv/Scripts/python.exe` (Python 3.13.5) không có torch, numpy hay fastapi, chỉ dùng cho ruff, check_scaffold và pytest nhẹ. Venv tạm có torch 2.14.1+cpu, fastapi và uvicorn nằm ở `C:\Users\NGOCTHAO\AppData\Local\Temp\claude\s\862153746216\scratchpad\tvenv`. Đây là Python 3.10 nên thiếu `tomllib` và `hashlib.file_digest`, và có thể bị xóa khi dọn dẹp máy.
  - Dựng mới: tạo venv Python 3.11+, cài torch và torchvision theo pytorch.org, rồi chạy `pip install -r requirements-dev.txt -r demo/server/requirements.txt pytest httpx`.
- **Flutter:** 3.35.6 / Dart 3.9.2, chỉ build web.
- **Biến môi trường:** `CHECKPOINT_DIR` (tùy chọn, mặc định `artifacts/demo_checkpoints`), `API_BASE_URL` truyền vào lúc build Flutter qua `--dart-define`. Không cần secret nào.

```powershell
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; [Console]::OutputEncoding = [Text.Encoding]::UTF8
$run = [guid]::NewGuid().ToString('N'); $py = '.\.venv\Scripts\python.exe'
& $py scripts/check_scaffold.py
& $py -m ruff check .
& $py -m pytest -q -o "cache_dir=artifacts/logs/cache-$run" "--basetemp=artifacts/logs/pytest-$run" tests
git diff --check
```

Với torch (venv tạm hoặc venv 3.11+), chạy từ gốc repo:

```powershell
$tvenv = "C:\Users\NGOCTHAO\AppData\Local\Temp\claude\s\862153746216\scratchpad\tvenv\Scripts\python.exe"
& $tvenv -m pytest -q -p no:cacheprovider --basetemp="$env:TEMP\pt-$run" tests/test_inference.py demo/server
```

Chạy demo trong mạng LAN:

```powershell
# 1. Server nhận dạng (gốc repo, môi trường có torch)
uvicorn demo.server.app:app --host 0.0.0.0 --port 8000
# 2. Build web với IP LAN của máy (ipconfig → Wi-Fi IPv4)
cd demo/flutter_app; flutter build web --dart-define=API_BASE_URL=http://<IP>:8000
# 3. Phục vụ web tĩnh
..\..\.venv\Scripts\python.exe -m http.server 8765 --bind 0.0.0.0 --directory build/web
# 4. Điện thoại cùng Wi-Fi mở http://<IP>:8765 ; cho phép python qua Windows Firewall (Private)
```

Test Flutter: chạy `flutter analyze` và `flutter test` trong `demo/flutter_app`. Lần chạy cuối có 11/11 test pass.

**Kết quả kiểm thử cuối phiên [Đã xác minh 19/12]:**
- Có torch: `tests/test_inference.py` 11 pass, `demo/server` 11 pass.
- Kiểu CI không torch: `tests/` 183 passed, 31 skipped.
- Chạy toàn bộ `tests/` trên Python 3.10: 216 pass, 2 fail ở ResNet do thiếu `hashlib.file_digest`.
- Ruff và `check_scaffold` pass. Flutter analyze sạch, 11/11 test pass.
- E2E Playwright ở khổ 1280×800 và 390×844: vẽ chữ し, cả 3 model đều đọc là し.

Chỉ dọn thư mục tạm do chính phiên tạo, sau khi đã xác minh đường dẫn.
