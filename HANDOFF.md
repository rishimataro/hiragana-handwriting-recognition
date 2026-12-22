# HANDOFF — Hiragana Handwriting Recognition (TV04)

Cập nhật 22/12/2026, khoảng 18:00 (Asia/Saigon) · tài khoản GitHub `rishimataro` (TV04), tên Git `nguyenthaingocthao` · repo local `E:\SEM7\03_HOCMAY\hiragana-handwriting-recognition` · GitHub `rishimataro/hiragana-handwriting-recognition` (**repo công khai**).

Ký hiệu: **[XM]** đã kiểm tra trong phiên này bằng file, Git, GitHub hoặc chạy lệnh · **[LS]** kết quả phiên trước, chưa chạy lại · **[GĐ]** giả định chưa kiểm chứng · **[ĐX]** đề xuất, không phải quyền thao tác.

> Không ghi địa chỉ endpoint Modal vào file này hay file tracked nào: repo công khai và endpoint không có xác thực. Lấy địa chỉ bằng `modal app list` hoặc trang quản lý Modal, app tên `hirara`.

## 0. Điểm dừng chính xác

- [XM] Lượt này: nhánh `docs/demo-hirara-final` cập nhật tài liệu demo và đưa hai file chỉ có ở `main` về `develop`. Xem `git log` để biết commit merge mới nhất.
- [XM] Báo cáo final: `report/ML_ETL7.docx` và `report/ML_ETL7.pdf` (68 trang, ngoài Git); bản trước khi sửa ở `report/backup/ML_ETL7_truoc_ban_final.docx`.
- [XM] Server Modal `hirara` đang deploy, `/health` trả đủ 8 model.
- [XM] APK local mới nhất (22/12 16:35) trỏ tới Modal và đã có bản sửa lỗi vẽ bị cuộn. Người dùng xác nhận **đạt** trên điện thoại: vẽ không cuộn trang, đủ 8 model trả kết quả.
- Không có việc code nào đang dở.

## 1. Tổng quan dự án

- **Mục tiêu:** bài tập nhóm bốn người, so sánh ResNet-18, VGG-16, DenseNet-121, MobileNetV3-Small **train từ đầu** trên 46 Hiragana cơ bản (ETL-7); kèm app demo "Hirara".
- **Giai đoạn:** model đã train và đánh giá; demo đã deploy; còn báo cáo cuối và các issue FINAL.
- **Công nghệ:** Python, PyTorch/Torchvision, Pillow, YAML, pytest, Ruff, Colab T4; FastAPI (`demo/server`); Flutter 3.35.6 cho web và Android (`demo/flutter_app`); Modal để host server. Không có database.
- **Kiến trúc:** `src/data` → `src/models` (`registry.py`, `library_models.py`) → `src/training` → `src/evaluation` → `src/inference/predictor.py`. `scripts/` là CLI mỏng, notebook điều phối. Artifacts ngoài Git.
- **Ownership** (`docs/TEAM_WORKFLOW.md`): TV01 `nguyenthuylinh05` (ResNet-18, INT, ENV-02) · TV02 `Mintori09` (VGG-16) · TV03 `TruyenThanhhhh` (DenseNet-121, EVAL, ENV-01) · TV04 `rishimataro` (data, MobileNetV3) · ENV-03 cả nhóm.

### Hợp đồng cố định [LS]

- Dataset `etl7-hiragana46-clean-v1`, 16.100 ảnh, chia stratified 70/15/15 = 11.270 / 2.415 / 2.415, seed 42; mapping `data/manifests/label_mapping.json`. Không đủ định danh người viết để khẳng định tách theo writer.
- Input (B,3,64,64), mean/std `[0.5,0.5,0.5]`, logits (B,46), `weights=None`, không Softmax trước CrossEntropyLoss.
- Checkpoint chọn theo min val_loss. Không dùng test để tuning. Không chạy lại đánh giá test chính thức.

### Kết quả test chính thức

| Model | Accuracy | Lỗi / 2.415 | Run |
|---|---:|---:|---|
| DenseNet-121 | 99,6273% | 9 | `…adamw-cosine_s42_20261213-1042` |
| ResNet-18 | 99,2961% | 17 | `…lr-0p0003-aug_s42_20261217-1852` |
| VGG-16 (EXP-04) | 99,0476% | 23 | `vgg16_exp04_adamw_cosine_s42` |
| MobileNetV3-Small (EXP-04) | 98,9234% | 26 | `…adamw-cosine_s42_20261213-0744` |

Số accuracy [XM] có trong `report/ML_ETL7.docx`; artifacts không đối chiếu lại trong phiên này.

## 2. Trạng thái phiên 22/12

**Mục tiêu ban đầu:** hoàn thành thay đổi dở trên `develop`. Sau đó người dùng mở rộng dần sang báo cáo, demo, deploy cloud.

| Việc | Trạng thái |
|---|---|
| Khôi phục test parity ResNet-18 bị xóa chưa commit | Xong [XM] |
| Cập nhật báo cáo theo VGG-16 EXP-04 | Xong phần VGG (chương 6 chưa, xem DOC-01) |
| Đưa VGG-16 và 4 bản TorchVision vào demo (#175) | Xong |
| App tự dò server trong LAN (#178, release #179) | Xong |
| Đổi tên "Hirara", icon, giao diện người dùng, kết quả dạng xổ xuống (#180, #181) | Xong |
| Deploy server lên Modal (#182, release #183) | Xong |
| Sửa vẽ bị cuộn trang (#184, release #185) | Xong, đã xác nhận trên điện thoại |
| Viết chi tiết lại chương 2–6 và kết luận của báo cáo, thêm 13 nguồn (tổng 41), Hình 6.2 là ảnh chụp trên điện thoại | Xong [XM] |
| Cập nhật README demo, decision 0001 | Xong [XM] |

Các PR demo do TV04 tạo và merge theo yêu cầu người dùng, **không có review của thành viên khác**.

## 3. Thay đổi và trạng thái Git

| Đường dẫn | Nội dung |
|---|---|
| `demo/server/app.py`, `demo/server/test_app.py` | 8 model key (4 kiến trúc × tự dựng/`_torchvision`) |
| `demo/server/modal_app.py` (mới) | App Modal `hirara`: CPU torch 2.16.0, torchvision 0.29.2; Volume `hirara-checkpoints`; cpu 2, RAM 4096 MB, `max_containers=1`, `scaledown_window=300` |
| `demo/server/slim_checkpoints.py` (mới) | Xóa optimizer/scheduler/rng, ghi vào `artifacts/deploy_checkpoints/` |
| `demo/server/README.md` | Bước deploy Modal |
| `demo/flutter_app/lib/src/data/` (`api_client.dart`, `discovery*.dart`) | `API_BASE_URL`, timeout 60 s, tự dò LAN khi không nối được |
| `demo/flutter_app/lib/src/screens/draw_screen.dart` | 4 mục xổ xuống, mỗi mục "Model tự dựng" / "Model thư viện"; bỏ số liệu và nút địa chỉ server |
| `demo/flutter_app/lib/src/widgets/ink_canvas.dart`, `test/ink_canvas_test.dart` | Ô vẽ giành cử chỉ khi chạm, trang không cuộn |
| `demo/flutter_app/android/`, `web/` | Tên Hirara, icon chữ ひ nền `#B4321F` |
| `tests/test_library_models.py` | Khôi phục về bản đã commit |

**API:** `POST /predict` và `GET /health` không đổi hình dạng; chỉ thêm model key. Không đổi `src/`, config hay schema dữ liệu trong các PR trên.

**File ngoài Git (không commit, không xóa):** `report/` (báo cáo, `report/backup/`, `report/figures/`) · `artifacts/` (checkpoint; `artifacts/demo_checkpoints/` và `artifacts/deploy_checkpoints/` đủ 8 model) · `artifacts/logs/pytest-*` · `.claude/launch.json` (phục vụ `demo/flutter_app/build/web` cổng 8765).

**Git khác [XM]:** Nhánh `main` local chậm 12 commit (không sao, dùng `origin/main`). Nhiều nhánh local/remote đã merge chưa dọn.

**Trên cloud:** `.venv` đã cài `modal` 1.7.1; token CLI do người dùng tạo bằng `modal setup`, nằm ở thư mục người dùng, không đọc và không sao chép.

## 4. Vấn đề và giải pháp

### Đã giải quyết

| Vấn đề · ảnh hưởng | Nguyên nhân và cách đã thử | Giải pháp · không lặp lại |
|---|---|---|
| App trên điện thoại không chạy AI | Địa chỉ mặc định `localhost` trỏ vào chính điện thoại. Nhập IP tay thì được | Tự dò LAN, sau đó chuyển hẳn sang Modal |
| Vẽ bị cuộn trang khi mở hết các mục | `SingleChildScrollView` thắng gesture arena với nét dọc. Test tái hiện: trang cuộn 80 px | Recognizer trong `ink_canvas.dart` nhận pointer ngay khi chạm. Đừng quay lại `GestureDetector` thường |
| `flutter build apk` lỗi | Flutter dùng Java 25 | Chạy Gradle với JDK 21 (§12). Không đổi cấu hình máy |
| Server cloud quá nặng | 8 model tốn khoảng 3,4 GB RAM [XM đo local]; checkpoint chứa trạng thái train | Cấp 4096 MB; lọc checkpoint (VGG thư viện 1.538 → 512 MB) |
| 2 test fail trên Windows | Console `charmap` không in được Hiragana | Đặt `PYTHONUTF8=1` |
| `modal volume put` sai đường dẫn trong Git Bash | MSYS tự đổi `/key/best.pt` | Đặt `MSYS_NO_PATHCONV=1`, hoặc dùng PowerShell |

### Chưa giải quyết

| Vấn đề | Mức độ | Nguyên nhân · hướng xử lý |
|---|---|---|
| APK trên GitHub Release **không** trỏ tới cloud [XM] | Đã chấp nhận | Người dùng đã chọn giữ như vậy (REL-01); README ghi rõ |
| Tiền xử lý DATA-04 sai ở một ít ảnh [XM] | Trung bình | Nhiễu ở viền làm khung bao mở rộng ở 405/16.100 ảnh (55 ảnh test, chứa 6/17 lỗi ResNet-18 và 7/26 lỗi MobileNetV3); đảo cực tính nhầm 3 ảnh. Báo cáo mục 3.6.5 và 5.5.6. Sửa hàm thì phải train lại cả bốn model, nên không sửa cho bản nộp |
| Endpoint Modal công khai | Trung bình (tốn tín dụng) | Chưa có xác thực hay rate limit. Người dùng **chưa đặt** giới hạn chi tiêu; tự đặt trong trang quản lý Modal, phần Usage and Billing của workspace |
| Cold start khoảng 21 s [XM], lần sau khoảng 1,6 s | Thấp | Chấp nhận; nhận dạng thử một lần trước khi demo. Không giữ container chạy liên tục (tốn tín dụng) |
| CI không chạy test `demo/server`, Flutter, hay test cần torch | Trung bình | Sửa CI dùng chung cần nhóm đồng ý |
| `modal_app.py`, `slim_checkpoints.py` chưa có test tự động | Thấp | Đã kiểm bằng mô phỏng container và gọi endpoint thật |
| `load_checkpoint` giải tuần tự hóa toàn bộ (`weights_only=False`) | Bảo mật | Chỉ nạp checkpoint của nhóm |

### Có thể phát sinh

- [GĐ] APK từ CI ký bằng khóa debug khác khóa local, nên cài đè lên bản local có thể bị từ chối.
- Đổi tài khoản Modal hoặc tên app thì URL đổi, phải build lại APK.
- Đổi `src/` (predictor, preprocessing, models) thì phải deploy lại Modal; đổi checkpoint thì lọc, tải lên, deploy lại.
- Hết $30 tín dụng/tháng của gói Starter thì bị tính tiền hoặc ngừng chạy (theo trang giá đọc ngày 22/12).

## 5. Quyết định kỹ thuật

| Quyết định (người dùng đã chọn hoặc chấp nhận) | Lý do · phương án khác |
|---|---|
| Model chạy trên server, không chạy trên điện thoại | Dùng lại đúng preprocessing DATA-04. Đã cân nhắc ONNX trên máy (APK nặng, VGG thư viện quá lớn) |
| Host trên Modal | Đủ RAM, có tín dụng miễn phí. HF Spaces Docker cần gói trả phí, Render free thiếu RAM, Cloud Run cần tài khoản thanh toán |
| Giữ tự dò LAN làm dự phòng | Vẫn demo được khi không dùng cloud |
| App dành cho người dùng thật: tên Hirara, không tiêu đề kỹ thuật, không số liệu, không nút địa chỉ server | Yêu cầu trực tiếp; **không thêm lại** |
| Thứ tự mục: ResNet-18, DenseNet-121, MobileNetV3-Small, VGG-16 | Theo yêu cầu người dùng |
| Giữ EXP-04 cho MobileNetV3 và VGG-16 | Run chính thức đã đóng băng |

**Cần người dùng/nhóm xác nhận:** đặt giới hạn chi tiêu Modal; đã báo nhóm việc checkpoint của họ nằm trên Modal chưa; `docs/decisions/0001-flutter-demo-app-and-model-serving.md` vẫn *Proposed*, chờ nhóm duyệt; issue #54 vẫn tên "Gradio".

## 6. Tài liệu cần đọc (theo thứ tự)

| # | File | Cần nắm |
|---|---|---|
| 1 | `AGENTS.md` | Ownership, điều cấm, TDD, không commit/push/train khi chưa được yêu cầu |
| 2 | `HANDOFF.md` | Trạng thái |
| 3 | `docs/GIT_WORKFLOW.md`, `docs/TEAM_WORKFLOW.md`, `CONTRIBUTING.md` | Gitflow, commit, review |
| 4 | `docs/BACKLOG.md`, `gh issue view N` | AC, DoD của issue |
| 5 | `demo/server/README.md`, `demo/flutter_app/README.md` | Chạy, deploy, build |
| 6 | `demo/server/modal_app.py`, `demo/server/app.py`, `src/inference/predictor.py` | Server |
| 7 | `demo/flutter_app/lib/src/screens/draw_screen.dart`, `demo/flutter_app/lib/src/data/api_client.dart` | App |
| 8 | `report/ML_ETL7.docx` chương 6 và Kết luận | Khi làm DOC-01 |
| 9 | `.github/workflows/ci.yml`, `git show origin/main:.github/workflows/build-release.yml` | CI, release |
| 10 | `docs/PROJECT_SPECIFICATION.md`, `docs/ARCHITECTURE.md`, `docs/EXPERIMENT_PROTOCOL.md` | Hợp đồng và giao thức |

Không có `CLAUDE.md`, PRD/SRS hay database schema riêng.

## 7. Quy trình làm việc

1. **Tiếp nhận:** đọc yêu cầu, issue, `git status`; giữ nguyên file người dùng. Đụng module của owner khác thì hỏi trước.
2. **Kế hoạch:** thay đổi nhỏ nhất đủ yêu cầu (người dùng bật ponytail), cuối câu trả lời nêu phần bỏ qua và rủi ro. Trả lời bằng tiếng Việt, ngắn gọn.
3. **Code:** viết test tái hiện/thất bại trước; dùng lại code có sẵn.
4. **Kiểm thử:** §12. Báo đúng số pass/fail/skip.
5. **Tài liệu:** sửa file sẵn có, không tạo tài liệu trùng.
6. **Git (chỉ khi người dùng yêu cầu):** nhánh `feature/…` hoặc `fix/…` từ `origin/develop` mới nhất; stage từng file; commit `<type>(<scope>): [TASK-ID] mô tả`; PR vào `develop` dùng `Refs #N`. Người dùng thường yêu cầu "commit và merge": PR → develop, CI 2/2, merge commit, PR `develop` → `main`, CI đạt, merge commit. Quyền này không tự áp dụng cho lần sau.
7. **Skills:** superpowers (systematic-debugging, TDD), ponytail, docx cho báo cáo.
8. **Không tự làm:** đóng issue, force-push, rebase nhánh chung, xóa nhánh remote, train, chạy lại test chính thức, dừng/deploy lại Modal, tải checkpoint lên dịch vụ ngoài, đọc token Modal, đăng URL endpoint hay APK công khai, gửi tin cho thành viên.

## 8. Công việc tiếp theo

ID có `#` là issue đang mở [XM]; ID còn lại do bàn giao đặt [ĐX], chưa có issue.

| Task · ưu tiên · trạng thái | Phụ thuộc · file | Mục tiêu và hướng làm | AC | DoD |
|---|---|---|---|---|
| **CHK-01** · xong | | Cài bản 16:35, mở hết 4 mục, vẽ nét dọc | Đạt | Người dùng xác nhận 22/12 |
| **DOC-01** (thuộc FINAL-04 #58) · xong, chờ nhóm đọc | `report/ML_ETL7.docx` | Bản final đã viết và xem lại bằng Word | Số liệu model giữ nguyên, không ghi URL | Nhóm đọc duyệt trước khi nộp |
| **REL-01** · đã quyết định | | APK GitHub Release chỉ dùng LAN | README ghi rõ | Không cần làm thêm |
| **DOC-02** (INT-06 #54) · xong | README demo, decision 0001 | Tên Hirara, luồng cloud, LAN dự phòng | | Nhóm duyệt decision 0001 |
| **SYNC-01** · xong khi PR `docs/demo-hirara-final` merge | | Hai file chỉ có ở `main` về `develop` | `git diff origin/develop origin/main` rỗng | |
| **ENV-03 #65** · P2 · bị chặn [LS] | #63, #64, log của từng owner; `docs/environment_readiness.md` | Gom bằng chứng môi trường, không xác nhận thay người khác | Mỗi thành viên một dòng Pass/Fail/Pending có nguồn | Nhóm review |
| **FINAL-01 #55** · P2 · rà soát | Notebook 01/02 | Đối chiếu AC báo cáo dữ liệu | AC trong issue | Có review |
| **FINAL-05..08 #59–#62** · P2 | #55–#58 | Notebook tích hợp, E2E, sửa lỗi, trình bày | AC trong issue | Nhóm xác nhận |
| **Rà issue cũ** · P3 | Owner tương ứng | Nhiều issue đã có code/kết quả nhưng vẫn mở (RES, DEN, MNV, INT, VGG-08 #172 dù PR #173 đã merge) | Đối chiếu AC | Chỉ owner hoặc người dùng đóng |

## 9. Hành động ngay khi mở phiên mới

1. Xác minh repo:

   ```powershell
   git status --short --branch
   git fetch origin
   git log -5 --oneline origin/develop
   git diff --stat origin/develop origin/main
   gh pr list --state open
   ```

2. Hỏi người dùng nhóm có góp ý gì cho báo cáo final không. Sửa báo cáo thì chờ Word đóng và sao lưu vào `report/backup/` trước; không ghi URL endpoint, không đổi số liệu model.
3. Nhắc đặt giới hạn chi tiêu Modal nếu chưa đặt. Phần còn lại (ENV-03, FINAL-05..08) cần các thành viên khác.

## 10. Sau mỗi task

1. Đối chiếu AC và yêu cầu người dùng.
2. Chạy test, lint, build liên quan.
3. Kiểm tra hồi quy module dùng chung.
4. Rà diff, bỏ thay đổi thừa.
5. Cập nhật tài liệu, trạng thái task.
6. Commit chỉ khi được phép.
7. Cập nhật file này nếu có thay đổi quan trọng.
8. Chỉ làm tiếp task kế nếu nằm trong phạm vi đã giao.

## 11. Rủi ro còn lại

Ngoài §4: phần lớn PR demo chưa có người khác review; độ chính xác với chữ vẽ tay trên màn hình chưa đo (khác phân phối ETL-7, các thử nghiệm chữ く/し chỉ là thử nhanh); SHA checkpoint DenseNet không lưu trong repo [LS]; app Android mới được thử trên một điện thoại của người dùng; chưa có bản iOS.

## 12. Môi trường

- `.venv` (Python 3.13.5) [XM] có torch 2.16.0, torchvision 0.29.2, fastapi, uvicorn, httpx2, modal; chạy đủ test ở local.
- Flutter 3.35.6 [XM]. JDK 21 tại `C:\Users\NGOCTHAO\.jdks\ms-21.0.9`.
- Biến môi trường: `CHECKPOINT_DIR` (server), `API_BASE_URL` (lúc build Flutter), `PYTHONUTF8=1`. Không secret nào trong repo.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe scripts\check_scaffold.py
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp="$env:TEMP\pt-tests" tests
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp="$env:TEMP\pt-demo" demo\server
```

```powershell
Set-Location demo\flutter_app; flutter test; flutter analyze
```

APK trỏ cloud (chạy trong `demo/flutter_app`, thay `<URL>`):

```powershell
$env:JAVA_HOME = "$env:USERPROFILE\.jdks\ms-21.0.9"; $d = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes('API_BASE_URL=<URL>')); Set-Location android; .\gradlew.bat assembleRelease --no-daemon "-Pdart-defines=$d"
```

Server local: `.\.venv\Scripts\python.exe -m uvicorn demo.server.app:app --host 0.0.0.0 --port 8000`. Modal: các lệnh ở `demo/server/README.md`; dừng hẳn bằng `.\.venv\Scripts\modal.exe app stop hirara`.

**Kết quả kiểm tra cuối [XM 22/12]:** ruff sạch (có cảnh báo "Access is denied" với vài thư mục `artifacts/logs/`) · `check_scaffold` đạt · `tests/` 239 passed · `demo/server` 12 passed · `flutter test` 14 passed · `flutter analyze` sạch · CI main sau #185 xanh. Lượt chốt báo cáo cùng ngày chạy lại cho cùng kết quả.
