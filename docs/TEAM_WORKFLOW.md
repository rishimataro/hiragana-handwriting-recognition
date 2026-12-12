# Quy trình làm việc của nhóm

Quy trình task và bàn giao ML dùng chung cho bốn thành viên. Branch/commit/PR theo [GIT_WORKFLOW.md](GIT_WORKFLOW.md); quy tắc đóng góp tại [CONTRIBUTING.md](../CONTRIBUTING.md).

## Phân công đã được duyệt

Phân công dưới đây lấy từ 62 issue gốc và ba ENV issue bổ sung, gồm điều chỉnh ENV-01 của người dùng. Reviewer là đề xuất phối hợp, không thay assignee hoặc chuyển trách nhiệm task.

| Thành viên | GitHub | Mô hình | Shared modules và task liên quan | Reviewer chính đề xuất |
|---|---|---|---|---|
| TV01 | [@nguyenthuylinh05](https://github.com/nguyenthuylinh05) | ResNet-18 | Integration, model registry, inference/demo; ENV-02, báo cáo deployment | TV02 cho model; TV04 cho inference/Colab |
| TV02 | [@Mintori09](https://github.com/Mintori09) | VGG-16 | Shared training, config/seed/loss/optimizer, checkpoint, resume; báo cáo training | TV03 cho model; TV01 cho training |
| TV03 | [@TruyenThanhhhh](https://github.com/TruyenThanhhhh) | DenseNet-121 | Evaluation/metrics/comparison; ENV-01; báo cáo so sánh | TV04 cho model; TV02 cho evaluation/environment |
| TV04 | [@rishimataro](https://github.com/rishimataro) | MobileNetV3-Small | Dataset/parser/acquisition/preprocessing/split/loader; báo cáo dữ liệu | TV01 cho model; TV03 cho data |

Mỗi người sở hữu thư mục model, model config, notebook và research tương ứng. `ALL` giữ đủ bốn assignee: ENV-03 và các FINAL-05..08. Các task ALL cần bảng bằng chứng theo thành viên hoặc một người điều phối do nhóm thống nhất; không tự bỏ bớt assignee.

Admin repository hiện là `rishimataro`; quyền admin không thay thế review. Shared config ảnh hưởng data/train/eval phải được các bên liên quan review. `.github/CODEOWNERS` gợi ý owner theo file, không cấp quyền mới hoặc quyết định task Done.

## Nguồn sự thật

- GitHub Issue: Task ID, owner đã xác nhận, priority, ngày, deliverable, Acceptance Criteria và dependency. Bộ JSON/CSV là snapshot nội dung đã duyệt; không sửa hàng loạt body hoặc lịch khi đổi quy trình.
- [Project #1](https://github.com/users/rishimataro/projects/1): trạng thái làm việc và field ngày hiện tại. Trạng thái đã kiểm tra là **Ready → In progress → In review → Done**; từ `Todo` trong body import chỉ là metadata ban đầu.
- Git/PR: mã nguồn, review và commit đã tích hợp. Drive/local artifacts: bằng chứng dữ liệu/thực nghiệm, gắn commit và hashes.
- Thay đổi phân công, deadline, priority hoặc contract phải có xác nhận của nhóm/người giao; không tự điều chỉnh để làm bảng trông đúng tiến độ.

## Một vòng đời task

| Trạng thái | Khi nào dùng | Bằng chứng / hành động |
|---|---|---|
| Ready | Task đã được duyệt, có owner và hiểu phạm vi | Đọc dependency, AC, docs; ghi rõ phần nào còn chờ |
| In progress | Bắt đầu code/nghiên cứu/thực nghiệm hoặc chuẩn bị được phép song song | Branch task, kế hoạch ngắn, test ở bước RED; ghi blocker nếu có |
| In review | PR/bộ kết quả đã sẵn sàng để người khác kiểm tra | PR, lệnh + kết quả test, artifacts, AC chưa đạt nếu có |
| Done | Đã merge đúng đích và được nghiệm thu đầy đủ | CI/test phù hợp đạt, smoke tích hợp, bằng chứng AC, reviewer xác nhận |

Không dùng việc “có file”, “có skeleton”, “đã merge PR một phần” hoặc “test bị skip” làm tiêu chí Done. Task training chỉ Done khi có run/checkpoint/metrics thật; task môi trường chỉ Done khi có log kiểm tra runtime thật.

Trình tự thực hiện:

1. Chọn task theo owner và priority đã duyệt; P1/P2 không làm chậm P0. Đọc title/body/AC, xác định dependency và output cho người nhận tiếp theo.
2. Tạo branch từ develop theo Gitflow, chuyển In progress. Nếu develop chưa tồn tại, theo phần chuyển đổi trong Gitflow, không giả định branch đã có.
3. Viết test trước logic mới; thống nhất API khi shared module có nhiều consumer. Thử bằng fixture nhỏ trước dataset/run lớn.
4. Mở Draft PR khi cần phối hợp; không yêu cầu người khác tích hợp mã chưa có contract rõ ràng.
5. Chạy kiểm tra, tự đọc diff và chuẩn bị handoff; chuyển In review khi đủ bằng chứng, request reviewer khác author.
6. Sửa nhận xét, merge PR vào develop và chạy smoke trên commit tích hợp. Reviewer/owner xác nhận AC rồi cập nhật Done, đóng issue thủ công nếu hoàn thành.
7. Nếu chỉ một phần task được merge, giữ In progress/In review theo tình trạng thật; ghi phần còn lại, không tự tạo issue ngoài backlog để chia nhỏ khi chưa được giao.

PR vào develop dùng `Refs #N`. Không dựa vào auto-close mặc định của GitHub; task phát hành/báo cáo cuối cần thêm nghiệm thu trên main. Tất cả cập nhật issue/Project do người được giao thực hiện, không yêu cầu agent tự đăng bình luận hoặc đổi trạng thái ngoài scope.

## Nhịp phối hợp mỗi ngày

Đầu buổi, mỗi người xem Project/dependency, fetch develop và thông báo task sẽ làm. Cuối buổi, ghi ngắn trong nơi nhóm thống nhất: đã xong + bằng chứng, việc tiếp theo, blocker/người cần hỗ trợ. Không cần họp dài hoặc thêm công cụ tracking ngoài GitHub/Drive.

Nếu bị chặn, ghi ngay Task ID, dependency/blocker, lỗi có bước tái hiện và bên cần hỗ trợ. Giữ trạng thái làm việc đúng thực tế; không tạo cột Blocked mới hoặc đổi deadline tùy ý. Có thể chuẩn bị unit test/research/config trước khi dependency hoàn thành, nhưng chưa nghiệm thu task phụ thuộc hoặc chạy full training bằng dữ liệu tạm không được ghi nhận.

Trước giờ kết thúc ngày, reviewer kiểm tra PR đang chờ, ưu tiên các shared modules chặn người khác. Các mốc data/pipeline cần owner thông báo snapshot/commit dùng được; không để cả nhóm tự đoán version mới nhất.

## Hợp đồng và bàn giao giữa các vai trò

| Bên bàn giao | Bên nhận | Deliverable tối thiểu | Kiểm tra khi nhận |
|---|---|---|---|
| TV04 — Data | TV02 và bốn model owners | Dataset version, mapping, manifest hashes, preprocess/loader API, EDA/lỗi và giới hạn writer metadata | Đúng classes/shape/dtype; cùng split, không leakage |
| TV02 — Training | Bốn model owners | API train/validate, config/optimizer/loss, checkpoint schema, best/last/resume, fixture smoke | Builder cắm vào được; save/reload/resume có test |
| Model owner | TV03 và TV01 | Builder, config, run ID/commit, checkpoint tin cậy, history/metrics, model notebook | Scratch, logits đúng contract, mapping/config đi kèm |
| TV03 — Evaluation | Model owners và báo cáo | Evaluator/metrics schema, class order, confusion matrix, benchmark protocol, bảng so sánh | Cùng split/device/budget được ghi; không chọn model bằng test |
| TV01 — Integration | Cả nhóm | Registry/inference/demo, lệnh tái lập và artifact references | Load đúng config/mapping; ảnh mới qua cùng preprocessing |
| TV03/TV01 — ENV-01/02 | Cả nhóm trong ENV-03 | Dependencies/preflight và GitHub–Colab/storage workflow | Từng thành viên xác nhận CPU/GPU/storage bằng log thật |

Handoff tối thiểu ghi: Task ID, PR/commit, API/schema/version, lệnh chạy, artifacts/hash, lỗi/giới hạn và người nhận. Người nhận chạy fixture/smoke rồi mới tích hợp; file được gửi chưa có nghĩa là đã tương thích.

Hiện raw có 48 mã nguồn nhưng contract model là 46 lớp. DATA-02 phải chốt mapping/chọn lớp trước khi đóng băng dữ liệu; không tự đổi số lớp từng model. Writer metadata chưa có thì báo rõ trước split, không suy từ tên PNG. Chi tiết tại [DATASET_SPECIFICATION.md](DATASET_SPECIFICATION.md).

## Quy trình Colab của mỗi thành viên

1. Mỗi runtime clone source riêng từ GitHub. Lập trình trên branch task của mình; khi chạy thực nghiệm chính thức, khóa commit SHA đã thống nhất.
2. Dùng dependencies/preflight của ENV-01, đường dẫn/storage theo ENV-02; không cho rằng runtime của notebook khác đã cài thư viện giúp mình.
3. Không chạy setup có `git pull origin main` trên feature checkout có thay đổi. Module setup hiện tại có hành vi này; xem [COLAB_GUIDE.md](COLAB_GUIDE.md) để chọn branch/commit an toàn, không tự sửa bootstrap của owner khác.
4. Dataset/mapping/split phải cùng version. Không tự chia lại dataset trong model notebook hoặc lưu split riêng chỉ trên runtime cá nhân.
5. Với notebook chỉnh từ Colab, lưu đúng feature branch, kiểm tra diff/outputs và mở PR vào develop. Không chọn Save to GitHub → main theo mặc định.
6. Trước khi runtime reset: đẩy code đã review phạm vi vào feature branch theo quyền được giao; lưu artifact vào Drive và kiểm tra đọc lại. Không coi file trong `/content` là lưu trữ bền vững.

Trong cùng runtime, không đổi branch hoặc pull code khi run đang chạy. Nếu cần phát triển và train song song, dùng checkout riêng và ghi commit của từng checkout. Hướng dẫn setup còn hạn chế phải được báo như hạn chế, không đánh dấu đã hỗ trợ mọi workflow.

## Quản lý thực nghiệm và artifacts

Run ID theo [CONTRIBUTING.md](../CONTRIBUTING.md): `<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>`, ghi timezone. Nếu hai run cùng phút hoặc chạy lại, thêm suffix `-r02`, `-r03`; không ghi đè run cũ.

Tách thư mục theo run trong storage đã thống nhất, ví dụ `artifacts/checkpoints/<run_id>/best.pt`, `artifacts/metrics/<run_id>/metrics.json`, `artifacts/logs/<run_id>/`. Đây là quy ước tổ chức, không tuyên bố engine đã tự tạo đường dẫn này. Script/module hiện chưa hỗ trợ phải được owner triển khai theo task tương ứng.

Mỗi run bàn giao: resolved config, source commit + dirty state nếu có, environment/device, dataset/mapping/split hashes, seed, lịch sử, best/last checkpoint, tiêu chí chọn và metrics/figures. Link Drive phải cấp quyền đúng cho nhóm; không chia sẻ token, thay đổi quyền rộng hơn cần thiết hoặc commit weights/dataset vào Git.

Chỉ fit statistics trên train, augmentation train-only, chọn checkpoint/tuning bằng validation. Khóa lựa chọn trước final test; tất cả model dùng chung split/protocol. Run lỗi/OOM vẫn được ghi nhận. Theo [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## Kiểm thử, review và Definition of Done

- Unit cho logic, integration giữa shared modules, E2E fixture cho luồng có thật. Coverage ít nhất 80% trên logic đã triển khai; không diễn giải placeholder/skip thành tính năng đạt.
- CI hiện kiểm tra Python/config/notebook/links, Ruff và CPU tests/coverage data. CI xanh chưa chứng minh GPU, full training, chất lượng nhãn hoặc thời gian Colab.
- PR thay model phải có test shape/gradient phù hợp; training/checkpoint có smoke/resume; data có dtype/path/leakage; inference có save/load/predict. Tài liệu thuần túy kiểm tra đường dẫn và tính nhất quán, không viết test giả cho prose.
- Reviewer khác author kiểm tra scope, contract, correctness, test evidence, data/secrets/artifacts và khả năng tái lập. Nếu owner là author, chọn reviewer dự phòng; không tự approve PR mình.
- Khi sửa shared API hoặc module người khác: phối hợp owner, cập nhật consumer/test/docs trong cùng thay đổi hoặc ghi migration rõ. Không mở rộng scope để “tiện sửa luôn”.

Done cần đầy đủ: deliverable thực, AC có bằng chứng, review được chấp thuận, kiểm tra phù hợp đạt, merge đúng đích, smoke tích hợp, tài liệu/handoff cập nhật, không còn blocker bắt buộc. Với deliverable chỉ tài liệu/thực nghiệm, phải có link tài liệu/log/results mà reviewer truy cập được; không buộc tạo code giả để đóng task.

## Thứ tự tích hợp

ENV-01/02 → ENV-03 và nguồn data → mapping/làm sạch → preprocessing/split/loader → trainer/checkpoint/registry → tích hợp từng model → thí nghiệm → evaluation/comparison → inference/demo → final report/release. Có thể nghiên cứu/viết kiến trúc và test song song; dependency được giữ nguyên như issue đã duyệt. Mục tiêu tối thiểu hai model train from scratch, kế hoạch nhóm là cả bốn.
