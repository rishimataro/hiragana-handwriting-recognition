# Product Backlog

Trạng thái ban đầu ngày 2026-12-12: chỉ khởi tạo repository. `Review` nghĩa là có deliverable chờ kiểm tra/bàn giao; `Todo` nghĩa là chưa triển khai. Placeholder không được tính Done. Owner shared module là vai trò chờ nhóm gán người; TV01–TV04 là phân công model đã xác định. P0: chặn giai đoạn sau, P1: cần cho yêu cầu học phần, P2: mở rộng sau nền tảng.

Cập nhật sau khởi tạo: phân công thực thi theo bộ 62 GitHub issue và ENV addendum đã được người dùng duyệt. DATA-01 (#1), owner rishimataro, đã có reader/acquisition PNG và kiểm chứng 16.800 ảnh; chờ review/provenance, chưa tự đánh dấu Done. Bảng Epic dưới là backlog khởi tạo lịch sử, không thay thế issue pack. Xem [báo cáo DATA-01](DATA01_IMPLEMENTATION_REPORT.md); task kế tiếp của owner là DATA-02 (#2), mapping/làm sạch.

## EP01 — Project Initialization

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP01-01 | Scaffold và tài liệu | Integration Lead | Tạo cấu trúc, config, skeleton, notebook và quy trình | Không | Repository scaffold, README, AGENTS, HANDOFF | Cấu trúc theo spec; không fake pipeline/output; báo kiểm tra thực tế và giới hạn | P0 | Review |
| EP01-02 | Chốt môi trường và ownership | Cả nhóm | Xác nhận Python/torch/torchvision local/Colab, shared owners và Git flow | EP01-01 | Environment record và phân công cập nhật | Kiểm tra cặp phiên bản trên môi trường thật; không cài toàn cục; owner chung được nhóm xác nhận | P0 | Todo |

## EP02 — Dataset & Data Pipeline

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP02-01 | Xác minh và thu thập ETL | Data Lead | Chọn subset, điều kiện dùng, record format, writer IDs và 46 lớp | EP01-02 | Provenance, checksum, dataset decision | Có nguồn hợp lệ; xác minh lớp và writer; không phân phối dữ liệu trái điều kiện | P0 | Todo |
| EP02-02 | Parser và EDA | Data Lead | Parse fixture trước, phát hiện ảnh lỗi/trùng/polarity/orientation | EP02-01 | Parser tests, EDA notebook và cleaning report | Test record đúng/hỏng; thống kê trước/sau lọc; không sửa raw | P0 | Todo |
| EP02-03 | Mapping và split chung | Data Lead | Chốt schema, version và writer-level split đề xuất 70/15/15 | EP02-02 | Mapping, manifests, hashes và split tests | Mapping đúng 46 lớp; không writer/record/duplicate leakage; tái lập seed42 | P0 | Todo |
| EP02-04 | Dataset và DataLoader | Data Lead | Triển khai preprocess, train augmentation, dataset và loader | EP02-03 | Data API, integration tests, preprocessing notebook | BCHW RGB 64×64 mặc định; long labels 0–45; val/test xác định; kiểm tra path/image lỗi | P0 | Todo |

## EP03 — Shared Training Engine

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP03-01 | Config và runtime utilities | Training Lead | Resolve/validate config, seed, device, logger | EP01-02 | Config loader và unit tests | Không mutate config chung; không xung đột key; CPU fallback rõ; lỗi input có ngữ cảnh | P0 | Todo |
| EP03-02 | Trainer và checkpoint | Training Lead | Optimizer/scheduler, loop, early stopping, best/last và resume | EP02-04, EP03-01 | Shared engine, checkpoint schema và tests | Smoke train fixture; save/load/resume nhất quán; chọn best bằng validation; không pretrained | P0 | Todo |

## EP04 — ResNet-18

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP04-01 | Nghiên cứu và kiến trúc | TV01 | Residual blocks, stem, builder và contract test | EP01-02, EP03-01 | Model, tests, research ResNet-18 | `build_model(46)` xuất logits B×46 với input contract; scratch; thay đổi bản gốc có lý do | P1 | Todo |
| EP04-02 | Thực nghiệm và báo cáo | TV01 | Train baseline và epoch/LR/augmentation qua shared engine | EP04-01, EP03-02 | Configs, checkpoint path, metrics và notebook | Run tái lập theo protocol; curves thật; không tuning test; bàn giao đủ metadata | P1 | Todo |

## EP05 — VGG-16

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP05-01 | Nghiên cứu và kiến trúc | TV02 | Convolution stack/classifier, lựa chọn BN rõ ràng | EP01-02, EP03-01 | VGG-16 model, tests, research | Builder đúng contract, scratch; kiểm tra kích thước 64×64 và tài liệu thay đổi | P1 | Todo |
| EP05-02 | Thực nghiệm và báo cáo | TV02 | Baseline, epoch/LR/augmentation và tài nguyên GPU | EP05-01, EP03-02 | Configs, checkpoint path, metrics và notebook | Tuân protocol; ghi OOM/batch changes; bàn giao đủ metadata; không fake output | P1 | Todo |

## EP06 — DenseNet-121

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP06-01 | Nghiên cứu và kiến trúc | TV03 | Dense blocks/transitions và builder | EP01-02, EP03-01 | Model, tests, research DenseNet-121 | Đúng contract/scratch; kiểm tra concatenate/shape; không import model khác | P1 | Todo |
| EP06-02 | Thực nghiệm và báo cáo | TV03 | Baseline và khảo sát epoch/LR/augmentation | EP06-01, EP03-02 | Configs, checkpoint path, metrics và notebook | Run cùng split/protocol; metadata đầy đủ; báo số đo thật và giới hạn | P1 | Todo |

## EP07 — MobileNetV3-Small

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP07-01 | Nghiên cứu và kiến trúc | TV04 | Inverted residual/SE/activation và Small variant | EP01-02, EP03-01 | Model, blocks/layers, tests, research | Builder đúng contract/scratch; variant small rõ; kích thước tensor được test | P1 | Todo |
| EP07-02 | Thực nghiệm và báo cáo | TV04 | Baseline, epoch/LR/augmentation, latency khi có engine | EP07-01, EP03-02 | Configs, checkpoint path, metrics và notebook | Cùng split/protocol; latency có điều kiện đo; không dùng test tuning | P1 | Todo |

## EP08 — Evaluation & Comparison

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP08-01 | Evaluation engine | Evaluation Lead | Accuracy/macro/per-class, confusion matrix, error analysis | EP02-04, EP03-02 | Evaluator, metrics schema và fixture tests | So khớp kết quả fixture đã biết; class order cố định; zero-division policy rõ | P1 | Todo |
| EP08-02 | So sánh công bằng | Evaluation Lead và model owners | Tổng hợp tối thiểu hai model, mục tiêu cả bốn | EP08-01; ít nhất 2 task trong EP04-02/05-02/06-02/07-02 | Comparison notebook, bảng và figures | Cùng dataset/split; phân biệt val selection và final test; ghi budget/device/config | P1 | Todo |

## EP09 — Inference & Deployment

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP09-01 | Save/load và dự đoán | Integration Lead | Tải checkpoint tin cậy, preprocess ảnh mới và ánh xạ nhãn | EP03-02, EP08-01; một model đã train | Predictor, CLI, inference notebook và tests | Kết quả save/load nhất quán; preprocessing/mapping đúng; lỗi ảnh/checkpoint rõ | P1 | Todo |
| EP09-02 | Bàn giao demo local/Colab | Integration Lead | Ghi cách tái lập demo và checkpoint path | EP09-01 | Demo README và ví dụ hợp lệ | Không credentials/weights trong Git; không web/backend trong phạm vi này | P2 | Todo |

## EP10 — Testing & Integration

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP10-01 | Kiểm thử và CI | Integration Lead và cả nhóm | Mở rộng unit/integration/E2E theo chức năng thực | Các task implementation tương ứng | Test suite, CI, coverage report | Test hữu ích; coverage logic triển khai ≥80% được đo; không assert giả hoặc tính skip là pass nghiệp vụ | P1 | Todo |
| EP10-02 | Tái lập tích hợp | Integration Lead | Kiểm chứng local/Colab bằng fixture và run được cho phép | EP08-02, EP09-01, EP10-01 | Integration report và runbook | Chuỗi data→train→reload→evaluate→predict chạy thực; giới hạn/dependencies được ghi | P1 | Todo |

## EP11 — Final Report

| Task ID | Tên nhiệm vụ | Phụ trách | Mô tả | Dependency | Deliverable | Acceptance Criteria | Priority | Status |
|---|---|---|---|---|---|---|---|---|
| EP11-01 | Tổng hợp báo cáo học phần | Report Lead và cả nhóm | Thuật toán, EDA, thực nghiệm, so sánh, limitations và đóng góp | EP08-02, EP09-02, EP10-02 | Final notebook và tài liệu trình bày | Tối thiểu hai model train scratch; citations đúng; figures thật; đầy đủ epoch/LR/augmentation, checkpoint và inference | P1 | Todo |
