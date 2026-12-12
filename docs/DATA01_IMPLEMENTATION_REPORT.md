# Báo cáo DATA-01 — Nguồn PNG ETL7 của nhóm

Ngày: 12/12/2026, Asia/Saigon. Task [DATA-01 #1](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/1), owner `@rishimataro`.

## Main và phạm vi thực hiện

Đã `git pull --ff-only origin main` từ `0260b3e` tới `28a8d7eb43ad697c204706a26789042c4246a234`. Commit mới nhất của `TruyenThanhhhh`, 12:34:57 +07:00 ngày 12/12/2026, message `Created using Colab`, sửa bootstrap ResNet-18. Commit `859f5cc` trước đó đưa setup dùng chung vào `notebooks/environment_setup.py`.

Người dùng xác nhận ENV-01 đã được TruyenThanhhhh thiết lập, yêu cầu làm task đầu tiên của rishimataro. Đã tạo branch `feature/data-pipeline` từ main mới. Các tài liệu đã staged trước phiên được giữ nguyên; không commit/push, không sửa module setup hoặc notebook/model của thành viên khác.

## Quyết định theo nguồn thực tế

- Dataset đã có tại `data/raw/`, không tải lại Drive. Đã kiểm tra metadata thư mục Drive người dùng cung cấp; có ZIP trùng ID module setup.
- Nguồn thực tế là PNG đã chuyển đổi, không có binary ETL. `etl_parser.py` triển khai reader PNG và báo rõ phạm vi này, không giả lập binary parser.
- Người dùng xác nhận tên folder là mã nhãn Hiragana: giữ nguyên trong `source_label`, không chuyển thành Unicode hoặc train label tùy ý.
- Giữ toàn bộ 48 mã và pixels 64×63 grayscale; không lọc/normalize/split/augmentation. Việc chọn 46 lớp theo contract hiện tại thuộc DATA-02.
- Writer ID, offset/header binary và converter chưa được cung cấp; không suy diễn từ tên PNG. Checksum snapshot không thay thế checksum ZIP hoặc chứng minh nguồn AIST/conversion khi chưa có metadata tương ứng.

## File đã triển khai/cập nhật

| File | Trách nhiệm |
|---|---|
| `src/data/etl_parser.py` | Reader bounded PNG, verify CRC/format/mode/shape, metadata immutable, stable IDs |
| `src/data/acquisition.py` | Export ảnh giữ pixels, manifest, checksum, provenance, error accounting, preview |
| `scripts/prepare_dataset.py` | CLI local, exit 0/1/2, không side effects network/setup |
| `tests/test_etl_parser.py` | Unit boundaries bằng ảnh tự sinh |
| `tests/test_prepare_dataset.py` | Integration và CLI E2E; source invariance/reproducibility/overwrite/path validation |
| `.github/workflows/ci.yml` | Bổ sung Pillow/pytest-cov, kiểm tra coverage data ≥80%; không cài Torch |
| `docs/DATA_ACQUISITION.md` | Hướng dẫn chạy, schema, provenance và giới hạn |
| `README.md`, `data/README.md` | Trạng thái và cách dùng DATA-01 thực tế |
| `docs/ARCHITECTURE.md`, `docs/DATASET_SPECIFICATION.md` | Hợp đồng acquisition riêng với training manifests |
| `docs/PROJECT_SPECIFICATION.md`, `docs/BACKLOG.md`, `HANDOFF.md` | Phạm vi và kết quả bàn giao mới, không sửa phân công GitHub |
| `docs/superpowers/plans/2026-12-12-data01-local-png.md` | Kế hoạch và các quyết định giới hạn phạm vi |

## Kiểm thử và review

Đã quan sát RED trước implementation: reader chưa tồn tại và CLI chưa có acquisition API. Sau GREEN, thêm hai regression test RED cho PNG CRC hỏng và source path có `..` vượt overlap guard; sửa và chạy lại toàn suite.

- 30 test thực pass; 6 test nghiệp vụ skeleton cũ skip có lý do.
- Branch+statement coverage của `etl_parser`, `acquisition` và CLI: **95,36%**, có đo CLI subprocess bằng Coverage subprocess patch. Report: `artifacts/metrics/data01_coverage.json` (ignored).
- Lệnh tương đương CI, coverage package `src.data`: **95,38%**. Các module placeholder không có logic thực thi không được diễn giải là tính năng đã hoàn thành.
- Ruff toàn repository đạt; format năm file Python thuộc task đạt.
- Python compileall, YAML/TOML/notebook JSON và local Markdown links qua `scripts/check_scaffold.py` đạt.
- Review độc lập không thấy lỗi nghiêm trọng về reader/export; phát hiện thiếu Pillow trong CI đã sửa. CI trên GitHub chưa chạy cho thay đổi chưa push.

Môi trường kiểm chứng local: venv riêng, Python 3.13.5 có sẵn qua uv, Pillow 13.0.0, pytest 9.2.0, pytest-cov 7.1.0, Coverage 7.18.0, Ruff 0.17.7. Đây là phiên bản đã dùng để kiểm tra phần đọc ảnh; không phải lock Torch/CUDA hoặc thay đổi môi trường Colab đã được nhóm thiết lập. Không cài package toàn cục.

## Kết quả dữ liệu thật

Output: `data/processed/etl7_png_snapshot_v1/` (ignored).

| Kiểm tra | Kết quả thực tế |
|---|---|
| Seen / decoded / lỗi | 16.800 / 16.800 / 0 |
| Mã nhãn nguồn | 48, mỗi mã 350 ảnh |
| Kích thước và mode | 64×63, L; giữ nguyên pixels |
| IDs | 16.800 unique |
| Manifest | 16.800 dòng, đường dẫn tương đối, source/output hashes |
| Raw trước/sau | 16.800 checksum đều không đổi |
| Export checksum | Đối chiếu đủ 16.800 file theo manifest |
| Mẫu pixel | Một mẫu mỗi mã, đủ 48 mã, source/output bằng nhau |
| Preview | Đã xem contact sheet đủ 48 mã; chỉ kiểm tra trực quan chiều ảnh/chất lượng, không thay thế mapping nguồn được xác minh |
| Writer | Rỗng toàn bộ; không fabricate |

Source snapshot SHA256:

```text
f1b57a26294fe919a0fe9724ff7437899bec74b97891bf680ae7eeae98031888
```

Manifest SHA256:

```text
584fd317376feaf6bbe5c8363042b26a2363b670df24a1f0611865ba480086b2
```

Artifacts gồm `images/`, `manifest.csv`, `summary.json`, `provenance.json`, `errors.jsonl` rỗng, `preview.png`, `verification.json`. Không commit dataset, output, preview hoặc manifest lớn. Verification script và baseline hashes nằm trong `artifacts/` ignored.

## Tiếp theo

Phần nhập/verify nguồn PNG đã chạy thực tế. Giữ DATA-01 mở để nhóm review bằng chứng và bổ sung provenance/chuyển đổi/điều kiện sử dụng còn thiếu; không tự đóng issue hoặc đổi trạng thái Project. Không tuyên bố đã có binary parser hoặc writer provenance.

Task tiếp theo của rishimataro: [DATA-02 #2 — Clean Dataset and Generate Label Mapping](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/2): xác minh mã→ký tự, chốt tập 46 lớp, kiểm tra ảnh lỗi/trùng và thống kê loại. Các record hỏng ở mức encoding không có trong lần nhập này; điều đó chưa chứng minh ảnh sạch về nội dung/nhãn hoặc không trùng.

Trước DATA-05, cần có writer metadata đáng tin cậy hoặc quyết định nhóm về phương pháp split thay thế và giới hạn. Không dùng test set để tuning, không tự gán writer theo thứ tự file.
