# DATA-01 — Nhập nguồn PNG ETL7 đã có

Task: [DATA-01 #1](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/1), owner `@rishimataro`.

## Nguồn thực tế và giới hạn

Người dùng cung cấp dataset trong `data/raw/` và [thư mục Google Drive của nhóm](https://drive.google.com/drive/folders/1ZBxG4LImxsg-wUIt6VsGNOjrUZbhJciG). Drive chứa `Archive.zip`, ID `1XZWR-a34y95PcSG2WWJFVEsh4uoUTKCx`, kích thước metadata 24.045.984 byte; ID này trùng module setup hiện tại. Chưa tải lại hoặc kiểm chứng checksum ZIP; lần nhập này dùng các PNG local.

Kiểm kê local: 16.800 PNG, 48 thư mục mã nguồn, 350 ảnh/mã; ảnh 64×63, grayscale `L`. Người dùng xác nhận tên thư mục là mã nhãn Hiragana. Giữ nguyên chuỗi mã `0xa6`, `0xb1`…`0xdf` trong `source_label`, không diễn giải chúng thành Unicode hoặc class index ở bước này.

[Danh mục AIST](https://etlcdb.db.aist.go.jp/?lang=en) mô tả ETL7 có 46 Hiragana cùng hai dấu. Nguồn được cung cấp **đã chuyển thành PNG**, không có file binary ETL hoặc log chuyển đổi. Vì vậy implementation đọc/verify PNG, không tuyên bố đã parse header M-type hay khôi phục writer ID từ số thứ tự tên ảnh. `source_record_id` là đường dẫn tương đối của PNG nguồn, không phải offset record binary.

Source version `team-etl7-png-20261212` là tên snapshot nguồn do phiên làm việc đặt, không phải release AIST hoặc dataset train đã đóng băng. Thông tin converter, nguồn tải AIST ban đầu, điều kiện sử dụng lưu kèm và writer IDs còn cần nhóm bổ sung. Không đưa ảnh/raw/derived output lên GitHub. Không tự suy diễn writer từ tên `008800.png`.

## Chạy local

Từ repository root, dùng venv của dự án; CLI chỉ cần Pillow và thư viện chuẩn, không cần Torch, GPU, dataset download hoặc Google credentials:

```powershell
python -m scripts.prepare_dataset --source data/raw --output data/processed/etl7_png_snapshot_v1 --source-url "https://drive.google.com/drive/folders/1ZBxG4LImxsg-wUIt6VsGNOjrUZbhJciG" --source-version team-etl7-png-20261212 --usage-note "Team-supplied decoded PNG. Original converter, writer metadata and upstream usage documentation pending."
```

Trên Colab, sau khi clone/import môi trường nhóm, truyền `--source` tới thư mục chứa trực tiếp các folder mã trên Drive/runtime, và `--output` tới thư mục snapshot **mới nằm ngoài source**. CLI không mount Drive, không pull Git, không cài package và không download tự động. Nó không thay thế module setup của ENV-01.

Output đã tồn tại sẽ bị từ chối kể cả thư mục rỗng. Để chạy lại, chọn output mới, ví dụ `etl7_png_snapshot_verify`; không xóa hoặc ghi đè bản cũ. Cùng nguồn sẽ cho cùng IDs, manifest bytes và source fingerprint.

## Output và schema

```text
data/processed/etl7_png_snapshot_v1/
├── images/<source_label>/<sample_id>.png
├── manifest.csv
├── provenance.json
├── summary.json
├── errors.jsonl
└── preview.png
```

CSV gồm:

| Cột | Ý nghĩa |
|---|---|
| `sample_id` | SHA256 của UTF-8 `source_record_id + NUL + source_sha256` |
| `image_path` | Đường dẫn tương đối từ thư mục output tới PNG đã xuất |
| `source_label` | Mã nhãn giữ nguyên tên folder nguồn |
| `source_record_id` | Đường dẫn PNG tương đối trong raw |
| `writer_id` | Rỗng vì nguồn chưa cung cấp metadata này |
| `width`, `height`, `mode` | Kích thước/mode nguồn: 64, 63, L |
| `sha256` | Checksum file PNG xuất ra |
| `source_sha256` | Checksum bytes PNG nguồn |

Ảnh output có **đúng pixels nguồn**, không resize, normalize, đổi polarity hoặc augmentation. PNG có thể được encode lại nên checksum file output và nguồn được lưu riêng. `preview.png` mới có resize để xem mẫu; không dùng preview làm dữ liệu train.

Source fingerprint là SHA256 của UTF-8 JSON compact `[[source_record_id, source_sha256], ...]`, thứ tự đường dẫn POSIX tăng dần, `ensure_ascii=False`, separators `(',', ':')`. Nó bao phủ các record decode thành công; chỉ `fingerprint_complete=true` khi không có lỗi. Fingerprint không chứng minh bản local giống ZIP trên Drive khi chưa có checksum ZIP/conversion log.

Manifest này là **acquisition manifest**, chưa có `label` 0–45, chưa thay thế train/validation/test manifests trong config. DATA-02 sẽ tạo mapping đã được xác minh, DATA-05 sẽ split; không tự split trong notebook mô hình.

## Kiểm tra lỗi và tính bất biến

- PNG phải ở đúng hai cấp `<0xHH>/<file>.png`; verify format, CRC, kích thước và mode trước khi đọc pixel.
- Giới hạn một PNG 16 MiB; không giải nén ZIP hoặc tự mở định dạng khác dù đổi đuôi `.png`.
- Từ chối source symlink/path escape, output trùng/lồng source, output đã tồn tại.
- `errors.jsonl` ghi relative path và lỗi cụ thể; `seen = decoded + errors`. Không âm thầm bỏ record hỏng.
- CLI exit 0 nếu mọi PNG hợp lệ; 1 nếu có record lỗi và snapshot chưa đầy đủ; 2 nếu tham số/path không hợp lệ.
- Raw chỉ được đọc; không đổi nội dung hoặc quyền file gốc. Đối chiếu checksum trước/sau khi nghiệm thu.

## Kiểm thử và việc tiếp theo

```powershell
python -m pytest -ra --cov=src.data --cov-report=term-missing --cov-fail-under=80
python -m ruff check .
python -m ruff format --check src/data/etl_parser.py src/data/acquisition.py scripts/prepare_dataset.py tests/test_etl_parser.py tests/test_prepare_dataset.py
```

Unit/integration/E2E sử dụng ảnh tự sinh nhỏ, không phụ thuộc dataset hoặc network. Coverage nêu trên chỉ áp dụng logic data đã triển khai; các module data khác chỉ có docstring, không phải tính năng đã kiểm thử. Sáu suite model/training/inference chưa triển khai vẫn skip rõ ràng.

Tiếp theo (đã triển khai ở DATA-02): `--mode clean` trong `scripts/prepare_dataset` dùng bảng mã `JIS X 0201` đã xác minh để lọc 46 Hiragana cơ bản (`16.800 → 16.100`, loại `0xde` và `0xdf`), kiểm tra trùng theo decoded pixels, cách ly xung đột nhãn và xuất `data/manifests/label_mapping.json`:

```powershell
python -m scripts.prepare_dataset --mode clean --source data/raw --output data/processed/etl7_hiragana46_clean_v1 --mapping-output data/manifests/label_mapping.json --dataset-version etl7-hiragana46-clean-v1 --source-version team-etl7-png-20261212
```

Xem chi tiết tại [báo cáo DATA-02](DATA02_IMPLEMENTATION_REPORT.md). Trước DATA-05, vẫn cần writer metadata đáng tin cậy hoặc quyết định nhóm về phương pháp split thay thế và ghi giới hạn; không mặc định số thứ tự file là writer ID. Không đóng DATA-01 với tuyên bố đã kiểm chứng nguồn binary khi chưa có bằng chứng gốc.
