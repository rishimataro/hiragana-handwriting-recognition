# Đặc tả dữ liệu

## Nguồn và trạng thái

Nguồn tham chiếu: [ETL Character Database — AIST](https://etlcdb.db.aist.go.jp/the-etl-character-database/). Người dùng đã cung cấp bộ PNG ETL7 trong `data/raw/` và Google Drive: 16.800 ảnh, 48 mã thư mục, 350 ảnh/mã, 64×63 grayscale. Tên thư mục là mã nhãn nguồn theo xác nhận người dùng. Converter, binary ETL gốc, writer metadata và tài liệu điều kiện sử dụng của bản nguồn chưa được cung cấp. Không mặc định 48 mã nguồn tương ứng 48 Hiragana cơ bản hoặc tự đổi contract model 46 lớp. Nhãn phiên bản phát hành Shared Dataset V1 đã được đóng băng trong `configs/dataset.yaml` thành `etl7-hiragana46-clean-v1` (kèm checksums tại `data/manifests/dataset_v1_release.json`, [báo cáo DATA-08](DATA08_SHARED_DATASET_V1_REPORT.md)).

DATA-01 hỗ trợ nhập và verify **nguồn đã decode thành PNG** qua `src/data/etl_parser.py` và `src/data/acquisition.py`, không tự tải hoặc giải mã binary M-type. DATA-02 (`src/data/label_mapping.py`, `src/data/cleaning.py`) đã xác minh bảng mã `JIS X 0201` (8-bit kana trong header M-type 2052-byte của ETL-7), lọc 46 Hiragana cơ bản (`0xb1..0xdc`, `0xa6`, `0xdd`), loại hai dấu phụ ngoài phạm vi (`0xde` = `゛` dakuten, `0xdf` = `゜` handakuten), kiểm tra trùng theo decoded pixels và xuất `data/manifests/label_mapping.json`. Xem [DATA_ACQUISITION.md](DATA_ACQUISITION.md) và [báo cáo DATA-02](DATA02_IMPLEMENTATION_REPORT.md).

Trước khi thu thập: ghi nguồn, thời điểm truy cập, điều kiện sử dụng, subset/revision, checksum file, record layout/encoding và cách ánh xạ mã ký tự. Không phân phối raw/processed hoặc ảnh minh họa nếu chưa được phép.

## Data Contract

| Thuộc tính | Giá trị |
|---|---|
| Lớp | 46 Hiragana cơ bản, nhãn `0–45` |
| Ảnh đầu vào model | 64×64 mặc định, cấu hình được |
| Kênh | 3; grayscale nhân thành ba kênh |
| Tensor | `(B,C,H,W)`, ảnh float sau preprocessing |
| Label | `torch.long` |
| Seed | 42 |
| Version/mapping/split | Dùng chung và đóng băng cho mọi model |

Thứ tự 46 lớp đã chốt ở DATA-02 theo thứ tự **Gojūon (`class_order = "gojuon"`)**: `0: あ (0xb1)` … `43: わ (0xdc)`, `44: を (0xa6)`, `45: ん (0xdd)` — trùng khớp thứ tự record gốc trong ETL-7 (`000000..009199`) và thứ tự mã Unicode của 46 Hiragana cơ bản (`U+3042..U+3093`). Tuyệt đối không dùng `chr(int(code, 16))` (Latin-1) và không sắp xếp thô theo chuỗi hex làm đưa `0xa6` (`を`) lên nhãn `0`.

## Tổ chức dữ liệu và manifest

`data/raw/`: PNG nguồn do nhóm cung cấp, bất biến. `data/processed/`: acquisition snapshot DATA-01 (`etl7_png_snapshot_v1`, 16.800 ảnh / 48 mã) và clean snapshot DATA-02 (`etl7_hiragana46_clean_v1`, 16.100 ảnh / 46 lớp, giữ nguyên pixels 64×63 grayscale `L`). `data/manifests/`: đã có `label_mapping.json` chuẩn hóa duy nhất (thay cho tên gợi ý `class_names.json` trong backlog cũ); các file split `train.csv`, `validation.csv`, `test.csv` đã cố định ở DATA-05/08. Các path được cấu hình hoặc truyền CLI, không hard-code ổ đĩa Windows hay Drive vào module.

Acquisition manifest tách riêng trong output DATA-01: `sample_id,image_path,source_label,source_record_id,writer_id,width,height,mode,sha256,source_sha256`. `writer_id` rỗng, `source_record_id` là relative PNG path; không diễn giải là binary offset.

Clean manifest trong output DATA-02 (`clean_manifest.csv`): `sample_id,image_path,label,character,source_label,source_record_id,writer_id,width,height,mode,sha256,source_sha256,pixel_sha256`, kèm `cleaning_report.json`, `isolated_conflicts.csv`, `rejected_records.jsonl` và `spotcheck_confusable.png`. CSV mỗi split ở DATA-05 có schema `sample_id,image_path,label,writer_id,source_record_id`; đường dẫn tương đối tới processed root, không có `..` hoặc path thoát root. Không công bố writer identity hoặc metadata bị hạn chế phân phối; nếu nguồn không cho chia sẻ, lưu metadata ngoài Git.

## Làm sạch và EDA

Kiểm tra record size, decode ký tự, polarity/background, orientation, ảnh rỗng/hỏng, ảnh trùng, phân bố lớp và writer. Lập thống kê số mẫu trước/sau mỗi quy tắc lọc và ghi lý do loại; không sửa raw. Minh họa phân bố và ảnh chỉ khi được phép. Dataset release phải chứng minh đủ 46 lớp và mapping một-một.

## Split và chống leakage

**Phương án đã chốt ở DATA-05:** `stratified` `70/15/15` với `seed=42` (`11.270` train / `2.415` validation / `2.415` test trên `16.100` mẫu sạch; đủ `46` lớp ở cả 3 tập). Kết quả được cố định trong `data/manifests/{train.csv,validation.csv,test.csv,split_report.json}` (xem [báo cáo DATA-05](DATA05_SPLIT_REPORT.md)).

Split thực hiện trước augmentation; không có `sample_id`, `source_record_id` hoặc `pixel_sha256` trùng xuyên split. Chỉ fit statistics hoặc phép biến đổi học từ `train`. Không tuning/early stopping bằng `test`. Mọi notebook dùng chính manifests/mapping đã cố định, không tự chia dữ liệu. Kiểm tra tính đầy đủ lớp ở từng split và hashes trước mỗi run.

## Preprocessing và augmentation

Đã chốt trong config: bright_foreground, crop bbox Otsu có margin, resize 64×64, grayscale → ba kênh, chuyển float `[0,1]`, normalize mean/std `[0.5,0.5,0.5]`. Mean/std này là hằng số đã chọn, không phải thống kê ETL đã đo; nếu dùng thống kê phải tính trên train và áp dụng giống nhau cho validation/test/inference.

Train augmentation có thể gồm rotation/translation nhỏ, cần xem ảnh để tránh đổi nghĩa ký tự. Không horizontal/vertical flip. Validation/test/inference chỉ dùng preprocessing xác định, không augmentation ngẫu nhiên. Ghi mọi thay đổi vào config/experiment protocol và tái chạy mô hình chịu ảnh hưởng.

## Acceptance Criteria Data Pipeline

Parser có fixture hợp lệ theo format nguồn, lỗi có ngữ cảnh cho record hỏng; dữ liệu ra đúng dtype/shape/range; mapping đủ 46 lớp; manifests tái lập và không leakage; kiểm tra input path và image lỗi; loaders không tải toàn bộ dữ liệu ngầm. Có unit/integration test, EDA notebook, provenance và hướng dẫn tái tạo release. Chỉ sau đó EP02 mới hoàn thành.
