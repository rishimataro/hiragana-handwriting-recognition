# Đặc tả dữ liệu

## Nguồn và trạng thái

Nguồn dự kiến: [ETL Character Database — AIST](https://etlcdb.db.aist.go.jp/the-etl-character-database/). Chưa chọn subset, chưa xác nhận format/điều kiện sử dụng, chưa tải hoặc parse dữ liệu. Danh mục nguồn mô tả ETL7 gồm 46 Hiragana cùng các dấu, còn ETL8 có 75 Hiragana; vẫn cần xác minh danh sách ký tự, bản ghi và writer IDs trước khi chọn. Không mặc định toàn bộ một subset tương ứng đúng 46 lớp mục tiêu. `pending-etl-subset` trong config chỉ là nhãn chờ xác nhận.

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

Thứ tự 46 lớp phải được nhóm xác nhận từ dữ liệu nguồn; không tự suy đoán thứ tự Unicode hoặc tạo mapping giả.

## Tổ chức dữ liệu và manifest dự kiến

`data/raw/`: file gốc bất biến. `data/processed/`: ảnh đã parse/làm sạch. `data/manifests/`: manifests và `label_mapping.json` sau khi được xác minh. Các path được cấu hình; không hard-code ổ đĩa Windows hay Drive vào module. Chưa có các file dữ liệu này trong scaffold.

Đề xuất CSV mỗi split với `sample_id,image_path,label,writer_id,source_record_id`; đường dẫn tương đối tới processed root, không có `..` hoặc path thoát root. Mapping JSON cần `dataset_version` và danh sách có thứ tự `index,character,source_code`; xác nhận schema trước khi triển khai. Metadata version phải ghi hashes của mapping/manifests và quy tắc lọc. Không công bố writer identity hoặc metadata bị hạn chế phân phối; nếu nguồn không cho chia sẻ, lưu metadata ngoài Git.

## Làm sạch và EDA

Kiểm tra record size, decode ký tự, polarity/background, orientation, ảnh rỗng/hỏng, ảnh trùng, phân bố lớp và writer. Lập thống kê số mẫu trước/sau mỗi quy tắc lọc và ghi lý do loại; không sửa raw. Minh họa phân bố và ảnh chỉ khi được phép. Dataset release phải chứng minh đủ 46 lớp và mapping một-một.

## Split và chống leakage

**Đề xuất ban đầu:** train/validation/test `70/15/15`, group theo writer với seed 42. Tỷ lệ thực tế có thể lệch vì group; cần báo phân bố từng lớp và xác nhận trước đóng băng. Nếu không xác định writer đáng tin cậy, dừng chọn phương pháp split để nhóm quyết định thay vì âm thầm random sample.

Split trước augmentation; không có writer/source record/ảnh trùng xuyên split. Chỉ fit statistics hoặc phép biến đổi học từ train. Không tuning/early stopping bằng test. Mọi notebook dùng chính manifests/mapping đã đóng băng, không tự chia dữ liệu. Kiểm tra tính đầy đủ lớp ở từng split và hashes trước mỗi run.

## Preprocessing và augmentation

Đề xuất: chuẩn hóa hướng/polarity sau EDA, resize 64×64, grayscale → ba kênh, chuyển float `[0,1]`, normalize mean/std `[0.5,0.5,0.5]`. Mean/std này là giả thuyết khởi đầu, không phải thống kê ETL đã đo; nếu dùng thống kê phải tính trên train và áp dụng giống nhau cho validation/test/inference.

Train augmentation có thể gồm rotation/translation nhỏ, cần xem ảnh để tránh đổi nghĩa ký tự. Không horizontal/vertical flip. Validation/test/inference chỉ dùng preprocessing xác định, không augmentation ngẫu nhiên. Ghi mọi thay đổi vào config/experiment protocol và tái chạy mô hình chịu ảnh hưởng.

## Acceptance Criteria Data Pipeline

Parser có fixture hợp lệ theo format nguồn, lỗi có ngữ cảnh cho record hỏng; dữ liệu ra đúng dtype/shape/range; mapping đủ 46 lớp; manifests tái lập và không leakage; kiểm tra input path và image lỗi; loaders không tải toàn bộ dữ liệu ngầm. Có unit/integration test, EDA notebook, provenance và hướng dẫn tái tạo release. Chỉ sau đó EP02 mới hoàn thành.
