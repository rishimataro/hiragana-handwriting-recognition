# Đặc tả dữ liệu

## Nguồn và trạng thái

Nguồn tham chiếu: [ETL Character Database — AIST](https://etlcdb.db.aist.go.jp/the-etl-character-database/). Người dùng đã cung cấp bộ PNG ETL7 trong `data/raw/` và Google Drive: 16.800 ảnh, 48 mã thư mục, 350 ảnh/mã, 64×63 grayscale. Tên thư mục là mã nhãn nguồn theo xác nhận người dùng. Converter, binary ETL gốc, writer metadata và tài liệu điều kiện sử dụng của bản nguồn chưa được cung cấp. Không mặc định 48 mã nguồn tương ứng 48 Hiragana cơ bản hoặc tự đổi contract model 46 lớp. `pending-etl-subset` trong config vẫn chỉ nhãn chờ dataset train được xác minh và đóng băng.

DATA-01 hiện hỗ trợ nhập và verify **nguồn đã decode thành PNG** qua `src/data/etl_parser.py`, không tự tải hoặc giải mã binary M-type. Xem [DATA_ACQUISITION.md](DATA_ACQUISITION.md) cho CLI, acquisition manifest, checksum và provenance. Toàn bộ nguồn được giữ nguyên; mapping/chọn lớp thuộc DATA-02.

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

`data/raw/`: PNG nguồn do nhóm cung cấp, bất biến. `data/processed/`: acquisition snapshot giữ nguyên pixel rồi mới có các phiên bản làm sạch sau. `data/manifests/`: manifests và `label_mapping.json` cho training sau khi được xác minh; các file training này chưa có. Các path được cấu hình hoặc truyền CLI, không hard-code ổ đĩa Windows hay Drive vào module.

Acquisition manifest tách riêng trong output DATA-01: `sample_id,image_path,source_label,source_record_id,writer_id,width,height,mode,sha256,source_sha256`. `writer_id` rỗng, `source_record_id` là relative PNG path; không diễn giải là binary offset. Nó chưa có training `label` và không thay thế schema dự kiến dưới đây.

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
