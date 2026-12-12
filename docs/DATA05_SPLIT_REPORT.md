# Báo cáo DATA-05 — Shared Train / Validation / Test Split

Ngày: 12/12/2026, Asia/Saigon (UTC+7). Task [DATA-05 #5](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/5), owner `@rishimataro`.

## 1. Cấu hình và phương pháp đã chốt

- **Nhánh phát triển:** `feature/data-05-split` (tách từ `develop` tại `08b3159`).
- **Phương pháp:** `stratified` (`seed = 42`, tỷ lệ `70 / 15 / 15`), đã chốt trong `configs/dataset.yaml` (`split.status: confirmed`, `split.method: stratified`).
- **Nguồn đầu vào:** `data/processed/etl7_hiragana46_clean_v1/clean_manifest.csv` (`16.100` mẫu sạch, `46 × 350`) và `data/manifests/label_mapping.json`.
- **Chiến lược phân bổ lớp:**
  - Nhóm theo `pixel_sha256` trước khi phân phối để bảo đảm không có hai ảnh trùng pixel nằm ở hai tập khác nhau.
  - Sắp xếp tất cả nhóm theo `sample_id` trước khi xáo trộn bằng `random.Random(42)` để kết quả bất biến với thứ tự dòng đầu vào.
  - Chia đều `350` mẫu/lớp thành **`245` train** và **`52` hoặc `53` validation / test** (luân phiên chia phần dư chẵn/lẻ giữa 46 lớp để tổng toàn cục đạt chính xác `70.00% / 15.00% / 15.00%`).

## 2. Kết quả thực tế trên `16.100` mẫu sạch

Lệnh tái lập:

```powershell
python -m scripts.prepare_dataset --mode split --source data/processed/etl7_hiragana46_clean_v1 --mapping-output data/manifests/label_mapping.json --output data/manifests --split-method stratified --seed 42 --train-ratio 0.7 --validation-ratio 0.15 --test-ratio 0.15
```

| Chỉ số | Giá trị thực tế |
|---|---|
| `total_rows` | **`16.100`** |
| `train.csv` | **`11.270`** (`0.700000` — `245` mẫu × `46` lớp) |
| `validation.csv` | **`2.415`** (`0.150000` — `52` hoặc `53` mẫu × `46` lớp) |
| `test.csv` | **`2.415`** (`0.150000` — `52` hoặc `53` mẫu × `46` lớp) |
| Độ phủ lớp | **`46 / 46`** lớp ở cả 3 tập (`all_46_classes_in_every_split = true`) |
| `sample_id_overlap` | **`0`** |
| `source_record_id_overlap` | **`0`** |
| `pixel_sha256_overlap` | **`0`** |

Checksums (`data/manifests/`):

```text
split_digest_sha256    = e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2
train_csv_sha256       = 073f406780123bff2b2b2f7f24c3f10fcef0f6b961e377f6a15abeb7f3bea588
validation_csv_sha256  = 0c4f243792a3259a672a0a84147e16c68ae929cf499b55aa8bef99ce015e9c63
test_csv_sha256        = 5256de72ac48701ff2507694ec9943117e007fc145e31945e9ac61f7d3253d9f
```

## 3. Kiểm thử

- **TDD RED → GREEN:** Viết `tests/test_split.py` trước khi viết code (`3 failed` ở RED), sau đó triển khai `src/data/split.py` và `--mode split` trong `scripts/prepare_dataset.py`.
- `tests/test_split.py` + `tests/test_prepare_dataset.py`: **`19 passed`**, coverage riêng `src/data/split.py` = **`89.12%`**.
- Toàn bộ 4 model notebook và engine chia sẻ phải sử dụng chung 3 manifest `data/manifests/{train,validation,test}.csv` này; tuyệt đối giữ nguyên `test.csv` cho bước đánh giá cuối cùng.
