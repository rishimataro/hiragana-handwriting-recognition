# DATA-02 Dataset Cleaning & Verified Label Mapping Plan

**Goal:** Xác minh codebook 48 mã nguồn ETL7, lọc đúng 46 Hiragana cơ bản (`0–45`), kiểm tra chất lượng ảnh / trùng decoded pixels / xung đột nhãn và xuất `data/manifests/label_mapping.json` cùng clean manifest có kiểm toán cho [DATA-02 #2](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/2) (owner `@rishimataro`).

**Architecture:** Tách bảng mã và kiểm tra song ánh trong `src/data/label_mapping.py`; pipeline làm sạch bất biến theo decoded pixels trong `src/data/cleaning.py`; tích hợp CLI có kiểm soát qua `scripts/prepare_dataset.py` mà không phá vỡ giao diện DATA-01. Không sửa `data/raw/`, không ghi đè `data/processed/etl7_png_snapshot_v1/`, không suy diễn `writer_id`, không đổi model contract 46 lớp.

**Tech Stack:** Python >=3.11, Pillow, CSV/JSON/SHA256 thư viện chuẩn, pytest, pytest-cov và Ruff.

**Spec & References:** [DATASET_SPECIFICATION.md](../../DATASET_SPECIFICATION.md), [DATA_ACQUISITION.md](../../DATA_ACQUISITION.md), [GIT_WORKFLOW.md](../../GIT_WORKFLOW.md), [configs/base.yaml](../../../configs/base.yaml), [configs/dataset.yaml](../../../configs/dataset.yaml), GitHub Issue #1 và #2.

## 1. Cổng điều kiện (Gate Check) — Đã mở khóa & hoàn tất triển khai local

1. **Base branch `develop` đã thiết lập:** PR [#66](https://github.com/rishimataro/hiragana-handwriting-recognition/pull/66) (`feature/data-pipeline` → `main`) đã **MERGED** thành commit `a4b3afe58bbe37e20005429427f46a86832e2396`. Theo xác nhận của người dùng, đã tạo `develop` từ `origin/main` (`a4b3afe`), push `origin/develop` và tạo nhánh `feature/data-02-label-mapping` từ `develop`.
2. **Hợp đồng schema/thứ tự lớp đã chốt:**
   - Đường dẫn duy nhất: `data/manifests/label_mapping.json` theo [configs/dataset.yaml](../../../configs/dataset.yaml) thay cho tên gợi ý `class_names.json` trong body Issue #2.
   - Thứ tự nhãn `0–45`: **Gojūon (`gojuon`)** `あ (0) .. わ (43), を (44), ん (45)`.

## 2. Bằng chứng xác minh Codebook 48 mã thư mục (JIS X 0201)

Tuyệt đối không dùng `chr(int(code, 16))` (vì `0xa6` trong Latin-1/Unicode là `¦`, `0xb1` là `±`). Codebook 48 mã thư mục trong `data/raw/` đã được xác minh khớp từ **ba nguồn độc lập**:

1. **Đặc tả kỹ thuật AIST ETL-7 (M-Type Record, 2052 bytes):** Byte số 4 của M-Type record lưu mã ký tự 1-byte theo chuẩn **`JIS X 0201` (8-bit half-width kana)**; vùng ảnh 2016 bytes lưu `64×63` pixel ở định dạng 4-bit grayscale (`16` mức xám). Kiểm tra thực tế toàn bộ `16.800` PNG trong `data/raw/` cho đúng 16 giá trị mức xám `{0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240}` (`×16` lossless từ 4-bit).
2. **Cấu trúc dãy chỉ số record gốc ETL7L + ETL7S trong tên tệp nguồn:**
   - `000000.png`..`009599.png` (`9.600` ảnh = `48 × 200`, tương ứng ETL7L) và `009600.png`..`016799.png` (`7.200` ảnh = `48 × 150`, tương ứng ETL7S) xếp đúng thứ tự Gojūon của ETL-7: `0xb1` (`あ`: `000000..000199`, `009600..009749`) → … → `0xdc` (`わ`: `008600..008799`, `016050..016199`) → `0xa6` (`を`: `008800..008999`, `016200..016349`) → `0xdd` (`ん`: `009000..009199`, `016350..016499`) → `0xde` (`゛`: `009200..009399`, `016500..016649`) → `0xdf` (`゜`: `009400..009599`, `016650..016799`).
   - Lưu ý chống suy diễn sai: các chỉ số `000000..016799` là số thứ tự record tuần tự khi trích xuất, **không phải `writer_id`** (thiếu trường 6-byte Employee/Writer Code và Sheet Number từ binary header gốc), nên `writer_id` bắt buộc giữ `None` / rỗng.
3. **Kiểm tra trực quan đa mẫu (`48 × 5 = 240` mẫu đầu–giữa–cuối + các mẫu cực trị):** Toàn bộ 48 thư mục khớp 100% chữ viết tay thực tế, kể cả các nhóm dễ nhầm (`あ/お`, `い/り`, `う/つ`, `き/さ`, `く/へ`, `け/は/ほ`, `し/つ`, `ぬ/め`, `ね/れ/わ`, `ち/ら`, `る/ろ`, `を`).

### Bảng ánh xạ chuẩn 46 Hiragana cơ bản (`class_order = "gojuon"`)

| Index | Ký tự | Unicode | Romaji | `source_code` | JIS X 0201 | Index | Ký tự | Unicode | Romaji | `source_code` | JIS X 0201 |
|---:|---|---|---|---|---|---:|---|---|---|---|---|
| 0 | あ | `U+3042` | `a` | `0xb1` | `0xB1` (`ｱ`) | 23 | ね | `U+306D` | `ne` | `0xc8` | `0xC8` (`ﾈ`) |
| 1 | い | `U+3044` | `i` | `0xb2` | `0xB2` (`ｲ`) | 24 | の | `U+306E` | `no` | `0xc9` | `0xC9` (`ﾉ`) |
| 2 | う | `U+3046` | `u` | `0xb3` | `0xB3` (`ｳ`) | 25 | は | `U+306F` | `ha` | `0xca` | `0xCA` (`ﾊ`) |
| 3 | え | `U+3048` | `e` | `0xb4` | `0xB4` (`ｴ`) | 26 | ひ | `U+3072` | `hi` | `0xcb` | `0xCB` (`ﾋ`) |
| 4 | お | `U+304A` | `o` | `0xb5` | `0xB5` (`ｵ`) | 27 | ふ | `U+3075` | `fu` | `0xcc` | `0xCC` (`ﾌ`) |
| 5 | か | `U+304B` | `ka` | `0xb6` | `0xB6` (`ｶ`) | 28 | へ | `U+3078` | `he` | `0xcd` | `0xCD` (`ﾍ`) |
| 6 | き | `U+304D` | `ki` | `0xb7` | `0xB7` (`ｷ`) | 29 | ほ | `U+307B` | `ho` | `0xce` | `0xCE` (`ﾎ`) |
| 7 | く | `U+304F` | `ku` | `0xb8` | `0xB8` (`ｸ`) | 30 | ま | `U+307E` | `ma` | `0xcf` | `0xCF` (`ﾏ`) |
| 8 | け | `U+3051` | `ke` | `0xb9` | `0xB9` (`ｹ`) | 31 | み | `U+307F` | `mi` | `0xd0` | `0xD0` (`ﾐ`) |
| 9 | こ | `U+3053` | `ko` | `0xba` | `0xBA` (`ｺ`) | 32 | む | `U+3080` | `mu` | `0xd1` | `0xD1` (`ﾑ`) |
| 10 | さ | `U+3055` | `sa` | `0xbb` | `0xBB` (`ｻ`) | 33 | め | `U+3081` | `me` | `0xd2` | `0xD2` (`ﾒ`) |
| 11 | し | `U+3057` | `shi` | `0xbc` | `0xBC` (`ｼ`) | 34 | も | `U+3082` | `mo` | `0xd3` | `0xD3` (`ﾓ`) |
| 12 | す | `U+3059` | `su` | `0xbd` | `0xBD` (`ｽ`) | 35 | や | `U+3084` | `ya` | `0xd4` | `0xD4` (`ﾔ`) |
| 13 | せ | `U+305B` | `se` | `0xbe` | `0xBE` (`ｾ`) | 36 | ゆ | `U+3086` | `yu` | `0xd5` | `0xD5` (`ﾕ`) |
| 14 | そ | `U+305D` | `so` | `0xbf` | `0xBF` (`ｿ`) | 37 | よ | `U+3088` | `yo` | `0xd6` | `0xD6` (`ﾖ`) |
| 15 | た | `U+305F` | `ta` | `0xc0` | `0xC0` (`ﾀ`) | 38 | ら | `U+3089` | `ra` | `0xd7` | `0xD7` (`ﾗ`) |
| 16 | ち | `U+3061` | `chi` | `0xc1` | `0xC1` (`ﾁ`) | 39 | り | `U+308A` | `ri` | `0xd8` | `0xD8` (`ﾘ`) |
| 17 | つ | `U+3064` | `tsu` | `0xc2` | `0xC2` (`ﾂ`) | 40 | る | `U+308B` | `ru` | `0xd9` | `0xD9` (`ﾙ`) |
| 18 | て | `U+3066` | `te` | `0xc3` | `0xC3` (`ﾃ`) | 41 | れ | `U+308C` | `re` | `0xda` | `0xDA` (`ﾚ`) |
| 19 | と | `U+3068` | `to` | `0xc4` | `0xC4` (`ﾄ`) | 42 | ろ | `U+308D` | `ro` | `0xdb` | `0xDB` (`ﾛ`) |
| 20 | な | `U+306A` | `na` | `0xc5` | `0xC5` (`ﾅ`) | 43 | わ | `U+308F` | `wa` | `0xdc` | `0xDC` (`ﾜ`) |
| 21 | に | `U+306B` | `ni` | `0xc6` | `0xC6` (`ﾆ`) | **44** | **を** | **`U+3092`** | **`wo`** | **`0xa6`** | **`0xA6` (`ｦ`)** |
| 22 | ぬ | `U+306C` | `nu` | `0xc7` | `0xC7` (`ﾇ`) | 45 | ん | `U+3093` | `n` | `0xdd` | `0xDD` (`ﾝ`) |

### Hai mã nguồn ngoài phạm vi 46 Hiragana cơ bản (loại có kiểm toán)

| `source_code` | JIS X 0201 | Ký tự | Unicode | Số ảnh raw | Lý do loại |
|---|---|---|---|---:|---|
| `0xde` | `0xDE` (`ﾞ`) | ゛ | `U+309B` | 350 | `out_of_scope_diacritic_dakuten` |
| `0xdf` | `0xDF` (`ﾟ`) | ゜ | `U+309C` | 350 | `out_of_scope_diacritic_handakuten` |

## 3. Kết quả kiểm tra chỉ đọc trên dữ liệu thật (`16.800` ảnh)

Đã đối chiếu toàn bộ `data/raw/` và `data/processed/etl7_png_snapshot_v1/` mà không ghi hay sửa bất kỳ file dữ liệu nào:

- **Tính toàn vẹn DATA-01:** `16.800` raw PNG và `16.800` exported PNG khớp 100% SHA256 trong `manifest.csv` (`0` sai khác); `manifest_sha256` (`584fd317...`) và `source_snapshot_sha256` (`f1b57a26...`) không đổi.
- **Trùng byte PNG (`source_sha256`):** `16.800` hash duy nhất (`0` nhóm trùng).
- **Trùng nội dung ảnh theo decoded pixels (`SHA256` trên `64×63` bytes grayscale `L`):** `16.800` hash duy nhất (`0` mẫu trùng cùng lớp, **`0` xung đột nhãn xuyên lớp**).
- **Ảnh hỏng / rỗng / tương phản thấp:** `0` ảnh hỏng, `0` ảnh hằng (`min == max`), `0` ảnh tương phản thấp (`max - min < 64`). Toàn bộ `16.800` ảnh có `max - min >= 160` (nhỏ nhất là `0xd2/014698.png` = `160`, chữ `め` rõ nét); trong 46 lớp cơ bản, số pixel nét sáng trên ngưỡng giữa `(min+max)/2` nằm trong khoảng `42` (`0xb2/000283.png`, chữ `い`) đến `1.540` (`0xc2/012298.png`, chữ `つ`), nền tối góc ảnh trung bình `55.04/255` và nét bút sáng `208–240`.
- **Thống kê làm sạch thực tế (Cleaning Counts):**
  - `seen`: `16.800` (48 mã × 350)
  - `excluded_out_of_scope`: `700` (`0xde`: 350, `0xdf`: 350)
  - `corrupt_or_invalid`: `0`
  - `blank_or_constant`: `0`
  - `same_class_pixel_duplicates_dropped`: `0`
  - `cross_class_pixel_conflicts_quarantined`: `0`
  - `retained_clean`: **`16.100`** (`46` lớp × `350` ảnh/lớp cân bằng tuyệt đối), `writer_id` rỗng toàn bộ.

## 4. Schema thống nhất cho Mapping và Clean Outputs

### 4.1. Nguồn mapping duy nhất: `data/manifests/label_mapping.json`

Thống nhất theo `configs/dataset.yaml` (`dataset.label_mapping: data/manifests/label_mapping.json`) và [DATASET_SPECIFICATION.md](../../DATASET_SPECIFICATION.md). Không sinh thêm `class_names.json` riêng để tránh lệch hai nguồn.

```json
{
  "schema_version": 1,
  "dataset_version": "etl7-hiragana46-clean-v1",
  "source_version": "team-etl7-png-20261212",
  "encoding_standard": "JIS_X_0201_8BIT_KANA",
  "class_order": "gojuon",
  "num_classes": 46,
  "classes": [
    {
      "index": 0,
      "character": "あ",
      "unicode": "U+3042",
      "romaji": "a",
      "source_code": "0xb1",
      "jis_x0201_hex": "0xB1"
    }
  ],
  "excluded_source_codes": [
    {
      "source_code": "0xde",
      "jis_x0201_hex": "0xDE",
      "character": "゛",
      "unicode": "U+309B",
      "reason": "out_of_scope_diacritic_dakuten"
    },
    {
      "source_code": "0xdf",
      "jis_x0201_hex": "0xDF",
      "character": "゜",
      "unicode": "U+309C",
      "reason": "out_of_scope_diacritic_handakuten"
    }
  ]
}
```

### 4.2. Clean snapshot & báo cáo kiểm toán (ngoài Git, ví dụ `data/processed/etl7_hiragana46_clean_v1/`)

- `images/<source_label>/<sample_id>.png`: ảnh sạch 46 lớp, giữ nguyên pixels `64×63` grayscale `L` (việc resize `64×64`, lặp 3 kênh RGB và normalize thuộc `DATA-04`).
- `clean_manifest.csv`: `sample_id,image_path,label,character,source_label,source_record_id,writer_id,width,height,mode,sha256,source_sha256,pixel_sha256`.
  - `pixel_sha256`: SHA256 của `f"{width}x{height}:{mode}\0".encode("ascii") + pixels` để phát hiện trùng nội dung độc lập với mức nén PNG.
  - `writer_id`: rỗng (`""`), sẵn cột cho `DATA-05`.
- `cleaning_report.json`: số mẫu trước/sau từng quy tắc lọc, phân bố 46 lớp, `source_snapshot_sha256`, `label_mapping_sha256`, `clean_manifest_sha256` và danh sách nhóm dễ nhầm đã spot-check.
- `isolated_conflicts.csv`: liệt kê mọi nhóm `pixel_sha256` xuất hiện ở từ 2 `source_label` trở lên (cách ly toàn bộ các bản ghi xung đột để người review kiểm tra, tuyệt đối không gán bừa theo file đầu tiên).
- `rejected_records.jsonl`: log chi tiết từng mẫu bị loại (`out_of_scope`, `corrupt`, `blank_or_constant`, `same_class_pixel_duplicate`, `cross_class_pixel_conflict`).
- `spotcheck_confusable.png`: ảnh lưới đối chiếu trực quan các nhóm ký tự dễ nhầm kèm `(label, character, source_code)`.

## 5. Kế hoạch TDD: Viết Test RED trước khi viết Code

Chỉ bắt đầu trên branch `feature/data-02-label-mapping` tách từ `origin/develop` (đã chứa `a4b3afe`):

### Task 1: Bộ test RED cho Label Mapping (`tests/test_label_mapping.py`)

- [x] `test_etl7_jis_x0201_codebook_bijection_and_gojuon_order`: kiểm tra đúng 46 lớp, index liên tục `0..45`, song ánh `index ↔ character ↔ source_code`; khẳng định `0xb1 -> 0 (あ)`, `0xdc -> 43 (わ)`, `0xa6 -> 44 (を)`, `0xdd -> 45 (ん)`; `0xde` và `0xdf` nằm trong tập loại trừ; khẳng định `chr(int(code, 16))` không khớp ký tự Hiragana.
- [x] `test_label_mapping_json_determinism_roundtrip_and_overwrite_guard`: ghi và đọc lại `label_mapping.json`, kiểm tra byte-identical, SHA256 ổn định và bảo vệ chống ghi đè ngoài ý muốn.
- [x] `test_validate_mapping_payload_rejects_invalid_contracts`: từ chối mapping thiếu lớp (`!= 46`), index nhảy cóc/ngoài `0..45`, trùng `character` hoặc trùng `source_code`, kana có dấu/nhỏ/katakana, hoặc có mã `0xde`/`0xdf` trong tập train.
- [x] Chạy RED: `pytest tests/test_label_mapping.py -q` → đã xác nhận FAIL (`ImportError`) trước khi viết code.
- [x] Triển khai tối thiểu `src/data/label_mapping.py` để đạt GREEN.

### Task 2: Bộ test RED cho Cleaning, Pixel Dedup & Conflict Quarantine (`tests/test_cleaning.py`)

Tất cả fixture là ảnh PNG `64×63` mode `L` tự sinh trong `tmp_path`, không chạm dataset thật:

- [x] `test_cleaning_filters_diacritics_preserves_raw_and_null_writer`: fixture 46 lớp + `0xde`, `0xdf`; kiểm tra loại đúng `0xde`/`0xdf` vào `excluded_out_of_scope`, giữ nguyên byte `raw`, giữ `writer_id == ""`.
- [x] `test_same_class_pixel_duplicate_detected_across_different_png_compressions`: hai file trong `0xb1/` có cùng ma trận pixel nhưng lưu ở `compress_level=0` và `compress_level=9` (khác `source_sha256`, trùng `pixel_sha256`); kiểm tra giữ đúng 1 bản ghi theo thứ tự đường dẫn POSIX xác định và ghi `same_class_pixel_duplicates_dropped == 1`.
- [x] `test_cross_class_pixel_conflict_quarantines_all_conflicting_samples`: cùng decoded pixels nhưng nằm ở `0xb1/000001.png` và `0xb5/000800.png`; kiểm tra **cả hai** đều không lọt vào `clean_manifest.csv`, được ghi đầy đủ vào `isolated_conflicts.csv` và `cross_class_pixel_conflicts_quarantined == 2`.
- [x] `test_blank_low_contrast_unknown_and_corrupt_accounting`: ảnh hằng toàn `240`, ảnh tương phản thấp, mã lạ `0xaa`, dấu phụ `0xde` và PNG hỏng bị phân loại đúng lý do; phương trình bảo toàn `seen == retained + sum(rejected)` luôn đúng.
- [x] `test_reproducibility_path_guards_and_cli_clean_mode` & `test_boundary_guards_and_multi_sample_spotcheck`: kiểm tra CLI `--mode clean` E2E, determinism giữa các lần chạy, sinh `spotcheck_confusable.png` 3 mẫu đầu–giữa–cuối và chặn path overlap/overwrite.
- [x] Chạy RED: `pytest tests/test_cleaning.py -q` → đã xác nhận FAIL trước khi viết code.
- [x] Triển khai `src/data/cleaning.py` + CLI `--mode clean`, đạt GREEN (`48 passed, 6 skipped`, coverage `src.data = 95.46%`).

### Task 3: Chạy trên dữ liệu thật, kiểm chứng và bàn giao PR vào `develop`

- [x] Chạy pipeline làm sạch từ `data/raw` sang thư mục mới `data/processed/etl7_hiragana46_clean_v1/` và xuất `data/manifests/label_mapping.json` (`label_mapping_sha256 = 9ea20b1e3ab46f81ebb225bdb1556fa69f8b83c329a60a877c13a2f1c3494986`, `clean_manifest_sha256 = 647eb4c7eb7612e63291f60be3b95ea4fcd7fc0ca5b14b14f0bad4e1cc0cfe2e`).
- [x] Đối chiếu kết quả thực tế với baseline đã đo (`16.800` → loại `700` dấu phụ → `16.100` sạch, `46 × 350`, `0` duplicate, `0` conflict, `0` thay đổi trên `data/raw` và `etl7_png_snapshot_v1`), kiểm tra trực quan `spotcheck_confusable.png`.
- [x] Cập nhật [DATA02_IMPLEMENTATION_REPORT.md](../../DATA02_IMPLEMENTATION_REPORT.md), `docs/DATASET_SPECIFICATION.md`, `docs/ARCHITECTURE.md`, `docs/DATA_ACQUISITION.md`, `data/README.md`, `README.md`, `HANDOFF.md`; chạy đủ `pytest --cov=src.data --cov-fail-under=80`, `ruff check .`, `ruff format --check`, `scripts/check_scaffold.py`, `git diff --check`.
- [x] Commit trên `feature/data-02-label-mapping`, push và mở PR vào `develop` với `Refs #2` và yêu cầu reviewer khác author (`@TruyenThanhhhh`).
