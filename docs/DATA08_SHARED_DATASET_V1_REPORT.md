# DATA-08 Shared Dataset V1 — Freeze, Verification & Team Handoff

**Task:** `DATA-08 (#8)` — Validate and Release Shared Dataset V1  
**Branch:** `feature/data-08-release-v1` (tách từ `develop` `88fe929`, chưa commit/push)  
**Frozen Dataset Version:** `etl7-hiragana46-clean-v1` (`release_tag = "dataset-v1"`)

## 1. Tài nguyên đóng băng & SHA-256 Checksums

- **Cấu hình chung:** `configs/base.yaml` + `configs/dataset.yaml` (`dataset.version: etl7-hiragana46-clean-v1`, `dataset.subset: etl7-hiragana46`, `dataset.directory: data/processed/etl7_hiragana46_clean_v1`, `dataset.release_metadata: data/manifests/dataset_v1_release.json`, `preprocessing.polarity: bright_foreground`, `normalization.mean/std: [0.5, 0.5, 0.5]`, `augmentation.scope: train_only`, `augmentation.enabled: false`).
- **Metadata phát hành:** `data/manifests/dataset_v1_release.json`.
- **SHA-256 của các manifest & mapping đã track trong Git:**

| Artifact | Đường dẫn | SHA-256 |
|---|---|---|
| Label mapping (46 lớp) | `data/manifests/label_mapping.json` | `9ea20b1e3ab46f81ebb225bdb1556fa69f8b83c329a60a877c13a2f1c3494986` |
| Train manifest (`11.270`) | `data/manifests/train.csv` | `073f406780123bff2b2b2f7f24c3f10fcef0f6b961e377f6a15abeb7f3bea588` |
| Validation manifest (`2.415`) | `data/manifests/validation.csv` | `0c4f243792a3259a672a0a84147e16c68ae929cf499b55aa8bef99ce015e9c63` |
| Test manifest (`2.415`) | `data/manifests/test.csv` | `5256de72ac48701ff2507694ec9943117e007fc145e31945e9ac61f7d3253d9f` |
| Split report | `data/manifests/split_report.json` | `fb0f3ada15c00267f2578d055b77a0e87f46ba9780530b2f05f4da22356cf207` |

- `split_digest_sha256` (từ `split_report.json`): `e70c85b4923bb99cbb02bc7f1eeeafb99dcab9879ee36f7b1eec91a5f03b4af2`
- **Tổng số mẫu:** `16.100` (`46` lớp × `350` ảnh/lớp; `train: 11.270`, `validation: 2.415`, `test: 2.415`), `0` trùng lặp `sample_id` và `source_record_id` xuyên split, `46/46` lớp có mặt ở cả 3 split. Raw/processed PNG nằm ngoài Git (`data/raw/` và `data/processed/` git-ignored).

## 2. Hợp đồng & Hướng dẫn truy cập cho TV01–TV04

- **Data contract:** ảnh `(B, 3, 64, 64)` float32, bố cục `BCHW`, chuẩn hóa mặc định `mean=std=(0.5, 0.5, 0.5)` trên ảnh `bright_foreground` từ `src/data/preprocessing.py`; nhãn `torch.long` `0..45` theo thứ tự Gojūon (`0: あ (0xb1)` … `44: を (0xa6)`, `45: ん (0xdd)`).
- **Lấy dữ liệu trên Colab / local:**
  1. Chạy `notebooks/environment_setup.py` (`ENV-01`) để tải/giải nén bộ PNG nguồn từ Drive nhóm vào local.
  2. Chạy bước clean nếu chưa có thư mục sạch `data/processed/etl7_hiragana46_clean_v1`:
     ```bash
     python -m scripts.prepare_dataset --mode clean --source data/raw --output data/processed/etl7_hiragana46_clean_v1 --mapping-output data/manifests/label_mapping.json --dataset-version etl7-hiragana46-clean-v1 --source-version team-etl7-png-20261212
     ```
  3. Tạo DataLoader dùng chung qua `build_dataloaders_from_configs()` (`src/data/dataloader.py`), **tuyệt đối không tự chia split lại** trong notebook mô hình.
- **Lệnh xác minh phát hành & 1 batch cho cả 3 split:**

```bash
python -m src.data.release_validation --verify-all-images
```

- **Kết quả chạy kiểm chứng thực tế (`16.100` PNG trên đĩa):**
  - `verified_image_count = 16100` (tất cả PNG trong `train/validation/test` đều tồn tại và decode sạch).
  - `cross_split_overlap = {"sample_id": 0, "source_record_id": 0}`, `all_classes_present_in_all_splits = true`.
  - Batch mẫu qua `DeterministicDataLoader` (`.venv` chưa cài `torch`): `train [32, 3, 64, 64]` (`shuffle=true`, `value=[-1.0, 0.882353]`, `has_nan=false`), `validation` & `test` `[32, 3, 64, 64]` (`shuffle=false`, `drop_last=false`, `has_nan=false`).

## 3. Trạng thái xác nhận truy cập TV01–TV04 (điều kiện đóng Issue #8)

- `TV04 (@rishimataro)`: đã xác minh local (`16.100/16.100` ảnh, `tests/test_dataset.py` và `python -m src.data.release_validation --verify-all-images`).
- `TV01 (@nguyenthuylinh05)`: **chờ xác nhận** chạy thành công trên máy/Colab và load được batch với PyTorch.
- `TV02 (@Mintori09)`: **chờ xác nhận** chạy thành công trên máy/Colab và load được batch với PyTorch.
- `TV03 (@TruyenThanhhhh)`: **chờ xác nhận** chạy thành công trên máy/Colab và load được batch với PyTorch.
