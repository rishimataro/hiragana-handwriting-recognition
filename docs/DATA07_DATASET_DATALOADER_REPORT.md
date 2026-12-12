# DATA-07 Implementation & Verification Report (Dataset and DataLoader)

**Task:** `DATA-07 (#7)` (`src/data/dataset.py`, `src/data/dataloader.py`)  
**Branch:** `feature/data-07-dataset-loader` (từ `develop` `788c017`, chưa commit/push)

## 1. Thành phần đã triển khai

1. **`src/data/dataset.py`**:
   - `ManifestRecord`, `DatasetConfig`, `validate_dataset_config`, `load_split_manifest`, `HiraganaManifestDataset`.
   - Kiểm tra schema CSV (`sample_id,image_path,label,writer_id,source_record_id`), chặn manifest rỗng, trùng `sample_id`, nhãn ngoài phạm vi `0..45` hoặc không phải số nguyên.
   - Chặn `image_path` tuyệt đối, `..`, hoặc symlink thoát `data_root`, kèm ngữ cảnh `sample_id` và `image_path` khi file thiếu hoặc hỏng.
   - Chặn truyền `image_transform` lên `validation`/`test`; tích hợp chuẩn `PreprocessingConfig` từ DATA-04 và subclass `torch.utils.data.Dataset` tự động khi môi trường có `torch`.
2. **`src/data/dataloader.py`**:
   - `DataLoaderConfig`, `validate_dataloader_config`, `seed_worker_rng`, `make_worker_init_fn`, `DeterministicDataLoader`, `build_dataloader`, `build_dataloaders`, `build_dataloaders_from_configs`, `inspect_loader_batch`, CLI `python -m src.data.dataloader`.
   - Khóa `shuffle=False` và `drop_last=False` cho `validation` và `test`, lặp đủ theo thứ tự manifest; hỗ trợ `shuffle_train`, `drop_last_train`, batch cuối `< batch_size` và seed theo `(seed, epoch)`/`worker_id`.
   - Dùng `torch.utils.data.DataLoader` khi `torch` khả dụng (`backend="auto"`/`"torch"`) và `DeterministicDataLoader` khi chạy trong môi trường không có `torch` (`backend="auto"`/`"python"`).

## 2. Kiểm chứng một batch trên dữ liệu thật (`16.100` ảnh sạch ETL7)

Lệnh tái lập:

```powershell
.venv\Scripts\python.exe -m src.data.dataloader `
  --base-config configs/base.yaml `
  --dataset-config configs/dataset.yaml `
  --data-root data/processed/etl7_hiragana46_clean_v1
```

Kết quả quan sát trực tiếp (môi trường `.venv` chưa cài `torch`, chạy qua `DeterministicDataLoader`):

| Split | `dataset_size` | `expected_num_batches` (`batch_size=32`) | `batch_shape` | `label_range` | `value_range` | `has_nan` | `shuffle` | `drop_last` |
|---|---|---|---|---|---|---|---|---|
| `train` | `11.270` | `353` | `[32, 3, 64, 64]` | `3..45` | `[-1.0, 0.882353]` | `false` | `true` | `false` |
| `validation` | `2.415` | `76` | `[32, 3, 64, 64]` | `0..0` | `[-1.0, 0.882353]` | `false` | `false` | `false` |
| `test` | `2.415` | `76` | `[32, 3, 64, 64]` | `0..0` | `[-1.0, 0.882353]` | `false` | `false` | `false` |

## 3. Giới hạn kiểm thử tại môi trường local/CI

- `.venv` (Python `3.13.5`) và CI GitHub Actions không cài `torch`, nên test PyTorch thực tế (`test_torch_dataset_and_dataloader_contract`) ở trạng thái `SKIPPED` tại local; cần chạy lại trên Colab GPU (`ENV-01`/`ENV-03`) có PyTorch để nghiệm thu hoàn toàn nhánh `torch.utils.data.DataLoader` (`num_workers > 0` và `torch.long` tensors).
