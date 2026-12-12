# Implementation Plan: DATA-07 PyTorch Dataset and DataLoader (`src/data/dataset.py`, `src/data/dataloader.py`)

## Mục tiêu
Triển khai `src/data/dataset.py` và `src/data/dataloader.py` bám sát hợp đồng 46 lớp (`64×64` RGB, `BCHW`, nhãn `0–45`, `seed=42`), tái sử dụng `src/data/preprocessing.py` (DATA-04) và các manifest cố định từ DATA-05 (`train.csv`, `validation.csv`, `test.csv`).

## Thiết kế API & Khả năng chạy không cần Torch trong CI
1. `src/data/dataset.py`:
   - `ManifestRecord`, `DatasetConfig`, `load_split_manifest(...)`, `HiraganaManifestDataset`.
   - Validate schema CSV, `sample_id` duy nhất, `label` nguyên `0..45`, `image_path` relative không `..` và không thoát `data_root` (kể cả symlink).
   - Báo lỗi có ngữ cảnh (`sample_id`, `image_path`, `split`, `index`) khi thiếu hoặc hỏng file ảnh.
   - Chặn `image_transform` trên `validation`/`test` để không rò rỉ augmentation vào đánh giá.
   - Khi `torch` khả dụng (`as_torch=True` hoặc auto-detect): subclass `torch.utils.data.Dataset` và trả `(torch.float32 (3, H, W), torch.long)`. Khi CI thiếu `torch`: trả `(chw_floats (3, H, W), int)` để kiểm thử đầy đủ hợp đồng và giữ `src.data` coverage ≥ 80%.
2. `src/data/dataloader.py`:
   - `DataLoaderConfig`, `validate_dataloader_config`, `seed_worker_rng`, `make_worker_init_fn`, `DeterministicDataLoader`, `build_dataloader`, `build_dataloaders`, `build_dataloaders_from_configs`, `inspect_loader_batch`, CLI `main()`.
   - Đảm bảo `train` shuffle tái lập theo `(seed, epoch)` và tùy chọn `drop_last_train`; `validation`/`test` luôn `shuffle=False`, `drop_last=False` và giữ đúng thứ tự manifest.
   - Sử dụng `torch.utils.data.DataLoader` khi `torch` được cài đặt (`backend="auto"`/`"torch"`) và `DeterministicDataLoader` trong môi trường không có `torch` (`backend="auto"`/`"python"`).

## Thứ tự thực hiện (TDD)
1. Viết `tests/test_dataset.py` (gỡ placeholder skip) và chạy `pytest` để xác nhận **RED**.
2. Triển khai `src/data/dataset.py` và `src/data/dataloader.py`, chạy `pytest` đạt **GREEN**.
3. Kiểm chứng trực tiếp một batch của cả 3 split (`train`, `validation`, `test`) trên bộ sạch `data/processed/etl7_hiragana46_clean_v1` và `data/manifests/*.csv`.
4. Cập nhật docs (`docs/ARCHITECTURE.md`, `README.md`, `docs/DATA07_DATASET_DATALOADER_REPORT.md`, `HANDOFF.md`) và chạy toàn bộ `check_scaffold.py`, `compileall`, `ruff`, `pytest --cov=src.data --cov-fail-under=80`.
