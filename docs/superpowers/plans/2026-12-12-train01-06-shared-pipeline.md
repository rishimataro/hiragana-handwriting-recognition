# Implementation Plan: TRAIN-01..06 Shared Training Pipeline

## Mục tiêu
Triển khai trọn bộ shared training pipeline (`TRAIN-01`..`TRAIN-06`, Issues `#9`–`#14`) bám sát hợp đồng 46 lớp (`64×64` RGB `BCHW`, `torch.long`, `seed=42`, `weights=None`, không Softmax trước `CrossEntropyLoss`, không chạm `test` split khi train/validate/early-stop).

## Thiết kế kiến trúc & Bảo vệ môi trường không có Torch (CI / `.venv`)
Mọi module trong `src/training/`, `src/utils/` và `scripts/train.py` tránh top-level `import torch` bắt buộc để `pytest` collection và CI (`ruff`, `pyyaml`, `pytest`, `pillow`) chạy an toàn khi không có `torch`:
1. **`TRAIN-02` (`src/utils/config.py`, `src/utils/seed.py`, `src/utils/device.py`, `src/training/optimizer.py`, `src/training/scheduler.py`)**:
   - `config.py`: `load_yaml_config`, `merge_configs` (deep-merge không mutate dict nguồn), `compose_config` (`base -> dataset -> model -> experiment -> overrides`), `validate_config` (chặn unknown keys, `weights != null`, `lr <= 0`, `epochs <= 0`, model/optimizer/scheduler không hợp lệ), `apply_override`, `save_resolved_config`.
   - `seed.py`: `set_seed(seed, deterministic=True)` cho Python/`PYTHONHASHSEED` + NumPy/Torch/CUDA khi khả dụng, ghi nhận giới hạn deterministic và `capture_rng_state`/`restore_rng_state`.
   - `device.py`: `validate_device_spec`, `resolve_device("auto"|"cpu"|"cuda"|"cuda:N")` (báo lỗi rõ khi yêu cầu CUDA nhưng không khả dụng), `collect_device_metadata`.
   - `optimizer.py`: `validate_optimizer_config`, `build_loss("cross_entropy")`, `build_optimizer(model, optimizer_cfg, learning_rate=...)` (`Adam` mặc định, `AdamW`, `SGD`).
   - `scheduler.py`: `validate_scheduler_config`, `build_scheduler(optimizer, scheduler_cfg, epochs=...)` (`none`, `step_lr`, `cosine`), step theo epoch.
2. **`TRAIN-01` (`src/training/trainer.py`)**:
   - `train_one_epoch(...)`: `model.train()`, `zero_grad(set_to_none=True)`, validate shape/labels, kiểm tra loss hữu hạn, `backward()`, `optimizer.step()`, trung bình loss/accuracy theo tổng số mẫu, chặn loader có `split == "test"`.
   - `validate(...)`: `model.eval()`, `torch.no_grad()`, trung bình theo tổng số mẫu, mặc định chặn `split == "test"`.
   - `fit(...)`: điều phối epochs, scheduler, `EarlyStopping`, `HistoryCSVWriter`, `save_checkpoint` (`best`/`last`), và `resume_from`.
3. **`TRAIN-03` (`src/training/checkpoint.py`)**:
   - `CHECKPOINT_SCHEMA_VERSION = 1`, `checkpoint_paths(checkpoint_root, run_id)` tách riêng theo `run_id`.
   - `save_checkpoint(...)`: ghi file tạm cùng thư mục rồi `os.replace` atomic; lưu `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `early_stopping_state`, `rng_state`, `epoch`, `val_loss`, `val_accuracy`, `best_metric`, `model_key`, `model_config`, `resolved_config`, `dataset_version`, `split_digest_sha256`, `mapping_ref`, `seed`, `source_commit`, `saved_at`.
   - `load_checkpoint(...)` & `restore_checkpoint_into(...)`: yêu cầu `trusted=True`, `map_location`, kiểm tra schema và mismatch metadata rõ ràng.
4. **`TRAIN-04` (`src/training/early_stopping.py`, `src/utils/logger.py`)**:
   - `EarlyStopping`: hỗ trợ `mode="min"|"max"`, `patience`, `min_delta`, finite check, `state_dict`/`load_state_dict`.
   - `logger.py`: `generate_run_id` (`<model>_<dataset-version>_<variant>_s<seed>_<YYYYMMDD-HHMM>` + `-r02`), `HistoryCSVWriter` (`epoch,train_loss,train_accuracy,val_loss,val_accuracy,learning_rate,epoch_seconds`), `RunLogger`, `write_run_metadata`.
5. **`TRAIN-05` (Resume trong `checkpoint.py`, `logger.py`, `trainer.py`)**:
   - Khôi phục `last.pt`, đối chiếu `model_key`/`dataset_version`/`seed`/`run_id`, nối `history.csv` từ `epoch + 1` (báo lỗi nếu thiếu/trùng dòng), giữ nguyên `best.pt` nếu các epoch sau không cải thiện.
6. **`TRAIN-06` (`scripts/train.py`, `tests/test_training.py`, `tests/test_checkpoint.py`)**:
   - CLI `scripts/train.py` nhận `--base-config`, `--dataset-config`, `--model-config`, `--experiment-config`, `--model`, `--data-root`, `--output-root`, `--run-id`, `--variant`, `--epochs`, `--batch-size`, `--lr`, `--seed`, `--device`, `--resume`, `--max-batches`, `--override`.
   - Phân giải model builder qua `src.models.registry` (nếu đã cài) hoặc fallback sang `src.models.<pkg>.model:build_model` mà không chỉnh `src/models/registry.py`.

## Thứ tự thực hiện (TDD)
1. Viết `tests/test_training.py` và `tests/test_checkpoint.py` (gỡ skip placeholder, giữ skip rõ ràng chỉ cho các test cần `torch`), chạy `pytest` để xác nhận **RED**.
2. Triển khai `TRAIN-02` (`config.py`, `seed.py`, `device.py`, `optimizer.py`, `scheduler.py`).
3. Triển khai `TRAIN-01`, `TRAIN-03`, `TRAIN-04`, `TRAIN-05`, `TRAIN-06` (`trainer.py`, `checkpoint.py`, `early_stopping.py`, `logger.py`, `scripts/train.py`).
4. Chạy `scripts/check_scaffold.py`, `compileall`, `ruff check .`, `ruff format --check`, `pytest`, `git diff --check`.
