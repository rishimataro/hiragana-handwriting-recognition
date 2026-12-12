# Implementation Plan: DATA-08 Validate and Release Shared Dataset V1

## Mục tiêu
Đóng băng và kiểm chứng phát hành **Shared Dataset V1** (`etl7-hiragana46-clean-v1`) tích hợp đủ `DATA-02..DATA-07`, ghi nhận checksums/digests, khóa cấu hình `configs/dataset.yaml`, tạo `data/manifests/dataset_v1_release.json`, và chuẩn hóa kiểm thử tích hợp trong `tests/test_dataset.py` để bàn giao cho TV01–TV04.

## Phạm vi triển khai
1. `src/data/release_validation.py`:
   - `build_dataset_v1_release_metadata(...)`: tính SHA-256 cho `label_mapping.json`, `train.csv`, `validation.csv`, `test.csv`, `split_report.json`; ghi `dataset_version="etl7-hiragana46-clean-v1"`, `release_tag="dataset-v1"`, `split_counts`, `class_count=46`, `data_contract`, `paths`, `limitations`, và `team_access_verification`.
   - `write_dataset_v1_release_metadata(...)`: xuất JSON có schema version `1` và không tự ghi nhận thành viên khác khi chưa kiểm chứng.
   - `validate_dataset_v1_release(...)`: kiểm tra cấu hình `configs/base.yaml` + `configs/dataset.yaml` (version đã đóng băng, split `confirmed`, augmentation `train_only` không flip), `label_mapping.json` 46 lớp `0..45`, độ khớp `split_report.json` + `dataset_v1_release.json`, 0 trùng lặp `sample_id`/`source_record_id` xuyên split, đủ 46/46 lớp ở mỗi split, tạo loader và kiểm chứng 1 batch `(B, 3, 64, 64)` không NaN cho cả 3 split (tùy chọn `verify_all_images=True` để kiểm tra toàn bộ PNG thực tế trên đĩa).
   - CLI `python -m src.data.release_validation` (hỗ trợ `--verify-all-images`).
2. `configs/dataset.yaml`:
   - Cập nhật `version: etl7-hiragana46-clean-v1`, `subset: etl7-hiragana46`, `directory: data/processed/etl7_hiragana46_clean_v1`, `release_metadata: data/manifests/dataset_v1_release.json`, `preprocessing.polarity: bright_foreground`.
3. `data/manifests/dataset_v1_release.json`:
   - Metadata đóng băng Dataset V1 theo đúng checksums của 5 file trong `data/manifests/` hiện có (không chia lại split).
4. `tests/test_dataset.py`:
   - Test hợp đồng `DATA-08` (build/write metadata, `validate_dataset_v1_release` với fixture tổng hợp + end-to-end `DATA-06` + `DATA-07`, từ chối leakage/thiếu lớp/sai checksum, và kiểm tra tracked `configs/dataset.yaml` + `data/manifests/dataset_v1_release.json` ngay trên CI).
5. Docs & bàn giao:
   - `docs/DATA08_SHARED_DATASET_V1_REPORT.md`, cập nhật `docs/DATASET_SPECIFICATION.md`, `data/README.md`, `docs/ARCHITECTURE.md`, `README.md`, `HANDOFF.md`.
