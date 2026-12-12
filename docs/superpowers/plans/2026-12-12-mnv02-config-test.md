# Implementation Plan: MNV-02 Configure, Test & Prepare Experiments for MobileNetV3-Small

## Mục tiêu
Hoàn thiện deliverable của `MNV-02 (#41)` (`tests/test_mobilenetv3.py`, helper đếm tham số/đo tài nguyên smoke trên CPU/GPU) và chuẩn bị sẵn cấu hình thực nghiệm + cell Colab trong `notebooks/models/06_mobilenetv3.ipynb` cho chuỗi `MNV-03..05` (#42–#44).

## Phạm vi triển khai
1. **`tests/test_mobilenetv3.py` (TDD RED -> GREEN):**
   - Kiểm tra cấu hình hợp nhất từ `configs/base.yaml` + `configs/dataset.yaml` + `configs/models/mobilenetv3_small.yaml` và các file `experiments/configs/mobilenetv3_exp01..03.yaml` (không mutate source dict, chặn `weights != null`).
   - Kiểm tra `count_parameters` và `estimate_or_profile` boundary validation (pure-Python + PyTorch).
   - Khi có `torch`: kiểm tra batch size `B=1, 2, 8` (train/eval), `CrossEntropyLoss` backward gradients hữu hạn, depthwise `groups == expanded_channels`, SE `(B, C, 1, 1)` broadcast, residual shortcut chỉ bật khi `stride == 1 and in_ch == out_ch`, và đo thời gian/peak memory smoke run.
2. **`src/models/mobilenetv3/model.py` & `__init__.py`:**
   - Bổ sung `count_parameters(model)` và `profile_smoke_step(model, ...)` phục vụ đo số tham số, thời gian epoch/step thử và peak CUDA memory (nếu có GPU).
3. **`experiments/configs/mobilenetv3_exp01_baseline.yaml`, `mobilenetv3_exp02_lr0003.yaml`, `mobilenetv3_exp03_aug.yaml`:**
   - Cấu hình override nhỏ gọn bám sát `EXP-01` (Adam `lr=0.001`, 30 epochs, aug off), `EXP-02` (`lr=0.0003`, aug off), `EXP-03` (`lr=0.0003`, `augmentation.enabled: true`).
4. **`notebooks/models/06_mobilenetv3.ipynb`:**
   - Bổ sung cell chạy PyTorch tests, `MNV-02` parameter/resource check, `MNV-03` smoke train, `MNV-04` baseline (`EXP-01`), `MNV-05` (`EXP-02`/`EXP-03`) và tổng hợp bảng validation; xóa toàn bộ outputs để pass CI.
