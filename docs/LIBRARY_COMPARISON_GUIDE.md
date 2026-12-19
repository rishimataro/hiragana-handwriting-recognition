# Hướng dẫn Huấn luyện & So sánh Mô hình Thư viện (`torchvision.models`)

Tài liệu này hướng dẫn cả **4 thành viên** (`ResNet-18`, `VGG-16`, `DenseNet-121`, `MobileNetV3-Small`) cách chạy thử nghiệm đối chứng giữa **kiến trúc tự cài đặt (custom)** và **kiến trúc thư viện chuẩn `torchvision.models`** trên cùng bộ dữ liệu `etl7-hiragana46-clean-v1`, cùng split, cùng `seed=42` và cùng shared training/evaluation engine.

## 1. Quy ước công bằng học thuật

- **Không sửa code mô hình tự dựng** (`src/models/{resnet18,vgg16,densenet121,mobilenetv3}/`) và giữ nguyên hợp đồng scratch-only trong `configs/models/*.yaml` (`weights: null`).
- **Tách riêng 2 chế độ trọng số qua `--weights-mode`:**
  1. **`--weights-mode none` (mặc định — khuyến nghị):** Dùng kiến trúc `torchvision.models.*(weights=None)` khởi tạo ngẫu nhiên hoàn toàn, so sánh trực tiếp **Custom scratch vs TorchVision scratch** (tuân thủ 100% hợp đồng môn học).
  2. **`--weights-mode pretrained` (tùy chọn mở rộng):** Dùng trọng số ImageNet (`weights="DEFAULT"`) thay lớp linear cuối thành 46 lớp. Các run này được tự động gắn nhãn `tv-pretrained-*` và **tuyệt đối không gộp vào bảng xếp hạng scratch chính thức của 4 mô hình** (chỉ báo cáo như mục phân tích mở rộng Transfer Learning).
- **Tách riêng thư mục lưu trữ:** Lưu tại `artifacts/<model>_torchvision/` và `artifacts/metrics/<model>_torchvision_<mode>_test/` để không ghi đè bất kỳ checkpoint hay metric nào của bản tự dựng.

## 2. Bảng ánh xạ 4 mô hình sang `torchvision.models`

| Thành viên | `model_key` | Kiến trúc tự dựng | Đối chứng `torchvision.models` | Ghi chú khác biệt cần nêu khi báo cáo |
|---|---|---|---|---|
| TV01 — Linh | `resnet18` | `src/models/resnet18/model.py` | `torchvision.models.resnet18` | Cấu trúc chuẩn ImageNet (`fc` → 46 lớp). |
| TV02 — Trí | `vgg16` | `src/models/vgg16/model.py` (`vgg16_bn_compact`) | `torchvision.models.vgg16_bn` | Cùng có BatchNorm, nhưng bản `torchvision` giữ classifier gốc `7×7 → 4096 → 4096` (nặng hơn đáng kể so với compact head `2×2 → 512`: `134,457,454` vs `15,791,598` tham số). Notebook riêng: [04b_vgg16_torchvision.ipynb](../notebooks/models/04b_vgg16_torchvision.ipynb). |
| TV03 — Truyền | `densenet121` | `src/models/densenet121/model.py` | `torchvision.models.densenet121` | Cùng cấu hình `(6, 12, 24, 16)`, $k=32$, $\theta=0.5$, `classifier` → 46 lớp (`7,001,006` tham số). |
| TV04 — Thảo | `mobilenetv3_small` | `src/models/mobilenetv3/model.py` | `torchvision.models.mobilenet_v3_small` | Cùng `width_mult=1.0`, 11 inverted residual blocks + SE + HardSwish (`classifier[3]` → 46 lớp, `1,565,006` tham số, trùng bản tự dựng). Notebook riêng: [06b_mobilenetv3_small_torchvision.ipynb](../notebooks/models/06b_mobilenetv3_small_torchvision.ipynb). |

## 3. Lệnh chạy mẫu cho từng thành viên

### Cách 1: Dùng notebook mẫu trên Colab (khuyến nghị)
Mở [notebooks/models/05b_densenet121_torchvision.ipynb](../notebooks/models/05b_densenet121_torchvision.ipynb), đổi 4 biến ở cell đầu (`MODEL_NAME`, `MODEL_CONFIG`, `EXPERIMENT_CONFIG`, `CUSTOM_FINAL_METRICS_DIR`) theo tên mô hình của mình rồi chạy lần lượt.

### Cách 2: Chạy trực tiếp bằng CLI

**Train `torchvision` từ đầu (`weights=None` — mặc định):**
```bash
python -u -m scripts.train_library \
  --model-config configs/models/densenet121.yaml \
  --experiment-config experiments/configs/densenet121_exp04_adamw_cosine.yaml \
  --weights-mode none \
  --data-root /content/.etl7_cache/etl7_hiragana46_clean_v1 \
  --output-root artifacts/densenet121_torchvision \
  --variant exp04
```

**Train `torchvision` Transfer Learning (tùy chọn mở rộng `pretrained`):**
```bash
python -u -m scripts.train_library \
  --model-config configs/models/densenet121.yaml \
  --experiment-config experiments/configs/densenet121_exp04_adamw_cosine.yaml \
  --weights-mode pretrained \
  --data-root /content/.etl7_cache/etl7_hiragana46_clean_v1 \
  --output-root artifacts/densenet121_torchvision \
  --variant exp04
```

**Đánh giá tập `test` (`2,415` ảnh), đo benchmark GPU & tự xuất bảng so sánh Custom vs TorchVision:**
```bash
python -m scripts.evaluate_library \
  --checkpoint artifacts/densenet121_torchvision/checkpoints/<RUN_ID>/best.pt \
  --model-config configs/models/densenet121.yaml \
  --weights-mode none \
  --data-root /content/.etl7_cache/etl7_hiragana46_clean_v1 \
  --split test \
  --output-dir artifacts/metrics/densenet121_torchvision_none_test \
  --compare-with artifacts/metrics/densenet121_final_test \
  --run-benchmark
```

Kết quả đối chiếu sẽ được xuất tự động tại `custom_vs_library.md` và `custom_vs_library.json` (gồm Accuracy, Macro F1, số lỗi, số tham số, dung lượng weights-only MB, latency ms và chênh lệch `Library − Custom`).
