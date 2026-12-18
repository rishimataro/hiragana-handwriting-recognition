# Kiến trúc

## Nguyên tắc

Modular Architecture và Separation of Concerns, đủ đơn giản cho nhóm bốn người. Giữ package `src` theo cấu trúc đã thống nhất; chạy script từ root bằng `python -m scripts.<name>`. Không thêm service, database, plugin framework hay experiment tracker bên ngoài khi chưa có nhu cầu.

## Trách nhiệm và phụ thuộc

| Module | Input dự kiến | Output/trách nhiệm |
|---|---|---|
| `src/data/etl_parser.py` | PNG local trong folder mã nguồn | Verify PNG và metadata bất biến, không suy đoán writer hoặc binary header |
| `src/data/acquisition.py` | PNG source root và provenance được truyền vào | Xuất snapshot, manifest mã nguồn, checksum, preview và error accounting; chưa mapping/split |
| `src/data/label_mapping.py` | Codebook ETL7 `JIS X 0201` đã xác minh | Song ánh 46 Hiragana cơ bản ↔ nhãn `0–45` (`gojuon`), loại `0xde`/`0xdf`, đọc/ghi/validate `label_mapping.json` |
| `src/data/cleaning.py` | PNG source root và `LabelMapping` | Lọc 46 lớp, dedup theo decoded pixels, cách ly xung đột nhãn xuyên lớp, xuất clean manifest/report/spot-check |
| `src/data/eda.py` | `clean_manifest.csv`, `label_mapping.json`, seed | Thống kê phân bố 46 lớp, polarity/nét/trọng tâm, cặp dễ nhầm và vẽ biểu đồ EDA tái lập |
| `src/data/preprocessing.py` | Ảnh `L`/`RGB`/`RGBA` và `PreprocessingConfig` | Chuẩn hóa polarity, bbox crop có margin giữ tỷ lệ, resize 64×64 RGB và chuẩn hóa CHW dùng chung cho dataset/inference |
| `src/data/split.py` | `clean_manifest.csv`, `label_mapping.json`, `SplitConfig` | Chia `train/validation/test` (`stratified` 70/15/15, `seed=42`), kiểm tra chống leakage và xuất `split_report.json` |
| `src/data/augmentation.py` | Ảnh `L`/`RGB`, `AugmentationConfig`, `split` | Biến đổi nhẹ (xoay/dịch/zoom) chỉ cho `train` khi bật; cấm flip; deterministic cho `val`/`test`/`inference` |
| `src/data/dataset.py` | Split manifests, `data_root`, `label_mapping`, preprocessing/transform | Dataset theo contract `(3, 64, 64)`, nhãn `0–45`, kiểm tra path/ảnh lỗi; tương thích PyTorch khi cài `torch` |
| `src/data/dataloader.py` | `HiraganaManifestDataset`, `configs/{base,dataset}.yaml`, `DataLoaderConfig` | DataLoader `train` shuffle theo seed; `validation`/`test` không shuffle và không `drop_last` |
| `src/data/release_validation.py` | `configs/{base,dataset}.yaml`, `data/manifests/*` | Đóng băng metadata Dataset V1, kiểm tra checksum/leakage/coverage và batch end-to-end |
| `src/models/registry.py` | Tên model, số lớp | Chọn builder, không điều khiển training |
| `src/models/mobilenetv3/*` | `num_classes=46` và ảnh BCHW `(B,3,64,64)` | MobileNetV3-Small tự cài từ đầu (`weights=None`), xuất raw logits `(B,46)` |
| Các `models/{resnet18,vgg16,densenet121}/model.py` | `num_classes` và ảnh BCHW | DenseNet đã triển khai; VGG architecture ở main PR #114 chưa sync develop; ResNet còn skeleton |
| `src/training` | Model, loader, resolved config | Vòng lặp train/validate (`TRAIN-01`), optimizer/scheduler (`TRAIN-02`), checkpoint atomic & resume (`TRAIN-03/05`), early stopping (`TRAIN-04`) |
| `src/evaluation` | Model/checkpoint, loader đánh giá | Metrics, confusion matrix, lỗi và benchmark |
| `src/inference` | Ảnh mới, checkpoint, mapping, preprocessing | Nhãn dự đoán và score theo contract tương lai |
| `src/utils` | Config, seed, device, logger, dữ liệu hiển thị | Merge/validate YAML không mutate (`config.py`), RNG policy (`seed.py`), CPU/CUDA (`device.py`), `history.csv`/metadata (`logger.py`) |
| `scripts` | CLI và configuration | `prepare_dataset.py` (DATA-01..05) và `train.py` (`TRAIN-06`); `evaluate`/`compare_models` đã triển khai qua PR #110; `predict` còn scaffold |
| `notebooks` | Shared API và artifact thực | EDA, thuật toán, biểu đồ và báo cáo tái lập |

Luồng phụ thuộc: scripts/notebooks → shared engines/data/model registry → utilities và configuration. Model không import training/evaluation hoặc model khác. Notebook không sao chép vòng lặp train hay tự chia dữ liệu. Checkpoint management tách khỏi kiến trúc model.

## Data Contract

`num_classes=46`, image size `[64,64]`, input channels `3`, tensor `(B,C,H,W)`, labels `torch.long` trong `0–45`, seed `42`. Grayscale được nhân thành ba kênh để giữ input chung cho bốn kiến trúc. Kích thước có thể thay đổi qua base config; kiến trúc và so sánh phải được kiểm tra lại khi đổi.

Một dataset version, label mapping, train/validation/test manifests dùng chung. `data/manifests/label_mapping.json` đã được xác minh và sinh ở DATA-02 (46 Hiragana cơ bản theo thứ tự Gojūon `0–45`); dataset version là `etl7-hiragana46-clean-v1`, split stratified 70/15/15 đã đóng băng (11.270/2.415/2.415), mean/std `[0.5,0.5,0.5]` và bright_foreground đã xác nhận trong config. Nguồn PNG thiếu writer metadata nên không xác minh được writer-disjoint. Xem [đặc tả dataset](DATASET_SPECIFICATION.md).

## Model Contract

```python
def build_model(num_classes: int = 46):
    """Trả model train from scratch khi được triển khai."""
```

Input `(B,3,H,W)`, output logits `(B,num_classes)`; baseline 46 lớp. Không pretrained weights, Softmax trước CrossEntropyLoss, hard-code GPU/path hoặc training logic trong architecture. Registry chỉ chọn builder; blocks/layers riêng từng model không tạo phụ thuộc chéo. `mobilenetv3` đã triển khai `build_model` (`MNV-01`); `densenet121` đã triển khai; `vgg16` đã có trên main PR #114 nhưng chưa sync develop tính đến 15/12/2026; `resnet18` và registry vẫn skeleton.

## Cấu hình và lưu trữ

`configs/base.yaml` sở hữu dimensions, class count, seed và training/evaluation defaults. `configs/dataset.yaml` sở hữu dataset paths, split, preprocessing và augmentation. Config model chỉ chọn tên, variant và `weights: null`; tránh khai báo mâu thuẫn. Loader/merge/validation dùng chung được triển khai tại `src/utils/config.py` (`TRAIN-02`), ghép rõ theo thứ tự `base -> dataset -> model -> experiment -> overrides` và không tự ghi đè cấu hình nguồn.

Raw/processed tại local hoặc Drive; manifests và mapping nhỏ chỉ commit nếu điều kiện phân phối cho phép. `artifacts/` chứa checkpoints/models/metrics/figures/logs ngoài Git; `experiments/configs/` chứa thiết kế run nhỏ. Không lưu credentials hoặc đường dẫn cá nhân vào mã nguồn. Mỗi run lưu resolved config, dataset/mapping/split hash, source commit, environment và seed.

## Quyết định thay đổi

Ghi rationale và ảnh hưởng tại [decisions](decisions/README.md), cập nhật contract, test và tài liệu liên quan cùng PR. Đóng băng dataset/protocol trước so sánh; các config hiện là baseline đề xuất, không phải cấu hình tối ưu.
