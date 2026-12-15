# ENV-03 — Bằng chứng môi trường của nhóm

Ngày đối chiếu: **15/12/2026 (Asia/Saigon)**. Task [#65](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/65), owner ALL: TV01, TV02, TV03, TV04. Báo cáo này tổng hợp bằng chứng đã có, không thay cho xác nhận độc lập của mỗi người trên runtime mới.

**Trạng thái: chưa đủ điều kiện nghiệm thu ENV-03.** Có bằng chứng Colab T4 thực tế của TV04 và báo cáo lịch sử TV03; chưa có đủ bốn log preflight trên một base commit được nhóm xác nhận. Không chạy lại EDA, full training hoặc final test để hoàn thiện task này.

## Cách đọc trạng thái

- **Đã xác minh:** đọc được output/artifact thực tế của phép kiểm tra nêu rõ.
- **Lịch sử/partial:** có bằng chứng liên quan nhưng chưa đủ toàn bộ AC hoặc chưa cùng base/runtime kiểm chứng.
- **Pending:** chưa nhận được bằng chứng; không diễn giải thành Fail hoặc GPU không được cấp.
- **Not available:** chỉ dùng khi runtime thực tế báo tài nguyên/phụ thuộc không sẵn có, kèm giới hạn.

## Bảng bốn thành viên

| Owner | Source/runtime được ghi nhận | CPU/import/contract | GPU | Storage và Git | Trạng thái nghiệm thu ENV-03 |
|---|---|---|---|---|---|
| TV01 `nguyenthuylinh05` | Chưa có log độc lập trong bộ bàn giao local | Pending | Pending, chưa có bằng chứng quota/device | Pending | Pending; cần log của chính TV01 |
| TV02 `Mintori09` | Có PR VGG-03 #117 và VGG-04 #119 đang mở; chưa đối chiếu output runtime trong phạm vi báo cáo này | Pending | Pending; sự tồn tại PR không thay cho preflight | Pending | Pending; cần log của chính TV02 |
| TV03 `TruyenThanhhhh` | [Research DenseNet](research/densenet121.md) ghi Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0; notebook local không có outputs | Lịch sử: báo cáo 47 tests pass; chưa có log CPU preflight riêng ở common base | Lịch sử: Tesla T4, train/test/benchmark đã được báo cáo | Lịch sử: có artifact paths; chưa có probe ghi/đọc nhỏ và xác nhận độc lập trong bộ local | Partial; không đánh dấu toàn bộ Pass |
| TV04 `rishimataro` | [Notebook MobileNetV3](../notebooks/models/06_mobilenetv3.ipynb), setup EXP-07: source `62c6122`, working tree CLEAN; Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0 | Đã thấy reload eval-forward CPU trên ảnh train ở notebook; lịch sử 50 tests/model profile tại `98c5d17`. Chưa có synthetic CPU forward/backward riêng trong log ENV-03 của common base | Đã xác minh output Tesla T4 14.56 GB ở setup, training/benchmark thực tế; không bảo đảm quota cho runtime sau | Đã thấy mount Drive, đọc cache, lưu run và reload checkpoint đúng hash; chưa có log probe file nhỏ riêng. Checkout code nằm SSD `/content`, artifacts trên Drive | Partial; phần chứng cứ đã có, còn log ENV-03 độc lập/base thống nhất |

Nguồn notebook `(5)` và artifacts EXP-07 mới đã được đọc ở local; cập nhật outputs EXP-07 chưa được đưa vào commit tài liệu ENV-03. Link notebook trong báo cáo dẫn tới vị trí mã nguồn; không mặc định mọi output local đã xuất bản trên base branch.

Không có `environment_setup*.json` hoặc `*preflight*.json` ở cấp đầu `artifacts/logs/` trong bộ local đã kiểm tra. Notebook TV04 ghi đã lưu `artifacts/logs/environment_setup_mobilenetv3.json` trên Drive; chưa nhận bản JSON đó để đối chiếu độc lập. Điều này không có nghĩa là file trên Drive bị mất.

## Bằng chứng TV04 có thể truy vết

- Setup trong notebook nhận từ `06_mobilenetv3 (5).ipynb`: SHA `62c6122ab7278b9cab0d97e766bc6e52b38d2087`, working tree CLEAN, Tesla T4, Drive nhóm và SSD cache; không hard-code đường dẫn tài khoản cá nhân vào module.
- Run EXP-07 `mobilenetv3_small_etl7-hiragana46-clean-v1_adamw-cosine-60ep_s42_20261215-0807`: `artifacts/mobilenetv3/exp07_validation/logs/<run_id>/{history.csv,resolved_config.yaml,run_metadata.json,train.log}`, status completed/early_stop, source `62c6122`, selected device CUDA/Tesla T4. Chỉ train/validation, không dùng run này thay kết quả test EXP-04.
- EXP-04 final bundle: `artifacts/metrics/mobilenetv3_final_test/handoff_bundle.json`; notebook đã reload checkpoint ở eval mode, logits hữu hạn `(1,46)` trên ảnh train[0], nhãn `あ`. Bundle/freeze cùng checkpoint SHA-256 `0327a5a5ef31410a7906af1a2bd720cdd75402dabcc42423cfd4daa9a030b73b`.
- Contract đã đối chiếu: 46 lớp Gojūon, input float32 `(B,3,64,64)`, raw logits `(B,46)`, label `torch.long`, seed 42, dataset `etl7-hiragana46-clean-v1`, cùng manifests/mapping. Chi tiết tại [dataset specification](DATASET_SPECIFICATION.md), [research MobileNetV3](research/mobilenetv3.md).
- Windows local `.venv` thiếu torch/numpy: **Not available cho preflight PyTorch local**, không phải kết luận CPU/GPU Colab thất bại. Không tự cài hoặc đổi môi trường hệ thống để thay xác minh runtime của thành viên.

## Bước bổ sung tối thiểu cho mỗi owner

1. Dùng runtime mới của chính mình; nhóm xác nhận common base SHA trước khi so trạng thái. Hiện chưa có bằng chứng cả bốn người thống nhất/chạy cùng SHA, nên không mặc định `62c6122` là common base đã duyệt. Ghi branch/HEAD/dirty state, Python/torch/torchvision/CUDA, device và paths.
2. Import module trên đúng checkout; CPU tiny forward/backward bằng dữ liệu tổng hợp. Xác nhận shape/dtype/logits/gradient hữu hạn, không cần dataset thật hoặc checkpoint final. Model chưa triển khai phải ghi blocker, không trả Pass giả.
3. Nếu CUDA sẵn có, chạy synthetic GPU smoke tương ứng; nếu không được cấp GPU, ghi **Not available** từ runtime và phương án CPU/quota, không coi là đã đo T4.
4. Ghi/đọc lại một artifact JSON nhỏ tại vùng riêng của model owner trên Drive; lưu kết quả đọc lại. Không dùng `best.pt`, frozen receipt hoặc final metrics làm file probe.
5. Gửi environment JSON, stdout/tests, probe path/kết quả và commit SHA cho người tổng hợp. Mỗi owner xác nhận dòng của mình; không nhờ agent dùng tài khoản TV04 để thay bằng chứng TV01/TV02/TV03.

Các bước chỉ là preflight tài nguyên/contract; không cần chạy lại data pipeline hoặc full training. Không gọi `scripts.evaluate --split test`.

### Các lệnh TV04 có thể tái sử dụng trên Colab

Sau khi chọn đúng checkout/base và mount Drive, kiểm tra hardware/import/seed bằng API hiện có (không gọi setup điều phối trên checkout đang sửa):

```python
from notebooks.environment_setup import check_hardware, seed_everything

hardware = check_hardware()
seed_everything(42)
```

CPU và GPU smoke dùng model **khởi tạo mới**, không load checkpoint EXP-04. Đây là một bước optimizer trên batch tổng hợp của helper đã có, không phải run training với dữ liệu thật:

```python
from src.models.mobilenetv3 import build_model, profile_smoke_step

cpu_smoke = profile_smoke_step(build_model(), batch_size=2, device="cpu", steps=1)
print(cpu_smoke)
```

Chỉ chạy phần CUDA khi hardware báo CUDA available:

```python
gpu_smoke = profile_smoke_step(build_model(), batch_size=2, device="cuda", steps=1)
print(gpu_smoke)
```

Chạy thêm bộ test contract hiện có trên runtime có torch để kiểm tra shape/finite output/gradient. Những lệnh này chưa được chạy lại trong phiên lập báo cáo:

```bash
python -m pytest tests/test_models.py tests/test_mobilenetv3.py -v
```

Đường dẫn probe/log cần là thư mục mới, riêng từng owner và lần kiểm tra, ví dụ `PATHS["model_artifacts"]/env03/<timestamp>/`; không ghi đè artifact cũ. Log gửi lại cần chứa ít nhất `owner`, `source_commit`, `dirty`, environment versions, CPU result, GPU result hoặc Not available, contract và Drive write/read result. Không đưa credentials vào output.

## Blocker và bước tiếp theo

| Hạng mục | Owner xử lý/xác nhận | Bằng chứng còn cần |
|---|---|---|
| Common base và workflow storage | Nhóm, TV01/TV03 theo ENV-01/02 | SHA được thống nhất, runtime logs trên SHA đó; issues #63/#64 vẫn OPEN khi kiểm tra |
| Preflight TV01 | TV01 | CPU/import/contract, GPU availability, artifact write/read; không giả định registry/ResNet đã xong khi #17 còn OPEN |
| Preflight TV02 | TV02 | Log runtime riêng; PR VGG #117/#119 chưa thay xác nhận ENV-03 |
| Preflight TV03 | TV03 | Environment/preflight JSON độc lập, không chỉ prose research lịch sử |
| Bổ sung preflight TV04 | TV04 | Environment JSON từ Drive, synthetic CPU/GPU smoke và probe JSON nhỏ trên common base |

FINAL-05 (#59) còn dependency FINAL-02/03/04 (#56–#58) OPEN; integration/inference chưa hoàn chỉnh. Không đánh dấu FINAL-05/06/07/08 hoặc ENV-03 Done chỉ từ hai model đã train. Chưa chạy môi trường của ba owner khác, không tự đóng issue/đổi Project/deadline hoặc merge vào main.
