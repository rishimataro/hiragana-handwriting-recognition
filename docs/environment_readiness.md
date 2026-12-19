# ENV-03 — Bằng chứng môi trường của nhóm

Ngày đối chiếu: **19/12/2026 (Asia/Saigon)**, base tài liệu `develop` `13cb1cd`. Task [#65](https://github.com/rishimataro/hiragana-handwriting-recognition/issues/65), owner ALL: TV01, TV02, TV03, TV04. Báo cáo tổng hợp bằng chứng đã có trong repo và artifact local; không thay cho xác nhận của từng người trên runtime của họ. Issue #65 chưa có comment nào tại thời điểm đối chiếu.

**Trạng thái: chưa đủ điều kiện nghiệm thu ENV-03.** TV02 đã tự báo cáo Pass; TV03 và TV04 có output Colab T4 thật nhưng chưa có preflight ENV-03 riêng; TV01 chỉ có provenance trong artifact. Bốn nguồn dùng bốn commit khác nhau, chưa có common base được nhóm thống nhất (AC 1). Không chạy lại EDA, training hoặc final test để hoàn thiện task này.

## Cách đọc trạng thái

- **Đã xác minh:** đọc được output/artifact thực tế của phép kiểm tra nêu rõ.
- **Lịch sử/partial:** có bằng chứng liên quan nhưng chưa đủ toàn bộ AC hoặc chưa cùng base/runtime kiểm chứng.
- **Pending:** chưa nhận được bằng chứng; không diễn giải thành Fail hoặc GPU không được cấp.
- **Not available:** chỉ dùng khi runtime thực tế báo tài nguyên/phụ thuộc không sẵn có, kèm giới hạn.

## Bảng bốn thành viên

| Owner | Nguồn và runtime | Import / CPU preflight / contract | GPU | Storage (đọc/ghi artifact) | Trạng thái ENV-03 |
|---|---|---|---|---|---|
| TV01 `nguyenthuylinh05` | Không có log runtime: [notebook ResNet-18](../notebooks/models/03_resnet18.ipynb) được commit không có output. Provenance trong artifact `artifacts/metrics/resnet18_final_test/`: `metrics.json` ghi Python 3.13.18, torch 2.14.1+cu130, Tesla T4, `source_commit` `b5894e9`; `handoff_bundle.json` ghi `80b2498` | Pending: không có log import/CPU preflight | Lịch sử: artifact evaluation ghi Tesla T4; không phải preflight | Lịch sử: artifact và `frozen_run.json` tồn tại; chưa có probe ghi/đọc | **Pending**, cần log của chính TV01 |
| TV02 `Mintori09` | [docs/tasks/ENV-03.md](tasks/ENV-03.md) (tự báo cáo, base `49b7380`): Colab, Tesla T4 15.360 MiB, Python 3.13.18 | Tự báo cáo Pass qua `scripts/train.py` và contract 46 lớp; **không ghi phiên bản torch/torchvision**, không có CPU preflight riêng | Tự báo cáo Pass: `device=cuda`, T4 | Gián tiếp: train/evaluate ghi được artifact; không có probe riêng | **Partial**: TV02 tự xác nhận Pass, thiếu phiên bản torch/torchvision, CPU preflight và log gốc |
| TV03 `TruyenThanhhhh` | [Notebook DenseNet-121](../notebooks/models/05_densenet121.ipynb) (output thật, #145): Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, commit `c13a85f`, working tree CLEAN. Cell kế tiếp `git checkout main && git pull`, nên các cell sau có thể chạy trên commit mới hơn | Pass trên runtime đó: 47 test (`test_densenet121`, `test_training`, `test_checkpoint`) pass, gồm forward/backward; contract `label_dtype torch.int64`. Chưa có CPU smoke riêng | Pass: Tesla T4 14,56 GB, smoke run `device=cuda`, peak 490 MB | Pass gián tiếp: mount Drive nhóm, ghi `environment_setup_densenet121.json`, ghi checkpoint/log trên Drive và đọc lại history; không có probe file nhỏ riêng | **Partial**: đủ bằng chứng runtime; thiếu common base và TV03 xác nhận dòng này |
| TV04 `rishimataro` | [Notebook MobileNetV3](../notebooks/models/06_mobilenetv3.ipynb), setup EXP-07: commit `62c6122`, CLEAN; Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0 | Reload eval-forward CPU trên ảnh train; lịch sử 50 test/model profile tại `98c5d17`. Chưa có CPU smoke tổng hợp riêng | Pass: Tesla T4 14,56 GB, training/benchmark thật; không bảo đảm quota cho runtime sau | Pass gián tiếp: mount Drive, đọc cache, lưu run và reload checkpoint đúng hash; chưa có probe file nhỏ riêng | **Partial**: thiếu log ENV-03 riêng trên common base |

Bốn commit khác nhau (`b5894e9`/`80b2498`, `49b7380`, `c13a85f`, `62c6122`): chưa đáp ứng điều kiện "cùng base commit đã thống nhất" của checklist. Các nguồn trên đều dùng cùng phiên bản Python 3.13.18 và Tesla T4; ba nguồn ghi được phiên bản torch đều là 2.14.1+cu130.

Output EXP-07 của notebook MobileNetV3 đã được commit (#136). Output DenseNet-121 đã được commit (#145).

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

| Hạng mục | Owner | Bằng chứng còn thiếu |
|---|---|---|
| Common base | Cả nhóm (ENV-01 #63, ENV-02 #64 vẫn OPEN) | Thống nhất một SHA, ví dụ `develop` hiện tại; mỗi người chạy preflight trên SHA đó |
| Preflight TV01 | TV01 | Toàn bộ: environment JSON (commit, dirty, Python/torch/torchvision/CUDA), import + CPU smoke, GPU hoặc Not available, probe ghi/đọc JSON nhỏ trên Drive |
| Preflight TV02 | TV02 | Phiên bản torch/torchvision, CPU smoke riêng, probe ghi/đọc và log gốc (stdout hoặc JSON) cho báo cáo tự xác nhận trong `docs/tasks/ENV-03.md` |
| Preflight TV03 | TV03 | Xác nhận dòng của mình; CPU smoke và probe ghi/đọc riêng trên common base; ghi rõ commit sau `git pull main` |
| Preflight TV04 | TV04 | `environment_setup_mobilenetv3.json` từ Drive, CPU/GPU smoke tổng hợp và probe JSON nhỏ trên common base |

Không đánh dấu ENV-03 Done hoặc đóng #65 khi chưa đủ bốn dòng Pass/Not available có log của chính owner. Chưa chạy môi trường của ba owner khác, không tự đóng issue/đổi Project/deadline hoặc merge vào main.
