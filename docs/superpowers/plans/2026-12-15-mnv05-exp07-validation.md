# MNV-05 EXP-07 — validation-only extension

- Base `62c6122` trên nhánh EXP-07 riêng; phụ thuộc PR #116 chưa merge vào develop. Giữ nguyên notebook outputs/test EXP-04 đã báo cáo.
- TDD: test compose config chỉ khác epochs=60, cosine T_max=60, patience=10; kiểm tra cell tạo config đúng YAML và cell train dùng output riêng, không resume/evaluate.
- Thêm config EXP-07 và mục 9 trong notebook: prepare config → train/validation → summary/history.
- Pin engine Colab vào commit đã xuất bản `62c6122`; prepare cell tạo experiment YAML ngoài checkout để chạy được trước khi config mới được push.
- Không sửa shared training/evaluation, không chạy training/GPU/test set local, không commit/push khi chưa được yêu cầu.
- Kiểm tra tests, scaffold, compileall, Ruff, diff; xác nhận hash artifact test/config EXP-04 và cell outputs cũ không đổi. Cập nhật research/HANDOFF với trạng thái chưa chạy EXP-07.
