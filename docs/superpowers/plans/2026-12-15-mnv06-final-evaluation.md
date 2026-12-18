# MNV-06 / MNV-07: chuẩn bị đánh giá cuối

- Base: `origin/develop` `ec6d7ad`; branch `feature/mnv-06-final-evaluation`.
- Giữ HANDOFF chưa commit của người dùng. Main có VGG-01, sync qua PR chờ xác nhận; không merge/commit/push trong task này.
- Chỉ sửa notebook/helper MobileNetV3, tests và tài liệu; không sửa shared evaluator, registry hoặc model khác.
- Viết test RED cho chặn đánh giá lặp và kiểm tra artifact sai provenance, sau đó triển khai helper notebook tối thiểu.
- Thêm preflight checkpoint EXP-04, freeze hashes trước test, CLI đánh giá một lần, đọc lại artifacts, biểu đồ history và reload trên ảnh train.
- So sánh bằng hai metrics path tường minh; giữ notebook so sánh của TV03 nguyên trạng, hướng dẫn chọn thư mục chỉ chứa hai kết quả cuối.
- Rà soát tài liệu dư thừa, giữ bằng chứng DATA/experiment; cập nhật research, README và HANDOFF.
- Chạy scaffold, compileall, Ruff, pytest/coverage với temp trong artifacts/logs, diff checks và review độc lập.
- Chưa hoàn tất #45/#46 cho tới khi có artifact T4 thật và xác nhận bàn giao. Không tự chạy training, tải dataset, đóng issue hoặc tạo số liệu.
