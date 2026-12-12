## Task và đích tích hợp

- Task ID:
- Issue: Refs #<!-- số issue thật; PR vào develop không dựa vào Closes -->
- Base branch: <!-- develop cho feature/fix/docs; main cho mốc/hotfix -->
- Owner / reviewer đề nghị:
- Phạm vi: <!-- toàn bộ AC hay chỉ một phần; ghi rõ skeleton nếu còn -->

## Vấn đề và hành vi sau thay đổi

<!-- Mô tả cụ thể; input/output hoặc ví dụ trước/sau khi hữu ích. -->

## Hợp đồng và dependency

<!-- API/config/schema/mapping/split/checkpoint bị ảnh hưởng, consumer cần cập nhật.
Dependency đã đạt hoặc còn chờ; không tự đổi assignment/deadline của task. -->

## Kiểm chứng

| Lệnh / phép kiểm tra | Kết quả thật | Bằng chứng / giới hạn |
|---|---|---|
| | | |

<!-- Unit/integration/E2E fixture, coverage đúng scope, Ruff, syntax/config/notebook.
Tài liệu thuần túy chỉ cần kiểm tra phù hợp; không viết test giả cho prose.
CI xanh chưa xác nhận GPU/full training. -->

## Thực nghiệm / dữ liệu (nếu áp dụng)

- Run ID / source commit / environment-device:
- Dataset version / mapping hash / split hash:
- Config resolved / checkpoint / metrics / artifact links:
- Người nhận handoff và cách tái lập:

<!-- Artifact ở Drive/local được cấp quyền phù hợp, không đính kèm credentials,
raw/processed hạn chế phân phối hoặc weights vào Git. Không có run thì ghi không áp dụng. -->

## Checklist trước review

- [ ] Base/branch/Task ID đúng, diff chỉ trong phạm vi task
- [ ] AC có bằng chứng; phần chưa đạt hoặc skip được ghi rõ
- [ ] Test và kiểm tra phù hợp đã chạy; không tuyên bố coverage ngoài scope đo
- [ ] Docs/contract/consumer được cập nhật khi thay đổi
- [ ] Không pretrained, test leakage, dữ liệu/weights lớn hoặc credentials trong diff
- [ ] Notebook JSON hợp lệ, không outputs nhạy cảm hoặc kết quả giả
- [ ] Đã request reviewer khác author và owner liên quan

## Sau merge — owner/reviewer xác nhận

- [ ] Smoke tích hợp trên commit đích và handoff đạt (nếu áp dụng)
- [ ] Task chỉ được đóng / Project Done khi đủ AC; nếu PR một phần thì giữ mở
