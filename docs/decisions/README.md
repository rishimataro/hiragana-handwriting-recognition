# Nhật ký quyết định kiến trúc

Ghi quyết định khi thay contract hoặc ảnh hưởng khả năng so sánh/tái lập. Dùng file `NNNN-ten-quyet-dinh.md` với: trạng thái, ngày, bối cảnh, lựa chọn, lý do, phương án cân nhắc, hệ quả, người xác nhận và tài liệu/test cần cập nhật.

Quyết định scaffold đã nêu trong [ARCHITECTURE.md](../ARCHITECTURE.md): giữ package `src`, shared engine, bốn model độc lập, train from scratch, config tách trách nhiệm, output lớn ngoài Git. Các quyết định ETL subset, split 70/15/15, normalization 0.5, augmentation và dependency versions vẫn chờ nhóm xác nhận; không ghi Accepted cho các đề xuất này.
