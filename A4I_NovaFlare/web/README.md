# Thư mục `web/` — Giao diện Web 5 Tab 100% Offline (WCAG AAA Light Mode, 0 CDN)

Giao diện thuần HTML5 / CSS3 / Vanilla JS (**0 CDN ngoài, 0 Google Fonts**, mặc định nền sáng dịu mắt, hỗ trợ chuyển `☀️ Sáng / 🌙 Tối` & cỡ chữ `A-/A+`) vận hành mượt mà trong Docker `--network none`:

1. **Tab 1 — Trắc Nghiệm Kỹ Thuật (Exam):** Nạp ảnh `Ctrl+V` (OCR Toán học 2D `MFD-1.5 + MFR-1.5` + `VietOCR`) hoặc tải file `.docx/.pdf/.json/.csv/.xlsx`, tách & giải 1 hoặc nhiều câu ngay tại chỗ (hỗ trợ đủ **Chọn 1 đáp án**, **Chọn nhiều đáp án**, **Đúng/Sai**), hiển thị phân số 2 tầng CSS thuần, sửa nhanh sau OCR (`/api/parse_text`, `Ctrl+Enter`) không dính rác cũ.
2. **Tab 2 — Trợ Lý Doanh Nghiệp (Chat):** Hỏi–đáp tự do trên tài liệu nội bộ có trích dẫn nguồn gốc & cơ chế chống bịa đặt (`POST /api/chat`).
3. **Tab 3 — Chấm Đề & Nộp Bài Phòng Thi:** Tải lên trực tiếp `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`, `.docx` (`POST /api/predict_upload`), biểu đồ phân bố `A/B/C/D`, tải ngay **`submission.csv`** và **`submission.json`**.
4. **Tab 4 — Kho Tri Thức Doanh Nghiệp:** Tải lên `.pdf`, `.docx`, `.md`, `.txt` (`POST /api/upload_document`) và tái lập chỉ mục Contextual Retrieval 1-click (`POST /api/ingest`).
5. **Tab 5 — Hệ Thống & Chốt Docker (A30/L40S):** Giám sát VRAM thực tế, kiểm toán pháp y toàn bộ trọng số `~5.23B <= 7.0B` (kể cả OCR/MathOCR), chứng chỉ kiểm toán **9/9 cổng** và lệnh Docker `--network none` bấm copy 1-click.
