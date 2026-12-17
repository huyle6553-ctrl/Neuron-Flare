# Thư mục `web/` — Giao diện Web Thi đấu 100% Offline (WCAG AAA Light Mode, 0 CDN)

Giao diện tối giản tập trung 100% vào giải đề trắc nghiệm kỹ thuật (HTML5 / CSS3 / Vanilla JS thuần, **0 CDN ngoài, 0 Google Fonts**, mặc định nền sáng dịu mắt, hỗ trợ chuyển `☀️ Sáng / 🌙 Tối` và cỡ chữ `A-/A+`), vận hành mượt mà trong Docker `--network none`:

- **Dán nhanh 1 phát Text hoặc Ảnh (`Ctrl+V` toàn cục & Ô Dán Nhanh):**
  - Tự bảo toàn cấu trúc xuống dòng `\n` từ `text/html` (`</p>`, `</li>`, `</div>`, `<br>`, `</tr>`, `</h1..6>`) khi `text/plain` bị gộp 1 dòng.
  - Tự tách nhãn dính sát (`?A. .B. UTP.D. $A. **A.** (A) a)`), tự nhận diện **12 bố cục** và **Đúng/Sai ẩn (`Implicit True/False`)**.
  - Hỗ trợ kéo-thả / tải trực tiếp `.png`, `.jpg`, `.webp`, `.docx`, `.pdf`, `.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx` — hiển thị & giải toàn bộ nhiều câu ngay tại chỗ.
- **Hiển thị Công thức Toán học & Xác suất Đồng bộ 100%:**
  - Render phân số 2 tầng, số mũ, chỉ số dưới và đủ 7 nhóm ký tự toán học/Hy Lạp bằng CSS/JS thuần (0 CDN).
  - Đồng bộ tuyệt đối đáp án chốt cuối, huy hiệu nguồn kiểm chứng (`Python Sandbox • Verified`, `Decomposed Negation • Verified`, `Binary Y/N • exact_k`, `Position-Swap • Debiased`) và thanh xác suất từng phương án A/B/C/D.
- **Luồng Chỉnh sửa Sạch sau OCR (`POST /api/parse_text`, `Ctrl+Enter`):**
  - Cho phép sửa trực tiếp trong khung văn bản trích xuất hoặc các ô Câu hỏi / A, B, C, D kèm spinner loading rõ ràng; tự động hủy `image_ocr_text` thô cũ để tránh dính nhiễu OCR.
