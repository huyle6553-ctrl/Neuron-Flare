# Dàn Ý Slide Thuyết Trình & Demo Bảo Vệ (10 Slides — 7 Phút)
## Đội NovaFlare (`A4I_NovaFlare`) — AI4Industry Challenge 2026

---

### Slide 1: Trang bìa
- **Tiêu đề:** `A4I_NovaFlare` — Hệ thống RAG Sáng Tạo + Dual-LLM Offline (`6.720B < 7.0B`) cho Kỹ thuật Công nghiệp
- **Phụ đề:** Tự thích ứng phần cứng Windows ↔ Linux A30/L40S | 100% Offline | 100% MIT & Apache-2.0
- **Điểm nhấn nhanh (3 thẻ số liệu):** `6.720B < 7.0B` | `70/70 (100.0%)` | `0.74–0.88s/câu` (RTX 5060)

### Slide 2: Bài toán & Thách thức Kỹ thuật Công nghiệp
- Dữ liệu giáo trình scan PDF (271 trang), nhiều bảng thông số dày đặc, công thức điện học, mã khung giao thức Hex (`SD2=68H`, `0x0B`), sơ đồ mạng PLC/SCADA.
- Yêu cầu gắt gao của BTC: `<= 7B` tham số, **100% Offline (`--network none`)**, tốc độ nhanh (15%), độ chính xác cao (70%), vận hành ổn định trên cả **A30 (24GB)** lẫn **L40/L40S (48GB)**.

### Slide 3: Cam kết Tuân thủ Thể lệ & Ngân sách Tham số (`6.720B < 7.0B`)
- Bảng 5 mô hình mở (`VietOCR 0.019B` + `BGE-M3 0.568B` + `BGE-Reranker-v2-M3 0.568B` + `Qwen3-4B 4.022B` + `Qwen2.5-1.5B 1.543B` = **`6.720B`**).
- 100% giấy phép thương mại/nghiên cứu mở (**MIT / Apache-2.0**), kiểm toán tự động bằng `scripts/verify_compliance.py` (`0` Cloud API, `0` file `.gguf` dư thừa).

### Slide 4: Kiến trúc Tổng thể & `AutoHardwareRuntime` (Giai đoạn A)
- Sơ đồ Pipeline 1 mã nguồn duy nhất (`src/runtime.py`):
  - **Linux A30 / L40S:** Tự bật **vLLM BF16** + `enable_prefix_caching=True` + CUDA Graph + Batch 16 + `bge-m3`/`reranker` GPU BF16 (`max_len=2048`), VRAM Guard khóa `util <= 0.72` (**0% OOM**: `19.6/24 GB` A30, `36.9/48 GB` L40S).
  - **Windows / Laptop 8GB:** Tự chuyển **Fast `llama.cpp`** (`logits_all=False` + `llama_get_logits_ith` → tăng tốc bước probe **~10x** xuống `156 ms`, giảm `450 MB` VRAM).
  - **Kho vector `vectors.pt` (`2.09 MB` trên VRAM):** Nhân ma trận cosine `< 2 ms`.

### Slide 5: Đột phá Sáng tạo #1 & #2 — Dữ liệu Sạch & Contextual Retrieval (Giai đoạn B)
- **63 lỗi bảng biểu/công thức OCR** được đối chiếu trực tiếp ảnh PDF gốc để khôi phục chính xác (nêu ví dụ nổi bật: **Bảng 4.12** nhiệt độ Industrial Ethernet `0°C..+60°C` bị OCR hỏng thành `0000.000`, và điện trở `120 Ω` RS-485).
- **Ma trận So sánh 8 Hệ thống Bus Công nghiệp** chuẩn hóa 100% từ giáo trình.
- **Contextual Retrieval (0-LLM-Cost) + Lọc bỏ 34 đoạn nhiễu Mục lục/Danh mục hình vẽ** (lập chỉ mục GPU chỉ `11.40 giây`).

### Slide 6: Đột phá Sáng tạo #3 & #4 — Query Decomposition, Neighbor ±1 & Question-Type Router
- **Query Decomposition:** Tách truy vấn phụ cho câu hỏi so sánh nhiều giao thức/chuẩn, hợp nhất Weighted RRF (`1.0 + 0.55`).
- **Neighbor Chunk Expansion (±1):** Tự động ghép ngữ cảnh liền trước/liền sau cùng mục cho Top-2 đoạn, tránh mất tiêu đề bảng & điều kiện công thức.
- **Question-Type Router (5 nhóm):** Tự nâng ngưỡng an toàn `+3.0` cho câu hỏi **Phủ định / Loại trừ** (*"KHÔNG ĐÚNG"*, *"SAI"*, *"NGOẠI TRỪ"*) nhưng vẫn giữ tĩnh System Prompt để bảo toàn **100% Prefix Caching** trên vLLM.

### Slide 7: Kết quả Thực nghiệm Offline (`70/70 = 100%` — Trước vs. Sau tối ưu)
- Biểu đồ/Bảng so sánh độ trễ:
  - Trước tối ưu: `2.04–2.06s/câu` (`adaptive`), `4.32–4.68s/câu` (`accurate`), Peak VRAM `7.13 GB`.
  - Sau Giai đoạn A + B: **`0.74–0.88s/câu`** (`adaptive`, nhanh hơn **2.5–2.8x** toàn trình, **> 6x** riêng LLM), Peak VRAM **`6.52 GB`**, **`70/70` (`100.00%`)** đúng trên cả 4 bộ đề gồm 25 câu đối kháng mới.

### Slide 8: Độ tin cậy Phòng thi (Giai đoạn C QLoRA & Giai đoạn D Exam Runner)
- **Pipeline QLoRA chống Overfitting (`training/`):** 4-way Cyclic Augmentation cân bằng tuyệt đối `A/B/C/D`, `0%` rò rỉ dữ liệu, gộp thẳng BF16 (`0` tham số phụ).
- **Universal Exam Runner (`scripts/run_exam_submission.py`):** Đọc tự động `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`; chống crash từng dòng; ghi checkpoint nguyên tử (`--resume` trong `0.00s`); xuất sạch `submission.csv` (`0` đáp án lỗi).

### Slide 9: Kịch bản Demo Trực tiếp (90 giây trước BGK)
1. Chạy `python scripts/verify_compliance.py` + `scripts/check_hardware_profile.py` (chứng minh `6.720B <= 7.0B`, Offline, VRAM an toàn A30/L40S).
2. Mở Web UI Offline (`http://127.0.0.1:8000`): gõ không dấu `"may chu scada"` → nhấn **`Tab`** (`0.52 ms` SQLite autocomplete) → bấm Chẩn đoán hiển thị đáp án + giải thích tiếng Việt + trích dẫn trang gốc.
3. Chạy thử 1 câu **Phủ định/So sánh đa giao thức** trong `stageB_adversarial_stress_test.json` để BGK thấy Question-Type Router & Ma trận Bus hoạt động dưới `1 giây`.

### Slide 10: Kết luận & Hỏi đáp (Q&A)
- Hệ thống sẵn sàng 100% Docker `--network none` cho A30/L40S lẫn Windows.
- Bộ 3 giá trị cốt lõi: **An toàn thể lệ tuyệt đối (`6.720B`) — Truy xuất sáng tạo 0-tham-số — Tốc độ & Ổn định đạt chuẩn phòng thi**.
