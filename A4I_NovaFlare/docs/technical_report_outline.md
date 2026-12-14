# Khung Báo Cáo Kỹ Thuật (Nộp Giai Đoạn 2 — Trọng số 10% Tổng Điểm)
## Tên đội: NovaFlare — AI4Industry Challenge 2026

### 1. Tổng quan Kiến trúc & Cam kết Tuân thủ Thể lệ (`6.720B < 7.0B`)
- **OCR Tiền xử lý (chỉ chạy lúc Ingest):** `VietOCR (vgg_seq2seq)` (`0.019B`, MIT — `0 MB VRAM` khi suy luận).
- **Mô hình Embedding:** `BAAI/bge-m3` (`0.568B`, MIT — `device: auto`: GPU BF16 trên A30/L40S `~1.14 GB VRAM`, CPU trên Laptop 6–8GB; nạp CPU rồi chuyển GPU để tránh lỗi treo `.bin` trên CUDA).
- **Mô hình Reranker:** `BAAI/bge-reranker-v2-m3` (`0.568B`, Apache-2.0 — GPU BF16 trên `sm>=80`, tự mở rộng `max_length=2048` trên A30/L40S).
- **Kho Vector GPU (`vectors.pt`):** Ma trận `1071×1024` BF16 nằm gọn trên VRAM (`2.09 MB`), tìm kiếm cosine `< 2 ms`.
- **LLM Chính (Primary):** `Qwen/Qwen3-4B-Instruct-2507` (`4.022B`, Apache-2.0) — tự động chạy **vLLM BF16** (`Prefix Caching + CUDA Graph + Batch 16`) trên Linux Docker A30/L40S hoặc **Fast `llama.cpp` Q4_K_M** (`logits_all=False` + `llama_get_logits_ith`) trên Windows/GPU 8GB.
- **LLM Kiểm chứng (Verifier):** `Qwen/Qwen2.5-1.5B-Instruct` (`1.543B`, Apache-2.0 — chạy song song trên `llama.cpp`; trên vLLM thay bằng 4-way Parallel Cyclic Permutation trên BF16 để tối đa KV Cache).
- **Tổng số tham số toàn hệ thống:** **`6.720 tỷ tham số (< 7.000B)`** — tuân thủ tuyệt đối Điều 3.2, 100% giấy phép mở **MIT / Apache-2.0** (Điều 10), vận hành **100% Offline** (`OFFLINE_MODE=1`, `--network none`).

### 2. Kiến trúc Đa Nền Tảng Tự Thích Ứng (`src/runtime.py` — Giai đoạn A)
- Tự nhận diện OS, Compute Capability (`sm_80` A30, `sm_89` L40/L40S, `sm_120` RTX 5060), dung lượng VRAM và chọn chính xác `bfloat16`/`float16` cùng backend `vllm`/`llama_cpp`.
- **VRAM Guard chống OOM tuyệt đối:** Tính `gpu_memory_utilization` động theo VRAM còn trống thực tế sau khi PyTorch nạp Embedding/Reranker, khóa trần `<= 0.72` (tổng VRAM sử dụng `19.57 / 24.00 GB` trên A30, `36.85 / 48.00 GB` trên L40S, và `6.52 / 7.96 GB` trên RTX 5060).
- **Chuẩn hóa đầu vào phòng thi (`normalize_mcq_options`):** Hỗ trợ đồng thời `Dict` hoa/thường và `List` 4 phương án, kèm atomic checkpointing ở `/api/predict_batch`.

### 3. Đột phá Xử lý Tri thức & 4 Cải tiến RAG Sáng Tạo 0-Tham-Số (`src/rag_innovations.py` — Giai đoạn B)
1. **Làm sạch Tri thức Sâu & Ma trận So sánh Bus Công nghiệp:** Kiểm định trực tiếp trên ảnh chụp trang PDF gốc để vá tổng cộng **63 lỗi công thức toán / bảng biểu OCR** (`Bảng 2.2`, `2.3`, `2.7`, `3.1`, `3.2`, `4.1`, `4.5`, `4.9`, `4.12`, mức điện áp & trở kết thúc `120 Ω` RS-485), dọn sạch vòng lặp OCR và biên soạn `data/raw/industrial_bus_comparison_matrix.md` chuẩn hóa 100% từ giáo trình.
2. **Contextual Retrieval (0-LLM-Cost) & Lọc nhiễu đầu sách:** Tự động gán tiền tố ngữ cảnh (chương mục, thực thể giao thức/chuẩn, tham chiếu `Bảng/Hình`) vào văn bản lập chỉ mục Embedding & BM25, đồng thời loại bỏ `34` đoạn nhiễu Mục lục / Danh mục hình vẽ (lập chỉ mục toàn kho trên GPU BF16 chỉ mất **`11.40 giây`**).
3. **Query Decomposition thích ứng phần cứng + Neighbor Chunk Expansion (±1):**
   - Tự động phân rã truy vấn phụ cho câu hỏi so sánh đa giao thức hoặc phủ định loại trừ, hợp nhất bằng Weighted RRF (`1.0` chính + `0.55` phụ), tự thích ứng số truy vấn Dense giữa GPU A30/L40S và CPU Laptop.
   - Tự động mở rộng đoạn liền trước/liền sau (`±1`, cùng tài liệu & cùng mục) cho Top-2 đoạn điểm Rerank cao nhất để không bao giờ mất tiêu đề bảng hoặc điều kiện công thức bị cắt giữa 2 trang.
4. **Question-Type Router (5 nhóm chiến lược, bảo toàn 100% Prefix Caching):**
   - Phân loại nhanh `< 0.1 ms` thành `NEGATIVE_ELIMINATION`, `COMPARISON_PROTOCOL`, `TROUBLESHOOT_SCENARIO`, `CALCULATION_FORMULA`, `FACTUAL_SPEC` và chèn chỉ dẫn chuyên biệt vào User Prompt (giữ nguyên System Prompt cho Prefix Caching của vLLM).
   - Tự động nâng ngưỡng độ tin cậy `+3.0` đối với câu hỏi **Phủ định / Loại trừ** (`KHÔNG ĐÚNG`, `SAI`, `NGOẠI TRỪ`) để buộc kiểm tra kỹ từng phương án, chống đảo cực logic.

### 4. Kết quả Thực nghiệm Kiểm Duyệt Lặp (RTX 5060 8GB — `OFFLINE_MODE=1`)
- **Kiểm toán tuân thủ (`scripts/verify_compliance.py`):** **ĐẠT** (`6.720B <= 7.0B`, `0` vi phạm Cloud API, `0` file `.gguf` dư thừa).
- **Kiểm thử tự động:** Gate 1 (Data), Gate 2 (Retrieval Recall **`5/5 = 100%`**), Stage B Unit Tests (`4/4`), Gate 4 (FastAPI 6/6 endpoints + `/api/suggest` **`0.52 ms`** + List-format options): **ALL PASS 100%**.
- **Độ chính xác & Tốc độ thực đo trên `70` câu độc lập (`95` lượt chấm qua 4 bộ đề):**
  - Bộ tình huống sự cố PLC / Modbus TCP / VLAN (`N = 5`, `accurate`): **`100.00%` (`5/5`)**, TB **`3.16s/câu`** (`Ret: 0.65s | LLM: 2.51s`).
  - Bộ kiểm chuẩn 5 chương giáo trình (`N = 20`, `adaptive`): **`100.00%` (`20/20`)**, TB **`0.83s/câu`** (`Ret: 0.47s | LLM: 0.36s`, tổng `16.97s`).
  - Bộ **20 câu siêu khó công thức & khung** (`hard_unseen_stress_test.json`, `adaptive`): **`100.00%` (`20/20`)**, TB **`0.74s/câu`** (`Ret: 0.41s | LLM: 0.34s`, tổng `15.30s`).
  - Bộ **25 câu đối kháng Giai đoạn B** (`stageB_adversarial_stress_test.json` — so sánh đa giao thức, câu phủ định, bảng OCR vừa vá):
    - Chế độ `adaptive`: **`100.00%` (`25/25`)**, TB **`0.88s/câu`** (`Ret: 0.52s | LLM: 0.35s`, tổng `22.39s`).
    - Chế độ `accurate`: **`100.00%` (`25/25`)**, TB **`3.08s/câu`** (`Ret: 0.53s | LLM: 2.55s`).
  - **Tổng hợp toàn bộ (`N = 70` câu độc lập / `95` lượt chấm):** **`100.00%` (`70/70` đúng, `0` câu sai)**, **`0%` lỗi JSON / crash**, **Peak VRAM `6,675 – 6,692 MB` (`6.52 GB`)**.
