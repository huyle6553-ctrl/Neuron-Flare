# A4I_NovaFlare — Hệ thống RAG Công nghiệp + 2D MathOCR Offline (`5.23B <= 7.0B`)
### Cuộc thi AI4Industry Challenge 2026 (FISU Việt Nam & Đại học Công nghiệp Hà Nội)

Hệ thống hỏi–đáp trắc nghiệm kỹ thuật công nghiệp (hỗ trợ đầy đủ **3 dạng đề BTC**: `Chọn 1 đáp án`, `Chọn nhiều đáp án`, `Đúng/Sai` hiện & ẩn) vận hành **100% Offline** (`OFFLINE_MODE=1`, Docker `--network none`, **0 CDN**, **0 Cloud API**, **0 Hardcoding**), chạy đồng nhất trên **1 mã nguồn duy nhất**:
- **Máy chủ thi đấu BTC (Linux Docker `--network none`, `NOVAFLARE_READONLY=1`):** NVIDIA **A30 (24GB, `sm_80`)** & **L40 / L40S (48GB, `sm_89`)** qua **vLLM BF16** (`gpu_memory_utilization <= 0.72`, Prefix Caching, CUDA Graph, Parallel Batching 16 câu, `bge-m3` nạp CPU → `.to('cuda', bfloat16)`, `bge-reranker-v2-m3` GPU BF16 `max_length=2048`).
- **Máy phát triển Windows / Laptop GPU (8GB VRAM):** NVIDIA **RTX 5060 (8GB, `sm_120`)** qua **Fast `llama.cpp`** (`logits_all=False`, `llama_get_logits_ith(ctx, -1)`, Single-LLM `Qwen3-4B`, Peak Total VRAM **`5.55–5.69 GB <= 6.5 GB`**, AppDelta **`4.38–4.50 GB`**).

---

## 1. Kiến trúc Tổng thể 5 Tầng (Generalization-First • 0 Hardcoding)

1. **Tầng 1 — Chuẩn hóa Ngôn ngữ & Toán học Trung tâm (`src/math_normalizer.py`):**
   - Áp dụng thống nhất cho **100% đầu vào** (`Ctrl+V` HTML/Text, file `.docx/.pdf/.xlsx/.json/.csv`, OCR ảnh): phân tích `\frac{A}{B}` lồng nhau bằng bộ đếm ngoặc cân bằng (stack-based), xử lý `{,}` thập phân, gỡ lệnh LaTeX thừa (`\min`/`\max`/`\log`/`\ln`/`\sin`/`\cos`), bảo toàn ngoặc tập hợp `{...}`.
   - Phủ trọn **7 nhóm ký tự toán học & khoa học** + **4 quy tắc chống trùng lặp thị giác (Visual Ambiguity)**, kèm hàng rào tuyệt đối: **không đổi `—`/`–` thành `→`** và **không biến từ viết tắt in hoa (`HD`, `CRC`, `STP`, `ACK`, `TCP`) thành chỉ số dưới**.
2. **Tầng 2 — Pipeline Thị giác, 2D MathOCR & Bộ Tách 12+ Bố cục (`src/multimodal_input.py`):**
   - Khôi phục ảnh bất biến ánh sáng/góc nghiêng: **Gray-World White Balance** → **LAB CLAHE** (cấm `cv2.erode`) → **Horizontal Projection Profile Auto-Deskew** (`-18°..+18°`, sai số `< 1.0°`) → **Per-Box Polarity**.
   - Lọc hình học cột nút radio/checkbox (`○`, `●`, `□`, `•`) & cắt sạch badge trần `A/B/C/D`; **Smart Gating** (`< 2.5s` cho ảnh thuần chữ); tách ngang trái–phải sạch quanh hộp `MFD-1.5` (không để `VietOCR` đọc xuyên mask) + đọc nguyên crop liên tục cho phương án inline + tách phân số 2 tầng khi thực sự có vạch ngang `>= 60%` bề rộng & `<= 15%` chiều cao.
   - Bộ tách đầu vào thống nhất: **`split_glued_options`** chạy trước `math_normalizer` (tách `?A.`, `.B.`, `UTP.D.`, `$A.`, `**A.**`, `(A)`, `a)`, `1..4` kèm guard chống `U.S.A.`, `e.g.`, `802.1Q`, `DP-V1`, `trạm A.`), phủ trọn **12 bố cục** (lưới 2×2 chữ Z/N, 1 cột nhiều dòng, inline, phục hồi 1 nhãn khuyết, nhiều câu nối tiếp) + **Nhận diện Đúng/Sai ẩn (`Implicit True/False`)** + **Cross-Option Consensus** + sửa `1↔I` mã chuẩn kỹ thuật + Fuzzy SI Units (`Levenshtein <= 2`).
3. **Tầng 3 — Hybrid RAG Siêu tốc & Per-Option Evidence Packing (`src/retriever.py`, `src/ingest.py`):**
   - **FAISS / GPU `vectors.pt` BF16 (`< 2ms`) + BM25Okapi + Weighted RRF + Contextual Retrieval (0-LLM-Cost) + Neighbor Chunk Expansion (±1)**.
   - 1 lượt `bge-m3.encode(batch)` duy nhất + **SHA-256 LRU Cache**; `bge-reranker-v2-m3` dùng `torch.inference_mode()` + **Dynamic Padding** với ngân sách ứng viên thích ứng (`6` thuần tính toán / `12` Fast-Adaptive / `16` Accurate-Multi).
   - **Per-Option Evidence Packing:** Tự động truy xuất **Top-2 bằng chứng riêng `(question + opt_i)`** đặt lên đầu prompt cho câu **Nhiều đáp án**, **Phủ định**, **So sánh/Bảng**, và **phương án dài (`avg_len > 55` ký tự)**.
4. **Tầng 4 — Suy luận Đa dạng Câu hỏi & Tính toán Tất định (`src/llm_engine.py`, `src/rag_innovations.py`):**
   - **Nhánh Tính toán (`CALCULATION_FORMULA`) — Khóa cứng Safe Python Math Sandbox:** Bắt buộc chạy ở mọi chế độ (`Fast`/`Adaptive`/`Accurate`), sinh code Python ngắn chạy trong AST sandbox cô lập (`math` + bitwise/XOR, timeout `0.5s`, `+0.000B`), kiểm tra tự sửa biến đầu vào bị bỏ quên, sau đó chốt cứng bằng **Deterministic Numeric Alignment** (dung sai `< 1.5%`, chuẩn hóa SI, thanh xác suất `99%`).
   - **Nhánh Phủ định (`NEGATIVE_ELIMINATION`) — Decomposed Negation:** Kiểm định độc lập Đúng/Sai từng phương án kèm `evidence_per_option[i]` (`m_i = logit(Đúng) - logit(Sai)`), chọn `argmin(m_i)` và cập nhật xác suất `softmax(-m_i / T)` (có CoT tie-break khi tranh chấp sát).
   - **Nhánh Nhiều đáp án (`multi_choice`) — Chống thiên kiến loại cực đoan:** Prompt đánh giá trung lập + `evidence_per_option[i]` ở đầu prompt, hỗ trợ ràng buộc `exact_k`, và **Position-Debiased Label-Swap** cho vùng tranh chấp (`|m_i| < 3.5` hoặc `< 2` ý được chọn), không bao giờ trả rỗng.
   - **Nhánh Đúng/Sai (`true_false`) & Lý thuyết (`single_choice`):** 1-token logit + Position-Swap khử thiên kiến chọn "Đúng" + Dual-LLM / 4-way Cyclic Permutation; đồng bộ tuyệt đối `option_scores` ở 100% nhánh.
5. **Tầng 5 — Giao diện Web Tối giản Thi đấu & Đóng gói Docker (`web/`, `src/api.py`, `Dockerfile*`):**
   - Web UI thuần HTML5/CSS3/Vanilla JS (**0 CDN**, bảo toàn `\n` từ `text/html` khi `Ctrl+V`, hỗ trợ dán 1 phát Text/Ảnh hoặc tải `.docx/.pdf/.json/.csv/.xlsx`, chỉnh sửa sau OCR sạch không dính rác cũ).

---

## 2. Kiểm toán Pháp y Trọng số (`5.2318B <= 7.0B`, 100% MIT / Apache-2.0)

| Vai trò | Mô hình cục bộ (trong Container) | Tham số | Giấy phép | Thiết bị mặc định |
| :--- | :--- | :---: | :---: | :--- |
| Embedding | `BAAI/bge-m3` | `0.568B` | MIT | GPU BF16 (A30/L40S) / CPU + LRU Cache (8GB) |
| Reranker | `BAAI/bge-reranker-v2-m3` | `0.568B` | Apache-2.0 | GPU BF16 (`max_len=2048` / `1024`) |
| Primary LLM | `Qwen/Qwen3-4B-Instruct-2507` | `4.022B` | Apache-2.0 | vLLM BF16 (A30/L40S) / GGUF `Q4_K_M` (8GB) |
| OCR Tiếng Việt | `VietOCR vgg_seq2seq` + `RapidOCR-Det` | `0.021B` | MIT / Apache-2.0 | GPU batch / CPU fallback |
| OCR Công thức 2D | `Pix2Text MFD-1.5` + `MFR-1.5` (ONNX) | `0.048B` | MIT | CPU ONNX (Smart-Gated) |
| RAG / Sandbox / Normalizer | Thuật toán Python/OpenCV/AST thuần | **`+0.000B`** | MIT | CPU |
| **Tổng cộng trong Container** | **Kiểm toán pháp y mọi file trọng số** | **`5.2318B <= 7.0B`** | **100% Mở** | **9/9 Cổng Kiểm toán PASS** |

---

## 3. Kết quả Kiểm duyệt Thực nghiệm (`OFFLINE_MODE=1` — RTX 5060 8GB)

| Tập kiểm chuẩn | Độ chính xác | Tốc độ TB | Retriever / LLM | Peak Total VRAM (AppDelta) |
| :--- | :---: | :---: | :---: | :---: |
| `sample_questions.json` (`N=5`, sự cố thực tế) | **100.00% (5/5)** | **`0.94s/câu`** | `0.63s` / `0.31s` | `5.55 GB` (`4.38 GB`) |
| `hackathon_textbook_benchmark.json` (`N=20`, 5 chương) | **100.00% (20/20)** | **`0.93s/câu`** | `0.44s` / `0.49s` | `5.55 GB` (`4.38 GB`) |
| `hard_unseen_stress_test.json` (`N=20`, công thức/khung) | **100.00% (20/20)** | **`1.59s/câu`** | `0.32s` / `1.26s` | `5.55 GB` (`4.38 GB`) |
| `stageB_adversarial_stress_test.json` (`N=25`, so sánh/phủ định/bảng) | **100.00% (25/25)** | **`1.46s/câu`** | `0.41s` / `1.06s` | `5.55 GB` (`4.38 GB`) |
| **Tổng hợp 70 câu độc lập (`adaptive`)** | **100.00% (70/70)** | **`1.31s/câu`** | **`0.41s` / `0.90s`** | **`5.55 GB` (`4.38 GB`)** |
| `Sample-AI4I-Hackathon.docx` (`N=10`, đủ 3 dạng đề BTC) | **100.00% (10/10)** | **`1.38s/câu`** | End-to-End API | `5.69 GB` (`4.50 GB`) |
| Ảnh chụp khó (6 ảnh nghiêng 10–14° / ám vàng + nền tối badge vàng) | **100.00% (7/7)** | `1.6s–4.5s` | Auto-Deskew + 2D OCR | `<= 5.7 GB` (0% OOM) |

---

## 4. Hướng dẫn Chạy Nhanh 1 Lệnh & Kiểm thử Đầy đủ

### Windows (RTX 5060 8GB — 100% Offline)
- **Mở Web UI 1-click:** Chạy trực tiếp file [`START_WEB_UI.bat`](START_WEB_UI.bat) → tự mở `http://127.0.0.1:8000`.
- **Chạy trọn bộ Kiểm thử & Kiểm toán 9/9:**
```powershell
$env:OFFLINE_MODE='1'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv_gpu\Scripts\python.exe scripts\test_math_normalizer.py
.\.venv_gpu\Scripts\python.exe scripts\test_option_parser.py
.\.venv_gpu\Scripts\python.exe scripts\test_generalization.py
.\.venv_gpu\Scripts\python.exe scripts\run_full_audit.py
```

### Linux Docker 100% Offline (`--network none`, A30 24GB / L40S 48GB)
```bash
# 1. Chạy trực tiếp bằng docker-compose (cổng 9000:8000, GPU_ID mặc định 0)
docker compose up -d

# 2. Build & chạy độc lập bản GGUF đa năng (8GB–48GB) hoặc vLLM BF16 (A30/L40S) khóa mạng hoàn toàn
docker build -f Dockerfile -t ai4industry-novaflare:latest .
docker run --rm --gpus all --shm-size=8g --network none -p 9000:8000 ai4industry-novaflare:latest

# Bản vLLM BF16 tốc độ cao (cần chạy `python scripts/download_models.py --include-hf-bf16` trước khi build)
docker build -f Dockerfile.vllm -t ai4industry-novaflare:vllm .
docker run --rm --gpus all --shm-size=8g --network none -p 9000:8000 ai4industry-novaflare:vllm

# 3. Chấm đề Private BTC đa định dạng (.docx/.pdf/.json/.jsonl/.csv/.tsv/.xlsx) & xuất submission.csv
docker run --rm --gpus all --shm-size=8g --network none -v /host/exam:/exam:ro -v /host/out:/out \
  ai4industry-novaflare:vllm python scripts/run_exam_submission.py --input /exam/private_test.json --out-dir /out --mode adaptive --resume
```
