# A4I_NovaFlare — Hệ thống RAG Sáng Tạo + 2D MathOCR Offline (`~5.23B <= 7.0B`)
### Cuộc thi AI4Industry Challenge 2026 (FISU Việt Nam & Đại học Công nghiệp Hà Nội)

Hệ thống hỏi–đáp trắc nghiệm kỹ thuật công nghiệp (hỗ trợ đầy đủ **3 dạng đề BTC**: `Chọn 1 đáp án`, `Chọn nhiều đáp án`, `Đúng/Sai`) vận hành **100% Offline**, kết hợp **AutoHardwareRuntime**, **OCR Toán học 2D (Detect-Mask-Recognize ONNX)** và **Bộ Cải tiến RAG 0-tham-số** trên **1 mã nguồn duy nhất**:
- **Máy chủ thi đấu BTC (Linux Docker `--network none`, `NOVAFLARE_READONLY=1`):** NVIDIA **A30 (24GB, `sm_80`)** & **L40 / L40S (48GB, `sm_89`)** qua **vLLM BF16** (`enable_prefix_caching=True`, CUDA Graph, Parallel Batching 16 câu, `bge-m3` + `bge-reranker-v2-m3` GPU BF16 `max_length=2048`).
- **Máy phát triển Windows / Laptop GPU (6–8GB VRAM):** NVIDIA **RTX 5060 (8GB)** qua **Fast `llama.cpp`** (`logits_all=False`, Single-LLM `Qwen3-4B` tự động khi bật Math OCR 2D → **`< 0.5s` Retrieval**, Peak VRAM **`<= 6.5 GB`**).

---

## 1. Điểm nhấn Kiến trúc & Kiểm toán Pháp y Tham số (`~5.23B <= 7.0B`, 100% MIT / Apache-2.0)

- **Kiểm toán pháp y toàn bộ trọng số trên đĩa (`scripts/verify_compliance.py` + `scripts/run_full_audit.py` — 9/9 cổng PASS):**
  - Embedding: `BAAI/bge-m3` (`0.568B`, MIT — Auto: GPU BF16 trên A30/L40S, CPU + SHA-256 LRU Cache trên Laptop 6–8GB)
  - Reranker: `BAAI/bge-reranker-v2-m3` (`0.568B`, Apache-2.0 — GPU BF16 `autocast` + Dynamic Padding)
  - Kho Vector GPU: `vector_store/vectors.pt` (`1071×1024` BF16 — chỉ `2.09 MB VRAM`, cosine `< 2 ms`)
  - LLM Chính: `Qwen/Qwen3-4B-Instruct-2507` (`4.022B`, Apache-2.0 — vLLM BF16 / GGUF `Q4_K_M`)
  - OCR & Công thức Toán 2D (Detect-Mask-Recognize 100% Offline):
    - `VietOCR vgg_seq2seq` (`0.019B`, MIT — chạy batch GPU/CPU cho chữ tiếng Việt thuần)
    - `RapidOCR-Det` (`0.002B`, Apache-2.0 — phát hiện hộp chữ Việt)
    - `Pix2Text MFD-1.5` (`0.019B`, MIT — phát hiện hộp công thức nội dòng/độc lập 2D)
    - `Pix2Text MFR-1.5` (`0.029B`, MIT — nhận diện phân số 2 tầng & số mũ `10^-8` sang LaTeX chuẩn)
  - **Bộ cải tiến RAG + Safe Python Math Evaluator (`src/rag_innovations.py`):** **`0.000B` tham số phụ!**
- **4 Đột phá RAG Sáng tạo (Giai đoạn B):**
  1. **Chuẩn hóa Tri thức & Ma trận So sánh 8 Hệ thống Bus Công nghiệp:** Vá tổng cộng **63 lỗi công thức/bảng biểu OCR** đối chiếu trực tiếp ảnh chụp PDF gốc (`Bảng 2.2`, `2.3`, `2.7`, `3.1`, `3.2`, `4.1`, `4.5`, `4.9`, `4.12`, thông số điện áp/trở kết thúc RS-485) và xây dựng `data/raw/industrial_bus_comparison_matrix.md`.
  2. **Contextual Retrieval (0-LLM-Cost) & Lọc nhiễu đầu sách:** Tự động trích xuất thực thể kỹ thuật & tham chiếu `Bảng/Hình` vào ngữ cảnh tìm kiếm, đồng thời lọc bỏ `34` đoạn nhiễu Mục lục / Danh mục hình vẽ (nạp lập chỉ mục GPU BF16 chỉ mất **`11.40s`**).
  3. **Query Decomposition thích ứng phần cứng + Neighbor Chunk Expansion (±1):** Tự động tách truy vấn phụ cho câu hỏi so sánh đa giao thức/loại trừ (trên GPU A30/L40S chạy đủ Dense+BM25 `< 15ms`; trên CPU tối ưu 1 Dense Ma trận + toàn bộ BM25) và mở rộng liền kề ±1 cùng mục cho Top-2 đoạn điểm cao nhất.
  4. **Question-Type Router (5 nhóm chiến lược, bảo toàn Prefix Cache):** Phân loại câu hỏi (`NEGATIVE_ELIMINATION`, `COMPARISON_PROTOCOL`, `TROUBLESHOOT_SCENARIO`, `CALCULATION_FORMULA`, `FACTUAL_SPEC`), tự động nâng ngưỡng an toàn `+3.0` cho câu hỏi **Phủ định/Loại trừ** chống đảo cực logic.

---

## 2. Kết quả Kiểm duyệt Thực nghiệm (`OFFLINE_MODE=1` — RTX 5060 8GB)

| Tập kiểm chuẩn | Chế độ | Độ chính xác | Tốc độ TB | Retriever / LLM | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sample_questions.json` (`N=5`, sự cố thực tế) | `accurate` | **100.0% (5/5)** | **`3.16s/câu`** | `0.65s` / `2.51s` | `6.52 GB` |
| `hackathon_textbook_benchmark.json` (`N=20`, 5 chương) | `adaptive` | **100.0% (20/20)** | **`0.83s/câu`** | `0.47s` / `0.36s` | `6.52 GB` |
| `hard_unseen_stress_test.json` (`N=20`, công thức/khung) | `adaptive` | **100.0% (20/20)** | **`0.74s/câu`** | `0.41s` / `0.34s` | `6.52 GB` |
| `stageB_adversarial_stress_test.json` (`N=25`, so sánh/phủ định/bảng) | `adaptive` | **100.0% (25/25)** | **`0.88s/câu`** | `0.52s` / `0.35s` | `6.52 GB` |
| `stageB_adversarial_stress_test.json` (`N=25`, full CoT) | `accurate` | **100.0% (25/25)** | **`3.08s/câu`** | `0.53s` / `2.55s` | `6.54 GB` |
| **Tổng hợp 4 bộ đề (`N=70` câu độc lập, `95` lượt chấm)** | — | **100.0% (70/70)** | **`0.74–0.88s/câu`** | **`~0.35s` LLM** | **0% OOM / 0% lỗi** |

---

## 3. Hướng dẫn Chạy Nhanh & Đóng gói Docker

### Windows Dev (RTX 5060 8GB)
```powershell
.\.venv_gpu\Scripts\python.exe scripts\check_hardware_profile.py
.\.venv_gpu\Scripts\python.exe scripts\verify_compliance.py
.\.venv_gpu\Scripts\python.exe tests\test_stageB_innovations.py

$env:OFFLINE_MODE='1'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv_gpu\Scripts\python.exe src\evaluate.py --questions data\questions\stageB_adversarial_stress_test.json --mode adaptive
.\.venv_gpu\Scripts\python.exe src\api.py
```

### Linux Docker 100% Offline (NVIDIA A30 24GB / L40 & L40S 48GB)
```bash
# Tải thêm trọng số HF BF16 cho vLLM (chạy 1 lần khi còn mạng)
python scripts/download_models.py --include-hf-bf16

# Build & kiểm tra tiền thi đấu khóa mạng hoàn toàn (--network none)
docker build -f Dockerfile.vllm -t ai4industry-novaflare:vllm .
docker run --rm --gpus all --shm-size=8g --network none ai4industry-novaflare:vllm python scripts/check_hardware_profile.py

# Chấm đề Private BTC đa định dạng (JSON/JSONL/CSV/TSV/XLSX) & xuất submission.csv/json/audit.json
docker run --rm --gpus all --shm-size=8g --network none -v /host/exam:/exam:ro -v /host/out:/out \
  ai4industry-novaflare:vllm python scripts/run_exam_submission.py --input /exam/private_test.json --out-dir /out --mode adaptive --resume
```

- **Sổ tay vận hành phòng thi đầy đủ (A30/L40S + kịch bản dự phòng):** `docs/exam_day_runbook.md`
- **Pipeline QLoRA tùy chọn cho `Qwen3-4B-Instruct-2507` (0% leakage, 4-way Cyclic):** `training/prepare_dataset.py` & `training/train_qlora.py --dry-run`
