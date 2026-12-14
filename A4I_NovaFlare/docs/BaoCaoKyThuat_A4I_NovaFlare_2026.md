# BÁO CÁO KỸ THUẬT HỆ THỐNG RAG + DUAL-LLM OFFLINE (`A4I_NOVAFLARE`)
## Cuộc thi AI4Industry Challenge 2026 — FISU Việt Nam & Đại học Công nghiệp Hà Nội

- **Tên đội / Hệ thống:** NovaFlare (`A4I_NovaFlare`)
- **Chủ đề:** Giải quyết tình huống kỹ thuật công nghiệp (Mạng truyền thông công nghiệp, PLC/SCADA, Phần cứng/Phần mềm, An ninh mạng công nghiệp) dạng trắc nghiệm `A/B/C/D`.
- **Chế độ vận hành:** **100% Offline** (`OFFLINE_MODE=1`, Docker `--network none` / `internal: true`, `0` gọi Cloud API).
- **Tổng tham số toàn hệ thống:** **`6.720 tỷ tham số (< 7.000B)`** — **100% giấy phép mở MIT / Apache-2.0**.
- **Phần cứng mục tiêu:** Chung **1 mã nguồn duy nhất** (`AutoHardwareRuntime`) tự thích ứng từ máy phát triển **Windows RTX 5060 (8GB)** đến máy chủ phòng thi **Linux Docker NVIDIA A30 (24GB, `sm_80`)** và **NVIDIA L40 / L40S (48GB, `sm_89`)**.

---

## 1. Tóm tắt Điều hành (Executive Summary)

Trong môi trường công nghiệp thực tế (nhà máy, hệ thống điều khiển phân tán DCS/SCADA, dây chuyền PLC), việc đưa dữ liệu kỹ thuật nhạy cảm lên các dịch vụ LLM đám mây gặp rào cản lớn về bảo mật OT và kết nối mạng. Đội **NovaFlare** xây dựng hệ thống **A4I_NovaFlare** tuân thủ chặt chẽ mọi điều khoản của **AI4Industry Challenge 2026** (Điều 1, 3.1, 3.2, 6, 9, 10) với 4 trụ cột kỹ thuật cốt lõi:

1. **Ngân sách tham số an toàn tuyệt đối (`6.720B < 7.0B` toàn hệ thống):** Kể cả khi cộng gộp toàn bộ thành phần (OCR + Embedding + Reranker + LLM Chính + LLM Kiểm chứng), tổng số tham số vẫn nhỏ hơn `7.0B` và 100% dùng giấy phép **MIT / Apache-2.0**.
2. **Kiến trúc đa nền tảng `AutoHardwareRuntime` (Giai đoạn A):** Tự động chạy **vLLM BF16** (`enable_prefix_caching=True`, CUDA Graph, Parallel Batching 16 câu) với cơ chế **VRAM Guard động chống OOM** trên Linux A30/L40S, và tự chuyển sang **Fast `llama.cpp`** (`logits_all=False` + đọc trực tiếp `llama_get_logits_ith(ctx, -1)`, nhanh gấp **> 6x**) trên Windows/Laptop GPU.
3. **Bộ 4 Đột phá RAG Sáng tạo 0-tham-số (Giai đoạn B):** (i) Làm sạch 63 lỗi OCR đối chiếu trực tiếp ảnh chụp trang PDF gốc & chuẩn hóa **Ma trận So sánh 8 Hệ thống Bus Công nghiệp**; (ii) **Contextual Retrieval** (0-LLM-Cost) & lọc bỏ 34 đoạn nhiễu Mục lục/Danh mục hình vẽ; (iii) **Query Decomposition** thích ứng phần cứng + **Neighbor Chunk Expansion (±1)**; (iv) **Question-Type Router** 5 nhóm chiến lược bảo toàn Prefix Caching, nâng ngưỡng bảo vệ `+3.0` cho câu hỏi **Phủ định / Loại trừ**.
4. **Hiệu năng & Độ tin cậy đã kiểm chứng 100% Offline:** Đạt **`70/70` (`100.00%`)** độ chính xác qua 4 tập kiểm chuẩn độc lập (bao gồm 20 câu siêu khó công thức/khung và 25 câu đối kháng so sánh/phủ định/bảng biểu), tốc độ `adaptive` **`0.74–0.88 giây/câu`** trên RTX 5060 8GB (ước tính `0.15–0.25 giây/câu` trên vLLM A30/L40S), **Peak VRAM `6.52 GB`**, **`0%` lỗi định dạng JSON / crash**.

---

## 2. Tuân thủ Thể lệ & Bảng Ngân sách Tham số (`<= 7.0B`)

Toàn bộ các mô hình trong `A4I_NovaFlare` đều là mô hình trọng số mở công khai, được lưu cục bộ trong `models/` và kiểm toán tự động bằng `scripts/verify_compliance.py`.

| STT | Thành phần | Mô hình sử dụng | Tham số | Giấy phép | Chế độ vận hành (Windows 8GB / Linux A30-L40S) |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | OCR Tiền xử lý *(chỉ Ingest)* | `VietOCR (vgg_seq2seq)` | `0.019B` | MIT | Chạy offline lúc tiền xử lý PDF Scan (`0 MB VRAM` khi thi) |
| 2 | Embedding | `BAAI/bge-m3` | `0.568B` | MIT | `auto`: CPU (Windows 8GB) / GPU BF16 `~1.14 GB` (A30 & L40S) |
| 3 | Cross-Encoder Reranker | `BAAI/bge-reranker-v2-m3` | `0.568B` | Apache-2.0 | `auto`: GPU BF16 (`max_len=1024` Laptop / `2048` A30 & L40S) |
| 4 | LLM Chính (Primary) | `Qwen/Qwen3-4B-Instruct-2507` | `4.022B` | Apache-2.0 | `auto`: Fast `llama.cpp` Q4_K_M / **vLLM BF16** (A30 & L40S) |
| 5 | LLM Kiểm chứng (Verifier) | `Qwen/Qwen2.5-1.5B-Instruct` | `1.543B` | Apache-2.0 | Chạy cùng `llama.cpp`; trên vLLM thay bằng 4-way Cyclic BF16 |
| 6 | Bộ sáng tạo RAG GĐ B | `src/rag_innovations.py` | `0.000B` | Tự phát triển | Quy tắc + Cấu trúc đồ thị liền kề (`< 1 ms`, 0 tham số) |
| — | **TỔNG CỘNG TOÀN HỆ THỐNG** | **5 mô hình mở + RAG 0-param** | **`6.720B`** | **100% Mở** | **ĐẠT NGƯỠNG `<= 7.000B` (dư an toàn `0.280B`)** |

*Kiểm toán pháp y cấp độ tensor (`scripts/verify_compliance.py`):* Đọc trực tiếp header nhị phân của từng tệp trọng số trên đĩa xác nhận `Emb = 567,754,752`, `Rer = 567,755,777`, `Primary GGUF = 4,022,468,096`, `Verifier GGUF = 1,777,088,000` (tổng Runtime đo đĩa kể cả tensor `output.weight` tách rời trong GGUF 1.5B = **`6.9353B <= 7.000B`**; còn trong container `Dockerfile.vllm` trên A30/L40S chỉ đóng gói đúng 3 mô hình = **`5.1580B <= 7.000B`**), **`0` gọi Cloud API**, **`0` file `.gguf` dư thừa**.

---

## 3. Kiến trúc Tổng thể & Tự thích ứng Phần cứng (`AutoHardwareRuntime`)

```mermaid
flowchart TD
    Q["Câu hỏi trắc nghiệm BTC (JSON/JSONL/CSV/XLSX)"] --> NORM["Chuẩn hóa đầu vào normalize_mcq_options()"]
    NORM --> ROUTE["Question-Type Router (5 nhóm chiến lược)"]
    NORM --> DECOMP["Query Decomposition (Đa giao thức / Phủ định)"]
    DECOMP --> HYBRID["Hybrid Search: GPU vectors.pt (<2ms) + BM25Okapi"]
    HYBRID --> RRF["Weighted RRF (1.0 chính + 0.55 phụ) -> Top 12-16"]
    RRF --> RERANK["Cross-Encoder Rerank BGE-v2-M3 (GPU BF16) -> Top 4"]
    RERANK --> EXPAND["Neighbor Chunk Expansion (±1 cùng mục) -> Top 2 mở rộng"]
    EXPAND --> PROMPT["User Prompt + Router Hint (Giữ tĩnh System Prompt cho Prefix Cache)"]
    ROUTE --> PROMPT
    PROMPT --> HW{"AutoHardwareRuntime (src/runtime.py)"}
    HW -->|"Linux A30/L40S (>=18GB)"| VLLM["vLLM BF16 + Prefix Caching + Batch 16 + 4-way Cyclic"]
    HW -->|"Windows / GPU 6-8GB"| LLAMA["Fast llama.cpp (logits_all=False, last-logits ~156ms) + Dual-LLM"]
    VLLM --> OUT["Ép khuôn JSON 100% -> submission.csv / submission.json / API"]
    LLAMA --> OUT
```

### Dự toán VRAM an toàn 0% OOM trên 3 cấu hình triển khai

| Thành phần chiếm VRAM | Windows Dev (RTX 5060 8GB) | Máy thi BTC: NVIDIA A30 (24GB, `sm_80`) | Máy thi BTC: NVIDIA L40 / L40S (48GB, `sm_89`) |
| :--- | :---: | :---: | :---: |
| `BAAI/bge-m3` (Embedding) | `0.00 GB` (CPU) | `1.14 GB` (GPU BF16) | `1.14 GB` (GPU BF16) |
| `BAAI/bge-reranker-v2-m3` (Reranker) | `1.09 GB` (BF16, `len=1024`) | `1.14 GB` (BF16, `len=2048`) | `1.14 GB` (BF16, `len=2048`) |
| Kho vector `vectors.pt` (`1071×1024` BF16) | `0.002 GB` (`2.09 MB`) | `0.002 GB` (`2.09 MB`) | `0.002 GB` (`2.09 MB`) |
| LLM Engine + KV Cache + CUDA Graph | `4.25 GB` (Dual-GGUF `Q4_K_M`) | `17.28 GB` (vLLM BF16, `util<=0.72`) | `34.56 GB` (vLLM BF16, `util<=0.72`) |
| **Tổng VRAM sử dụng / Dung lượng** | **`6.52 / 7.96 GB`** *(thực đo NVML)* | **`19.57 / 24.00 GB`** *(dự phòng +4.43 GB)* | **`36.85 / 48.00 GB`** *(dự phòng +11.15 GB)* |

---

## 4. Phương pháp Xử lý Dữ liệu & 4 Đột phá Sáng tạo RAG (0 Tham số phụ)

### 4.1. Khảo sát 0-Token, Tiền xử lý PDF Scan & Làm sạch Sâu OCR
- **0-Token Profiling (`scripts/inspect_data.py`):** Khảo sát toàn bộ tài liệu đầu vào (`Data-AI4I-Hackathon.pdf`, 271 trang scan giáo trình *Mạng truyền thông công nghiệp* — PGS.TS Hoàng Minh Sơn) xuất `data/catalog_manifest.json` mà không tốn token LLM.
- **Sửa triệt để 63 lỗi công thức & bảng biểu OCR + Dọn nhiễu:** Thông qua đối chiếu trực tiếp từng ảnh chụp trang PDF gốc, đội đã khôi phục 100% các công thức định lượng (`T_s`, `T_MTBF`, định lý Shannon/Nyquist) và các bảng số liệu quan trọng bị OCR phá hỏng như **Bảng 2.2** (RS-232), **Bảng 2.3** (RS-422), **Hình 2.40/2.41** (RS-485 `±1,5V..±5V`, `120 Ω`, `60 mA`), **Bảng 2.7** (IEC 1158-2 MBP), **Bảng 3.1** (AWG), **Bảng 3.2** (Cáp quang SMF/MMF), **Bảng 4.1** (PROFIBUS tốc độ–chiều dài), **Bảng 4.5** (DeviceNet ID), **Bảng 4.9** (cáp Foundation Fieldbus), **Bảng 4.12** (Industrial Ethernet `0°C..+60°C`, `24 VDC` so với Ethernet văn phòng `5°C..+40°C`, `110/220 VAC`).
- **Ma trận So sánh 8 Hệ thống Bus Công nghiệp (`data/raw/industrial_bus_comparison_matrix.md`):** Chuẩn hóa đối chiếu đa chiều (Lớp OSI, chuẩn truyền dẫn, mã hóa bit, truy nhập bus, topology, tốc độ–khoảng cách, số trạm, khung & bảo toàn dữ liệu) giúp trả lời chính xác tuyệt đối các câu hỏi tổng hợp nhiều chương.

### 4.2. Contextual Retrieval (0-LLM-Cost) & Lọc nhiễu đầu sách
- Lọc bỏ `34` đoạn nhiễu từ *Mục lục* và *Danh mục hình vẽ* (chỉ chứa số trang, làm loãng BM25/FAISS), thu gọn kho tri thức tinh khiết xuống `1,071` chunks (`2.09 MB` trong `vectors.pt`).
- Tự động trích xuất thực thể kỹ thuật (`PROFIBUS-DP/PA`, `CAN`, `DeviceNet`, `Modbus`, `INTERBUS`, `AS-i`, `Foundation Fieldbus`, `RS-485`, `IEC 1158-2`, `Bảng/Hình X.Y`) ghép vào tiền tố `search_text` lúc lập chỉ mục mà không làm phình ngữ cảnh nạp vào LLM.
- Tối ưu nạp `bge-m3` (`pytorch_model.bin`) về CPU trước rồi mới `.to(cuda, bfloat16)` giúp khắc phục triệt để lỗi treo CUDA và lập lại toàn bộ chỉ mục trên GPU chỉ trong **`11.40 giây`**.

### 4.3. Query Decomposition thích ứng & Neighbor Chunk Expansion (±1)
- Khi gặp câu hỏi so sánh nhiều giao thức hoặc loại trừ đa thực thể, `decompose_query()` tự sinh truy vấn phụ nhắm thẳng vào Ma trận so sánh và từng thực thể trọng tâm, hợp nhất qua Weighted RRF (`1.0` chính + `0.55` phụ). Trên GPU A30/L40S chạy đủ Dense+BM25 (`< 15 ms`), trên CPU Laptop chạy đủ BM25 + 1 Dense Ma trận để giữ tốc độ truy xuất `~0.4–0.5s`.
- Sau bước Rerank, `expand_chunks_with_neighbors()` tự động gắn thêm ngữ cảnh liền trước/liền sau (`±1`, giới hạn cùng tài liệu & cùng mục) cho Top-2 đoạn điểm cao nhất, bảo đảm không bao giờ mất tiêu đề bảng hay điều kiện áp dụng công thức bị ngắt giữa 2 đoạn.

### 4.4. Question-Type Router & Tối ưu Suy luận `logits_all=False`
- `classify_question_type()` phân loại câu hỏi trong `< 0.1 ms` thành 5 nhóm (`NEGATIVE_ELIMINATION`, `COMPARISON_PROTOCOL`, `TROUBLESHOOT_SCENARIO`, `CALCULATION_FORMULA`, `FACTUAL_SPEC`), chèn chỉ dẫn suy luận chuyên biệt vào **User Prompt** nhằm giữ tĩnh 100% **System Prompt** cho **Prefix Caching** của vLLM.
- Riêng câu hỏi **Phủ định / Loại trừ** (*"KHÔNG ĐÚNG"*, *"SAI"*, *"NGOẠI TRỪ"*), hệ thống tự động nâng ngưỡng tin cậy `+3.0` (lên `6.5`) để buộc suy luận Short-CoT + đối chiếu kỹ cả 4 phương án, triệt tiêu lỗi đảo cực logic.
- Ở tầng `llama.cpp`, chuyển sang `logits_all=False` kết hợp đọc trực tiếp vector logits token cuối qua `llama_get_logits_ith(ctx, -1)` giúp giảm thời gian 1-token probe từ `~1,650 ms` xuống **`~156 ms` (~10x)** và tiết kiệm **`~450 MB` VRAM**.

---

## 5. Kết quả Thực nghiệm & Quy trình Kiểm duyệt Lặp (`OFFLINE_MODE=1`)

Toàn bộ thí nghiệm được đo trực tiếp trên **NVIDIA GeForce RTX 5060 (8GB VRAM)** với biến môi trường `OFFLINE_MODE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`:

| Tập kiểm chuẩn | Chế độ | Độ chính xác | Tốc độ TB (Trước → Sau A+B) | Retriever / LLM | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sample_questions.json` (`N=5`, sự cố PLC/VLAN) | `accurate` | **100.0% (5/5)** | `4.68s` → **`3.16s/câu`** | `0.65s` / `2.51s` | `6.52 GB` |
| `hackathon_textbook_benchmark.json` (`N=20`, 5 chương) | `adaptive` | **100.0% (20/20)** | `2.04s` → **`0.83s/câu`** (**2.5x**) | `0.47s` / `0.36s` | `6.52 GB` |
| `hard_unseen_stress_test.json` (`N=20`, công thức/khung) | `adaptive` | **100.0% (20/20)** | `2.06s` → **`0.74s/câu`** (**2.8x**) | `0.41s` / `0.34s` | `6.52 GB` |
| `stageB_adversarial_stress_test.json` (`N=25`, so sánh/phủ định/bảng) | `adaptive` | **100.0% (25/25)** | **`0.88s/câu`** *(mới)* | `0.52s` / `0.35s` | `6.52 GB` |
| `stageB_adversarial_stress_test.json` (`N=25`, full CoT) | `accurate` | **100.0% (25/25)** | **`3.08s/câu`** *(mới)* | `0.53s` / `2.55s` | `6.54 GB` |
| **Tổng hợp toàn hệ thống (`70` câu độc lập / `95` lượt chấm)** | — | **100.0% (70/70)** | **`0.74–0.88s/câu`** | **`~0.35s` LLM** | **0% OOM / 0% lỗi** |

### Kiểm thử Độ ổn định, QLoRA (Giai đoạn C) & Phòng thi (Giai đoạn D)
- **Stage Gates 1 → 4:** Gate 1 (Data 0-token), Gate 2 (Recall@TopK **`5/5 = 100%`**), Gate 4 (FastAPI 6/6 endpoints + gợi ý phím Tab **`0.52 ms`** + đầu vào `options` dạng List): **PASS 100%**.
- **Giai đoạn C (QLoRA `Qwen3-4B-Instruct-2507`):** Tạo sẵn bộ dữ liệu `train.jsonl` (`224` mẫu cân bằng tuyệt đối `A=56, B=56, C=56, D=56` bằng 4-way Cyclic Permutation) + `val.jsonl` (`14` mẫu tách độc lập `0%` leakage); `train_qlora.py --dry-run` PASS 100% với dự toán `~9.5 GB` VRAM trên A30 (`merge_and_unload` giữ nguyên `6.720B`).
- **Giai đoạn D (`scripts/run_exam_submission.py`):** Kiểm chứng thành công 100% trên định dạng **CSV 4 cột A/B/C/D tách rời** (`4/4 = 100%`), **JSONL options dạng List + 1 dòng lỗi cố ý** (`0` crash, fallback an toàn, `3/3 = 100%` câu hợp lệ) và **`--resume` khôi phục tức thì `0.00s`**.

---

## 6. Giao diện Web 5 Tab On-Premise Doanh Nghiệp, Đóng gói Docker & Hướng phát triển

- **Giao diện Web 5 Tab 100% Offline (`web/` — 0 CDN/font mạng ngoài, đã kiểm duyệt trực quan 0 lỗi Console):**
  1. *Tab 1 — Trắc Nghiệm Kỹ Thuật (Exam):* Smart Autocomplete `< 1ms` phím `Tab`, 4 nút demo nhanh, chế độ mặc định `Adaptive`, huy hiệu `Question-Type Router`, `margin` tin cậy và thẻ `Mở rộng ±1` / `Ma trận Bus`.
  2. *Tab 2 — Trợ Lý Kỹ Thuật Doanh Nghiệp (`POST /api/chat`):* Hỏi–đáp tự do cho kỹ sư vận hành nhà máy có render Markdown an toàn, trích dẫn trang tài liệu gốc và chống bịa đặt.
  3. *Tab 3 — Chấm Đề & Nộp Bài Phòng Thi (`POST /api/predict_upload`):* Nhận trực tiếp `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`, biểu đồ phân bố `A/B/C/D`, tải ngay `submission.csv` + `submission.json`.
  4. *Tab 4 — Kho Tri Thức Doanh Nghiệp (`POST /api/upload_document` & `/api/ingest`):* Tải lên trực tiếp `.pdf/.docx/.md/.txt` nội bộ và tự động OCR + tái lập chỉ mục Contextual Retrieval trên GPU (`~12s`).
  5. *Tab 5 — Hệ Thống & Chốt Docker (A30/L40S):* Hiển thị thanh VRAM thực tế, bảng dự toán 3 mục tiêu GPU, kiểm toán tham số `<= 7.0B`, chứng chỉ 8 cổng Offline và 4 lệnh Docker `--network none` bấm copy 1 click.
- **Đóng gói Docker chuẩn sạch không trùng trọng số:** `Dockerfile.vllm` chỉ COPY đúng 3 mô hình vLLM BF16 (`5.158B`), `Dockerfile` chỉ COPY đúng 4 mô hình Dual-LLM GGUF (`6.72B` HF / `6.935B` GGUF), cả hai đều tích hợp `HEALTHCHECK` Python 100% Offline, kèm `docker-compose.yml` (`internal: true`), script build 1-chạm (`scripts/build_docker_packages.sh` & `.ps1`) và sổ tay `docs/exam_day_runbook.md`.
