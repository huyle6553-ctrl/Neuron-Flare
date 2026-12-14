# Sổ Tay Vận Hành Phòng Thi (Exam-Day Runbook) — A4I_NovaFlare
### Cuộc thi AI4Industry Challenge 2026 | Mục tiêu: NVIDIA A30 (24GB) & L40 / L40S (48GB) — 100% Offline

---

## 1. Chuẩn bị TRƯỚC ngày thi (Khi còn Internet)

```bash
# 1. Đóng gói & kiểm thử khóa mạng 1-chạm trên Linux A30/L40S (tự kiểm toán <= 7B + tải BF16 nếu thiếu + build + test --network none + xuất .tar.gz)
bash scripts/build_docker_packages.sh vllm save

# Hoặc trên Windows Docker Desktop (bản Dual-LLM 6.72B chạy mọi GPU >= 8GB):
# .\scripts\build_docker_packages.ps1 -Target llama -ExportTar
```

---

## 2. Kiểm tra Tiền Thi Đấu (Pre-Flight Check — 30 giây đầu nhận máy BTC)

```bash
# Kiểm tra phần cứng GPU thực tế, Compute Capability, VRAM trống & backend tự chọn (khóa mạng --network none)
docker run --rm --gpus all --shm-size=8g --network none \
  ai4industry-novaflare:vllm python scripts/check_hardware_profile.py

# Kiểm tra tuân thủ & tài nguyên Offline bên trong container
docker run --rm --gpus all --shm-size=8g --network none \
  ai4industry-novaflare:vllm python scripts/verify_compliance.py
```

**Kỳ vọng đầu ra trên máy BTC:**
- **NVIDIA A30 (24GB, `sm_80`):** `tier=datacenter_24g`, `backend=vllm`, `Embedding=cuda (BF16)`, `Reranker=cuda (BF16, max_length=2048)`, `Vectors=cuda (< 2ms)`, `util <= 0.72` → tổng VRAM `~19.6 / 24.0 GB` (0% OOM).
- **NVIDIA L40 / L40S (48GB, `sm_89`):** `tier=datacenter_48g`, `backend=vllm`, tổng VRAM `~36.9 / 48.0 GB` (0% OOM).

---

## 3. Chạy Chấm Bộ Đề Private của BTC (1 lệnh duy nhất, hỗ trợ JSON / JSONL / CSV / TSV / XLSX)

Giả sử BTC cấp file đề thi tại `/host/exam/private_test.json` (hoặc `.csv`, `.jsonl`, `.xlsx`) và thư mục xuất bài nộp tại `/host/out`:

```bash
docker run --rm --gpus all --shm-size=8g --network none \
  -v /host/exam:/exam:ro \
  -v /host/out:/out \
  ai4industry-novaflare:vllm \
  python scripts/run_exam_submission.py \
    --input /exam/private_test.json \
    --out-dir /out \
    --mode adaptive \
    --resume
```

**Kết quả tự động xuất trong `/host/out/`:**
1. `submission.csv` (`id,answer` — bảo đảm 100% chỉ gồm `A/B/C/D`, không dòng trống).
2. `submission.json` (`[{"id": ..., "answer": "A/B/C/D", "reasoning": "..."}]`).
3. `submission_audit.json` (báo cáo kiểm định: tổng số câu, `invalid_answers: 0`, phân bố `A/B/C/D`, thời gian, Peak VRAM).

> **Mẹo tốc độ & độ chính xác phòng thi:**
> - `--mode adaptive` (Khuyến nghị mặc định): tự chốt nhanh câu tự tin (`margin >= 3.5`), tự động bật Short-CoT + 4-way Cyclic Permutation cho câu khó và nâng ngưỡng `+3.0` cho câu **Phủ định/Loại trừ**. Tốc độ ước tính trên A30/L40S vLLM Batch 16: **~0.15–0.25 giây/câu** (~20–30 giây cho 100 câu!).
> - `--mode accurate`: nếu thời gian BTC rộng rãi và đề nhỏ (< 100 câu), bật full Short-CoT cho mọi câu (~0.4–0.7 giây/câu trên A30/L40S).
> - Nếu BTC chấm qua **REST API** (`POST /api/predict` hoặc `POST /api/predict_batch`):
>   ```bash
>   docker run --rm --gpus all --shm-size=8g --network none -p 8000:8000 ai4industry-novaflare:vllm
>   ```

---

## 4. Kịch bản Dự phòng Khẩn Cấp (Fallback Plan — 0% Đứng Hình)

| Sự cố có thể gặp trong phòng thi | Cơ chế tự xử lý của `A4I_NovaFlare` |
| :--- | :--- |
| Bộ đề BTC dùng cột `A, B, C, D` riêng hoặc `options` dạng List `["A. ...", ...]` | `scripts/run_exam_submission.py` & `src/api.py` (`normalize_mcq_options`) tự chuẩn hóa 100%. |
| Mất điện / Container bị ngắt giữa chừng | Chạy lại đúng lệnh kèm `--resume`: tự khôi phục từ `exam_checkpoint.json` ghi nguyên tử. |
| Máy BTC cung cấp tài liệu PDF mới bổ sung tại phòng thi | Copy PDF mới vào `data_train/`, chạy `python src/ingest.py` (`~12s` trên GPU) → tự động tái lập chỉ mục Contextual Retrieval + `vectors.pt`! |
| Quên nạp thư mục HF BF16 hoặc `vllm` không tương thích driver | `AutoHardwareRuntime` tự rơi mượt về `llama_cpp` GGUF Q4_K_M (`0.74–0.88s/câu`) mà không cần sửa 1 dòng code nào! |
| Một câu hỏi trong file đề bị lỗi cú pháp / thiếu phương án | Ghi nhận cảnh báo ở `submission_audit.json`, tự điền đáp án hợp lệ dự phòng `A` và tiếp tục chạy các câu còn lại (không crash toàn bộ đề). |
