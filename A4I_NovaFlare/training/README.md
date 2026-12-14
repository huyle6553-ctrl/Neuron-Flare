# Thư mục `training/` — Pipeline Tinh chỉnh QLoRA An Toàn (`Qwen3-4B-Instruct-2507`, 4.022B Apache-2.0)

## Nguyên tắc tuân thủ & chống Overfitting
- **Không tăng tham số:** LoRA adapter (`r=16, alpha=32`) được gộp hoàn toàn (`merge_and_unload`) về trọng số gốc `Qwen3-4B-Instruct-2507` (`4.022B`) → tổng hệ thống giữ nguyên **`6.720B < 7.0B`**.
- **0% rò rỉ dữ liệu (Leak-Free Group Split):** `training/prepare_dataset.py` tách độc lập `train` / `val` **TRƯỚC** khi áp dụng tăng cường **4-way Cyclic Option Permutation** trên `train`.
- **Chỉ áp dụng khi thật sự cải thiện:** Chỉ thay thế base model nếu độ chính xác trên tập `val.jsonl` độc lập tăng rõ rệt (`>= +2%`) mà không giảm khả năng tổng quát hóa.

## Quy trình chạy (trên Linux A30 24GB / L40S 48GB)
```bash
# 1. Tạo dữ liệu ChatML đồng bộ 100% với prompt Giai đoạn B (Question-Type Router + HybridRetriever)
python training/prepare_dataset.py

# 2. Kiểm định dữ liệu & dự toán VRAM trước khi chạy (Dry-Run)
python training/train_qlora.py --dry-run

# 3. Huấn luyện QLoRA 4-bit NF4 -> gộp trực tiếp ra BF16 sẵn sàng cho vLLM A30/L40S
python training/train_qlora.py --engine hf_peft --epochs 2 --output-dir models/qwen3-4b-instruct-2507-hf
```
