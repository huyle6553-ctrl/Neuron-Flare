# Thư mục `scripts/` & `tests/` & `docs/`

## Danh sách Script trong `scripts/`
- `setup_env_d_drive.py`: Cài đặt môi trường ảo Python 3.12 + CUDA hoàn toàn bên trong `d:\A4I_NovaFlare` (không chiếm ổ `C:`).
- `inspect_data.py`: Khảo sát siêu dữ liệu PDF/DOCX **0-token** (số trang, mục lục, tỷ lệ trang chữ gốc/trang scan, số bảng) → xuất `data/catalog_manifest.json`.
- `download_models.py`: Tải đầy đủ bộ mô hình theo profile đang chọn (`< 5B` hoặc `7B`) về `models/` để chạy 100% Offline.
- `verify_compliance.py`: Kiểm tra tự động tổng số tham số (`< 5B` / `≤ 7B`) và chạy thử nghiệm ngắt mạng hoàn toàn (`OFFLINE_MODE=1`).
