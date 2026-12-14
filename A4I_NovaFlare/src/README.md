# Thư mục `src/` — Mã Nguồn Lõi Hệ Thống (Core Engine)

## Kiến trúc các Module
- `__init__.py`: Quản lý cấu hình `config.yaml`, khóa biến môi trường `OFFLINE_MODE`, bộ tách từ kỹ thuật công nghiệp.
- `preprocessing.py`: Trích xuất văn bản có cấu trúc từ PDF/DOCX/MD/TXT, bảo toàn bảng biểu Markdown và tự động gọi **RapidOCR** cho các trang PDF Scan.
- `ingest.py`: Chia đoạn theo phân cấp tiêu đề & bảng biểu; xây dựng đồng thời 3 chỉ mục (`FAISS`, `BM25`, `SQLite Suggestions`).
- `retriever.py`: Truy xuất lai **Hybrid Search (Reciprocal Rank Fusion - RRF)** lấy Top 10, sau đó xếp hạng lại bằng **Cross-Encoder Reranker (`fp16` GPU)** lấy Top 3 ngữ cảnh chuẩn nhất.
- `llm_engine.py`: Vận hành mô hình GGUF qua `llama-cpp-python` với 2 chế độ (`accurate`: Short-CoT + GBNF JSON Schema; `fast`: 1-token nhanh), tự động bảo vệ VRAM.
- `evaluate.py`: Đo kiểm toàn trình **Accuracy (%)**, **Latency TB/câu (giây)**, **VRAM thực tế (NVML)** và phân tích lỗi chi tiết.
- `api.py`: Máy chủ REST API **FastAPI** cung cấp `GET /api/health`, `GET /api/documents`, `GET /api/suggest`, `POST /api/predict`, `POST /api/predict_batch`, `POST /api/ingest` và phục vụ giao diện `web/`.
