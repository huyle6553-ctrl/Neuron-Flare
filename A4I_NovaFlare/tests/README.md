# Thư mục `tests/` — Kiểm Thử Cổng Chất Lượng (Stage Gate Tests)

- `test_stage1_data.py`: Kiểm tra `catalog_manifest.json` và chất lượng trích xuất văn bản/bảng biểu ở `data/processed/`.
- `test_stage2_retrieval.py`: Đo lường độc lập chất lượng truy xuất (`Recall@3`, `Recall@10`, `MRR`) của FAISS + BM25 + Reranker trước khi đưa vào LLM.
- `test_stage4_api.py`: Kiểm thử toàn bộ các endpoint `GET`/`POST` của FastAPI và tốc độ phản hồi gợi ý `< 20 ms`.
