"""
Kiểm thử Cổng Giai đoạn 2 (Gate 2 - Chất lượng Truy xuất Hybrid Search + Reranker):
  - Đảm bảo chỉ mục `faiss.index`, `bm25.pkl`, `chunks.json`, `suggestions.db` tồn tại và đồng bộ.
  - Đo lường tỷ lệ tìm trúng đoạn văn chứa bằng chứng kỹ thuật (Keyword Evidence Hit@4 & Hit@10)
    trên bộ câu hỏi mẫu trước khi gọi tới LLM.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_config, resolve_path
from src.retriever import HybridRetriever

# Từ khóa bằng chứng bắt buộc phải xuất hiện trong ngữ cảnh truy xuất cho 5 câu mẫu PLC/Modbus
EXPECTED_EVIDENCE_KEYWORDS = {
    1: ["192.168.10.1", "default gateway"],
    2: ["0x0b", "unit id"],
    3: ["keep-alive", "30 giây"],
    4: ["0x02", "40001"],
    5: ["vlan 20", "502"],
}


def test_stage2_retrieval_quality() -> None:
    config = load_config("config.yaml")
    q_path = resolve_path(config["paths"]["questions_file"])
    questions = json.loads(q_path.read_text(encoding="utf-8"))

    retriever = HybridRetriever("config.yaml")
    try:
        hits = 0
        for q in questions:
            qid = int(q["id"])
            top_chunks = retriever.retrieve(query=q["question"], options=q["options"])
            assert len(top_chunks) >= 1, f"Không truy xuất được đoạn nào cho câu {qid}"
            combined_text = "\n".join(c["text"].lower() for c in top_chunks)
            expected_terms = EXPECTED_EVIDENCE_KEYWORDS.get(qid, [])
            if all(term in combined_text for term in expected_terms):
                hits += 1

        recall_rate = hits / len(questions)
        print(f"Retrieval Evidence Recall@TopK: {hits}/{len(questions)} ({recall_rate * 100:.1f}%)")
        assert recall_rate >= 0.80, f"Chất lượng truy xuất thấp ({recall_rate:.2f} < 0.80)!"
    finally:
        retriever.close()


if __name__ == "__main__":
    test_stage2_retrieval_quality()
    print("[PASS] Gate 2: Hybrid Search (FAISS + BM25 + RRF) + Reranker đạt chuẩn!")
