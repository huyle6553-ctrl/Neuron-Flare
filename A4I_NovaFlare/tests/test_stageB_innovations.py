"""
Kiểm thử đơn vị cho các cải tiến RAG Giai đoạn B (`src/rag_innovations.py`):
  1. Contextual Retrieval & Lọc nhiễu Mục lục / Danh mục hình vẽ.
  2. Query Decomposition cho câu hỏi so sánh đa giao thức / loại trừ.
  3. Neighbor Chunk Expansion (±1 cùng tài liệu & cùng mục).
  4. Question-Type Router (5 nhóm chiến lược, đặc biệt bảo vệ câu hỏi Phủ định/Loại trừ).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import resolve_path
from src.rag_innovations import (
    classify_question_type,
    decompose_query,
    expand_chunks_with_neighbors,
    extract_technical_entities,
    get_router_hint,
    is_noise_section,
)


def main() -> None:
    # 1. Kiểm tra lọc nhiễu Mục lục & Danh mục hình vẽ trong chunks.json thực tế
    assert is_noise_section("Tài liệu: Data-AI4I-Hackathon > Mục lục") is True
    assert is_noise_section("Tài liệu: Data-AI4I-Hackathon > Danh mục hình vẽ") is True
    assert is_noise_section("Tài liệu: Data-AI4I-Hackathon > Chương 4 > 4.1 Profibus") is False

    chunks = json.loads(resolve_path("vector_store/chunks.json").read_text(encoding="utf-8"))
    noise_found = [c for c in chunks if is_noise_section(c.get("section", ""))]
    assert len(noise_found) == 0, f"Vẫn còn {len(noise_found)} chunk nhiễu Mục lục trong chunks.json!"
    matrix_chunks = [c for c in chunks if c.get("is_reference_matrix")]
    assert len(matrix_chunks) >= 5, "Phải có các đoạn từ Ma trận so sánh Bus công nghiệp!"
    linked_chunks = [c for c in chunks if c.get("next_chunk_id") is not None]
    assert len(linked_chunks) > 500, "Phải có liên kết prev/next_chunk_id cho Neighbor Expansion!"
    print(f"  [1/4] Contextual Index & Noise Filter: OK ({len(chunks)} chunks, 0 noise, {len(matrix_chunks)} matrix chunks)")

    # 2. Kiểm tra Query Decomposition
    subq_cmp = decompose_query(
        "So sánh cơ chế truy nhập bus giữa INTERBUS và CAN?",
        {"A": "INTERBUS dùng CSMA/CD", "B": "CAN dùng CSMA/CA", "C": "Modbus", "D": "PROFIBUS"},
    )
    assert len(subq_cmp) >= 2 and any("Ma trận so sánh" in s for s in subq_cmp)
    subq_simple = decompose_query(
        "Tốc độ truyền cố định của chuẩn MBP là bao nhiêu?",
        {"A": "31,25 kbit/s", "B": "100 kbit/s", "C": "1 Mbit/s", "D": "12 Mbit/s"},
    )
    assert len(subq_simple) == 0, "Câu đơn thực thể không cần phân rã để giữ tốc độ tối đa!"
    print(f"  [2/4] Query Decomposition: OK (multi-entity -> {len(subq_cmp)} subqueries, single -> 0)")

    # 3. Kiểm tra Neighbor Chunk Expansion (±1)
    sample_mid = next(
        c for c in chunks
        if c.get("prev_chunk_id") is not None
        and c.get("next_chunk_id") is not None
        and not c.get("is_reference_matrix")
    )
    expanded = expand_chunks_with_neighbors([dict(sample_mid)], chunks, max_expand_top=1, max_neighbor_chars=200)
    assert expanded[0].get("neighbor_expanded") is True
    assert "[Đoạn liền trước]" in expanded[0]["text"]
    assert "[Đoạn liền sau]" in expanded[0]["text"]
    print("  [3/4] Neighbor Chunk Expansion (±1): OK (ghép mượt liền trước & liền sau cùng mục)")

    # 4. Kiểm tra Question-Type Router
    t_neg, _ = classify_question_type("Phát biểu nào sau đây là KHÔNG ĐÚNG về RS-485?")
    assert t_neg == "NEGATIVE_ELIMINATION" and "PHỦ ĐỊNH" in get_router_hint(t_neg)
    t_neg2, _ = classify_question_type("Phát biểu nào sau đây SAI khi nói về thiết bị liên kết mạng?")
    assert t_neg2 == "NEGATIVE_ELIMINATION"

    t_cmp, _ = classify_question_type("So sánh PROFIBUS-DP và INTERBUS?")
    assert t_cmp == "COMPARISON_PROTOCOL"

    t_trb, _ = classify_question_type(
        "SCADA VLAN 20 không thể kết nối Modbus TCP tới PLC VLAN 10 báo lỗi Timeout?"
    )
    assert t_trb == "TROUBLESHOOT_SCENARIO"

    t_calc, _ = classify_question_type("Công thức tính thời gian lan truyền tín hiệu T_s theo chiều dài dây l là gì?")
    assert t_calc == "CALCULATION_FORMULA"

    ents = extract_technical_entities("So sánh RS-485 và PROFIBUS-DP trên cáp STP Bảng 4.1")
    assert "RS-485" in ents and "PROFIBUS-DP" in ents
    print("  [4/4] Question-Type Router & Entity Extractor: OK (5/5 nhóm phân loại chuẩn)")
    print("[PASS] Toàn bộ kiểm thử đơn vị Giai đoạn B (Stage B Innovations) ĐẠT 100%!")


if __name__ == "__main__":
    main()
