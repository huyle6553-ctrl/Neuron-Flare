"""
Kiểm thử Cổng Giai đoạn 4 (Gate 4 - Giao diện Web, Gợi ý Phím Tab & REST API):
  - Kiểm chứng toàn bộ các route handler & Pydantic schema của FastAPI (`src/api.py`):
      1. `GET /` (giao diện HTML Offline `web/index.html`)
      2. `GET /api/health` (ngân sách tham số < 5B, GPU VRAM, trạng thái Offline)
      3. `GET /api/documents` (báo cáo danh mục giáo trình 0-token)
      4. `GET /api/suggest` (hỗ trợ gõ có dấu & không dấu tiếng Việt, sinh `ghost_suffix` phím Tab < 20ms)
      5. `POST /api/predict` (suy luận đơn chính xác kèm trích dẫn nguồn)
      6. `POST /api/predict_batch` (chấm hàng loạt bộ đề chế độ siêu tốc `fast`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_config, resolve_path
from src.api import (
    BatchPredictRequest,
    EnterpriseChatRequest,
    PredictRequest,
    enterprise_chat,
    get_documents_catalog,
    get_health,
    get_system_audit,
    predict_batch,
    predict_single,
    serve_web_ui,
    service,
    suggest_questions,
)


def test_stage4_all_endpoints() -> None:
    config = load_config("config.yaml")
    sample_qs = json.loads(resolve_path(config["paths"]["questions_file"]).read_text(encoding="utf-8"))

    service.initialize()
    try:
        # 1. Trang giao diện chính
        ui_resp = serve_web_ui()
        ui_html = Path(ui_resp.path).read_text(encoding="utf-8")
        assert "A4I NovaFlare" in ui_html
        print("  [1/6] GET / (Web UI Offline) -> OK (index.html sẵn sàng)")

        # 2. Health & Ngân sách tham số < 5B
        h_data = get_health()
        assert h_data["ready"] is True
        assert h_data["parameter_budget"]["within_safe_budget"] is True
        print(
            f"  [2/6] GET /api/health -> Tham số {h_data['parameter_budget']['total_system_billion']}B "
            f"/ {h_data['parameter_budget']['budget_limit_billion']}B, Chunks={h_data['indexed_chunks']}"
        )

        # 3. Danh mục giáo trình 0-token
        d_data = get_documents_catalog()
        assert d_data["total_documents"] >= 1
        print(f"  [3/6] GET /api/documents -> {d_data['total_pages']} trang (0-token manifest)")

        # 4. Gợi ý câu hỏi thông minh (gõ không dấu 'may chu scada' vẫn khớp câu hỏi có dấu!)
        s_data = suggest_questions(q="may chu scada", limit=5)
        assert len(s_data["suggestions"]) >= 1
        assert len(s_data["ghost_suffix"]) > 5, "Phải sinh được ghost_suffix cho phím Tab!"
        assert s_data["latency_ms"] < 50.0
        print(
            f"  [4/6] GET /api/suggest?q='may chu scada' -> {len(s_data['suggestions'])} gợi ý "
            f"trong {s_data['latency_ms']}ms | Tab Ghost='{s_data['ghost_suffix'][:42]}...'"
        )

        # 5. Suy luận đơn POST /api/predict (chế độ accurate)
        first_q = sample_qs[0]
        req_single = PredictRequest(
            question=first_q["question"],
            options=first_q["options"],
            mode="accurate",
        )
        p_data = predict_single(req_single)
        assert p_data["answer"] in {"A", "B", "C", "D"}
        assert len(p_data["citations"]) >= 1
        print(
            f"  [5/6] POST /api/predict (accurate) -> Answer={p_data['answer']} "
            f"(Gold={first_q['answer']}) trong {p_data['latency_ms']}ms"
        )

        # 6. Chấm hàng loạt POST /api/predict_batch (chế độ fast trên toàn bộ 5 câu mẫu)
        req_batch = BatchPredictRequest(questions=sample_qs, mode="fast")
        b_data = predict_batch(req_batch)
        assert b_data["total_questions"] == len(sample_qs)
        print(
            f"  [6/6] POST /api/predict_batch (fast, {b_data['total_questions']} câu) -> "
            f"Accuracy={b_data['accuracy_percent']}%, TB={b_data['avg_time_per_question_sec']}s/câu"
        )

        # 6b. Kiểm chứng chuẩn hóa đầu vào linh hoạt (options dạng List 4 phần tử thay vì Dict)
        opts_list = [f"{k}. {first_q['options'][k]}" for k in ("A", "B", "C", "D")]
        req_list = PredictRequest(question=first_q["question"], options=opts_list, mode="fast")
        p_list = predict_single(req_list)
        assert p_list["answer"] == first_q["answer"]
        print(
            f"  [6b]  POST /api/predict (list-format options) -> Answer={p_list['answer']} "
            f"trong {p_list['latency_ms']}ms (ĐẠT)"
        )

        # 7. Kiểm chứng Trợ lý Doanh nghiệp POST /api/chat & Kiểm toán GET /api/system_audit
        chat_res = enterprise_chat(
            EnterpriseChatRequest(
                question="Nhiệt độ làm việc và nguồn cấp của Industrial Ethernet theo Bảng 4.12 là bao nhiêu?",
                max_tokens=200,
            )
        )
        assert chat_res["grounded"] is True and len(chat_res["answer_text"]) > 20
        assert len(chat_res["citations"]) >= 1
        print(
            f"  [7/8] POST /api/chat (Enterprise Assistant) -> grounded={chat_res['grounded']}, "
            f"rerank={chat_res['retrieval_confidence']} trong {chat_res['latency_ms']}ms"
        )

        audit_res = get_system_audit()
        assert audit_res["parameter_budget"]["within_7b_rule"] is True
        assert audit_res["measured_disk_params"]["within_7b_measured"] is True
        assert len(audit_res["forbidden_api_violations"]) == 0
        print(
            f"  [8/8] GET /api/system_audit -> HF={audit_res['parameter_budget']['total_system_billion']}B | "
            f"DiskGGUF={audit_res['measured_disk_params']['measured_runtime_dual_billion']}B <= 7.0B (ĐẠT)"
        )
    finally:
        service.shutdown()


if __name__ == "__main__":
    test_stage4_all_endpoints()
    print("[PASS] Gate 4: Toàn bộ API GET/POST và Gợi ý Phím Tab hoạt động hoàn hảo!")
