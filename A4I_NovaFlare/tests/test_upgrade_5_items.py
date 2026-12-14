"""
Test tổng hợp Kiểm chứng 5 Hạng mục Nâng cấp A4I_NovaFlare (+0.000B tham số, 100% Offline):
  1. Tách & giải toàn bộ 10/10 câu trong `Sample-AI4I-Hackathon.docx` qua `/api/parse_input` + `/api/predict`:
       - Kiểm tra nhận diện đúng loại từng câu (Q2 & Q6 = multi_choice, Q9 & Q10 = true_false, còn lại = single_choice)
       - Kiểm tra giải đúng 10/10: 1:A, 2:A,B,C, 3:A, 4:A, 5:A, 6:A,B,C, 7:A, 8:A, 9:A, 10:B
  2. Kiểm thử OCR trên ảnh đề toán LaTeX chứa `η ≈ 57,66% và R_eff ≈ 576,6 kbit/s` (có nút radio tròn +
     thẻ nguồn mờ ở phương án D) -> xác nhận sạch `O B.`/`0 C.`, sạch số thập phân & chốt đúng đáp án `C`.
  3. Kiểm thử OCR trên ảnh đề lưới 2 cột (`a) ...   b) ...` / `c) ...   d) ...`) -> tách đủ 4 phương án A/B/C/D.
  4. Kiểm thử Keyword-to-Chunk Trace (không cache đáp án) & `/api/feedback` & cờ `read_only=True`.
  5. Kiểm thử Web UI Nền Sáng mặc định (`data-theme="light"`) và 0 CDN ngoài trong thư mục `web/`.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.api import app  # noqa: E402
from src.evaluate import get_gpu_vram_info  # noqa: E402
from src.rag_innovations import KeywordChunkTracer, append_feedback_entry  # noqa: E402


def _load_font(size: int = 20):
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _render_math_radio_mcq_image() -> bytes:
    """
    Tạo ảnh đề toán kỹ thuật mô phỏng sát thực tế chụp màn hình đề thi:
      - Có vòng tròn nút radio `○` bên trái từng đáp án A, B, C, D
      - Chứa ký hiệu toán `η ≈ 57,66%`, `R_eff ≈ 576,6 kbit/s`, `1 Mbit/s`
      - Có thẻ nguồn mờ `LoTrinh_RAG_AI4Industry_2026.pdf` dính ở cuối dòng phương án D
      - Đáp án đúng là C (64 bit dữ liệu / 111 bit tổng khung CAN chuẩn ở 1 Mbit/s -> 57,66% & 576,6 kbit/s)
    """
    w, h = 1040, 440
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_q = _load_font(22)
    f_opt = _load_font(21)
    f_pill = _load_font(16)

    draw.text(
        (28, 26),
        "Câu 1. Một khung dữ liệu chuẩn (Standard CAN) có chiều dài tổng 111 bit (gồm 64 bit dữ liệu)",
        fill=(15, 23, 42),
        font=f_q,
    )
    draw.text(
        (28, 60),
        "truyền ở tốc độ 1 Mbit/s. Hiệu suất truyền dẫn η và tốc độ dữ liệu hiệu dụng R_eff là:",
        fill=(15, 23, 42),
        font=f_q,
    )

    options_rows = [
        ("A.", "η ≈ 64,00% và R_eff ≈ 640,0 kbit/s", False),
        ("B.", "η ≈ 48,12% và R_eff ≈ 481,2 kbit/s", False),
        ("C.", "η ≈ 57,66% và R_eff ≈ 576,6 kbit/s", False),
        ("D.", "η ≈ 72,50% và R_eff ≈ 725,0 kbit/s", True),
    ]

    y = 128
    for label, text, with_source_pill in options_rows:
        # Vẽ nút radio tròn bên trái nhãn (nguồn gốc lỗi 'O B.', '0 C.', 'O D.')
        draw.ellipse((32, y + 4, 52, y + 24), outline=(71, 85, 105), width=2)
        draw.text((64, y), f"{label} {text}", fill=(15, 23, 42), font=f_opt)
        if with_source_pill:
            # Vẽ thẻ nguồn mờ ở cuối dòng D
            draw.rounded_rectangle((620, y + 1, 965, y + 28), radius=6, fill=(241, 245, 249), outline=(203, 213, 225))
            draw.text((632, y + 5), "LoTrinh_RAG_AI4Industry_2026.pdf", fill=(100, 116, 139), font=f_pill)
        y += 64

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _render_two_column_mcq_image() -> bytes:
    """Tạo ảnh đề trắc nghiệm bố cục lưới 2 cột (a) ... b) ... / c) ... d) ...)."""
    w, h = 980, 290
    img = Image.new("RGB", (w, h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_q = _load_font(22)
    f_opt = _load_font(21)

    draw.text(
        (28, 28),
        "Chuẩn truyền dẫn RS-485 sử dụng điện trở kết thúc tiêu chuẩn ở mỗi đầu dây là bao nhiêu?",
        fill=(15, 23, 42),
        font=f_q,
    )
    draw.text((38, 108), "a) 50 ohm", fill=(15, 23, 42), font=f_opt)
    draw.text((520, 108), "b) 75 ohm", fill=(15, 23, 42), font=f_opt)
    draw.text((38, 178), "c) 120 ohm", fill=(15, 23, 42), font=f_opt)
    draw.text((520, 178), "d) 240 ohm", fill=(15, 23, 42), font=f_opt)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_all_checks() -> None:
    print("=" * 78)
    print("KIỂM CHỨNG 5 HẠNG MỤC NÂNG CẤP A4I_NovaFlare (100% OFFLINE)")
    print("=" * 78)

    # 1. Kiểm tra tĩnh Web UI: Light Mode mặc định + 0 CDN ngoài
    web_dir = ROOT / "web"
    html_txt = (web_dir / "index.html").read_text(encoding="utf-8")
    css_txt = (web_dir / "styles.css").read_text(encoding="utf-8")
    js_txt = (web_dir / "app.js").read_text(encoding="utf-8")
    assert 'data-theme="light"' in html_txt, "index.html phải đặt mặc định Light Mode!"
    for fname, content in (("index.html", html_txt), ("styles.css", css_txt), ("app.js", js_txt)):
        ext_urls = re.findall(r"https?://[^\s'\"<>]+", content)
        assert not ext_urls, f"Phát hiện URL/CDN ngoài trong web/{fname}: {ext_urls}"
    print("[PASS] Check 1: Web UI Light Mode mặc định + 0 CDN ngoài.")

    # 2. Kiểm tra đơn vị KeywordChunkTracer & read_only guard
    with tempfile.TemporaryDirectory() as tmpd:
        kw_path = Path(tmpd) / "learned_keywords.json"
        fb_path = Path(tmpd) / "feedback_review.jsonl"
        tracer = KeywordChunkTracer(kw_path, enabled=True, read_only=False, max_entries=50)
        r_save = tracer.record_trace(
            "Chuẩn RS-485 dùng điện trở kết thúc 120 Ohm",
            chunk_ids=[12, 34],
            options={"A": "120 Ohm", "B": "50 Ohm", "C": "75 Ohm", "D": "240 Ohm"},
        )
        assert r_save["saved"] is True
        raw_saved = kw_path.read_text(encoding="utf-8")
        assert '"answer"' not in raw_saved and '"predicted_answer"' not in raw_saved, "KHÔNG ĐƯỢC cache đáp án!"
        boosts = tracer.lookup_boosted_chunks("Thông số RS-485 điện trở kết thúc?")
        assert 12 in boosts and 34 in boosts

        # read_only=True phải chặn ghi đĩa
        ro_tracer = KeywordChunkTracer(kw_path, enabled=True, read_only=True)
        ro_res = ro_tracer.record_trace("PROFIBUS-DP tốc độ tối đa", chunk_ids=[99])
        assert ro_res["saved"] is False and ro_res["reason"] == "read_only"
        ro_fb = append_feedback_entry({"action": "flag_wrong"}, feedback_file=fb_path, read_only=True)
        assert ro_fb["saved"] is False and ro_fb["reason"] == "read_only"
    print("[PASS] Check 2: KeywordChunkTracer (0 answer cache) + read_only guard.")

    # 3. Kiểm thử End-to-End qua FastAPI TestClient (100% Offline trên GPU thật)
    expected_modes = {
        "Câu 1": "single_choice",
        "Câu 2": "multi_choice",
        "Câu 3": "single_choice",
        "Câu 4": "single_choice",
        "Câu 5": "single_choice",
        "Câu 6": "multi_choice",
        "Câu 7": "single_choice",
        "Câu 8": "single_choice",
        "Câu 9": "true_false",
        "Câu 10": "true_false",
    }
    expected_answers = {
        "Câu 1": "A",
        "Câu 2": "A, B, C",
        "Câu 3": "A",
        "Câu 4": "A",
        "Câu 5": "A",
        "Câu 6": "A, B, C",
        "Câu 7": "A",
        "Câu 8": "A",
        "Câu 9": "A",
        "Câu 10": "B",
    }

    sample_docx = ROOT / "Sample-AI4I-Hackathon.docx"
    assert sample_docx.exists(), f"Không tìm thấy {sample_docx}"

    baseline_vram = get_gpu_vram_info()["total_used_vram_mb"]
    with TestClient(app) as client:
        # 3a. Parse Sample-AI4I-Hackathon.docx qua POST /api/parse_input
        resp_parse = client.post(
            "/api/parse_input",
            files={
                "file": (
                    sample_docx.name,
                    sample_docx.read_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert resp_parse.status_code == 200, f"parse_input lỗi: {resp_parse.text}"
        parsed = resp_parse.json()
        assert parsed["source_type"] == "docx"
        assert parsed["total_questions"] == 10, f"Kỳ vọng 10 câu, nhận {parsed['total_questions']}"

        print("\n--- KẾT QUẢ GIẢI 10 CÂU Sample-AI4I-Hackathon.docx ---")
        correct_cnt = 0
        mismatches = []
        for it in parsed["items"]:
            qid = it["id"]
            det_mode = it["detected_mode"]
            assert det_mode == expected_modes[qid], f"{qid}: kỳ vọng mode={expected_modes[qid]}, nhận {det_mode}"

            resp_pred = client.post(
                "/api/predict",
                json={
                    "question": it["question"],
                    "options": it["options"],
                    "mode": "adaptive",
                    "question_mode": det_mode,
                },
            )
            assert resp_pred.status_code == 200, f"{qid} predict lỗi: {resp_pred.text}"
            pr = resp_pred.json()
            got_ans = pr["predicted_answer"]
            gold_ans = expected_answers[qid]
            ok = got_ans == gold_ans
            if ok:
                correct_cnt += 1
            else:
                mismatches.append((qid, gold_ans, got_ans, pr.get("option_scores"), pr.get("reasoning")))
            print(
                f"  [{'OK' if ok else 'MISS'}] {qid:<6} | mode={pr['question_mode']:<13} | "
                f"pred={got_ans:<7} | gold={gold_ans:<7} | {pr['latency_ms']:.0f}ms | scores={pr.get('option_scores')}"
            )

        print(f"Tổng kết Sample-AI4I-Hackathon.docx: {correct_cnt}/10")
        if mismatches:
            for m in mismatches:
                print("  MISMATCH DETAIL:", m)
        assert correct_cnt == 10, f"Chưa đạt 10/10 trên Sample-AI4I-Hackathon.docx ({correct_cnt}/10)!"

        # 3b. Test POST /api/feedback (confirm_keywords & flag_wrong)
        resp_fb = client.post(
            "/api/feedback",
            json={
                "action": "confirm_keywords",
                "question": parsed["items"][0]["question"],
                "options": parsed["items"][0]["options"],
                "predicted_answer": "A",
                "selected_options": ["A"],
                "question_mode": "single_choice",
                "retrieved_chunk_ids": [0, 1],
            },
        )
        assert resp_fb.status_code == 200 and resp_fb.json()["status"] in ("ok", "read_only")
        print("[PASS] Check 3b: POST /api/feedback hoạt động chuẩn.")

        # 3c. Test OCR ảnh đề toán có nút radio + thẻ nguồn mờ trên D + chốt đáp án C
        math_img_bytes = _render_math_radio_mcq_image()
        resp_ocr_math = client.post(
            "/api/parse_input",
            files={"file": ("math_radio_test.png", math_img_bytes, "image/png")},
        )
        assert resp_ocr_math.status_code == 200, f"OCR math lỗi: {resp_ocr_math.text}"
        math_parsed = resp_ocr_math.json()
        print("\n--- KẾT QUẢ OCR ẢNH ĐỀ TOÁN (RADIO + SOURCE PILL) ---")
        print("  raw_text:\n", math_parsed["raw_text"])
        assert math_parsed["total_questions"] >= 1, f"Không tách được câu hỏi từ ảnh toán: {math_parsed}"
        m_item = math_parsed["items"][0]
        print("  parsed_item:", json.dumps(m_item, ensure_ascii=False))
        # Kiểm tra sạch nhiễu nút radio & sạch thẻ nguồn & bảo toàn số 57,66% / 576,6
        for k, v in m_item["options"].items():
            assert not re.match(r"^[O0o○●]\s+[A-D]", v), f"Phương án {k} còn dính nhiễu radio: {v}"
            assert "LoTrinh_RAG" not in v, f"Phương án {k} còn dính thẻ nguồn: {v}"
        assert "57,66%" in m_item["options"]["C"], f"C thiếu 57,66%: {m_item['options']['C']}"
        assert "576,6" in m_item["options"]["C"], f"C thiếu 576,6: {m_item['options']['C']}"

        resp_math_pred = client.post(
            "/api/predict",
            json={
                "question": m_item["question"],
                "options": m_item["options"],
                "mode": "accurate",
                "question_mode": "single_choice",
            },
        )
        assert resp_math_pred.status_code == 200
        mp = resp_math_pred.json()
        print(f"  Math MCQ predict: ans={mp['predicted_answer']} | reason={mp['reasoning']}")
        assert mp["predicted_answer"] == "C", f"Kỳ vọng đáp án C, nhận {mp['predicted_answer']} ({mp['reasoning']})"

        # 3d. Test OCR ảnh đề lưới 2 cột (a) ... b) ... / c) ... d) ...)
        col2_img_bytes = _render_two_column_mcq_image()
        resp_ocr_2col = client.post(
            "/api/parse_input",
            files={"file": ("two_col_test.png", col2_img_bytes, "image/png")},
        )
        assert resp_ocr_2col.status_code == 200
        col2_parsed = resp_ocr_2col.json()
        print("\n--- KẾT QUẢ OCR ẢNH LƯỚI 2 CỘT ---")
        print("  raw_text:\n", col2_parsed["raw_text"])
        assert col2_parsed["total_questions"] == 1
        c2_opts = col2_parsed["items"][0]["options"]
        print("  options:", c2_opts)
        assert set(c2_opts.keys()) == {"A", "B", "C", "D"}, f"Lưới 2 cột phải tách đủ 4 phương án A/B/C/D: {c2_opts}"
        assert "120" in c2_opts["C"]

        vram = get_gpu_vram_info()
        delta_mb = max(0.0, vram["total_used_vram_mb"] - baseline_vram)
        print(
            f"\n[VRAM] Baseline={baseline_vram:.0f} MB | CurrentTotal={vram['total_used_vram_mb']:.0f} / "
            f"{vram['total_capacity_vram_mb']:.0f} MB | AppDelta={delta_mb:.0f} MB ({delta_mb / 1024:.2f} GB)"
        )
        if vram["gpu_available"] and vram["total_capacity_vram_mb"] <= 9000:
            assert delta_mb <= 6800, f"App Delta VRAM vượt ngưỡng an toàn 6.8GB: {delta_mb:.0f} MB"

    print("\n" + "=" * 78)
    print("TẤT CẢ KIỂM CHỨNG 5 HẠNG MỤC ĐỀU ĐẠT 100% PASS!")
    print("=" * 78)


if __name__ == "__main__":
    run_all_checks()
