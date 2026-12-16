"""
Kiểm chứng Auto-Deskew bằng Horizontal Projection Profile (`deskew_by_projection`)
và chuẩn hóa `-` -> `=` / đơn vị (`Mbil/s`, `Mbius`, `kbil/s`, `kbitls`) trên ảnh nghiêng Câu 24
(Nyquist/Shannon: H = 250 kHz, S/N = 63, C_max = 1,5 Mbit/s, V_max = 0,5 Mbit/s — đáp án A).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.llm_engine import QwenLLMEngine
from src.multimodal_input import (
    _repair_options_math_from_question_context,
    deskew_by_projection,
    get_image_extractor,
    normalize_math_and_ocr_text,
)
from src.retriever import HybridRetriever
from tests.test_tilted_yellow_6_cases import _apply_phone_photo_degradation


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    cands = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/timesbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf"]
    )
    cands.append("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for p in cands:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_tilted_q24_nyquist_shannon(tilt_deg: float = -11.5) -> bytes:
    """
    Mô phỏng đúng ảnh chụp nghiêng Câu 24 nền tối, ám vàng, lóa đèn:
      - Đề bài 4 dòng với `H = 250 kHz` ở dòng 1.
      - Lưới 2×2 có ô badge vàng A/B/C/D, mỗi ô có 2 dòng `C_max = ... Mbit/s` và `V_max = ... Mbit/s`.
    """
    bg = (14, 22, 44)
    card_bg = (22, 34, 64)
    border = (56, 78, 122)
    yellow = (245, 194, 58)
    white = (242, 246, 255)

    img = Image.new("RGB", (1180, 580), bg)
    d = ImageDraw.Draw(img)
    f_tag = _get_font(16, bold=True)
    f_q = _get_font(24)
    f_opt = _get_font(24)
    f_badge = _get_font(24, bold=True)

    # Khung câu hỏi 4 dòng (H = 250 kHz ở dòng 1!)
    d.rounded_rectangle([(24, 16), (1156, 212)], radius=12, fill=card_bg, outline=border, width=2)
    d.text((44, 26), "CHỌN 1 ĐÁP ÁN", fill=yellow, font=f_tag)
    q_lines = [
        "Một kênh truyền dẫn có băng thông H = 250 kHz và tỉ lệ tín hiệu-nhiễu S/N = 63.",
        "Áp dụng định lý Shannon (C_max = H · log2(1 + S/N)) để tính tốc độ bit tối đa C_max",
        "và định lý Nyquist cho tín hiệu nhị phân X = 2 (V_max = 2H) để tính tốc độ tối đa V_max.",
        "Cặp giá trị (C_max, V_max) tương ứng bằng bao nhiêu?",
    ]
    for i, ql in enumerate(q_lines):
        d.text((44, 54 + i * 36), ql, fill=white, font=f_q)

    cards = [
        ("A", 24, 236, "C_max = 1,5 Mbit/s", "V_max = 0,5 Mbit/s"),
        ("B", 602, 236, "C_max = 0,5 Mbit/s", "V_max = 1,5 Mbit/s"),
        ("C", 24, 408, "C_max = 1,0 Mbit/s", "V_max = 0,25 Mbit/s"),
        ("D", 602, 408, "C_max = 3,0 Mbit/s", "V_max = 1,0 Mbit/s"),
    ]
    for letter, x, y, ln1, ln2 in cards:
        d.rounded_rectangle([(x, y), (x + 554, y + 150)], radius=12, fill=card_bg, outline=border, width=2)
        d.rounded_rectangle([(x + 22, y + 52), (x + 64, y + 94)], radius=7, fill=yellow)
        d.text((x + 34, y + 59), letter, fill=(14, 18, 28), font=f_badge)
        d.text((x + 86, y + 38), ln1, fill=white, font=f_opt)
        d.text((x + 86, y + 80), ln2, fill=white, font=f_opt)

    return _apply_phone_photo_degradation(img, tilt_deg=tilt_deg, yellow_tint=True, glare_strength=55.0)


def main() -> None:
    print("=== [1] UNIT TEST: CHUẨN HÓA ĐƠN VỊ & DẤU `=` TRONG PHƯƠNG ÁN ===")
    u1 = normalize_math_and_ocr_text("Cmax - 1,5 Mbil/s và Vmax - 0,5 Mbius; R = 640 kbil/s hoặc 500 kbitls")
    print("  Unit norm:", u1)
    assert "Mbit/s" in u1 and "Mbil/s" not in u1 and "Mbius" not in u1
    assert "kbit/s" in u1 and "kbil/s" not in u1 and "kbitls" not in u1
    assert "C_max" in u1 and "V_max" in u1

    q_rep, o_rep = _repair_options_math_from_question_context(
        "Tính C_max và V_max khi H = 250 kHz, S/N = 63?",
        {
            "A": normalize_math_and_ocr_text("Cmax - 1,5 Mbil/s Vmax - 0,5 Mbius"),
            "B": "C_max = 0,5 Mbit/s V_max = 1,5 Mbit/s",
            "C": "C_max - 1,0 Mbit/s V_max = 0,25 Mbit/s",
            "D": "C_max = 3,0 Mbit/s V_max - 1,0 Mbit/s",
        },
    )
    print("  Repaired A:", o_rep["A"])
    print("  Repaired C:", o_rep["C"])
    print("  Repaired D:", o_rep["D"])
    assert o_rep["A"] == "C_max = 1,5 Mbit/s V_max = 0,5 Mbit/s", o_rep
    assert o_rep["C"] == "C_max = 1,0 Mbit/s V_max = 0,25 Mbit/s", o_rep
    assert o_rep["D"] == "C_max = 3,0 Mbit/s V_max = 1,0 Mbit/s", o_rep
    print("  [PASS] Unit tests for `-` -> `=` & `Mbil/s`/`Mbius`/`kbil/s`/`kbitls`!")

    print("\n=== [2] TEST PROJECTION DESKEW + OCR + LLM TRÊN CÂU 24 NGHIÊNG ±11.5° ===")
    retriever = HybridRetriever()
    llm = QwenLLMEngine()
    ext = get_image_extractor()
    ext._ensure_engine()

    for tilt_deg in (-11.5, +12.0):
        raw = make_tilted_q24_nyquist_shannon(tilt_deg=tilt_deg)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        wb = ext._apply_wb_and_lab_clahe(img_bgr)
        best_ang, stats = deskew_by_projection(wb)
        print(f"\n--- Câu 24 (ảnh nghiêng gốc {tilt_deg:+.1f}°) ---")
        print(f"  deskew_by_projection: best_angle={best_ang:+.2f}° | stats={stats}")
        # Xác nhận phát hiện đúng góc khoảng ±10°..±13°, tuyệt đối KHÔNG còn 0° và đúng chiều dấu!
        assert 9.5 <= abs(best_ang) <= 14.5, f"Góc phát hiện sai: {best_ang}"
        assert abs(best_ang + tilt_deg) <= 1.2, f"Ngược chiều hoặc lệch > 1.2°: best={best_ang}, tilt={tilt_deg}"

        res = ext.extract_from_bytes(raw, f"q24_tilt_{tilt_deg}.jpg")
        q = res["parsed_question"]
        opts = res["parsed_options"] or {}
        meta = res["image_meta"]
        print(f"  Meta: angle={meta.get('deskew_angle_deg')}° | residual={meta.get('deskew_residual_deg')}° | latency={res['latency_ms']} ms")
        print(f"  Extracted lines:\n    " + "\n    ".join(res["extracted_text"].splitlines()))
        print(f"  Parsed Q: {q}")
        for k in ("A", "B", "C", "D"):
            print(f"    {k}: {opts.get(k)}")

        # 1. Xác nhận `H = 250 kHz` nằm đúng ở nửa đầu (dòng 1) câu hỏi, không rớt xuống dòng 3!
        h_pos = q.find("250")
        assert 0 <= h_pos <= 65, f"`H = 250 kHz` bị tráo vị trí (pos={h_pos}): {q}"

        # 2. Xác nhận Ô A tách sạch `C_max = 1,5 Mbit/s V_max = 0,5 Mbit/s`, không đan xen `Mbit/s Mbit/s`
        assert set(opts.keys()) == {"A", "B", "C", "D"}
        opt_a = opts["A"]
        assert "Mbit/s Mbit/s" not in opt_a, f"Ô A bị đan xen dòng: {opt_a}"
        assert opt_a.find("1,5") < opt_a.find("0,5"), f"Ô A bị đảo dòng: {opt_a}"
        assert "1,5 Mbit/s" in opt_a and "0,5 Mbit/s" in opt_a, f"Ô A chưa sạch: {opt_a}"
        # Ô C & D không đảo dòng 2 (`V_max`) lên trước dòng 1 (`C_max`)
        c_norm = opts["C"].replace(".", ",")
        d_norm = opts["D"].replace(".", ",")
        assert c_norm.find("1,0") < c_norm.find("0,25"), f"Ô C bị đảo dòng: {opts['C']}"
        assert d_norm.find("3,0") < d_norm.find("1,0"), f"Ô D bị đảo dòng: {opts['D']}"

        # 3. Xác nhận RAG + LLM chốt đúng A!
        chunks = retriever.retrieve(q, options=opts, top_k_rerank=5, question_mode=res["detected_mode"])
        ans = llm.answer_mcq(q, opts, chunks, question_mode=res["detected_mode"])
        pred = str(ans.get("predicted_answer", "")).strip().upper()
        print(f"  -> LLM Answer: {pred} (Expected: A) | Margin: {ans.get('confidence_margin')}")
        assert pred == "A", f"Chốt sai đáp án Câu 24 (tilt={tilt_deg}): pred={pred}"

    print("\n=== PROJECTION AUTO-DESKEW + Q24 NYQUIST/SHANNON PASSED 100%! ===")


if __name__ == "__main__":
    main()
