"""
Kiểm chứng tổng quát & hồi quy 6 mô-đun OCR + Tách bố cục (100% Offline, +0.000B):
  1. Ảnh chụp điện thoại bị nghiêng (~5.5°) có phân số dài (tử ngắn `2l`, mẫu dài `0,67 · 300.000.000`) + biến `n_min`.
  2. Ảnh giao diện nền tối lưới 2×2 có phương án 2 dòng (chữ `ngày` rớt dòng 2) + ô vàng `A/B/C/D` không dấu chấm.
  3. Ảnh nền sáng 1 cột truyền thống có ký hiệu toán học `η ≈ 57,66%`.
  4. Kiểm thử đơn vị Dynamic Context-Aware Math Repair (không hardcode) + Strict Mode Guardrails (chống nhầm Đúng/Sai).
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.multimodal_input import (
    _repair_options_math_from_question_context,
    _resolve_strict_question_mode,
    get_image_extractor,
)


def _get_font(size: int) -> ImageFont.FreeTypeFont:
    for p in ("C:/Windows/Fonts/times.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_tilted_long_fraction_img() -> bytes:
    """Mô phỏng ảnh chụp điện thoại bị nghiêng ~5.5° chứa phân số dài `2l / (0,67 · 300.000.000)` & biến `n_min`."""
    img = Image.new("RGB", (1120, 560), (242, 240, 235))
    d = ImageDraw.Draw(img)
    f = _get_font(26)
    f_sm = _get_font(18)
    d.text((40, 34), "Câu 21. (Chọn 1 đáp án) Trên tuyến cáp dài l = 500 m, tốc độ v = 10 Mbit/s,", fill=(18, 18, 18), font=f)
    d.text((40, 74), "áp dụng điều kiện CSMA/CD với số bit khung tối thiểu n_min:", fill=(18, 18, 18), font=f)
    # Phân số 2 tầng: tử rất ngắn `2l`, mẫu rất dài `0,67 · 300.000.000`
    d.text((40, 146), "T_p =", fill=(18, 18, 18), font=f)
    d.text((225, 122), "2l", fill=(18, 18, 18), font=f)
    d.line([(125, 158), (365, 158)], fill=(18, 18, 18), width=3)
    d.text((130, 166), "0,67 · 300.000.000", fill=(18, 18, 18), font=f)
    d.text((385, 146), ", giá trị n_min lớn hơn bao nhiêu bit?", fill=(18, 18, 18), font=f)
    opts = [
        "A. n_min > 25 bit",
        "B. n_min > 50 bit",
        "C. n_min > 100 bit",
        "D. n_min > 200 bit",
    ]
    for i, opt in enumerate(opts):
        d.text((55, 250 + i * 62), opt, fill=(18, 18, 18), font=f)

    # Xoay nghiêng ảnh 5.5° + thêm độ bóng nhẹ như chụp điện thoại
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    h, w = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -5.5, 1.0)
    tilted = cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(235, 232, 226))
    ok, enc = cv2.imencode(".png", tilted)
    assert ok
    return enc.tobytes()


def make_dark_2x2_multiline_card_img() -> bytes:
    """Mô phỏng giao diện web nền tối lưới 2×2 có ô vàng `A/B/C/D` (không dấu chấm) và phương án 2 dòng (`ngày`)."""
    bg = (16, 26, 52)
    card_bg = (22, 34, 66)
    border = (52, 74, 118)
    yellow = (245, 194, 58)
    white = (240, 245, 255)
    img = Image.new("RGB", (1160, 520), bg)
    d = ImageDraw.Draw(img)
    f_tag = _get_font(16)
    f_q = _get_font(26)
    f_opt = _get_font(23)
    f_badge = _get_font(24)

    # Header câu hỏi
    d.rounded_rectangle([(20, 14), (1140, 138)], radius=12, fill=card_bg, outline=border, width=2)
    d.text((38, 24), "CHỌN 1 ĐÁP ÁN", fill=yellow, font=f_tag)
    d.text((38, 52), "Một hệ thống truyền thông có tốc độ v = 10 kbit/s và tỉ lệ lỗi dư R = 10^-8.", fill=white, font=f_q)
    d.text((38, 90), "Thời gian trung bình giữa hai lỗi T_MTBF xấp xỉ bằng bao nhiêu?", fill=white, font=f_q)

    # Lưới 2×2 thẻ phương án 2 dòng (`ngày` nằm ở dòng 2!)
    cards = [
        ("A", 20, 164, "Khoảng 10^5 giây (tương đương 1,16", "ngày vận hành liên tục)"),
        ("B", 590, 164, "Khoảng 10^6 giây (tương đương 11,6", "ngày vận hành liên tục)"),
        ("C", 20, 344, "Khoảng 10^7 giây (tương đương 115,7", "ngày vận hành liên tục)"),
        ("D", 590, 344, "Khoảng 9,6 × 10^6 giây (tương đương 111", "ngày vận hành liên tục)"),
    ]
    for letter, x, y, ln1, ln2 in cards:
        d.rounded_rectangle([(x, y), (x + 550, y + 154)], radius=12, fill=card_bg, outline=border, width=2)
        d.rounded_rectangle([(x + 22, y + 52), (x + 62, y + 92)], radius=7, fill=yellow)
        d.text((x + 33, y + 58), letter, fill=(15, 18, 28), font=f_badge)
        d.text((x + 82, y + 44), ln1, fill=white, font=f_opt)
        d.text((x + 82, y + 82), ln2, fill=white, font=f_opt)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_light_1col_math_img() -> bytes:
    """Ảnh nền sáng 1 cột truyền thống chứa `η ≈ 57,66% và R_eff ≈ 576,6 kbit/s`."""
    img = Image.new("RGB", (1020, 390), (255, 255, 255))
    d = ImageDraw.Draw(img)
    f = _get_font(25)
    d.text((24, 24), "Một khung truyền 1 Mbit/s chứa 64 bit dữ liệu trên tổng 111 bit.", fill=(0, 0, 0), font=f)
    d.text((24, 60), "Hiệu suất truyền khung η và tốc độ hiệu dụng R_eff bằng bao nhiêu?", fill=(0, 0, 0), font=f)
    for i, opt in enumerate([
        "A. η ≈ 64,00% và R_eff ≈ 640,0 kbit/s",
        "B. η ≈ 48,12% và R_eff ≈ 481,2 kbit/s",
        "C. η ≈ 57,66% và R_eff ≈ 576,6 kbit/s",
        "D. η ≈ 72,50% và R_eff ≈ 725,0 kbit/s",
    ]):
        d.text((34, 128 + i * 54), opt, fill=(0, 0, 0), font=f)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    print("=== [1] UNIT TEST: DYNAMIC CONTEXT-AWARE MATH REPAIR & STRICT MODE GUARDRAILS ===")
    q_math = "Tính số bit khung tối thiểu n_min lớn hơn bao nhiêu?"
    dirty_opts = {
        "A": "n_min > 25 bit",
        "B": "Nmin ? 50 bit",
        "C": "Nhân ~ 100 bit",
        "D": "n_min 7200 bit",
    }
    qf, of = _repair_options_math_from_question_context(q_math, dirty_opts)
    print("  Repaired opts:", of)
    assert of["A"] == "n_min > 25 bit"
    assert of["B"] == "n_min > 50 bit"
    assert of["C"] == "n_min > 100 bit"
    assert of["D"] == "n_min > 200 bit"

    # Kiểm tra số mũ `10 ? 6` -> `10^6`
    _, of_exp = _repair_options_math_from_question_context(
        "Thời gian T_MTBF xấp xỉ bao nhiêu?",
        {"A": "10 ? 5 giây", "B": "10 ? 6 giây", "C": "10 ? 7 giây", "D": "9,6 × 10 ? 6 giây"},
    )
    assert of_exp["A"] == "10^5 giây" and of_exp["B"] == "10^6 giây" and of_exp["D"] == "9,6 × 10^6 giây", of_exp

    # Kiểm tra Strict Mode Guardrails (chống nhầm biểu thức toán 2 phương án sang true_false!)
    assert _resolve_strict_question_mode("Tính T_MTBF?", {"A": "10^5 ngày", "B": "10^6 ngày"}) == "single_choice"
    assert _resolve_strict_question_mode("Khẳng định sau đúng hay sai?", {"A": "Đúng", "B": "Sai"}) == "true_false"
    assert _resolve_strict_question_mode("Chọn câu đúng?", {"A": "1", "B": "2", "C": "3", "D": "4"}, header_mode="single_choice") == "single_choice"
    print("  [PASS] Unit tests for Module 4 & Module 5!")

    ext = get_image_extractor()
    ext._ensure_engine()

    print("\n=== [2] TEST ẢNH CHỤP NGHIÊNG 5.5° + PHÂN SỐ DÀI `2l / (0,67 · 300.000.000)` ===")
    res_tilt = ext.extract_from_bytes(make_tilted_long_fraction_img(), "tilted_q21.png")
    print(f"  Deskew angle: {res_tilt['image_meta'].get('deskew_angle_deg')}° | Mode: {res_tilt['detected_mode']}")
    print("  Q   :", res_tilt["parsed_question"])
    print("  Opts:", res_tilt["parsed_options"])
    assert abs(float(res_tilt["image_meta"].get("deskew_angle_deg", 0.0))) >= 2.0, res_tilt["image_meta"]
    assert "300.000.000" in res_tilt["extracted_text"] or "300000000" in res_tilt["extracted_text"].replace(".", ""), res_tilt["extracted_text"]
    assert res_tilt["total_questions"] == 1
    assert set((res_tilt["parsed_options"] or {}).keys()) == {"A", "B", "C", "D"}
    for k in ("A", "B", "C", "D"):
        assert "n_min >" in res_tilt["parsed_options"][k], res_tilt["parsed_options"]
    print("  [PASS] Auto-Deskew + Union-Width Fraction + Dynamic `n_min >` repair!")

    print("\n=== [3] TEST ẢNH NỀN TỐI LƯỚI 2×2 PHƯƠNG ÁN 2 DÒNG (`ngày`) + Ô VÀNG A/B/C/D ===")
    res_2x2 = ext.extract_from_bytes(make_dark_2x2_multiline_card_img(), "dark_2x2_q17.png")
    print(f"  Total Q: {res_2x2['total_questions']} | Mode: {res_2x2['detected_mode']}")
    print("  Q   :", res_2x2["parsed_question"])
    for k, v in (res_2x2["parsed_options"] or {}).items():
        print(f"    {k}: {v}")
    assert res_2x2["total_questions"] == 1
    assert res_2x2["detected_mode"] == "single_choice"
    assert "CHỌN 1 ĐÁP ÁN" not in res_2x2["parsed_question"].upper()
    assert set((res_2x2["parsed_options"] or {}).keys()) == {"A", "B", "C", "D"}
    for k in ("A", "B", "C", "D"):
        v = res_2x2["parsed_options"][k]
        assert "|" not in v, f"Bị dồn ô bằng `|` ở {k}: {v}"
        # Chữ ở dòng 2 (`ngày`) phải nằm ở nửa sau, KHÔNG nhảy lên đầu câu!
        assert not v.lower().startswith("ngày"), f"Dòng 2 nhảy lên đầu ở {k}: {v}"
        assert "ngày" in v.lower(), f"Thiếu dòng 2 `ngày` ở {k}: {v}"
    print("  [PASS] 2×2 Multi-Line Cards + Strip Header + Single-Choice Guardrail!")

    print("\n=== [4] TEST HỒI QUY ẢNH NỀN SÁNG 1 CỘT (`η ≈ 57,66%`) ===")
    res_1c = ext.extract_from_bytes(make_light_1col_math_img(), "light_1col_eta.png")
    print("  Q   :", res_1c["parsed_question"])
    print("  Opts:", res_1c["parsed_options"])
    assert res_1c["total_questions"] == 1
    assert set((res_1c["parsed_options"] or {}).keys()) == {"A", "B", "C", "D"}
    assert "57,66" in res_1c["parsed_options"]["C"]
    print("  [PASS] Light 1-Column Regression!")

    print("\n=== ALL UNIVERSAL OCR PIPELINE TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
