"""
Kiểm chứng chuyên biệt OCR ảnh nền tối Câu 16 (có phân số 2 tầng, LaTeX nội dòng & tiếng Việt có dấu):
  1. Render ảnh nền tối (#111827) mô phỏng sát thực tế Câu 16:
       - Dòng 1: `Câu 16. (Chọn 1 đáp án) Trên kênh có tỉ lệ bit lỗi p = 10^{-3}, ta so sánh hai cách đóng gói`
       - Dòng 2: `m = 8 bit dữ liệu: Khung 1 (UART) có n_1 = 11 bit; Khung 2 bổ sung mã nên n_2 = 20 bit.`
       - Dòng 3: `Áp dụng công thức E = [phân số 2 tầng m(1-p)^n / n], cặp giá trị (E_1, E_2) xấp xỉ bằng bao nhiêu?`
       - 4 phương án A/B/C/D có nút radio tròn.
  2. In ra toàn bộ JSON của `POST /api/parse_input` và xác nhận:
       - Tiếng Việt sạch có dấu, không dính chữ (`(Chọn 1 đáp án)`, `ta so sánh hai cách đóng gói`,
         `Khung 1 (UART) có`, `Khung 2 bổ sung`).
       - Không mất đoạn `, cặp giá trị (E_1, E_2) xấp xỉ bằng bao nhiêu?` sau phân số 2 tầng.
       - Đủ 4 tham số (`p = 10^-3`, `m = 8 bit`, `n_1 = 11 bit`, `n_2 = 20 bit`) và 4 phương án `E_1 ≈ ... và E_2 ≈ ...`.
  3. Kiểm tra hậu xử lý `E, ~ 0,719 và E, ~ 0,392` -> `E_1 ≈ 0,719 và E_2 ≈ 0,392` và `ng = 20` -> `n_2 = 20`.
  4. Kiểm tra Router chọn `CALCULATION_FORMULA` và `/api/predict` chốt đúng đáp án `A`.
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from src.api import app  # noqa: E402
from src.multimodal_input import normalize_math_and_ocr_text  # noqa: E402
from src.rag_innovations import classify_question_type  # noqa: E402


def _load_font(size: int = 20):
    for fp in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _draw_mixed_math_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    segments: list[tuple[str, str]],
    font_main,
    font_small,
    fill=(229, 231, 235),
) -> int:
    cx = x
    for kind, text in segments:
        if kind == "sup":
            draw.text((cx, y - 7), text, fill=fill, font=font_small)
            bb = draw.textbbox((0, 0), text, font=font_small)
            cx += bb[2] - bb[0]
        elif kind == "sub":
            draw.text((cx, y + 8), text, fill=fill, font=font_small)
            bb = draw.textbbox((0, 0), text, font=font_small)
            cx += bb[2] - bb[0]
        else:
            draw.text((cx, y), text, fill=fill, font=font_main)
            bb = draw.textbbox((0, 0), text, font=font_main)
            cx += bb[2] - bb[0]
    return cx


def _render_darkmode_q16_stacked_fraction_image() -> bytes:
    """Tạo ảnh nền tối Câu 16 có đầy đủ tiếng Việt + phân số 2 tầng + phần chữ phía sau phân số."""
    w, h = 1120, 520
    bg = (17, 24, 39)  # #111827
    fg = (229, 231, 235)  # #E5E7EB
    img = Image.new("RGB", (w, h), color=bg)
    draw = ImageDraw.Draw(img)
    f_main = _load_font(21)
    f_small = _load_font(14)
    f_frac = _load_font(18)

    # Dòng 1
    _draw_mixed_math_line(
        draw,
        28,
        28,
        [
            ("txt", "Câu 16. (Chọn 1 đáp án) Trên kênh có tỉ lệ bit lỗi p = 10"),
            ("sup", "-3"),
            ("txt", ", ta so sánh hai cách đóng gói"),
        ],
        f_main,
        f_small,
        fill=fg,
    )
    # Dòng 2
    _draw_mixed_math_line(
        draw,
        28,
        70,
        [
            ("txt", "m = 8 bit dữ liệu: Khung 1 (UART) có n"),
            ("sub", "1"),
            ("txt", " = 11 bit; Khung 2 bổ sung mã nên n"),
            ("sub", "2"),
            ("txt", " = 20 bit."),
        ],
        f_main,
        f_small,
        fill=fg,
    )
    # Dòng 3: Có phân số 2 tầng thực sự `m(1-p)^n / n` nằm giữa dòng!
    y3 = 132
    cx = _draw_mixed_math_line(
        draw,
        28,
        y3,
        [("txt", "Áp dụng công thức E = ")],
        f_main,
        f_small,
        fill=fg,
    )
    # Vẽ phân số 2 tầng: tử số ở trên, vạch ngang ở giữa, mẫu số `n` ở dưới
    frac_x0 = cx + 6
    num_end = _draw_mixed_math_line(
        draw,
        frac_x0 + 4,
        y3 - 15,
        [("txt", "m(1-p)"), ("sup", "n")],
        f_frac,
        f_small,
        fill=fg,
    )
    frac_x1 = num_end + 6
    bar_y = y3 + 12
    draw.line((frac_x0, bar_y, frac_x1, bar_y), fill=fg, width=2)
    den_x = (frac_x0 + frac_x1) // 2 - 5
    draw.text((den_x, bar_y + 4), "n", fill=fg, font=f_frac)

    # Phần chữ bên phải phân số 2 tầng (bắt buộc KHÔNG được cắt cụt!)
    _draw_mixed_math_line(
        draw,
        frac_x1 + 8,
        y3,
        [
            ("txt", ", cặp giá trị (E"),
            ("sub", "1"),
            ("txt", ", E"),
            ("sub", "2"),
            ("txt", ") xấp xỉ bằng bao nhiêu?"),
        ],
        f_main,
        f_small,
        fill=fg,
    )

    options_spec = [
        ("A.", [("txt", "E"), ("sub", "1"), ("txt", " ≈ 0,719 và E"), ("sub", "2"), ("txt", " ≈ 0,392")]),
        ("B.", [("txt", "E"), ("sub", "1"), ("txt", " ≈ 0,512 và E"), ("sub", "2"), ("txt", " ≈ 0,256")]),
        ("C.", [("txt", "E"), ("sub", "1"), ("txt", " ≈ 0,850 và E"), ("sub", "2"), ("txt", " ≈ 0,620")]),
        ("D.", [("txt", "E"), ("sub", "1"), ("txt", " ≈ 0,392 và E"), ("sub", "2"), ("txt", " ≈ 0,719")]),
    ]

    y = 216
    for lbl, segs in options_spec:
        draw.ellipse((32, y + 4, 52, y + 24), outline=(148, 163, 184), width=2)
        _draw_mixed_math_line(draw, 64, y, [("txt", f"{lbl} ")] + segs, f_main, f_small, fill=fg)
        y += 64

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    print("=" * 80)
    print("KIỂM CHỨNG OCR NỀN TỐI CÂU 16 (PHÂN SỐ 2 TẦNG + XƯƠNG SỐNG VIETOCR)")
    print("=" * 80)

    # 1. Kiểm thử hậu xử lý `E, ~ ... và E, ~ ...` & `ng = 20` sau `n_1 =`
    raw_sub_sample = (
        "Câu 16. (Chọn 1 đáp án) Trên kênh tỉ lệ bit lỗi p ? 10 ?, m ? 8 bit, "
        "Khung 1 (UART) có n, - 11 bit; Khung 2 bổ sung nên ng = 20 bit.\n"
        "A. E, ~ 0,719 và E, ~ 0,392\n"
        "B. E ≈ 0,512 và E, ~ 0,256"
    )
    rec_sub = normalize_math_and_ocr_text(raw_sub_sample)
    print("[1] Subscript & tilde post-recovery:")
    print(rec_sub)
    assert "p = 10^-3" in rec_sub
    assert "m = 8 bit" in rec_sub
    assert "n_1 = 11 bit" in rec_sub
    assert "n_2 = 20 bit" in rec_sub, f"Không khôi phục được ng=20 -> n_2=20: {rec_sub}"
    assert "E_1 ≈ 0,719 và E_2 ≈ 0,392" in rec_sub, f"Không chuẩn hóa được A: {rec_sub}"
    assert "E_1 ≈ 0,512 và E_2 ≈ 0,256" in rec_sub, f"Không chuẩn hóa được B: {rec_sub}"

    # 2. Kiểm thử End-to-End trên ảnh nền tối Câu 16 có phân số 2 tầng
    img_bytes = _render_darkmode_q16_stacked_fraction_image()
    with TestClient(app) as client:
        r_parse = client.post(
            "/api/parse_input",
            files={"file": ("image_29958a_sim.png", img_bytes, "image/png")},
        )
        assert r_parse.status_code == 200, f"parse_input lỗi: {r_parse.text}"
        parsed = r_parse.json()

        print("\n[2] JSON KẾT QUẢ /api/parse_input:")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))

        assert parsed["ocr_meta"]["image_meta"]["dark_mode_inverted"] is True
        assert parsed["total_questions"] == 1
        item = parsed["items"][0]
        q_ocr = item["question"]
        opts_ocr = item["options"]

        # Xác nhận tiếng Việt sạch có dấu, KHÔNG bị RapidOCR ghi đè dính chữ
        for must_have in ("(Chọn 1 đáp án)", "so sánh hai cách đóng gói", "Khung 1 (UART) có", "Khung 2 bổ sung"):
            assert must_have in q_ocr, f"Thiếu cụm tiếng Việt chuẩn '{must_have}' trong: {q_ocr}"
        for must_not in ("Chon1dap", "taso", "sanhhai", "cachdon", "2b sung"):
            assert must_not not in q_ocr, f"Còn rác RapidOCR '{must_not}' trong: {q_ocr}"

        # Xác nhận KHÔNG mất phần chữ sau phân số 2 tầng!
        assert "cặp giá trị" in q_ocr and "xấp xỉ bằng bao nhiêu?" in q_ocr, (
            f"Bị mất đoạn cuối sau phân số 2 tầng: {q_ocr}"
        )

        # Xác nhận đủ 4 tham số & 0 dấu `?` sai trong biểu thức
        q_before_end = q_ocr[:-1] if q_ocr.endswith("?") else q_ocr
        assert "?" not in q_before_end, f"Còn dấu `?` sai trong câu hỏi: {q_ocr}"
        assert "p = 10^-3" in q_ocr, f"Thiếu p = 10^-3: {q_ocr}"
        assert "m = 8 bit" in q_ocr, f"Thiếu m = 8 bit: {q_ocr}"
        assert "n_1 = 11 bit" in q_ocr, f"Thiếu n_1 = 11 bit: {q_ocr}"
        assert "n_2 = 20 bit" in q_ocr, f"Thiếu n_2 = 20 bit: {q_ocr}"

        # Xác nhận 4 phương án sạch E_1 ≈ ... và E_2 ≈ ...
        for k in ("A", "B", "C", "D"):
            assert "E_1 ≈" in opts_ocr[k] and "E_2 ≈" in opts_ocr[k], f"Phương án {k} chưa chuẩn: {opts_ocr[k]}"
            assert "?" not in opts_ocr[k] and "~" not in opts_ocr[k]

        # 3. Kiểm tra Router & Suy luận chốt đúng đáp án A
        q_type_direct, _ = classify_question_type(q_ocr, opts_ocr)
        assert q_type_direct == "CALCULATION_FORMULA"

        r_pred = client.post(
            "/api/predict",
            json={
                "question": q_ocr,
                "options": opts_ocr,
                "mode": "accurate",
                "question_mode": item["detected_mode"],
            },
        )
        assert r_pred.status_code == 200
        pr = r_pred.json()
        print(
            f"\n[3] Predict: Router={pr['question_type']} | Ans={pr['predicted_answer']} | "
            f"Margin={pr['confidence_margin']} | Reason={pr['reasoning']}"
        )
        assert pr["question_type"] == "CALCULATION_FORMULA"
        assert pr["predicted_answer"] == "A"

    print("\n" + "=" * 80)
    print("PASS 100%! TIẾNG VIỆT SẠCH + PHÂN SỐ 2 TẦNG + ĐỦ 4 THAM SỐ + CHỐT A!")
    print("=" * 80)


if __name__ == "__main__":
    main()
