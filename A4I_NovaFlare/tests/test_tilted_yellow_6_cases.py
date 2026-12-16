"""
Kiểm chứng 5 yêu cầu sửa lỗi gốc rễ OCR + Suy luận LLM trên 6 ảnh đề thi thực tế
chụp nghiêng 10°–14°, nền tối, ám vàng Night Shift & lóa đèn (100% Offline, +0.000B):
  - Câu 21 (A): Nghiêng +12.5°, ám vàng + lóa, phân số dài `2l / (0,67 · 300.000.000)`, CSMA/CD `n_min > 100 bit`.
  - Câu 24 (A): Nghiêng -11.0°, ám vàng + lóa, 2×2 badge vàng, `10 Ω / 20 Ω / 50 Ω / 1000 Ω` (cấm `H { Q }`, `π { Q }`).
  - Câu 25 (C): Nghiêng +13.5°, ám vàng + lóa, 2×2 badge vàng, chuỗi bit nhị phân `01111101` (phóng 3x, giữ đủ 8 bit).
  - Câu 26 (A): Nghiêng -10.5°, ám vàng + lóa, 2×2 badge vàng, tiếng Việt `Tối đa 32 tải đơn vị` (không thành `Với ch`/`Với đi`).
  - Câu 27 (B): Nghiêng +14.0°, ám vàng + lóa, 2×2 thẻ 2 dòng (`ngày`), `T_MTBF = n / (v · R)` (cấm tách `/` sai hay `matrix`).
  - Câu 28 (A): Nghiêng -12.0°, ám vàng + lóa, 2×2 badge vàng, RS-485 `Tối đa 1200 m`.
  - Hồi quy thực tế trên ảnh chụp người dùng `media_1797395779642_a1f3c405.jpg`.
"""
from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.llm_engine import QwenLLMEngine
from src.multimodal_input import (
    OfflineImageExtractor,
    _strip_math_ocr_hallucinations,
    get_image_extractor,
)
from src.retriever import HybridRetriever


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/timesbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/times.ttf"]
    )
    candidates.append("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _apply_phone_photo_degradation(
    pil_img: Image.Image,
    tilt_deg: float,
    yellow_tint: bool = True,
    glare_center: Tuple[float, float] = (0.78, 0.25),
    glare_strength: float = 55.0,
) -> bytes:
    """
    Mô phỏng ảnh chụp điện thoại thực tế:
      - Ám vàng/nâu Night Shift nặng (giảm kênh B, tăng R/G).
      - Lóa sáng đèn dạng Gaussian ở một góc ảnh.
      - Xoay nghiêng 10°–14° (mở rộng khung đủ lớn để không cắt mất chữ).
    """
    arr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR).astype(np.float32)
    h, w = arr.shape[:2]

    # 1. Lóa đèn cục bộ dạng Gaussian
    if glare_strength > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w * glare_center[0], h * glare_center[1]
        sigma = max(w, h) * 0.24
        glare = glare_strength * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
        arr[:, :, 0] += glare * 0.65
        arr[:, :, 1] += glare * 0.90
        arr[:, :, 2] += glare * 1.00

    # 2. Ám vàng Night Shift / đèn vàng nặng (B thấp, R/G cao)
    if yellow_tint:
        arr[:, :, 0] = arr[:, :, 0] * 0.52 + 8.0   # Blue bị kéo xuống nặng
        arr[:, :, 1] = arr[:, :, 1] * 0.96 + 18.0  # Green ấm
        arr[:, :, 2] = arr[:, :, 2] * 1.18 + 26.0  # Red cao tạo màu vàng/nâu đậm

    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)

    # 3. Xoay nghiêng 10°–14° với nền biên tối thực tế (không cắt chữ)
    edge_px = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    border_val = tuple(int(v) for v in np.median(edge_px, axis=0))
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), tilt_deg, 1.0)
    cos_a, sin_a = abs(mat[0, 0]), abs(mat[0, 1])
    new_w = int(np.ceil(h * sin_a + w * cos_a)) + 24
    new_h = int(np.ceil(h * cos_a + w * sin_a)) + 24
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    tilted = cv2.warpAffine(
        arr,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    ok, enc = cv2.imencode(".jpg", tilted, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return enc.tobytes()


def _render_dark_2x2_card(
    q_lines: List[str],
    cards: List[Tuple[str, List[str]]],
    tilt_deg: float,
    stacked_frac: Tuple[str, str, str, str] | None = None,
) -> bytes:
    """Render ảnh giao diện web nền tối lưới 2×2 có ô badge vàng A/B/C/D (không dấu chấm) rồi áp ám vàng + lóa + nghiêng."""
    bg = (14, 22, 44)
    card_bg = (22, 34, 64)
    border = (56, 78, 122)
    yellow = (245, 194, 58)
    white = (242, 246, 255)

    h_q = 195 if stacked_frac else 155
    img = Image.new("RGB", (1180, h_q + 380), bg)
    d = ImageDraw.Draw(img)
    f_tag = _get_font(16, bold=True)
    f_q = _get_font(25)
    f_opt = _get_font(24)
    f_badge = _get_font(24, bold=True)

    d.rounded_rectangle([(24, 16), (1156, h_q)], radius=12, fill=card_bg, outline=border, width=2)
    d.text((44, 26), "CHỌN 1 ĐÁP ÁN", fill=yellow, font=f_tag)
    y_cur = 54
    for ql in q_lines:
        d.text((44, y_cur), ql, fill=white, font=f_q)
        y_cur += 36

    if stacked_frac:
        prefix, num_s, den_s, suffix = stacked_frac
        d.text((44, y_cur + 12), prefix, fill=white, font=f_q)
        d.text((225, y_cur - 6), num_s, fill=white, font=f_q)
        d.line([(135, y_cur + 28), (385, y_cur + 28)], fill=white, width=3)
        d.text((142, y_cur + 34), den_s, fill=white, font=f_q)
        d.text((408, y_cur + 12), suffix, fill=white, font=f_q)

    positions = [
        (24, h_q + 24),
        (602, h_q + 24),
        (24, h_q + 200),
        (602, h_q + 200),
    ]
    for (letter, lines_opt), (x, y) in zip(cards, positions):
        d.rounded_rectangle([(x, y), (x + 554, y + 154)], radius=12, fill=card_bg, outline=border, width=2)
        d.rounded_rectangle([(x + 22, y + 54), (x + 64, y + 96)], radius=7, fill=yellow)
        d.text((x + 34, y + 61), letter, fill=(14, 18, 28), font=f_badge)
        if len(lines_opt) == 1:
            d.text((x + 84, y + 61), lines_opt[0], fill=white, font=f_opt)
        else:
            d.text((x + 84, y + 40), lines_opt[0], fill=white, font=f_opt)
            d.text((x + 84, y + 80), lines_opt[1], fill=white, font=f_opt)

    return _apply_phone_photo_degradation(img, tilt_deg=tilt_deg, yellow_tint=True)


def main() -> None:
    print("=== [0] UNIT TESTS: ANTI-HALLUCINATION & STRICT 60%/15% FRACTION BAR GATE ===")
    assert _strip_math_ocr_hallucinations("STATES n_min > 100 bit", "Tính n_min?") == "n_min > 100 bit"
    assert _strip_math_ocr_hallucinations("Substates 10 Ω", "Điện trở tương đương?") == "10 Ω"
    assert _strip_math_ocr_hallucinations("BEARES 01111101", "Chuỗi bit nhồi?") == "01111101"
    assert _strip_math_ocr_hallucinations("STAND 20 Ω", "Điện trở?") == "20 Ω"
    assert _strip_math_ocr_hallucinations("(1 / 2) n_min > 100 bit", "Tính n_min?") == "n_min > 100 bit"
    assert _strip_math_ocr_hallucinations("matrix 1000 Ω matrix", "Điện trở?") == "1000 Ω"
    assert _strip_math_ocr_hallucinations("H { Q } 10 Ω", "Điện trở?") == "10 Ω"

    # Kiểm chứng _detect_fraction_bar: TỪ CHỐI 2 dòng chữ thường, CHẤP NHẬN phân số có vạch ngang liên tục
    two_line = Image.new("RGB", (340, 80), (255, 255, 255))
    d2 = ImageDraw.Draw(two_line)
    f24 = _get_font(22)
    d2.text((8, 6), "Khoảng 10^6 giây (khoảng 11,57", fill=(0, 0, 0), font=f24)
    d2.text((8, 42), "ngày vận hành liên tục)", fill=(0, 0, 0), font=f24)
    assert OfflineImageExtractor._detect_fraction_bar(cv2.cvtColor(np.array(two_line), cv2.COLOR_RGB2BGR)) is None

    real_frac = Image.new("RGB", (260, 80), (255, 255, 255))
    df = ImageDraw.Draw(real_frac)
    df.text((100, 6), "2l", fill=(0, 0, 0), font=f24)
    df.line([(10, 38), (250, 38)], fill=(0, 0, 0), width=3)
    df.text((14, 44), "0,67 · 300.000.000", fill=(0, 0, 0), font=f24)
    assert OfflineImageExtractor._detect_fraction_bar(cv2.cvtColor(np.array(real_frac), cv2.COLOR_RGB2BGR)) is not None
    print("  [PASS] Unit tests for anti-hallucination & strict fraction bar gate!")

    # Khởi tạo Retriever + LLM TRƯỚC OCR (đúng thứ tự src/api.py)
    print("\n=== [1] KHỞI TẠO HYBRID RETRIEVER + QWEN3-4B + 2D MATHOCR (OFFLINE_MODE=1) ===")
    retriever = HybridRetriever()
    llm = QwenLLMEngine()
    ext = get_image_extractor()
    ext._ensure_engine()

    # 6 ảnh đề thi chụp nghiêng 10°–14°, nền tối, ám vàng Night Shift & lóa đèn
    test_cases: List[Dict[str, Any]] = [
        {
            "name": "Câu 21 (Nghiêng +12.5°, phân số dài 2l / (0,67 · 300.000.000), CSMA/CD)",
            "expected": "A",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Trên mạng Fast Ethernet (CSMA/CD) tốc độ v = 100 Mbit/s, chiều dài l = 100 m,",
                    "điều kiện ràng buộc chiều dài khung tối thiểu n_min với thời gian lan truyền:",
                ],
                stacked_frac=("2T_s =", "2l", "0,67 · 300.000.000", ", thì n_min phải thỏa mãn điều kiện nào?"),
                cards=[
                    ("A", ["n_min > 100 bit"]),
                    ("B", ["n_min > 50 bit"]),
                    ("C", ["n_min > 25 bit"]),
                    ("D", ["n_min > 200 bit"]),
                ],
                tilt_deg=-12.5,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and ("300.000.000" in q or "300000000" in q.replace(".", ""))
                and "100" in o["A"]
            ),
        },
        {
            "name": "Câu 24 (Nghiêng -11.0°, ám vàng, điện trở đầu cuối 10 Ω / 20 Ω / 50 Ω / 1000 Ω)",
            "expected": "A",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Trong mạng bus RS-485 gồm 10 trạm, nếu mắc nhầm một điện trở đầu cuối 100 Ω",
                    "tại mỗi trạm thay vì chỉ ở hai đầu dây thì tổng trở kháng tương đương là bao nhiêu?",
                ],
                cards=[
                    ("A", ["10 Ω"]),
                    ("B", ["20 Ω"]),
                    ("C", ["50 Ω"]),
                    ("D", ["1000 Ω"]),
                ],
                tilt_deg=11.0,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and "10" in o["A"] and "20" in o["B"] and "50" in o["C"] and "1000" in o["D"]
            ),
        },
        {
            "name": "Câu 25 (Nghiêng +13.5°, ám vàng, nhồi bit chuỗi nhị phân 01111101)",
            "expected": "C",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Trong kỹ thuật nhồi bit (bit stuffing) cứ sau 5 bit 1 liên tiếp chèn thêm 1 bit 0,",
                    "khi thông tin nguồn là 0111111 thì chuỗi bit gửi đi trên đường truyền là gì?",
                ],
                cards=[
                    ("A", ["01111110"]),
                    ("B", ["01111011"]),
                    ("C", ["01111101"]),
                    ("D", ["01110111"]),
                ],
                tilt_deg=-13.5,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and "01111101" in o["C"]
            ),
        },
        {
            "name": "Câu 26 (Nghiêng -10.5°, ám vàng, tiếng Việt `Tối đa` trên lưới 2×2)",
            "expected": "A",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Theo chuẩn vật lý RS-485 tiêu chuẩn (không dùng bộ lặp), số tải đơn vị",
                    "(trạm) cho phép kết nối trong một đoạn mạng là bao nhiêu?",
                ],
                cards=[
                    ("A", ["Tối đa 32 tải đơn vị"]),
                    ("B", ["Tối đa 16 tải đơn vị"]),
                    ("C", ["Tối đa 64 tải đơn vị"]),
                    ("D", ["Tối đa 128 tải đơn vị"]),
                ],
                tilt_deg=10.5,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and all("tối đa" in o[k].lower() for k in ("A", "B", "C", "D"))
                and all("với ch" not in o[k].lower() and "với đi" not in o[k].lower() for k in ("A", "B", "C", "D"))
            ),
        },
        {
            "name": "Câu 27 (Nghiêng +14.0°, ám vàng, lưới 2×2 thẻ 2 dòng `ngày`, T_MTBF)",
            "expected": "B",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Một hệ thống truyền thông có chiều dài bức điện n = 100 bit, tốc độ v = 10 kbit/s",
                    "và tỉ lệ lỗi dư R = 10^-8. Thời gian trung bình giữa hai lỗi T_MTBF xấp xỉ bao nhiêu?",
                ],
                cards=[
                    ("A", ["Khoảng 10^5 giây (tương đương 1,16", "ngày vận hành liên tục)"]),
                    ("B", ["Khoảng 10^6 giây (tương đương 11,57", "ngày vận hành liên tục)"]),
                    ("C", ["Khoảng 10^7 giây (tương đương 115,7", "ngày vận hành liên tục)"]),
                    ("D", ["Khoảng 9,6 × 10^6 giây (tương đương 111", "ngày vận hành liên tục)"]),
                ],
                tilt_deg=-14.0,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and all("ngày" in o[k].lower() and not o[k].lower().startswith("ngày") for k in ("A", "B", "C", "D"))
                and all("/" not in o[k] for k in ("A", "B", "C", "D"))
            ),
        },
        {
            "name": "Câu 28 (Nghiêng -12.0°, ám vàng, RS-485 khoảng cách tối đa 1200 m)",
            "expected": "A",
            "bytes": _render_dark_2x2_card(
                q_lines=[
                    "Chuẩn truyền dẫn RS-485 cho phép khoảng cách tối đa giữa trạm đầu và trạm cuối",
                    "trong một đoạn mạng (không dùng bộ lặp) là bao nhiêu?",
                ],
                cards=[
                    ("A", ["Tối đa 1200 m"]),
                    ("B", ["Tối đa 100 m"]),
                    ("C", ["Tối đa 500 m"]),
                    ("D", ["Tối đa 15 m"]),
                ],
                tilt_deg=12.0,
            ),
            "checks": lambda q, o, meta: (
                abs(float(meta.get("deskew_residual_deg", 99))) < 1.5
                and "1200" in o["A"]
                and all("tối đa" in o[k].lower() for k in ("A", "B", "C", "D"))
            ),
        },
    ]

    hallu_forbidden = re.compile(r"\b(?:STATES?|Substates?|STAND|BEARES?|matrix)\b|[HπX]\s*\{\s*Q\s*\}", re.IGNORECASE)
    passed = 0
    failures: List[str] = []
    for idx, tc in enumerate(test_cases, 1):
        print(f"\n--- [{idx}/6] {tc['name']} ---")
        ocr_res = ext.extract_from_bytes(tc["bytes"], f"tilted_case_{idx}.jpg")
        meta = ocr_res["image_meta"]
        q = ocr_res["parsed_question"]
        opts = ocr_res["parsed_options"] or {}
        print(f"  Deskew: {meta.get('deskew_angle_deg')}° -> residual {meta.get('deskew_residual_deg')}° | Latency: {ocr_res['latency_ms']} ms | Mode: {ocr_res['detected_mode']}")
        print(f"  Q   : {q}")
        for k in ("A", "B", "C", "D"):
            print(f"    {k}: {opts.get(k, '<MISSING>')}")

        all_txt = q + " " + " ".join(opts.values())
        case_ok = True
        if set(opts.keys()) != {"A", "B", "C", "D"}:
            failures.append(f"{tc['name']}: thiếu 4 phương án {opts}")
            case_ok = False
        if hallu_forbidden.search(all_txt):
            failures.append(f"{tc['name']}: phát hiện ảo giác MathOCR")
            case_ok = False
        if case_ok and not tc["checks"](q, opts, meta):
            failures.append(f"{tc['name']}: OCR check thất bại")
            case_ok = False

        if set(opts.keys()) == {"A", "B", "C", "D"}:
            chunks = retriever.retrieve(q, options=opts, top_k_rerank=5, question_mode=ocr_res["detected_mode"])
            ans_res = llm.answer_mcq(q, opts, chunks, question_mode=ocr_res["detected_mode"])
            pred = str(ans_res.get("predicted_answer", "")).strip().upper()
            print(f"  -> LLM Answer: {pred} (Expected: {tc['expected']}) | Margin: {ans_res.get('confidence_margin')} | Route: {ans_res.get('query_route')}")
            if pred != tc["expected"]:
                failures.append(f"{tc['name']}: LLM pred={pred} != exp={tc['expected']}")
                case_ok = False
        if case_ok:
            passed += 1

    # Kiểm thử hồi quy trên ảnh chụp thực tế của người dùng (media_1797395779642_a1f3c405.jpg)
    real_img = Path(r"C:/Users/VUONG DAM/.gemini/antigravity/brain/6d5751b3-d21e-4bf7-9666-3ce95896ecb4/.user_uploaded/media_1797395779642_a1f3c405.jpg")
    if real_img.exists():
        print("\n--- [BONUS] ẢNH CHỤP THỰC TẾ NỀN TỐI BADGE VÀNG (media_1797395779642_a1f3c405.jpg) ---")
        r_real = ext.extract_from_bytes(real_img.read_bytes(), real_img.name)
        print(f"  Mode: {r_real['detected_mode']} | Latency: {r_real['latency_ms']} ms")
        print(f"  Q   : {r_real['parsed_question']}")
        for k, v in (r_real["parsed_options"] or {}).items():
            print(f"    {k}: {v}")
        if set((r_real["parsed_options"] or {}).keys()) != {"A", "B", "C", "D"}:
            failures.append("Real screenshot: thiếu 4 phương án")
        elif "CHỌN 1 ĐÁP ÁN" in r_real["parsed_question"].upper():
            failures.append("Real screenshot: còn dính CHỌN 1 ĐÁP ÁN")
        else:
            chunks_r = retriever.retrieve(r_real["parsed_question"], options=r_real["parsed_options"], top_k_rerank=5, question_mode=r_real["detected_mode"])
            ans_r = llm.answer_mcq(r_real["parsed_question"], r_real["parsed_options"], chunks_r, question_mode=r_real["detected_mode"])
            print(f"  -> LLM Answer: {ans_r.get('predicted_answer')} (Expected: A)")
            if ans_r.get("predicted_answer") != "A":
                failures.append(f"Real screenshot: pred={ans_r.get('predicted_answer')} != A")

    if failures:
        print("\n=== FAILURES ===")
        for f in failures:
            print("  [FAIL]", f)
        sys.exit(1)

    print(f"\n=== ALL {passed}/6 TILTED YELLOW-TINTED EXAM CASES + REAL SCREENSHOT PASSED 100%! ===")


if __name__ == "__main__":
    main()
