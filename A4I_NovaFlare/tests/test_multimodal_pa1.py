"""
Kiểm thử toàn trình Phương án 1 (Đầu vào Ảnh + Văn bản — 0 tham số thêm, 0 MB VRAM, 100% Offline):
  1. Ảnh thật #1: Bảng thông số kỹ thuật (Trang 252 PDF — Bảng 4.12 Industrial Ethernet).
  2. Ảnh thật #2: Sơ đồ điện học có nhãn (Trang 108 PDF — Hình 2.40 RS-485).
  3. Ảnh thật #3: Ảnh chụp màn hình câu hỏi trắc nghiệm A/B/C/D (kiểm chứng tự tách MCQ).
  4. Ảnh thật #4: Ảnh chụp màn hình lỗi HMI/Terminal nền tối (kiểm chứng tự đảo nền tối + chấm đề với `image_path`).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageDraw, ImageFont

from scripts.run_exam_submission import run_exam_submission
from src import resolve_path
from src.multimodal_input import get_image_extractor


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _make_mcq_screenshot(dest: Path) -> None:
    img = Image.new("RGB", (980, 360), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_q = _load_font(22)
    f_o = _load_font(20)
    lines = [
        ("Cau 1: Trong mang Modbus RTU, ma kiem soat loi khung thong bao la gi?", f_q, 24),
        ("A. LRC 8-bit", f_o, 92),
        ("B. CRC-16", f_o, 142),
        ("C. Parity 1 chieu", f_o, 192),
        ("D. Khong co ma kiem tra loi", f_o, 242),
    ]
    for txt, font, y in lines:
        draw.text((28, y), txt, fill=(15, 23, 42), font=font)
    img.save(str(dest))


def _make_dark_hmi_alarm_screenshot(dest: Path) -> None:
    img = Image.new("RGB", (920, 260), color=(15, 23, 42))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(24)
    f_body = _load_font(20)
    draw.text((24, 24), "[SCADA HMI ALARM - MODBUS TCP/RTU GATEWAY]", fill=(248, 250, 252), font=f_title)
    draw.text((24, 82), "STATUS: ERROR EXCEPTION CODE 0x0B", fill=(252, 165, 165), font=f_body)
    draw.text((24, 126), "DETAIL: Gateway Target Device Failed to Respond", fill=(241, 245, 249), font=f_body)
    draw.text((24, 170), "BUS: RS-485 Slave ID=12 | Baud=19200 | Timeout=1000ms", fill=(186, 230, 253), font=f_body)
    img.save(str(dest))


def main() -> None:
    extractor = get_image_extractor()
    tmp_dir = resolve_path("vector_store/_test_multimodal_pa1")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1 & 2. Render 2 trang thật từ PDF gốc (Bảng 4.12 & Hình 2.40 RS-485)
        import pymupdf

        pdf_path = resolve_path("data_train/Data-AI4I-Hackathon.pdf")
        doc = pymupdf.open(str(pdf_path))

        p252_png = doc[251].get_pixmap(dpi=150).tobytes("png")
        res_tbl = extractor.extract_from_bytes(p252_png, filename="page_252_bang_4_12.png")
        txt_tbl = res_tbl["extracted_text"].upper()
        assert "24 VDC" in txt_tbl and "RJ-45" in txt_tbl, f"Đọc thiếu bảng 4.12: {txt_tbl[:300]}"
        print(
            f"  [1/4] Ảnh thật #1 (Bảng 4.12 PDF): PASS ({res_tbl['engine']}, {res_tbl['latency_ms']}ms, "
            f"{res_tbl['num_text_boxes']} boxes, chứa 24 VDC & RJ-45)"
        )

        p108_png = doc[107].get_pixmap(dpi=150).tobytes("png")
        res_diag = extractor.extract_from_bytes(p108_png, filename="page_108_rs485.png")
        txt_diag = res_diag["extracted_text"].upper()
        assert "RS-485" in txt_diag and ("60MA" in txt_diag or "32" in txt_diag), f"Đọc thiếu sơ đồ RS-485: {txt_diag[:300]}"
        print(
            f"  [2/4] Ảnh thật #2 (Sơ đồ RS-485 PDF): PASS ({res_diag['latency_ms']}ms, "
            f"{res_diag['num_text_boxes']} boxes, chứa RS-485 & thông số điện)"
        )
        doc.close()

        # 3. Ảnh chụp đề thi MCQ -> Tự tách Câu hỏi & 4 phương án A/B/C/D
        mcq_img = tmp_dir / "mcq_screenshot.png"
        _make_mcq_screenshot(mcq_img)
        res_mcq = extractor.extract_from_path(mcq_img)
        assert res_mcq["detected_mcq"] is True, f"Không nhận diện được MCQ từ ảnh: {res_mcq['extracted_text']}"
        assert res_mcq["parsed_options"] and "CRC-16" in res_mcq["parsed_options"]["B"]
        print(
            f"  [3/4] Ảnh thật #3 (Ảnh đề thi A/B/C/D): PASS ({res_mcq['latency_ms']}ms, "
            f"detected_mcq=True, B='{res_mcq['parsed_options']['B']}')"
        )

        # 4. Ảnh màn hình lỗi HMI nền tối -> Tự đảo nền tối + End-to-End Exam Runner với image_path
        hmi_img = tmp_dir / "hmi_alarm_dark.png"
        _make_dark_hmi_alarm_screenshot(hmi_img)
        res_hmi = extractor.extract_from_path(hmi_img)
        assert res_hmi["image_meta"]["dark_mode_inverted"] is True
        assert "0X0B" in res_hmi["extracted_text"].upper()

        exam_json = tmp_dir / "multimodal_exam.json"
        exam_json.write_text(
            json.dumps(
                [
                    {
                        "id": "mm_01",
                        "question": "Dựa vào ảnh màn hình cảnh báo HMI đính kèm, mã lỗi ngoại lệ nào đang xuất hiện trên Modbus Gateway và nguyên nhân/ý nghĩa đúng nhất là gì?",
                        "image_path": "hmi_alarm_dark.png",
                        "options": {
                            "A": "Mã lỗi 0x01: Sai mã hàm chức năng (Illegal Function).",
                            "B": "Mã lỗi 0x0B: Thiết bị đích phía sau Gateway (Slave RS-485) không phản hồi (Gateway Target Device Failed to Respond).",
                            "C": "Mã lỗi 0x04: Lỗi bộ nhớ EEPROM bên trong PLC trung tâm.",
                            "D": "Không có lỗi nào, hệ thống đang chạy bình thường ở 100 Mbps.",
                        },
                        "answer": "B",
                    }
                ],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        out_dir = tmp_dir / "out"
        sub_res = run_exam_submission(exam_json, out_dir=out_dir, mode="adaptive")
        assert sub_res["accuracy_percent"] == 100.0 and sub_res["invalid_answers"] == 0
        print(
            f"  [4/4] Ảnh thật #4 (HMI nền tối + Exam Runner image_path): PASS "
            f"(dark_inverted=True, 0x0B detected, Accuracy={sub_res['accuracy_percent']}%, wall={sub_res['wall_time_sec']}s)"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[PASS] Toàn bộ kiểm thử Phương án 1 (Ảnh + Văn bản 0-tham-số) ĐẠT 100%!")


if __name__ == "__main__":
    main()
