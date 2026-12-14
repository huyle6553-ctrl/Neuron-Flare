"""
Kiểm thử API `POST /api/parse_text` & tạo 2 ảnh kiểm thử Kịch bản 1 & Kịch bản 2 cho trình duyệt thực:
  - Kịch bản 1 (`scenario1_typo_mcq.png`): Ảnh đề RS-485 cố ý ghi lỗi ở phương án B (`1200 ohm` thay vì `120 ohm`),
    sau khi sửa thành `120 Ω` và bấm "Cập nhật & Giải lại" -> đáp án phải cập nhật đúng sang `B` (không dính OCR cũ!).
  - Kịch bản 2 (`scenario2_incomplete_q.png`): Ảnh CHỈ có câu hỏi (thiếu đáp án A/B/C/D) -> khung sửa tự mở ra,
    bổ sung đáp án rồi bấm "⚡ Cập nhật & Giải lại ngay" -> tách sạch & chốt đúng đáp án `C`.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from src.multimodal_input import normalize_math_and_ocr_text, parse_questions_from_text  # noqa: E402


def _load_font(size: int = 21):
    for fp in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def render_scenario1_typo_image(out_path: Path) -> None:
    """Ảnh có lỗi nhỏ ở phương án B ('1200 ohm' thay vì '120 ohm', đáp án D là '240 ohm')."""
    img = Image.new("RGB", (980, 340), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    f = _load_font(21)
    draw.text((28, 24), "Câu 1. Điện trở kết thúc tiêu chuẩn ở mỗi đầu đường dây RS-485 là bao nhiêu?", fill=(15, 23, 42), font=f)
    draw.text((36, 94), "A. 50 ohm", fill=(15, 23, 42), font=f)
    draw.text((36, 144), "B. 1200 ohm", fill=(15, 23, 42), font=f)
    draw.text((36, 194), "C. 75 ohm", fill=(15, 23, 42), font=f)
    draw.text((36, 244), "D. 240 ohm", fill=(15, 23, 42), font=f)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def render_scenario2_incomplete_image(out_path: Path) -> None:
    """Ảnh chỉ chứa câu hỏi, bị thiếu hoàn toàn 4 phương án A/B/C/D."""
    img = Image.new("RGB", (980, 150), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    f = _load_font(22)
    draw.text((28, 34), "Câu 1. Mô hình tham chiếu OSI gồm bao nhiêu lớp (tầng) chức năng?", fill=(15, 23, 42), font=f)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def run_unit_checks() -> None:
    # 1. Verify 0 CDN in web/
    web_dir = ROOT / "web"
    for fn in ("index.html", "styles.css", "app.js"):
        txt = (web_dir / fn).read_text(encoding="utf-8")
        urls = re.findall(r"https?://[^\s'\"<>]+", txt)
        assert not urls, f"Phát hiện CDN ngoài trong web/{fn}: {urls}"
    assert "/api/parse_text" in (web_dir / "app.js").read_text(encoding="utf-8")
    assert "applyAndSolveTextBtn" in (web_dir / "index.html").read_text(encoding="utf-8")

    # 2. Verify parse_text backend parser on single, multi, and incomplete text
    single_txt = normalize_math_and_ocr_text(
        "Câu 1. Điện trở kết thúc RS-485 là?\nA. 50 Ω\nB. 120 Ω\nC. 75 Ω\nD. 240 Ω"
    )
    items_1 = parse_questions_from_text(single_txt)
    assert len(items_1) == 1 and items_1[0]["options"]["B"] == "120 Ω" and items_1[0]["detected_mode"] == "single_choice"

    multi_txt = normalize_math_and_ocr_text(
        "Câu 1. (Chọn nhiều đáp án) Các giao thức lớp ứng dụng TCP/IP?\nA. FTP\nB. SMTP\nC. DNS\nD. ARP\n"
        "Câu 2. (Đúng/sai) RS-485 dùng truyền vi sai?\nA. Đúng   B. Sai"
    )
    items_2 = parse_questions_from_text(multi_txt)
    assert len(items_2) == 2
    assert items_2[0]["detected_mode"] == "multi_choice"
    assert items_2[1]["detected_mode"] == "true_false" and items_2[1]["options"] == {"A": "Đúng", "B": "Sai"}

    inc_txt = normalize_math_and_ocr_text("Câu 1. Mô hình tham chiếu OSI gồm bao nhiêu lớp?")
    items_0 = parse_questions_from_text(inc_txt)
    assert len(items_0) == 0

    print("[PASS] Unit checks for /api/parse_text & Web UI (0 CDN) passed 100%!")


if __name__ == "__main__":
    run_unit_checks()
    if len(sys.argv) > 1:
        stage_dir = Path(sys.argv[1])
        render_scenario1_typo_image(stage_dir / "scenario1_typo_mcq.png")
        render_scenario2_incomplete_image(stage_dir / "scenario2_incomplete_q.png")
        print(f"[PASS] Staged browser test images in {stage_dir}")
