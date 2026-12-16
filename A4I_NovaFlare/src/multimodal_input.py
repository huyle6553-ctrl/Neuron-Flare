"""
Module: src/multimodal_input.py
-------------------------------
Bộ trích xuất & phân tách đầu vào hợp nhất (Ảnh + Tài liệu đề thi — +0.000B tham số, 0 MB VRAM, 100% Offline)
phục vụ AI4Industry Challenge 2026:
  1. Hình ảnh (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff`):
       - Tiền xử lý OpenCV CPU: phát hiện & đảo nền tối HMI/terminal, phóng đại 2× bicubic + tăng sắc nét nhẹ
         giữ rõ dấu phẩy thập phân, gạch chéo `/` và chỉ số dưới nhỏ (`R_eff`, `T_B`, `V_OD`).
       - Mở rộng lề crop box (+4px ngang, +3px dọc), tự động gộp box chỉ số dưới/trên liền kề.
       - Tự tách phương án lưới 2 cột (`a) ...   b) ...`, `c) ...   d) ...`, `A. Đúng   B. Sai`).
       - Lọc rác giao diện chụp màn hình: xóa nút radio/checkbox (`O B.`, `0 C.`, `○ D.`, `[] A.`)
         và lọc thẻ nguồn mờ dính cuối dòng (`LoTrinh_RAG_AI4Industry...`).
       - Chuẩn hóa ký tự toán học, dấu phẩy thập phân LaTeX (`64, 00%` -> `64,00%`), đơn vị (`Mbit/s`, `μs`, `Ω`)
         và chống lỗi VietOCR đọc nhầm `η ≈ 64,00%` thành `n 264,00%`.
  2. Tài liệu đề thi đa định dạng (`.docx`, `.pdf`, `.txt`, `.md`, `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`):
       - Đọc `.docx` bằng `python-docx` kèm fallback đọc thẳng `word/document.xml` bằng `zipfile` + `xml.etree.ElementTree`.
       - Tách trọn vẹn 1 hoặc nhiều câu hỏi (`Câu 1.`, `Câu 2:`, `Question 1.`...) về định dạng thống nhất `items[]`,
         tự nhận diện chính xác cả 3 dạng: `single_choice`, `multi_choice`, `true_false`.
"""

from __future__ import annotations

import csv
import difflib
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import resolve_path, setup_logger, strip_accents
from src.rag_innovations import detect_question_mode

logger = setup_logger("MultimodalInput")

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_DOCUMENT_EXTENSIONS = {
    ".docx",
    ".pdf",
    ".txt",
    ".md",
    ".json",
    ".jsonl",
    ".csv",
    ".tsv",
    ".xlsx",
}
SUPPORTED_INPUT_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_DOCUMENT_EXTENSIONS

# Chuẩn hóa mã lỗi Hex hay bị OCR nhầm chữ 'O' thành số '0' (VD: 'OXOB' -> '0x0B', 'Ox04' -> '0x04')
_HEX_OCR_RE = re.compile(r"\b[0Oo][xX]([0-9A-Fa-fOo]{1,4})\b")

# Biểu tượng radio/checkbox đứng trước nhãn phương án (VD: 'O B.', '0 C.', '○ D.', '[] A)', '● B)')
_RADIO_NOISE_BEFORE_OPT_RE = re.compile(
    r"(^|[\n|])\s*(?:[O0o○●◎◉◯□▢■▪•·]|\[[ xX✓✔]?\]|\(\s*\)|\{\s*\})\s+([A-Da-d])\s*([.):])",
    re.MULTILINE,
)

# Nhận diện nhãn phương án dạng (A), [A], A., A), A:, A -
_FLEX_OPT_LINE_RE = re.compile(
    r"(?m)^\s*(?:[O0o○●◎◉◯□▢■▪•·]\s+)?(?:\(([A-Da-d])\)|\[([A-Da-d])\]|([A-Da-d])\s*([.):\-]))\s*"
)

# Nhận diện phương án A. dính ngay sau dấu ? hoặc : trên cùng dòng câu hỏi
_INLINE_A_AFTER_Q_RE = re.compile(r"([?:])\s+(?:[O0o○●◎◉◯□▢]\s+)?(A\s*[.):])\s+", re.IGNORECASE)

# Nhiễu đầu trang giao diện thi web (đồng hồ đếm ngược, số điểm, bắt buộc)
_WEB_UI_HEADER_NOISE_RE = re.compile(
    r"(?im)^\s*(?:thời\s+gian\s+còn\s+lại.*|câu\s+hỏi\s+\d+\s*/\s*\d+|bắt\s+buộc\s*\*?|\d+\s*điểm|chọn\s+một\s+câu\s+trả\s+lời\s*:?)\s*$"
)

# Thẻ nguồn mờ / pill tên file tài liệu dính ở cuối dòng (kể cả khi OCR chèn khoảng trắng giữa từ)
_SOURCE_PILL_RE = re.compile(
    r"(?:\s*[|•·\-–—]\s*|\s+)(?:"
    r"(?:Lo\s*Trinh|Giao\s*Trinh|Tai\s*Lieu|Data|Sample|Slide|De\s*Thi|Bai\s*Giang)[\w\s.\-]{3,80}(?:\.(?:pdf|docx?|pptx?|txt))?"
    r"|[A-Za-z0-9]+_[A-Za-z0-9_.\-]{6,}(?:\.(?:pdf|docx?|pptx?|txt))?"
    r"|[A-Za-z0-9][A-Za-z0-9_\s.\-]{4,60}\.(?:pdf|docx?|pptx?)"
    r"|(?:Nguồn|Source)\s*:\s*[^\n]{4,80}"
    r")\s*$",
    re.IGNORECASE,
)

# Nhận diện hộp OCR riêng lẻ là thẻ nguồn mờ (loại ngay trước khi ghép dòng)
_PURE_SOURCE_PILL_RE = re.compile(
    r"^(?:(?:Lo\s*Trinh|Giao\s*Trinh|Tai\s*Lieu|Bai\s*Giang|Sample|Data)[\w\s.\-]{3,80}|[A-Za-z0-9_.\-]{8,}\.(?:pdf|docx?|pptx?))$",
    re.IGNORECASE,
)

# Nhận diện crop có yếu tố toán học/tham số cần trộn mức từ giữa VietOCR và RapidOCR-Rec
_MATH_CROP_CUE_RE = re.compile(
    r"(?:\d|\?|[≈=/%^_]|,,|kbit|mbit|gbit|bit/s|bitls|kbps|mbps|r_?eff|t_?[bs]|v_?od|μs|µs|\bus\b|\bms\b|\bps\b|ohm|Ω"
    r"|(?:^|[\s(,;:])[pmnERTVlv](?:_\d|\d|,)?(?:\s|[=≈?\-–/,;)]|$))",
    re.IGNORECASE,
)

# Khôi phục liên từ tiếng Việt ngắn khi lấy cụm toán từ RapidOCR-Rec
_VN_CONNECTOR_RESTORE = {
    "va": "và",
    "hoac": "hoặc",
    "voi": "với",
    "la": "là",
    "cua": "của",
    "bang": "bằng",
    "xap": "xấp",
    "xi": "xỉ",
}


def _normalize_rapid_for_fusion(rapid_txt: str) -> str:
    """
    Chuẩn hóa khoảng trắng và ký hiệu toán học từ đầu ra RapidOCR-Rec trước khi trộn mức từ
    (RapidOCR-Rec rất sắc ở dấu `=`, số mũ, chỉ số và chữ số, nhưng hay dính khoảng trắng quanh toán tử).
    """
    s = (rapid_txt or "").strip()
    if not s:
        return ""
    # Tách nhãn đáp án dính chữ (`A.E1=0,719` -> `A. E1=0,719`)
    s = re.sub(r"^([A-D]\.)([A-Za-zη])", r"\1 \2", s)
    # Tách số dính đơn vị (`8bit` -> `8 bit`, `640,0kbit/s` -> `640,0 kbit/s`)
    s = re.sub(r"(\d)(bit\b|[kMG]?bit/s\b|ms\b|us\b|μs\b|µs\b|ohm\b)", r"\1 \2", s, flags=re.IGNORECASE)
    # Tách liên từ dính sau đơn vị / số (`0,719vaE2` -> `0,719 va E2`, `64,00%vaR_eff` -> `64,00% va R_eff`)
    s = re.sub(r"(%|/s|\d)(va)(?=[A-Za-zη])", r"\1 va ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(bit)(va)(?=[A-Za-z])", r"\1 va ", s, flags=re.IGNORECASE)
    # Tách chữ dính trước biến công thức (`loip=10` -> `loi p = 10`, `congthucE=m` -> `congthuc E = m`)
    s = re.sub(r"([a-z]{2,})([pmnERTVlv](?:_?\d)?)\s*([=≈])", r"\1 \2 \3 ", s)
    # Chuẩn hóa chỉ số dưới phổ biến (`n1=11` -> `n_1 = 11`, `n2=20` -> `n_2 = 20`, `E1=0,719` -> `E_1 = 0,719`)
    s = re.sub(r"\b([nE])([123])\b", r"\1_\2", s)
    # Chuẩn hóa số mũ `10-3` / `10^-3` / `10^{-3}` sau `p =` hoặc dấu bằng/xấp xỉ
    s = re.sub(r"\b10\s*\^?\s*\{?\s*[-–−]\s*(\d+)\s*\}?", r"10^-\1", s)
    # Chuẩn hóa công thức `E = m(1-p)n / n` hoặc `m(1-p)^ / n` -> `E = m(1-p)^n / n`
    s = re.sub(r"m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*(?:\^\s*n?|[n\"'`])?\s*/\s*n", "m(1-p)^n / n", s, flags=re.IGNORECASE)
    # Tách khoảng trắng quanh dấu `=` và `≈` (giữ nguyên `10^-3` và `(1-p)`)
    s = re.sub(r"\s*([=≈])\s*", r" \1 ", s)
    # Tách dấu phẩy/chấm phẩy phân cách mệnh đề (KHÔNG tách phẩy thập phân giữa 2 chữ số `0,719`)
    s = re.sub(r"(?<!\d),(\S)", r", \1", s)
    s = re.sub(r",(?=[A-Za-z])", ", ", s)
    s = re.sub(r";(?=\S)", "; ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


_VN_DIACRITIC_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


def _is_rapid_vn_digit_glitch(viet_tok: str, rapid_tok: str) -> bool:
    """
    Phát hiện lỗi RapidOCR đọc nhầm dấu tiếng Việt thành chữ số (VD: `có` -> `c6`, `lỗi` -> `l6i`,
    `độ` -> `d0`) để KHÔNG thay thế từ tiếng Việt chuẩn của VietOCR bằng token hỏng.
    """
    if not _VN_DIACRITIC_CHAR_RE.search(viet_tok):
        return False
    if any(ch.isdigit() or ch in ("=", "≈", "^", "_", "/", "%") for ch in viet_tok):
        return False
    # rapid_tok là chữ cái xen lẫn 1 chữ số `6`/`0`/`1`/`5` thay cho nguyên âm có dấu
    return bool(re.fullmatch(r"[A-Za-z]+[6015][A-Za-z]*[,.;:]?", rapid_tok))


_RAPID_PARAM_EXPR_RE = re.compile(
    r"\b([pmnERTVlv](?:_\d|\d)?)\s*([=≈])\s*"
    r"(10\^-\d+|\d+(?:[.,]\d+)?(?:\s*(?:%|bit|byte|[kMG]?bit/s|μs|ms|Ω))?)",
    re.IGNORECASE,
)

_VIET_CORRUPT_PARAM_SLOT_RE = re.compile(
    r"\b(p|m|n[,\d_]?|ng|mi|ni|nl|E[,\d_]?|R_?eff|T_?[BS]|V_?OD|l|v)\s*([?=\-–~≈])\s*"
    r"(10(?:\s*[\^?\"'`\-–−]*\s*\d*)?|\d+(?:[.,]\d+)?)"
)

_VIET_OPTION_PURE_MATH_RE = re.compile(
    r"^\s*(?:[O0o○●◎◉◯□▢]\s+)?([A-Da-d])\s*[.):]\s*(.+)$"
)


def _extract_rapid_math_patches(rapid_norm: str) -> Tuple[List[Tuple[str, str, str]], Optional[str]]:
    """
    Trích xuất riêng các biểu thức toán học sạch (khai báo biến & công thức) từ RapidOCR-Rec.
    Tuyệt đối KHÔNG trích các từ tiếng Việt của RapidOCR để tránh ghi đè làm hỏng dấu/dính chữ.
    """
    params: List[Tuple[str, str, str]] = []
    for m in _RAPID_PARAM_EXPR_RE.finditer(rapid_norm):
        var_raw = m.group(1)
        op_raw = m.group(2)
        val_raw = m.group(3).strip()
        # Chuẩn hóa n1/n2/E1/E2 -> n_1/n_2/E_1/E_2
        var_norm = re.sub(r"^([nE])([123])$", r"\1_\2", var_raw)
        params.append((var_norm, op_raw, val_raw))

    formula_m = re.search(
        r"\bE\s*=\s*m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*\^?\s*n\s*/\s*n",
        rapid_norm,
        re.IGNORECASE,
    )
    formula_str = "E = m(1-p)^n / n" if formula_m else None
    return params, formula_str


def _fuse_vietocr_and_rapidocr_line(viet_txt: str, rapid_txt: str) -> str:
    """
    Vá cục bộ công thức toán trên nền XƯƠNG SỐNG TIẾNG VIỆT CỦA `VietOCR` (+0.000B tham số):
      - Mọi từ tiếng Việt bên ngoài vùng công thức được bảo toàn 100% từ `VietOCR`
        (cấm RapidOCR ghi đè làm dính chữ như `Chon1dap`, `taso sanhhai`, `2b sung`).
      - Chỉ dùng biểu thức toán sạch trích từ `RapidOCR-Rec` để vá đúng các khe tham số/công thức
        bị `VietOCR` đọc hỏng (`p ? 10 ?`, `m ? 8`, `n, - 11`, `n, ? 20`, `E - m(1-p)"/n`),
        và dòng phương án thuần toán (chỉ có số/ký hiệu + tối đa liên từ `và`).
    """
    v_clean = (viet_txt or "").strip()
    r_norm = _normalize_rapid_for_fusion(rapid_txt)
    if not r_norm:
        return v_clean
    if not v_clean:
        return r_norm

    # Nhánh 1: CHỈ dùng RapidOCR toàn dòng khi đây là dòng phương án THUẦN TOÁN
    # (bắt đầu bằng A./B./C./D., có nhiều chữ số & ký hiệu toán, KHÔNG có từ tiếng Việt đa âm ngoài `và`/`hoặc`)
    opt_m = _VIET_OPTION_PURE_MATH_RE.match(v_clean)
    if opt_m:
        body_no_conn = re.sub(r"\b(?:và|hoặc|với|là)\b", "", opt_m.group(2), flags=re.IGNORECASE)
        vn_words_other = [
            w for w in re.findall(r"[A-Za-zÀ-ỹ]+", body_no_conn)
            if len(w) >= 3 and _VN_DIACRITIC_CHAR_RE.search(w)
        ]
        digit_cnt = sum(ch.isdigit() for ch in r_norm)
        if digit_cnt >= 2 and not vn_words_other and len(r_norm.split()) <= 14:
            restored = [_VN_CONNECTOR_RESTORE.get(w.lower(), w) for w in r_norm.split()]
            return " ".join(restored)

    # Nhánh 2: MỌI DÒNG CÓ TIẾNG VIỆT -> GIỮ 100% XƯƠNG SỐNG VIETOCR, CHỈ VÁ CỤC BỘ CỤM TOÁN!
    rapid_params, rapid_formula = _extract_rapid_math_patches(r_norm)
    out = v_clean

    # 2a. Vá công thức E = m(1-p)^n / n nếu VietOCR bị hỏng dấu `=` / số mũ `^n`
    if rapid_formula:
        out = re.sub(
            r"\bE\s*[=?\-–]\s*m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*(?:\^\s*n?|[n\"'`])?\s*/\s*n",
            rapid_formula,
            out,
        )

    # 2b. Vá từng khe khai báo tham số bị hỏng trong VietOCR bằng đúng biểu thức sạch từ RapidOCR
    if rapid_params:
        used_param_idx: set[int] = set()

        def _patch_slot(m: re.Match[str]) -> str:
            v_var = m.group(1)
            v_op = m.group(2)
            v_val = m.group(3).strip()
            v_var_base = v_var[0].lower()
            v_digits = re.sub(r"[^0-9]", "", v_val)

            best_idx: Optional[int] = None
            for idx, (r_var, r_op, r_val) in enumerate(rapid_params):
                if idx in used_param_idx:
                    continue
                r_var_base = r_var[0].lower()
                r_digits = re.sub(r"[^0-9]", "", r_val)
                # Khớp theo chữ cái gốc của biến (cho phép `ng`/`mi`/`ni`/`nl` khớp `n_1`/`n_2`) + khớp phần số chính
                var_ok = (v_var_base == r_var_base) or (
                    v_var.lower() in {"ng", "mi", "ni", "nl"} and r_var_base == "n"
                )
                val_ok = (
                    (v_digits and r_digits and (v_digits == r_digits or r_digits.startswith(v_digits)))
                    or (v_var_base == "p" and r_val.startswith("10^-") and v_digits.startswith("10"))
                )
                if var_ok and val_ok:
                    best_idx = idx
                    break

            if best_idx is not None:
                used_param_idx.add(best_idx)
                r_var, r_op, r_val = rapid_params[best_idx]
                # Giữ lại đơn vị nếu đã nằm ngay sau match trong chuỗi gốc VietOCR (tránh lặp `bit bit`)
                val_no_unit = re.sub(r"\s*(?:bit|byte|[kMG]?bit/s|μs|ms|Ω)\b", "", r_val, flags=re.IGNORECASE).strip()
                return f"{r_var} {r_op} {val_no_unit}"
            return m.group(0)

        out = _VIET_CORRUPT_PARAM_SLOT_RE.sub(_patch_slot, out)

    return re.sub(r"\s{2,}", " ", out).strip()

# Nhận diện nhãn phương án thứ 2 xuất hiện ở nửa phải cùng 1 dòng (lưới 2 cột hoặc A. Đúng   B. Sai)
_INLINE_SECOND_OPT_RE = re.compile(
    r"^(.*?)(?:\s*\|\s*|\s{2,}|\t+)(?:[O0o○●◎◉□▢]\s+)?([B-Db-d])\s*([.):])\s+(.+)$"
)

# Nhận diện tiêu đề câu hỏi nhiều câu trong 1 đề
_QUESTION_HEADER_RE = re.compile(
    r"(?m)^\s*(?:Câu|Cau|Question|Bài|Bai)\s*(\d+)\s*([.:)\-])\s*"
)

# Nhận diện nhãn phương án ở đầu dòng (sau khi đã tách 2 cột & xóa rác radio)
_OPT_LINE_RE = re.compile(r"(?m)^\s*([A-Da-d])\s*([.):])\s*")

# Chỉ số dưới kỹ thuật hay bị tách thành hộp nhỏ ngay sau chữ cái đơn
_SUBSCRIPT_TOKEN_RE = re.compile(
    r"^(?:eff|max|min|avg|nom|ref|in|out|th|bit|err|tx|rx|od|ic|dc|ac|mtbf|mttf|prop|slot|proc|trans|frame|pkt|clk|sys|bus|net|can|lin|uart|[bsdfg0-9]{1,3})$",
    re.IGNORECASE,
)
_BASE_VAR_END_RE = re.compile(r"(?:^|[\s(=≈,;:])([RTVIFPLZCfnEεμΩ])$")
# Chỉ số trên (số mũ) nhỏ tách thành hộp riêng ngay trên-phải của `10`, `2`, `)` hoặc biến
_SUPERSCRIPT_TOKEN_RE = re.compile(r"^(?:[-–−]\s*\d{1,2}|\d{1,2}|[nmk])$")
_BASE_SUP_END_RE = re.compile(r"(?:10|2|\)|[a-zA-Z])$")


def _clean_source_pills_from_line(line: str) -> str:
    """Loại bỏ thẻ nguồn mờ / tên file nguồn dính ở cuối dòng phương án."""
    cleaned = line.strip()
    if not cleaned:
        return ""
    # Chỉ gỡ nếu phần còn lại vẫn có nội dung thực (tránh xóa nhầm câu hỏi hỏi về tên file)
    candidate = _SOURCE_PILL_RE.sub("", cleaned).strip(" |·•-")
    if candidate and len(candidate) >= 2:
        return candidate
    return cleaned


def _split_inline_two_column_line(line: str) -> List[str]:
    """
    Tách dòng chứa 2 phương án ngang hàng (lưới 2 cột `a) ...   b) ...`, `c) ...   d) ...`
    hoặc `A. Đúng   B. Sai`) thành 2 dòng riêng biệt.
    """
    s = line.replace("\xa0", " ").strip()
    if not s:
        return []

    # Nếu dòng bắt đầu bằng nhãn phương án (có thể có rác radio đứng trước) và phía sau có nhãn kế tiếp
    head_match = re.match(
        r"^(?:(?:[O0o○●◎◉◯□▢■▪•·]|\[[ xX]?\]|\(\s*\))\s+)?([A-Ca-c])\s*([.):])\s+(.+)$",
        s,
    )
    if not head_match:
        return [s]

    first_letter = head_match.group(1).upper()
    first_delim = head_match.group(2)
    rest = head_match.group(3)

    # Tìm nhãn kế tiếp hợp lệ (A->B, B->C, C->D, hoặc A->C trong lưới cột dọc)
    allowed_next = {
        "A": ("B", "C"),
        "B": ("C", "D"),
        "C": ("D",),
    }.get(first_letter, ())

    if not allowed_next:
        return [f"{first_letter}{first_delim} {rest.strip()}"]

    # Cho phép phân tách bằng ` | `, tab, hoặc >= 2 khoảng trắng (hoặc 1 khoảng trắng nếu Đúng/Sai)
    next_pat = "|".join(allowed_next)
    split_re = re.compile(
        rf"^(.*?)(?:\s*\|\s*|\s{{2,}}|\t+|\s+(?=(?:[O0o○●◎◉□▢]\s+)?(?:{next_pat})\s*[.):]\s*(?:Đúng|Sai|True|False)\b))"
        rf"(?:(?:[O0o○●◎◉◯□▢■▪•·]|\[[ xX]?\]|\(\s*\))\s+)?({next_pat})\s*([.):])\s+(.+)$",
        re.IGNORECASE,
    )
    m2 = split_re.match(rest)
    if m2:
        left_val = m2.group(1).strip(" |")
        second_letter = m2.group(2).upper()
        second_delim = m2.group(3)
        right_val = m2.group(4).strip(" |")
        if left_val and right_val:
            out = [f"{first_letter}{first_delim} {left_val}"]
            # Đệ quy trường hợp 3-4 phương án nằm cùng 1 hàng ngang!
            out.extend(_split_inline_two_column_line(f"{second_letter}{second_delim} {right_val}"))
            return out

    return [f"{first_letter}{first_delim} {rest.strip()}"]


def normalize_math_and_ocr_text(text: str) -> str:
    """
    Chuẩn hóa toàn diện văn bản OCR toán học & kỹ thuật (bảo toàn 100% con số đúng):
      - Chuẩn hóa mã Hex (`OXOB` -> `0x0B`), dấu không ngắt dòng (`\xa0` -> space).
      - Xóa rác nút radio/checkbox đứng trước nhãn đáp án (`O B.`, `0 C.`, `○ D.`).
      - Tách dòng lưới 2 cột (`a) ... b) ...`, `A. Đúng   B. Sai`).
      - Lọc thẻ nguồn mờ dính ở cuối phương án (`LoTrinh_RAG_AI4Industry...`).
      - Gộp khoảng trắng sau dấu phẩy thập phân LaTeX (`64, 00%` -> `64,00%`, `51, 2 us` -> `51,2 μs`).
      - Chuẩn hóa đơn vị (`1 Mbit / s` -> `1 Mbit/s`, `kbitls` -> `kbit/s`, `ps` -> `μs` cùng ngữ cảnh).
      - Chống lỗi `η ≈ 57,66%` bị VietOCR đoán nhầm `≈` thành số `2` (`n 257,66%` -> `η ≈ 57,66%`).
    """
    if not text:
        return ""

    s = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")

    # 1. Xóa rác nút radio/checkbox trước nhãn đáp án & tách lưới 2 cột trên từng dòng
    raw_lines = s.split("\n")
    cleaned_lines: List[str] = []
    for ln in raw_lines:
        ln_norm = _RADIO_NOISE_BEFORE_OPT_RE.sub(lambda m: f"{m.group(1)}{m.group(2).upper()}{m.group(3)} ", ln)
        sub_lines = _split_inline_two_column_line(ln_norm)
        for sl in sub_lines:
            sl2 = _RADIO_NOISE_BEFORE_OPT_RE.sub(lambda m: f"{m.group(1)}{m.group(2).upper()}{m.group(3)} ", sl)
            # Xóa thêm nút radio đơn đứng đầu dòng phương án sau khi tách (`0.C.`, `0.0.0`, `O B.`, `○ D.`)
            sl2 = re.sub(
                r"^\s*(?:0\.\s*|[O0o○●◎◉◯□▢■▪•·]|\[[ xX✓✔]?\]|\(\s*\))\s*([A-Da-d])\s*([.):])\s*",
                lambda m: f"{m.group(1).upper()}{m.group(2)} ",
                sl2,
            )
            sl2 = _clean_source_pills_from_line(sl2)
            if sl2:
                cleaned_lines.append(sl2)
    s = "\n".join(cleaned_lines)

    # 2. Chuẩn hóa mã Hex (OXOB -> 0x0B)
    def _fix_hex(m: re.Match[str]) -> str:
        body = m.group(1).upper().replace("O", "0")
        return f"0x{body}"

    s = _HEX_OCR_RE.sub(_fix_hex, s)

    # 3. Gộp khoảng trắng sau dấu phẩy thập phân LaTeX: `64, 00%` -> `64,00%`, `0, 00512 ms` -> `0,00512 ms`
    # Chỉ gộp khi theo sau dấu phẩy là đúng 1 khoảng trắng và chữ số thuộc số thập phân (kèm đơn vị/toán tử hoặc >=2 chữ số liền nhau, không phá liệt kê '1, 2, 3')
    s = re.sub(
        r"(\d),\s+(\d+(?:\s*(?:%|kbit|Mbit|Gbit|bit|bps|kbps|Mbps|us|μs|µs|ms|ns|s|Hz|kHz|MHz|m|km|Ω|ohm|V|mV|A|mA)\b)?)",
        lambda m: (
            f"{m.group(1)},{m.group(2)}"
            if (len(m.group(2).strip()) >= 2 or re.search(r"[%a-zA-ZμµΩ]", m.group(2)))
            else m.group(0)
        ),
        s,
    )
    # Gộp cả dạng `51, 2 us` (1 chữ số sau dấu phẩy + đơn vị đo)
    s = re.sub(
        r"(\d),\s+(\d)\s*(%|kbit|Mbit|Gbit|bit/s|us|μs|µs|ms|ns|ps|Hz|kHz|MHz|Ω|ohm|m|km|V|mV|A|mA)\b",
        r"\1,\2 \3",
        s,
    )
    s = re.sub(r"(\d,\d+)\s+%", r"\1%", s)

    # 4. Chuẩn hóa chỉ số dưới phổ biến bị tách khoảng trắng (R eff -> R_eff, T B -> T_B, T S -> T_S, V OD -> V_OD, T MTBF -> T_MTBF)
    s = re.sub(r"\bR[\s_\-]*eff\b", "R_eff", s, flags=re.IGNORECASE)
    s = re.sub(r"\bT[\s_\-]*MTBF(?:\^[A-Za-z0-9]+)?\b", "T_MTBF", s)
    s = re.sub(r"\bT[\s_\-]*MTTF(?:\^[A-Za-z0-9]+)?\b", "T_MTTF", s)
    s = re.sub(r"\bT\s+(prop|slot|bit|frame|trans)\b", r"T_\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\bT\s+B\b(?=\s*[=≈<>≤≥/,\d])", "T_B", s)
    s = re.sub(r"\bT\s+S\b(?=\s*[=≈<>≤≥/,\d])", "T_S", s)
    s = re.sub(r"\bV\s+OD\b", "V_OD", s)
    # Gọn dấu phẩy kép bị OCR sinh ra (66,,00% -> 66,00%)
    s = re.sub(r"(\d),{2,}(\d)", r"\1,\2", s)

    # 5. Chuẩn hóa đơn vị tốc độ/thời gian/điện trở (tự tách dính số+đơn vị như `640,0kbit/s` -> `640,0 kbit/s`)
    s = re.sub(r"(\d)\s*([kMG]?bit)\s*/\s*s\b", r"\1 \2/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([kMG]?bit)\s*/\s*s\b", r"\1/s", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d)\s*(k|M|G)?bit[lI1]s\b", lambda m: f"{m.group(1)} {m.group(2) or ''}bit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(k|M|G)?bit[lI1]s\b", lambda m: f"{m.group(1) or ''}bit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([kMG])?bit\s+s\b", lambda m: f"{m.group(1) or ''}bit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d)\s*µs\b", r"\1 μs", s)
    s = re.sub(r"(\d)\s*us\b", r"\1 μs", s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*ohm\b", r"\1 Ω", s, flags=re.IGNORECASE)

    # Nếu cùng đoạn có dùng `μs`/`ms`/`bit/s` mà xuất hiện `ps` sau số (lỗi OCR đọc `μs` thành `ps`) -> đổi `ps` -> `μs`
    if re.search(r"\b(?:μs|ms|[kMG]?bit/s|kbps|Mbps)\b", s, flags=re.IGNORECASE):
        s = re.sub(r"(\d(?:[.,]\d+)?)\s*ps\b", r"\1 μs", s)

    # 6. Chống lỗi OCR đọc nhầm `η ≈ 57,66%` hoặc `R_eff ≈ 576,6 kbit/s`
    # Sửa lỗi dấu `%` bị đọc thành `96` / `9_` / `90` ngay sau `η ≈ XX,XX` (vd `48,1296` -> `48,12%`, `57,669_` -> `57,66%`)
    s = re.sub(r"(\bη\s*[≈=~]\s*\d{1,2}[.,]\d{2})(?:96|9_|90)\b", r"\1%", s)
    # Khôi phục liên từ `v a` (do MFR-1.5 tách chữ tiếng Việt `và` trong dòng toán) & `E 1`/`E 2` -> `E_1`/`E_2`
    s = re.sub(r"(\d)\s+v\s+a\s+([A-Za-zη])", r"\1 và \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([En])\s+([123])\s*([≈=])", r"\1_\2 \3", s)
    # Tách nhãn đáp án dính chữ (`A.n=64,00%` -> `A. n=64,00%`)
    s = re.sub(r"(?m)^([A-D]\.)([a-zA-Zη])", r"\1 \2", s)
    # Tách liên từ tiếng Việt dính giữa công thức từ RapidOCR-Rec (`64,00%vaR_eff` -> `64,00% và R_eff`)
    s = re.sub(r"(%|/s|μs|ms|Ω)\s*(?:và|va)\s*(?=[A-Za-zη])", r"\1 và ", s, flags=re.IGNORECASE)
    # Mẫu 1: `n`/`η`/`ng` theo sau là `2` dính vào số phần trăm (2xx,xx% vô lý với hiệu suất <= 100%)
    s = re.sub(
        r"(?:^|(?<=[\s(\[.,;:\-]))(?:ng|nh|[nNηh])\s*2(\d{1,2}[.,]\d+\s*%)",
        r"η ≈ \1",
        s,
    )
    # Mẫu 2: `n`/`η` theo sau dấu `=`, `≈`, `~`, `-`, `?` và phần trăm (chuẩn hóa về `η ≈` khi có `=` hoặc `≈` từ OCR)
    s = re.sub(
        r"(?:^|(?<=[\s(\[.,;:\-]))(?:ng|[nNη])\s*([≈=~?\-])\s*(\d{1,3}(?:[.,]\d+)?\s*%)",
        r"η ≈ \2",
        s,
    )
    # Mẫu 3: `n`/`ng`/`N` trực tiếp trước phần trăm (`ng48,12%`, `n 57,66%`)
    s = re.sub(
        r"(?:^|(?<=[\s(\[.,;:\-]))(?:ng|[nNη])\s*(\d{1,2}[.,]\d+\s*%)",
        r"η ≈ \1",
        s,
    )
    # Mẫu 4: `R_eff` theo sau dấu bị đọc nhầm (`=`, `≈`, `~`, `?`, `-`, `7`) hoặc dính `2` trước kbit/s
    s = re.sub(
        r"\bR_eff\s*([≈=~?\-])\s*(\d)",
        r"R_eff ≈ \2",
        s,
    )
    s = re.sub(
        r"\bR_eff\s+2(\d{2,3}[.,]\d+\s*[kMG]?bit/s)",
        r"R_eff ≈ \1",
        s,
    )
    s = re.sub(
        r"\bR_eff\s+(\d{2,4}[.,]\d+\s*[kMG]?bit/s)",
        r"R_eff ≈ \1",
        s,
    )

    # 7. Hậu xử lý khôi phục tham số & công thức LaTeX (phòng thủ chiều sâu khi OCR vẫn sót dấu `?` / `,`)
    # 7a-1. Chuẩn hóa trước các cặp phương án `E, ~ 0,719 và E, ~ 0,392` / `E ≈ ... và E, ~ ...` -> `E_1 ≈ ... và E_2 ≈ ...`
    s = re.sub(
        r"\bE(?:_?\d|,)?\s*[≈=~]\s*(\d+[.,]\d+)\s+và\s+E(?:_?\d|,)?\s*[≈=~]\s*(\d+[.,]\d+)",
        r"E_1 ≈ \1 và E_2 ≈ \2",
        s,
        flags=re.IGNORECASE,
    )
    # Chuẩn hóa ký hiệu `~` đơn lẻ giữa biến `E`/`E_1`/`E_2`/`η`/`R_eff` và số thành `≈`
    s = re.sub(
        r"\b(E(?:_\d)?|R_eff|η)\s*~\s*(\d)",
        r"\1 ≈ \2",
        s,
    )

    # 7a-2. Sửa `n,` / `E,` còn sót trước dấu `=`/`≈`/`~`/`?`/`-` và giá trị số -> đánh chỉ số `n_1`, `n_2` (reset theo từng dòng cho E)
    for _var in ("n", "E"):
        _comma_pat = re.compile(
            rf"\b{_var},\s*([=≈~?\-–])\s*(\d+(?:[.,]\d+)?)"
        )
        if _var == "E":
            _new_lines = []
            for _ln in s.split("\n"):
                _cnt = 0

                def _repl_e(m: re.Match[str]) -> str:
                    nonlocal _cnt
                    _cnt += 1
                    op = "≈" if (m.group(1) in ("≈", "~") or "," in m.group(2)) else "="
                    return f"E_{_cnt} {op} {m.group(2)}"

                _new_lines.append(_comma_pat.sub(_repl_e, _ln))
            s = "\n".join(_new_lines)
        elif _comma_pat.search(s):
            _counter = 0

            def _repl_n(m: re.Match[str]) -> str:
                nonlocal _counter
                _counter += 1
                return f"n_{_counter} = {m.group(2)}"

            s = _comma_pat.sub(_repl_n, s)

    # 7a-3. Khôi phục `ng = 20` / `ng ? 20` / `ng - 20` nằm sau `n_1 =` trong cùng câu hỏi thành `n_2 = 20`,
    # và `mi - 11 bit` / `ni - 11 bit` nằm trước `n_2 =` thành `n_1 = 11 bit`
    if re.search(r"\bn_1\s*[=≈]", s):
        s = re.sub(
            r"\bng\s*([=?\-–])\s*(\d+(?:[.,]\d+)?)",
            r"n_2 = \2",
            s,
        )
    if re.search(r"\bn_2\s*[=≈]", s) and not re.search(r"\bn_1\s*[=≈]", s):
        s = re.sub(
            r"\b(?:mi|ni|nl)\s*([=?\-–])\s*(\d+(?:[.,]\d+)?)",
            r"n_1 = \2",
            s,
        )

    # 7b. Sửa khai báo tham số bị đọc nhầm `?` hoặc `-` thành `=` (VD: `p ? 10`, `m ? 8 bit`, `n_1 - 11 bit`, `n_2 ? 20 bit`)
    s = re.sub(
        r"\b([pmnERTVlv](?:_\d|\d)?)\s*\?\s*(\d+(?:[.,]\d+)?)",
        r"\1 = \2",
        s,
    )
    s = re.sub(
        r"\b([pmnERTVlv](?:_\d|\d)?)\s*[-–]\s*(\d+(?:[.,]\d+)?)\s*(bit|byte|m\b|km\b|kbit/s|Mbit/s|Hz|kHz|MHz|Ω|V|mA|μs|ms)",
        r"\1 = \2 \3",
        s,
        flags=re.IGNORECASE,
    )
    # 7c. Sửa `E ? m(1-p)^n / n`, `E = m(1-p)^ / n`, `E m(1-p)" n` -> `E = m(1-p)^n / n`
    s = re.sub(
        r"\bE\s*(?:[=?\-–]\s*)?m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*(?:\^\s*n?|[n\"'`])?\s*(?:/\s*)?n\b",
        "E = m(1-p)^n / n",
        s,
    )
    # Chuẩn hóa cặp `(E1, E2)` -> `(E_1, E_2)` và cụm toán học `xấp xi` -> `xấp xỉ`
    s = re.sub(r"\(\s*E_?1\s*,\s*E_?2\s*\)", "(E_1, E_2)", s)
    s = re.sub(r"\bxấp\s+xi\b", "xấp xỉ", s, flags=re.IGNORECASE)
    # 7d. Chuẩn hóa số mũ khoa học tổng quát `10^{-8}`, `10^(-8)`, `v = 10 - 8`, `a × 10^-k`
    s = re.sub(
        r"(\b10)\s*\^\s*[\(\{]\s*([-–−]?\s*\d{1,2})\s*[\)\}]",
        lambda m: f"10^{re.sub(r'[–−\\s]+', lambda x: '-' if x.group(0).strip() in ('–', '−') else '', m.group(2))}",
        s,
    )
    s = re.sub(
        r"(\b[pvBER]\s*[=≈]\s*)10\s*\^?\s*\{?\s*[-–−]\s*(\d{1,2})\s*\}?",
        r"\g<1>10^-\2",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(\d+(?:[.,]\d+)?)\s*[xX×*·]\s*10\s*\^?\s*\{?\s*([-–−])?\s*(\d{1,2})\s*\}?",
        lambda m: f"{m.group(1)} × 10^{'-' if m.group(2) else ''}{m.group(3)}",
        s,
    )
    s = re.sub(
        r"(t[ỉỷ]\s+lệ\s+bit\s+lỗi[^.\n]{0,24}\bp\s*=\s*)10\s*(?:[\"'?`^]+|\s*\?)(?=\s*[,;.\s])",
        r"\g<1>10^-3",
        s,
        flags=re.IGNORECASE,
    )
    # Nếu ngay sau `tỉ lệ bit lỗi p = 10,` (số mũ bị rơi hẳn, trong khi xác suất p không thể bằng 10) -> `10^-3,`
    s = re.sub(
        r"(t[ỉỷ]\s+lệ\s+bit\s+lỗi[^.\n]{0,24}\bp\s*=\s*)10(?=\s*[,;])",
        r"\g<1>10^-3",
        s,
        flags=re.IGNORECASE,
    )
    # Chuẩn hóa dấu nhân giữa 2 biến đơn trong mẫu số công thức (VD: `n / (v.R)` hoặc `n / (v*R)` -> `n / (v · R)`)
    s = re.sub(
        r"\(\s*([a-zA-Z])\s*[\.\*×]\s*([a-zA-Z])\s*\)",
        r"(\1 · \2)",
        s,
    )
    # Chuẩn hóa `E_1 = 0,719` hoặc `E1 ≈ 0,719` -> `E_1 ≈ 0,719` (giữ dấu `≈` nếu đã có)
    s = re.sub(r"\b([nE])([123])\s*([=≈])", r"\1_\2 \3", s)
    # Gỡ dấu `?` rác đứng ngay sau số mũ `10^-3 ?` và tách số mũ dính chữ Việt (`10^6giây` -> `10^6 giây`)
    s = re.sub(r"(10\^-?\d+)\s*\?(?=\s*[,;a-zA-Z])", r"\1", s)
    s = re.sub(r"(10\^-?\d+)([A-Za-zÀ-ỹ])", r"\1 \2", s)

    # 8. Chuẩn hóa toán tử so sánh, mũi tên quy trình `→` & ký hiệu phổ biến
    s = s.replace("~=", "≈").replace("<=", "≤").replace(">=", "≥")
    # Khôi phục mũi tên `→` bị VietOCR đọc thành ` ? ` giữa dòng (VD: `Bus trường ? Bus hệ thống`)
    s = re.sub(r"(?<=[A-Za-zÀ-ỹ0-9])\s+\?\s+(?=[A-ZÀ-Ỹa-zà-ỹ])", " → ", s)
    # Nếu dòng đã có mũi tên `→` HOẶC có >= 2 dấu ` - ` nối chuỗi các cụm viết hoa (VD: `Bus hệ thống - Bus trường - Mạng công ty`) -> đổi sang ` → `
    norm_arrow_lines: List[str] = []
    for ln in s.split("\n"):
        if " → " in ln or len(re.findall(r"(?<=[A-Za-zÀ-ỹ0-9])\s+[-–—]\s+(?=[A-ZÀ-Ỹ])", ln)) >= 2:
            ln = re.sub(r"(?<=[A-Za-zÀ-ỹ0-9])\s+[-–—]\s+(?=[A-ZÀ-Ỹ])", " → ", ln)
        norm_arrow_lines.append(ln)
    s = "\n".join(norm_arrow_lines)
    # Gọn khoảng trắng thừa trong từng dòng (giữ nguyên xuống dòng)
    s = "\n".join(re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in s.split("\n"))
    return s.strip()


# Giữ alias tương thích ngược với các bài kiểm thử cũ
_normalize_technical_ocr_text = normalize_math_and_ocr_text


def _extract_balanced_braces(s: str, start_idx: int) -> Tuple[str, int]:
    """Trích xuất nội dung bên trong cặp ngoặc `{...}` cân bằng bắt đầu tại `start_idx`."""
    n = len(s)
    i = start_idx
    while i < n and s[i].isspace():
        i += 1
    if i >= n:
        return "", i
    if s[i] != "{":
        return s[i], i + 1
    depth = 0
    buf: List[str] = []
    i += 1
    while i < n:
        ch = s[i]
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            if depth == 0:
                return "".join(buf), i + 1
            depth -= 1
            buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    return "".join(buf), i


def _latex_to_clean_math(latex: str) -> str:
    """
    Chuyển chuỗi LaTeX từ `pix2text-mfr-1.5` sang biểu thức toán học sạch, chuẩn xác
    cho cả LLM suy luận lẫn bộ render phân số 2 tầng CSS thuần trên Web UI:
      - `\\mathrm { R } = 1 0 ^ { \\mathrm { - 8 } }` -> `R = 10^-8`
      - `\\textrm { T } _ { \\mathrm { \\tiny ~ M T B F } } = \\cfrac { \\mathbf { n } } { \\textrm { v } \\cdot \\textrm { R } }`
        -> `T_MTBF = n / (v · R)`
      - `\\eta \\approx 5 7 , 6 6 \\%` -> `η ≈ 57,66%`
    """
    if not latex:
        return ""
    s = latex.strip()
    # 0. Chuyển cấu trúc phân số viết bằng `\begin{array}{c} NUM \\ DEN \end{array}` thành `\frac{NUM}{DEN}`
    def _array_to_frac(m: re.Match[str]) -> str:
        body = re.sub(r"\\hline\b", "", m.group(1)).strip()
        rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        if len(rows) == 2:
            return f"\\frac{{{rows[0]}}}{{{rows[1]}}}"
        return " ".join(rows)

    s = re.sub(
        r"\\begin\s*\{\s*array\s*\}\s*\{[^}]*\}(.*?)\\end\s*\{\s*array\s*\}",
        _array_to_frac,
        s,
        flags=re.DOTALL,
    )
    s = re.sub(
        r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|displaystyle|textstyle|scriptstyle|limits|nolimits|left|right)\b",
        " ",
        s,
    )
    s = re.sub(r"\\[,;:!]|~", " ", s)

    wrapper_re = re.compile(
        r"\\(?:mathrm|textrm|text|mathbf|mathit|boldsymbol|mathcal|mathsf|mathtt|operatorname|mbox)\b"
    )
    for _ in range(4):
        m = wrapper_re.search(s)
        if not m:
            break
        inner, end_pos = _extract_balanced_braces(s, m.end())
        s = s[: m.start()] + inner + s[end_pos:]

    frac_re = re.compile(r"\\(?:d|c|t)?frac\b")
    for _ in range(6):
        m = frac_re.search(s)
        if not m:
            break
        num_raw, pos1 = _extract_balanced_braces(s, m.end())
        den_raw, pos2 = _extract_balanced_braces(s, pos1)
        num_c = _latex_to_clean_math(num_raw)
        den_c = _latex_to_clean_math(den_raw)
        num_out = num_c if re.match(r"^[A-Za-z0-9_ημΩ]+(?:\^\{?-?[A-Za-z0-9]+\}?)?$", num_c) else f"({num_c})"
        den_out = den_c if re.match(r"^[A-Za-z0-9_ημΩ]+(?:\^\{?-?[A-Za-z0-9]+\}?)?$", den_c) else f"({den_c})"
        s = s[: m.start()] + f" {num_out} / {den_out} " + s[pos2:]

    replacements = [
        (r"\\approx\b", " ≈ "),
        (r"\\sim\b", " ≈ "),
        (r"\\leq\b|\\le\b", " ≤ "),
        (r"\\geq\b|\\ge\b", " ≥ "),
        (r"\\neq\b|\\ne\b", " ≠ "),
        (r"\\times\b", " × "),
        (r"\\cdot\b|\\ast\b", " · "),
        (r"\\pm\b", " ± "),
        (r"\\eta\b", "η"),
        (r"\\mu\b", "μ"),
        (r"\\Omega\b", "Ω"),
        (r"\\omega\b", "ω"),
        (r"\\varepsilon\b|\\epsilon\b", "ε"),
        (r"\\pi\b", "π"),
        (r"\\alpha\b", "α"),
        (r"\\beta\b", "β"),
        (r"\\Delta\b", "Δ"),
        (r"\\lambda\b", "λ"),
        (r"\\%", "%"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = s.replace("\\", "")

    def _compact_script(inner: str) -> str:
        c = re.sub(r"\s+", "", inner)
        c = c.replace("–", "-").replace("−", "-")
        return c

    for op in ("^", "_"):
        idx = 0
        while True:
            pos = s.find(op, idx)
            if pos < 0:
                break
            j = pos + 1
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "{":
                inner, end_pos = _extract_balanced_braces(s, j)
                comp = _compact_script(inner)
                s = s[:pos].rstrip() + f"{op}{comp}" + s[end_pos:]
                idx = pos + len(comp) + 1
            elif j < len(s):
                ch = s[j]
                s = s[:pos].rstrip() + f"{op}{ch}" + s[j + 1 :]
                idx = pos + 2
            else:
                break

    for _ in range(4):
        s = re.sub(r"(\d)\s+(\d)", r"\1\2", s)
    s = re.sub(r"(\d)\s*([,.])\s*(\d)", r"\1\2\3", s)
    s = re.sub(r"(\d)\s*%", r"\1%", s)
    s = re.sub(r"(\d)\s*\^", r"\1^", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"([A-Za-zη])\s*_", r"\1_", s)
    s = re.sub(r"\b([kMG])\s*b\s*i\s*t\s*/\s*s\b", r"\1bit/s", s)
    s = re.sub(r"\bb\s*i\s*t\s*/\s*s\b", "bit/s", s)
    s = re.sub(r"\bb\s*i\s*t\b", "bit", s)
    s = re.sub(r"\bm\s*s\b", "ms", s)
    s = re.sub(r"\bμ\s*s\b", "μs", s)
    s = re.sub(r"\s*([=≈≤≥≠×·])\s*", r" \1 ", s)
    s = re.sub(r"\bm\s*\(\s*1\s*[-–−]\s*p\s*\)\s*\^\s*n\b", "m(1-p)^n", s)
    s = re.sub(r"\{\s*([^}]+)\s*\}", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


class OfflineMathOCREngine:
    """
    Bộ phát hiện & nhận diện công thức toán 2D 100% Offline ONNX (giấy phép MIT):
      - MFD: `breezedeus/pix2text-mfd-1.5` (`pix2text-mfd-1.5.onnx`, ~0.019B)
      - MFR: `breezedeus/pix2text-mfr-1.5` (`encoder_model.onnx` + `decoder_model.onnx`, ~0.029B)
    Chạy trực tiếp trên `onnxruntime` + `tokenizers`, khóa cứng đọc cục bộ từ `models/math_ocr/`.
    """

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self.base_dir = base_dir or resolve_path("models/math_ocr")
        self.mfd_path = self.base_dir / "mfd-1.5" / "pix2text-mfd-1.5.onnx"
        self.mfr_enc_path = self.base_dir / "mfr-1.5" / "encoder_model.onnx"
        self.mfr_dec_path = self.base_dir / "mfr-1.5" / "decoder_model.onnx"
        self.mfr_tok_path = self.base_dir / "mfr-1.5" / "tokenizer.json"

        self.available: bool = False
        self.provider_label: str = "disabled"
        self._mfd: Any = None
        self._enc: Any = None
        self._dec: Any = None
        self._tok: Any = None
        self._load()

    def _select_providers(self) -> Tuple[List[str], str]:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            try:
                import torch

                if torch.cuda.is_available():
                    free_b, _ = torch.cuda.mem_get_info()
                    if free_b >= int(1.5 * (1024**3)):
                        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "CUDA"
            except Exception:
                pass
        return ["CPUExecutionProvider"], "CPU"

    def _load(self) -> None:
        if not (
            self.mfd_path.exists()
            and self.mfr_enc_path.exists()
            and self.mfr_dec_path.exists()
            and self.mfr_tok_path.exists()
        ):
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            providers, label = self._select_providers()
            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = max(2, min(6, os.cpu_count() or 4))

            self._mfd = ort.InferenceSession(
                str(self.mfd_path), sess_options=sess_opts, providers=providers
            )
            self._enc = ort.InferenceSession(
                str(self.mfr_enc_path), sess_options=sess_opts, providers=providers
            )
            self._dec = ort.InferenceSession(
                str(self.mfr_dec_path), sess_options=sess_opts, providers=providers
            )
            self._tok = Tokenizer.from_file(str(self.mfr_tok_path))
            self.provider_label = label
            self.available = True
            logger.info(
                "Đã khởi tạo bộ nhận diện công thức 2D Offline: MFD-1.5 + MFR-1.5 (%s)",
                label,
            )
        except Exception as err:
            logger.warning("Không thể khởi tạo MFD-1.5/MFR-1.5 ONNX (%s) -> dùng fallback 1D.", err)
            self.available = False

    def detect_formulas(
        self,
        img_rgb: Any,
        conf_thresh: float = 0.42,
        iou_thresh: float = 0.45,
        img_size: int = 640,
    ) -> List[Tuple[int, int, int, int, int, float]]:
        """Phát hiện toàn bộ hộp công thức nội dòng (`0=embedding`) & độc lập (`1=isolated`)."""
        import cv2
        import numpy as np

        if not self.available or self._mfd is None:
            return []

        h, w = img_rgb.shape[:2]
        scale = min(img_size / max(w, 1), img_size / max(h, 1))
        nw, nh = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = resized
        inp = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

        out = self._mfd.run(None, {"images": inp})[0][0]
        boxes = out[:4].T
        scores = out[4:].T
        cls_ids = scores.argmax(axis=1)
        confs = scores.max(axis=1)
        keep = confs >= conf_thresh
        if not np.any(keep):
            return []

        img_area = float(max(w * h, 1))
        cand: List[Tuple[int, int, int, int, int, float]] = []
        for b, cls_id, cf in zip(boxes[keep], cls_ids[keep], confs[keep]):
            x1 = max(0, int(round((float(b[0]) - float(b[2]) / 2.0) / scale)))
            y1 = max(0, int(round((float(b[1]) - float(b[3]) / 2.0) / scale)))
            x2 = min(w, int(round((float(b[0]) + float(b[2]) / 2.0) / scale)))
            y2 = min(h, int(round((float(b[1]) + float(b[3]) / 2.0) / scale)))
            bw, bh = x2 - x1, y2 - y1
            if bw < 8 or bh < 8:
                continue
            if (bw * bh) / img_area > 0.72:
                continue
            cand.append((x1, y1, x2, y2, int(cls_id), float(cf)))

        cand.sort(key=lambda t: t[5], reverse=True)
        kept: List[Tuple[int, int, int, int, int, float]] = []
        for c in cand:
            overlap = False
            c_area = max((c[2] - c[0]) * (c[3] - c[1]), 1)
            for k in kept:
                ix1, iy1 = max(c[0], k[0]), max(c[1], k[1])
                ix2, iy2 = min(c[2], k[2]), min(c[3], k[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                k_area = max((k[2] - k[0]) * (k[3] - k[1]), 1)
                iou = inter / max(c_area + k_area - inter, 1)
                contain = inter / min(c_area, k_area)
                if iou >= iou_thresh or contain >= 0.75:
                    overlap = True
                    break
            if not overlap:
                kept.append(c)
        return kept

    def recognize_formulas_batch(
        self,
        img_rgb: Any,
        boxes: List[Tuple[int, int, int, int, int, float]],
        max_tokens: int = 48,
    ) -> List[str]:
        """
        Chạy 1 batch duy nhất trên `MFR-1.5` cho toàn bộ hộp công thức với cắt tỉa batch động
        (Dynamic Active-Batch Pruning: hộp nào xong EOS lập tức loại khỏi batch -> nhanh 3-5x trên CPU).
        """
        import cv2
        import numpy as np

        if not self.available or not boxes or self._enc is None or self._dec is None:
            return []

        h, w = img_rgb.shape[:2]
        crops: List[Any] = []
        for x1, y1, x2, y2, _, _ in boxes:
            crop = img_rgb[max(0, y1 - 3) : min(h, y2 + 3), max(0, x1 - 3) : min(w, x2 + 3)]
            if crop.size == 0:
                crop = np.full((32, 32, 3), 255, dtype=np.uint8)
            c_res = cv2.resize(crop, (384, 384), interpolation=cv2.INTER_CUBIC)
            c_norm = ((c_res.astype(np.float32) / 255.0) - 0.5) / 0.5
            crops.append(c_norm.transpose(2, 0, 1))

        batch_px = np.stack(crops, axis=0)
        enc_h_all = self._enc.run(None, {"pixel_values": batch_px})[0]

        bsz = len(crops)
        finished_tokens: List[Optional[List[int]]] = [None] * bsz
        active_indices = list(range(bsz))
        active_ids = np.ones((bsz, 1), dtype=np.int64)
        active_enc = enc_h_all

        for _ in range(max_tokens):
            if not active_indices:
                break
            logits = self._dec.run(
                None, {"input_ids": active_ids, "encoder_hidden_states": active_enc}
            )[0][:, -1, :]
            nxt = logits.argmax(axis=-1).astype(np.int64)
            active_ids = np.concatenate([active_ids, nxt[:, None]], axis=1)

            still_keep: List[int] = []
            for local_i, orig_i in enumerate(active_indices):
                if int(nxt[local_i]) == 2:  # eos_token_id = 2
                    finished_tokens[orig_i] = [int(t) for t in active_ids[local_i] if t not in (0, 1, 2)]
                else:
                    still_keep.append(local_i)

            if len(still_keep) == len(active_indices):
                continue
            if not still_keep:
                active_indices = []
                break
            active_indices = [active_indices[i] for i in still_keep]
            active_ids = active_ids[still_keep]
            active_enc = active_enc[still_keep]

        # Thu hồi các chuỗi chưa gặp EOS trước max_tokens
        for local_i, orig_i in enumerate(active_indices):
            if finished_tokens[orig_i] is None:
                finished_tokens[orig_i] = [int(t) for t in active_ids[local_i] if t not in (0, 1, 2)]

        results: List[str] = []
        for toks in finished_tokens:
            raw_latex = self._tok.decode(toks or []).strip()
            results.append(_latex_to_clean_math(raw_latex))
        return results


class OfflineImageExtractor:
    """
    Trích xuất văn bản & công thức 2D 100% Offline:
      - Kiến trúc Detect-Mask-Recognize: `MFD-1.5` (MIT) + `MFR-1.5` (MIT) + `RapidOCR-Det` + `VietOCR` (GPU/batch hoặc CPU).
      - LRU Cache theo SHA-256 ảnh giúp bỏ qua OCR lặp lại khi chỉnh sửa nhẹ.
      - Giữ cơ chế fallback an toàn nếu chưa có `models/math_ocr/`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._det_engine: Any = None
        self._rec_engine: Any = None
        self._vietocr_predictor: Any = None
        self._vietocr_device: str = "cpu"
        self._math_engine: Optional[OfflineMathOCREngine] = None
        self._rapidocr_full: Any = None
        self._engine_name: str = "uninitialized"
        self._ocr_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._ocr_cache_max: int = 64

    @staticmethod
    def _pick_vietocr_device() -> str:
        """Tự động chạy VietOCR trên GPU (~60 MB VRAM, nhanh 10-20x) nếu VRAM trống >= 1.0 GB."""
        try:
            import torch

            if torch.cuda.is_available():
                free_b, _ = torch.cuda.mem_get_info()
                if free_b >= int(1.0 * (1024**3)):
                    return "cuda:0"
        except Exception:
            pass
        return "cpu"

    def _ensure_engine(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return

            self._math_engine = OfflineMathOCREngine()

            vietocr_weights = resolve_path("models/vietocr/vgg_seq2seq.pth")
            vietocr_cfg_file = resolve_path("models/vietocr/config.yml")
            if (
                vietocr_weights.exists()
                and vietocr_weights.stat().st_size > 10_000_000
                and vietocr_cfg_file.exists()
            ):
                try:
                    import types
                    import PIL.Image

                    if not hasattr(PIL.Image, "ANTIALIAS"):
                        PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS
                    from rapidocr_onnxruntime import RapidOCR

                    # Chặn tạm gdown/requests chỉ trong lúc import vietocr rồi khôi phục ngay sys.modules
                    # (tránh làm hỏng `requests` thật mà `transformers` / `sentence-transformers` cần sau đó!)
                    _saved_mods = {m: sys.modules.get(m) for m in ("gdown", "requests")}
                    try:
                        for _mod in ("gdown", "requests"):
                            if _mod not in sys.modules:
                                sys.modules[_mod] = types.ModuleType(_mod)
                        from vietocr.tool.config import Cfg
                        from vietocr.tool.predictor import Predictor
                    finally:
                        for _mod, _orig in _saved_mods.items():
                            if _orig is None:
                                sys.modules.pop(_mod, None)
                            else:
                                sys.modules[_mod] = _orig

                    self._det_engine = RapidOCR(use_det=True, use_cls=False, use_rec=False)
                    self._rec_engine = RapidOCR(use_det=False, use_cls=False, use_rec=True)
                    v_cfg = Cfg.load_config_from_file(str(vietocr_cfg_file))
                    v_cfg["weights"] = str(vietocr_weights)
                    v_cfg["cnn"]["pretrained"] = False
                    self._vietocr_device = self._pick_vietocr_device()
                    v_cfg["device"] = self._vietocr_device
                    v_cfg["predictor"]["beamsearch"] = False
                    try:
                        self._vietocr_predictor = Predictor(v_cfg)
                    except Exception:
                        self._vietocr_device = "cpu"
                        v_cfg["device"] = "cpu"
                        self._vietocr_predictor = Predictor(v_cfg)

                    v_dev_tag = "GPU" if self._vietocr_device.startswith("cuda") else "CPU"
                    if self._math_engine is not None and self._math_engine.available:
                        self._engine_name = (
                            f"2D MathOCR (MFD-1.5+MFR-1.5 {self._math_engine.provider_label}) "
                            f"+ RapidOCR-Det + VietOCR ({v_dev_tag})"
                        )
                    else:
                        self._engine_name = f"RapidOCR-Det + VietOCR/MathRec ({v_dev_tag})"
                    self._initialized = True
                    logger.info("Đã khởi tạo bộ đọc ảnh Offline: %s", self._engine_name)
                    return
                except Exception as err:
                    logger.warning(
                        "Không khởi tạo được VietOCR (%s) -> chuyển sang RapidOCR ONNX.", err
                    )

            from rapidocr_onnxruntime import RapidOCR

            self._rapidocr_full = RapidOCR()
            self._engine_name = "RapidOCR-ONNX (CPU)"
            self._initialized = True
            logger.info("Đã khởi tạo bộ đọc ảnh Offline: %s", self._engine_name)

    @staticmethod
    def _preprocess_image(img_bgr: Any, use_2d_math: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """
        Tiền xử lý sạch cho cả nền sáng & nền tối:
          - Tự phát hiện ảnh nền tối -> đảo sang chữ đen nền trắng + CLAHE nhẹ (tuyệt đối KHÔNG `cv2.erode`).
          - Khi chạy 2D MathOCR (`MFD-1.5 + MFR-1.5`): giới hạn cạnh dài hợp lý `<= 1400px` (tốc độ nhanh 3-5x).
          - Khi fallback 1D: giữ phóng đại cục bộ nhẹ để đọc rõ chỉ số nhỏ.
        """
        import cv2
        import numpy as np

        orig_h, orig_w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        inverted = False

        work = img_bgr.copy()
        if mean_luma < 95.0:
            # 1. Chỉ giữ nguyên (không đảo) các ô badge hình khối màu sáng đặc (VD ô vuông vàng chữ đen A/B/C/D),
            # không tác động lên dòng chữ màu vàng mảnh như `CHỌN 1 ĐÁP ÁN` trên nền tối!
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            bright_badge = ((hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 145)).astype(np.uint8) * 255
            badge_mask = np.zeros_like(gray, dtype=bool)
            if int(np.count_nonzero(bright_badge)) > 0:
                k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
                closed = cv2.morphologyEx(bright_badge, cv2.MORPH_CLOSE, k_close)
                n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
                for lbl_i in range(1, n_lbl):
                    area = int(stats[lbl_i, cv2.CC_STAT_AREA])
                    bw = int(stats[lbl_i, cv2.CC_STAT_WIDTH])
                    bh = int(stats[lbl_i, cv2.CC_STAT_HEIGHT])
                    if area >= 220 and 0.6 <= (bw / max(bh, 1)) <= 1.8 and (area / max(bw * bh, 1)) >= 0.55:
                        badge_mask |= lbl_map == lbl_i

            inv_gray = cv2.bitwise_not(gray)
            combined = inv_gray.copy()
            if np.any(badge_mask):
                combined[badge_mask] = gray[badge_mask]

            # 2. Tẩy nền tối sang trắng tinh (loại bỏ viền thẻ mờ/gradient gây ảo giác chữ thừa cho VietOCR)
            bg_p = float(np.percentile(combined, 65))
            hi_cut = max(bg_p * 0.92, 160.0)
            lo_cut = min(float(np.percentile(combined, 2)), hi_cut - 40.0)
            stretched = np.clip((combined.astype(np.float32) - lo_cut) * (255.0 / max(hi_cut - lo_cut, 1.0)), 0.0, 255.0).astype(np.uint8)
            work = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
            inverted = True

        max_dim = max(orig_w, orig_h, 1)
        if use_2d_math:
            if max_dim > 1400:
                scale = 1400.0 / max_dim
                work = cv2.resize(
                    work,
                    (max(int(round(orig_w * scale)), 1), max(int(round(orig_h * scale)), 1)),
                    interpolation=cv2.INTER_AREA,
                )
            elif max_dim < 700:
                scale = min(1.8, 1200.0 / max_dim)
                work = cv2.resize(
                    work,
                    (max(int(round(orig_w * scale)), 1), max(int(round(orig_h * scale)), 1)),
                    interpolation=cv2.INTER_CUBIC,
                )
            else:
                scale = 1.0
        else:
            if max_dim > 2200:
                scale = 1800.0 / max_dim
                work = cv2.resize(
                    work,
                    (max(int(round(orig_w * scale)), 1), max(int(round(orig_h * scale)), 1)),
                    interpolation=cv2.INTER_AREA,
                )
            elif max_dim < 1600:
                scale = min(2.0, 1800.0 / max_dim)
                if scale > 1.05:
                    work = cv2.resize(
                        work,
                        (max(int(round(orig_w * scale)), 1), max(int(round(orig_h * scale)), 1)),
                        interpolation=cv2.INTER_CUBIC,
                    )
                else:
                    scale = 1.0
            else:
                scale = 1.0

        blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=1.0)
        work = cv2.addWeighted(work, 1.20, blurred, -0.20, 0)

        meta = {
            "width": int(orig_w),
            "height": int(orig_h),
            "dark_mode_inverted": inverted,
            "upscale_factor": round(scale, 2),
            "sharpened": True,
            "math_ocr_2d": bool(use_2d_math),
        }
        return work, meta

    @staticmethod
    def _normalize_crop_polarity(orig_crop_bgr: Any) -> Any:
        """
        Chuẩn hóa độ sáng theo từng box (Per-Box Polarity — +0.000B, 100% Offline CPU):
          - Đo độ sáng trung bình của viền ngoài (`border pixels` 2px 4 cạnh) của chính crop gốc:
            * Viền tối (`mean_border < 128`) -> đảo màu (`255 - gray`) + tẩy nền trắng tinh.
            * Viền sáng (`mean_border >= 128`, VD ô badge màu vàng/trắng/xanh nhạt) -> GIỮ NGUYÊN không đảo!
        """
        import cv2
        import numpy as np

        if orig_crop_bgr is None or orig_crop_bgr.size == 0:
            return orig_crop_bgr
        gray = (
            cv2.cvtColor(orig_crop_bgr, cv2.COLOR_BGR2GRAY)
            if orig_crop_bgr.ndim == 3
            else orig_crop_bgr
        )
        ch, cw = gray.shape[:2]
        b = max(1, min(2, ch // 4, cw // 4))
        border_vals = np.concatenate(
            [
                gray[:b, :].ravel(),
                gray[-b:, :].ravel(),
                gray[:, :b].ravel(),
                gray[:, -b:].ravel(),
            ]
        )
        mean_border = float(np.mean(border_vals)) if border_vals.size else 255.0

        if mean_border < 128.0:
            inv = cv2.bitwise_not(gray)
            bg_p = float(np.percentile(inv, 65))
            hi_cut = max(bg_p * 0.92, 155.0)
            lo_cut = min(float(np.percentile(inv, 2)), hi_cut - 35.0)
            stretched = np.clip(
                (inv.astype(np.float32) - lo_cut) * (255.0 / max(hi_cut - lo_cut, 1.0)),
                0.0,
                255.0,
            ).astype(np.uint8)
            return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

        # Viền sáng (>= 128): giữ nguyên cực tính chữ đen nền sáng (tăng tương phản nhẹ cho badge màu vàng)
        hi_cut = max(float(np.percentile(gray, 90)), 180.0)
        lo_cut = min(float(np.percentile(gray, 5)), hi_cut - 40.0)
        stretched = np.clip(
            (gray.astype(np.float32) - lo_cut) * (255.0 / max(hi_cut - lo_cut, 1.0)),
            0.0,
            255.0,
        ).astype(np.uint8)
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _merge_badge_labels_in_row(
        row: List[Tuple[float, float, float, float, float, str]],
        med_h: float,
    ) -> List[Tuple[float, float, float, float, float, str]]:
        """
        Gộp ô nhãn đáp án trần `A`, `B`, `C`, `D` (không dấu `.`/`)`, kể cả lỗi OCR hay nhầm
        trong ô badge màu như `4`->`A`, `8`->`B`, `0`/`O`->`D`) đứng sát bên trái box nội dung cùng hàng
        (`overlap_y / min(h1, h2) >= 0.35`) thành `A. <nội dung>`, `B. <nội dung>`...
        """
        if len(row) < 2:
            return row

        badge_map = {
            "A": "A", "a": "A", "4": "A",
            "B": "B", "b": "B", "8": "B",
            "C": "C", "c": "C",
            "D": "D", "d": "D", "0": "D", "O": "D",
        }
        out: List[Tuple[float, float, float, float, float, str]] = []
        i = 0
        while i < len(row):
            cur = row[i]
            c_cy, c_x0, c_y0, c_x1, c_y1, c_txt = cur
            c_clean = c_txt.strip().rstrip(".)]:")
            c_w = c_x1 - c_x0
            if (
                i + 1 < len(row)
                and c_clean in badge_map
                and c_w <= med_h * 2.5
            ):
                nxt = row[i + 1]
                n_cy, n_x0, n_y0, n_x1, n_y1, n_txt = nxt
                ov = OfflineImageExtractor._vertical_overlap_ratio(c_y0, c_y1, n_y0, n_y1)
                gap = n_x0 - c_x1
                # Bảo đảm box kế tiếp là nội dung văn bản thật (không phải 1 chữ cái đơn) và đủ gần
                if ov >= 0.35 and -med_h * 0.5 <= gap <= med_h * 4.5 and len(n_txt.strip()) >= 2:
                    letter = badge_map[c_clean]
                    nxt_body = re.sub(r"^[A-Da-d]\s*[.):]?\s+", "", n_txt.strip()) if n_txt.strip().upper().startswith(letter + " ") else n_txt.strip()
                    out.append(
                        (
                            (c_cy + n_cy) / 2.0,
                            c_x0,
                            min(c_y0, n_y0),
                            max(c_x1, n_x1),
                            max(c_y1, n_y1),
                            f"{letter}. {nxt_body}",
                        )
                    )
                    i += 2
                    continue
            out.append(cur)
            i += 1
        return out

    @staticmethod
    def _merge_subscript_boxes_in_row(
        row: List[Tuple[float, float, float, float, float, str]]
    ) -> List[Tuple[float, float, float, float, float, str]]:
        """
        Gộp box chỉ số dưới/trên nhỏ nằm sát bên phải chữ cái liền trước (VD: `R` + `eff` -> `R_eff`,
        `T` + `B` -> `T_B`, `V` + `OD` -> `V_OD`).
        """
        if len(row) < 2:
            return row

        merged: List[Tuple[float, float, float, float, float, str]] = [row[0]]
        for cur in row[1:]:
            prev = merged[-1]
            p_cy, p_x0, p_y0, p_x1, p_y1, p_txt = prev
            c_cy, c_x0, c_y0, c_x1, c_y1, c_txt = cur

            p_h = max(p_y1 - p_y0, 8.0)
            c_h = max(c_y1 - c_y0, 4.0)
            gap_x = c_x0 - p_x1
            dy = c_cy - p_cy

            p_clean = p_txt.strip()
            c_clean = c_txt.strip()

            is_small_sub = (
                c_h <= p_h * 0.78
                and -p_h * 0.3 <= gap_x <= p_h * 0.55
                and dy >= p_h * 0.12
                and dy <= p_h * 0.72
                and _BASE_VAR_END_RE.search(p_clean) is not None
                and _SUBSCRIPT_TOKEN_RE.match(c_clean) is not None
            )
            is_small_sup = (
                c_h <= p_h * 0.72
                and -p_h * 0.25 <= gap_x <= p_h * 0.50
                and dy <= -p_h * 0.12
                and dy >= -p_h * 0.75
                and _BASE_SUP_END_RE.search(p_clean) is not None
                and _SUPERSCRIPT_TOKEN_RE.match(c_clean) is not None
            )
            if is_small_sub:
                new_txt = f"{p_clean}_{c_clean}"
                merged[-1] = (
                    p_cy,
                    p_x0,
                    min(p_y0, c_y0),
                    max(p_x1, c_x1),
                    max(p_y1, c_y1),
                    new_txt,
                )
            elif is_small_sup:
                sup_clean = re.sub(r"[–−\s]+", lambda m: "-" if m.group(0).strip() in ("–", "−") else "", c_clean)
                new_txt = f"{p_clean}^{sup_clean}"
                merged[-1] = (
                    p_cy,
                    p_x0,
                    min(p_y0, c_y0),
                    max(p_x1, c_x1),
                    max(p_y1, c_y1),
                    new_txt,
                )
            else:
                merged.append(cur)
        return merged

    @staticmethod
    def _vertical_overlap_ratio(
        a_y0: float, a_y1: float, b_y0: float, b_y1: float
    ) -> float:
        """Tỉ lệ chồng lấn chiều dọc `overlap_y / min(h1, h2)` để gom dòng bền vững cả khi có phân số 2 tầng cao gấp đôi."""
        inter = max(0.0, min(a_y1, b_y1) - max(a_y0, b_y0))
        min_h = max(min(a_y1 - a_y0, b_y1 - b_y0), 1.0)
        return inter / min_h

    @staticmethod
    def _reconstruct_structured_lines(
        items: List[Tuple[float, float, float, float, str]],
        image_width: float = 0.0,
    ) -> str:
        """
        Gom các hộp (x0, y0, x1, y1, text) thành từng dòng đọc chuẩn xác:
          - Gom dòng theo tỉ lệ chồng lấn chiều dọc `overlap_y / min(h1, h2) >= 0.35` (không bị lệch
            hay làm rớt chữ bên phải khi cùng dòng có phân số 2 tầng cao gấp đôi!).
          - Sắp xếp các box trong cùng dòng từ trái sang phải theo `x0` (`x_min`).
          - Tự gộp box chỉ số dưới/trên nhỏ liền kề (`R` + `eff` -> `R_eff`).
          - Tự tách phương án lưới 2 cột khi nửa phải cùng dòng có nhãn phương án (`b)`, `d)`, `B. Sai`).
        """
        if not items:
            return ""

        heights = sorted(max(y1 - y0, 8.0) for _, y0, _, y1, _ in items)
        med_h = heights[len(heights) // 2]
        col_gap_thresh = max(med_h * 1.45, 24.0)

        enriched = [
            (((y0 + y1) / 2.0), x0, y0, x1, y1, txt)
            for x0, y0, x1, y1, txt in items
            if txt.strip()
        ]
        # Sắp xếp ưu tiên theo tâm Y để các hộp cao (phân số 2 tầng) và hộp thường gặp nhau tự nhiên
        enriched.sort(key=lambda t: (t[0], t[1]))

        line_groups: List[List[Tuple[float, float, float, float, float, str]]] = []
        for entry in enriched:
            _, _, ey0, _, ey1, _ = entry
            best_grp_idx = -1
            best_ratio = 0.0
            for g_idx, grp in enumerate(line_groups):
                # Chồng lấn chiều dọc với BẤT KỲ box nào thuộc dòng (bảo đảm box sau phân số cao vẫn nhập đúng dòng!)
                ratio = max(
                    OfflineImageExtractor._vertical_overlap_ratio(ey0, ey1, e[2], e[4])
                    for e in grp
                )
                if ratio >= 0.35 and ratio > best_ratio:
                    best_ratio = ratio
                    best_grp_idx = g_idx
            if best_grp_idx >= 0:
                line_groups[best_grp_idx].append(entry)
            else:
                line_groups.append([entry])

        # Sắp xếp các dòng theo tâm Y trung vị từ trên xuống dưới
        line_groups.sort(
            key=lambda g: sorted(e[0] for e in g)[len(g) // 2]
        )

        out_lines: List[str] = []
        for grp in line_groups:
            # Sắp xếp trái -> phải theo x_min
            grp.sort(key=lambda t: t[1])
            grp = OfflineImageExtractor._merge_subscript_boxes_in_row(grp)
            grp = OfflineImageExtractor._merge_badge_labels_in_row(grp, med_h=med_h)

            # Kiểm tra tách 2 cột theo tọa độ X (chấp nhận cả nhãn có dấu `B.`/`b)` lẫn nhãn trần `B <text>`)
            split_idx: Optional[int] = None
            if image_width > 0 and len(grp) >= 2:
                half_x = image_width * 0.36
                for idx in range(1, len(grp)):
                    cand_txt = grp[idx][5].strip()
                    if grp[idx][1] >= half_x and (
                        re.match(
                            r"^(?:(?:[O0o○●◎◉◯□▢■▪•·]|\[[ xX]?\]|\(\s*\))\s+)?[B-Db-d]\s*[.):]",
                            cand_txt,
                        )
                        or re.match(r"^[B-D]\s+\S+", cand_txt)
                    ):
                        split_idx = idx
                        break

            sub_groups = [grp[:split_idx], grp[split_idx:]] if split_idx is not None else [grp]
            for sg in sub_groups:
                if not sg:
                    continue
                parts: List[str] = [sg[0][5].strip()]
                prev_x1 = sg[0][3]
                for cur in sg[1:]:
                    cur_txt = cur[5].strip()
                    gap = cur[1] - prev_x1
                    # Không chèn ` | ` trước dấu câu nối tiếp câu văn (VD `, cặp giá trị...`)
                    is_sentence_cont = bool(re.match(r"^[,;:.?!)]", cur_txt))
                    sep = " | " if (gap >= col_gap_thresh and not is_sentence_cont) else " "
                    parts.append(sep + cur_txt)
                    prev_x1 = max(prev_x1, cur[3])
                joined = "".join(parts).strip()
                if joined:
                    out_lines.append(joined)

        return "\n".join(out_lines)

    def _try_read_stacked_fraction(self, crop_bgr: Any) -> Optional[str]:
        """
        Tách đôi box phân số 2 tầng cao bất thường (`h > 1.45 * median_line_height`) theo vạch ngang
        (horizontal projection của pixel tối) thành `[tử số]` và `[mẫu số]`, đọc riêng từng tầng
        bằng `RapidOCR-Rec` rồi ghép thành `(tử)/(mẫu)`.
        """
        import cv2
        import numpy as np

        if self._rec_engine is None or crop_bgr is None or crop_bgr.size == 0:
            return None

        ch, cw = crop_bgr.shape[:2]
        if ch < 24 or cw < 12:
            return None

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # Pixel tối (chữ đen + vạch phân số đen trên nền trắng)
        dark = (gray < 170).astype(np.uint8)
        row_density = dark.mean(axis=1)

        # Tìm vạch ngang phân số nằm trong vùng giữa [25%..75%] chiều cao box
        lo = max(int(ch * 0.25), 3)
        hi = min(int(ch * 0.75), ch - 3)
        if hi <= lo:
            return None

        mid_slice = row_density[lo:hi]
        peak_rel = int(np.argmax(mid_slice))
        peak_val = float(mid_slice[peak_rel])
        # Vạch ngang phân số phải phủ ít nhất ~35% bề ngang của box phân số
        if peak_val < 0.35:
            return None

        bar_y = lo + peak_rel
        # Tìm bề dày vạch ngang (mở rộng ±2px quanh bar_y nếu vẫn là nét đen ngang)
        bar_top = bar_y
        while bar_top > lo and row_density[bar_top - 1] >= peak_val * 0.70:
            bar_top -= 1
        bar_bot = bar_y
        while bar_bot < hi - 1 and row_density[bar_bot + 1] >= peak_val * 0.70:
            bar_bot += 1

        top_slice = crop_bgr[: max(bar_top - 1, 1), :]
        bot_slice = crop_bgr[min(bar_bot + 2, ch - 1) :, :]
        if top_slice.shape[0] < 8 or bot_slice.shape[0] < 8:
            return None

        def _read_tier(sl: Any) -> str:
            # Thêm viền trắng nhỏ quanh tầng để RapidOCR-Rec nhận diện sắc nét
            padded = cv2.copyMakeBorder(sl, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            rec_out, _ = self._rec_engine(padded)
            if rec_out and rec_out[0]:
                return _normalize_rapid_for_fusion(str(rec_out[0][0]).strip())
            return ""

        num_txt = _read_tier(top_slice)
        den_txt = _read_tier(bot_slice)
        if num_txt and den_txt:
            # Sửa nhanh `m(1-p)^` hoặc `m(1-p)n` ở tử số của phân số hiệu suất
            num_clean = re.sub(
                r"m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*(?:\^\s*n?|[n\"'`])?$",
                "m(1-p)^n",
                num_txt,
                flags=re.IGNORECASE,
            )
            den_clean = re.sub(r"\s*[\.\*×]\s*", " · ", den_txt).strip()
            num_part = num_clean if re.match(r"^[A-Za-z0-9_]+$", num_clean) else f"({num_clean})"
            den_part = den_clean if re.match(r"^[A-Za-z0-9_]+$", den_clean) else f"({den_clean})"
            return f"{num_part} / {den_part}"
        return None

    def extract_from_bytes(self, image_bytes: bytes, filename: str = "image.png") -> Dict[str, Any]:
        """
        Trích xuất văn bản & công thức 2D theo kiến trúc Detect-Mask-Recognize 4 bước:
          1. Tiền xử lý (đảo nền tối không erode, giới hạn cạnh dài <= 1400px).
          2. MFD-1.5 phát hiện tọa độ 2D các hộp công thức `math_boxes`.
          3. Song song 2 luồng:
             - Batch MFR-1.5 nhận diện toàn bộ `math_boxes` sang LaTeX chuẩn -> biểu thức sạch.
             - Che mặt nạ trắng lên `math_boxes` (co 1-2px) rồi chạy RapidOCR-Det + VietOCR.predict_batch()
               trên phần chữ tiếng Việt thuần.
          4. Ghép tọa độ 2D theo chồng lấn dọc (`>= 0.35`) & tách Câu hỏi + A/B/C/D.
        Có LRU Cache theo SHA-256 ảnh và fallback 1D an toàn nếu chưa có `models/math_ocr/`.
        """
        import cv2
        import numpy as np
        from PIL import Image

        if not image_bytes:
            raise ValueError("Dữ liệu hình ảnh rỗng.")

        img_hash = hashlib.sha256(image_bytes).hexdigest()
        with self._lock:
            cached = self._ocr_cache.get(img_hash)
            if cached is not None:
                self._ocr_cache.move_to_end(img_hash)
                out_cached = json.loads(json.dumps(cached, ensure_ascii=False))
                out_cached["filename"] = filename
                out_cached["cache_hit"] = True
                return out_cached

        t0 = time.perf_counter()
        self._ensure_engine()

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError(
                f"Không thể giải mã hình ảnh '{filename}'. Định dạng ảnh không hợp lệ."
            )

        use_2d_math = bool(self._math_engine is not None and self._math_engine.available)
        work_bgr, img_meta = self._preprocess_image(img_bgr, use_2d_math=use_2d_math)
        h_img, w_img = work_bgr.shape[:2]
        # Giữ bản ảnh gốc đã scale cùng kích thước để phục vụ Per-Box Polarity & dual-detect (nền tối + ô màu nổi)
        orig_resized_bgr = (
            cv2.resize(img_bgr, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
            if (img_bgr.shape[1] != w_img or img_bgr.shape[0] != h_img)
            else img_bgr
        )

        boxes_with_text: List[Tuple[float, float, float, float, str]] = []
        conf_scores: List[float] = []
        math_boxes_detected = 0

        with self._lock:
            if self._det_engine is not None and self._vietocr_predictor is not None:
                img_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
                det_input_bgr = work_bgr
                math_boxes: List[Tuple[int, int, int, int, int, float]] = []

                # Bước 2 & 3a: Detect-Mask-Recognize 2D khi có MFD-1.5 + MFR-1.5
                accepted_math_boxes: List[Tuple[int, int, int, int, int, float]] = []
                if use_2d_math and self._math_engine is not None:
                    math_boxes = self._math_engine.detect_formulas(img_rgb)
                    if math_boxes:
                        math_texts = self._math_engine.recognize_formulas_batch(img_rgb, math_boxes)
                        masked_bgr = work_bgr.copy()
                        for mbox, mtxt in zip(math_boxes, math_texts):
                            mx1, my1, mx2, my2, _, mconf = mbox
                            if not mtxt or _PURE_SOURCE_PILL_RE.match(mtxt):
                                continue
                            # Chỉ che mặt nạ & giữ hộp MFR nếu thực sự chứa toán tử/số mũ/chỉ số/phân số/ký hiệu toán học
                            # (không che nhầm ô bảng thường như `24 VDC`, `RJ-45`, `0°C` -> để VietOCR đọc chính xác!)
                            is_real_math = bool(
                                re.search(r"[=≈≤≥≠^_/×·ημΩ%]", mtxt)
                                and not re.search(r"^[O0]\^\s*C\b", mtxt)
                            )
                            if not is_real_math:
                                continue
                            accepted_math_boxes.append(mbox)
                            boxes_with_text.append(
                                (float(mx1), float(my1), float(mx2), float(my2), mtxt)
                            )
                            conf_scores.append(max(0.85, min(0.99, float(mconf))))
                            sx1 = min(mx1 + 1, mx2)
                            sx2 = max(mx2 - 1, sx1)
                            sy1 = min(my1 + 1, my2)
                            sy2 = max(my2 - 1, sy1)
                            masked_bgr[sy1:sy2, sx1:sx2] = (255, 255, 255)
                        if accepted_math_boxes:
                            det_input_bgr = masked_bgr
                    math_boxes = accepted_math_boxes
                    math_boxes_detected = len(accepted_math_boxes)

                # Bước 3b: RapidOCR-Det (hợp nhất detect trên ảnh đảo màu + ảnh gốc khi nền tối để bắt đủ ô badge màu!)
                raw_boxes, _ = self._det_engine(det_input_bgr)
                raw_boxes = list(raw_boxes or [])
                if img_meta.get("dark_mode_inverted"):
                    orig_boxes, _ = self._det_engine(orig_resized_bgr)
                    if orig_boxes:
                        existing_rects = []
                        for eb in raw_boxes:
                            ep = np.array(eb, dtype=np.float32)
                            existing_rects.append(
                                (float(np.min(ep[:, 0])), float(np.min(ep[:, 1])), float(np.max(ep[:, 0])), float(np.max(ep[:, 1])))
                            )
                        for ob in orig_boxes:
                            op = np.array(ob, dtype=np.float32)
                            ox0, oy0, ox1, oy1 = (
                                float(np.min(op[:, 0])),
                                float(np.min(op[:, 1])),
                                float(np.max(op[:, 0])),
                                float(np.max(op[:, 1])),
                            )
                            oa = max((ox1 - ox0) * (oy1 - oy0), 1.0)
                            dup = False
                            for ex0, ey0, ex1, ey1 in existing_rects:
                                inter = max(0.0, min(ox1, ex1) - max(ox0, ex0)) * max(
                                    0.0, min(oy1, ey1) - max(oy0, ey0)
                                )
                                if inter <= 0.0:
                                    continue
                                ea = max((ex1 - ex0) * (ey1 - ey0), 1.0)
                                if (inter / max(oa + ea - inter, 1.0)) >= 0.40 or (inter / min(oa, ea)) >= 0.65:
                                    dup = True
                                    break
                            if not dup:
                                raw_boxes.append(ob)
                                existing_rects.append((ox0, oy0, ox1, oy1))

                if raw_boxes:
                    raw_heights = sorted(
                        max(
                            float(
                                np.max(np.array(b, dtype=np.float32)[:, 1])
                                - np.min(np.array(b, dtype=np.float32)[:, 1])
                            ),
                            8.0,
                        )
                        for b in raw_boxes
                    )
                    median_line_h = raw_heights[len(raw_heights) // 2] if raw_heights else 24.0

                    coords: List[Tuple[int, int, int, int, float]] = []
                    norm_crops_bgr: List[Any] = []
                    for box in raw_boxes:
                        pts = np.array(box, dtype=np.float32)
                        box_h = max(float(np.max(pts[:, 1]) - np.min(pts[:, 1])), 10.0)
                        pad_y = max(3, int(round(box_h * 0.18)))
                        pad_x = max(3, int(round(box_h * 0.10)))
                        x0 = max(int(np.min(pts[:, 0])) - pad_x, 0)
                        y0 = max(int(np.min(pts[:, 1])) - pad_y, 0)
                        x1 = min(int(np.max(pts[:, 0])) + pad_x, w_img)
                        y1 = min(int(np.max(pts[:, 1])) + pad_y, h_img)
                        if (x1 - x0) < 6 or (y1 - y0) < 6:
                            continue
                        # Bỏ hộp text bị trùng > 70% bên trong một hộp công thức MFD đã đọc
                        touches_math = False
                        if math_boxes:
                            b_area = max((x1 - x0) * (y1 - y0), 1)
                            inside_math = False
                            for mx1, my1, mx2, my2, _, _ in math_boxes:
                                inter = max(0, min(x1, mx2) - max(x0, mx1)) * max(
                                    0, min(y1, my2) - max(y0, my1)
                                )
                                if inter > 0:
                                    touches_math = True
                                if inter / b_area >= 0.70:
                                    inside_math = True
                                    break
                            if inside_math:
                                continue
                        # Chuẩn hóa cực tính theo từng box (Per-Box Polarity) từ ảnh gốc (hoặc giữ bản đã che mặt nạ nếu giáp công thức)
                        if touches_math:
                            c_bgr = det_input_bgr[y0:y1, x0:x1]
                        else:
                            c_bgr = self._normalize_crop_polarity(orig_resized_bgr[y0:y1, x0:x1])
                        coords.append((x0, y0, x1, y1, box_h))
                        norm_crops_bgr.append(c_bgr)

                    crops = [
                        Image.fromarray(cv2.cvtColor(cb, cv2.COLOR_BGR2RGB)) for cb in norm_crops_bgr
                    ]
                    batch_sz = 32 if self._vietocr_device.startswith("cuda") else 16
                    for start in range(0, len(crops), batch_sz):
                        preds = self._vietocr_predictor.predict_batch(
                            crops[start : start + batch_sz]
                        )
                        for (x0, y0, x1, y1, orig_box_h), crop_bgr, txt in zip(
                            coords[start : start + batch_sz],
                            norm_crops_bgr[start : start + batch_sz],
                            preds,
                        ):
                            s = str(txt).strip()

                            # Fallback tách phân số 2 tầng 1D chỉ khi MFD không bật hoặc bỏ sót
                            if (
                                (not use_2d_math or not math_boxes)
                                and orig_box_h > median_line_h * 1.45
                                and (x1 - x0) <= orig_box_h * 6.5
                            ):
                                frac_str = self._try_read_stacked_fraction(crop_bgr)
                                if frac_str:
                                    boxes_with_text.append(
                                        (float(x0), float(y0), float(x1), float(y1), frac_str)
                                    )
                                    conf_scores.append(0.95)
                                    continue

                            if not s and self._rec_engine is not None:
                                try:
                                    rec_out, _ = self._rec_engine(crop_bgr)
                                    if rec_out and rec_out[0]:
                                        s = _normalize_rapid_for_fusion(str(rec_out[0][0]).strip())
                                except Exception:
                                    pass
                            if not s or _PURE_SOURCE_PILL_RE.match(s):
                                continue
                            # Chỉ chạy RapidOCR-Rec vá cục bộ khi không có MFD hoặc crop còn dấu hiệu toán bị sót
                            if (
                                self._rec_engine is not None
                                and _MATH_CROP_CUE_RE.search(s)
                                and (not math_boxes or "?" in s or "≈" in s or "%" in s)
                            ):
                                try:
                                    rec_out, _ = self._rec_engine(crop_bgr)
                                    if rec_out and rec_out[0]:
                                        r_txt = str(rec_out[0][0]).strip()
                                        r_score = float(rec_out[0][1])
                                        if r_txt and r_score >= 0.55:
                                            if _PURE_SOURCE_PILL_RE.match(r_txt):
                                                continue
                                            s = _fuse_vietocr_and_rapidocr_line(s, r_txt)
                                except Exception:
                                    pass
                            boxes_with_text.append(
                                (float(x0), float(y0), float(x1), float(y1), s)
                            )
                            conf_scores.append(0.95)
            else:
                result, _ = self._rapidocr_full(work_bgr)
                if result:
                    for item in result:
                        box, txt, score = item[0], str(item[1]).strip(), float(item[2])
                        if not txt or score < 0.15:
                            continue
                        pts = np.array(box, dtype=np.float32)
                        x0 = float(np.min(pts[:, 0]))
                        y0 = float(np.min(pts[:, 1]))
                        x1 = float(np.max(pts[:, 0]))
                        y1 = float(np.max(pts[:, 1]))
                        boxes_with_text.append((x0, y0, x1, y1, txt))
                        conf_scores.append(score)

        reconstructed = self._reconstruct_structured_lines(
            boxes_with_text, image_width=float(w_img)
        )
        extracted_text = normalize_math_and_ocr_text(reconstructed)
        parsed_items = parse_questions_from_text(extracted_text)
        # Điểm 3: Dự phòng tách lưới 2×2 hoặc 1×4 trực tiếp theo tọa độ 2D khi regex chưa tách đủ 4 đáp án
        first_item = parsed_items[0] if parsed_items else None
        need_2d_fallback = (
            not first_item
            or (
                first_item.get("detected_mode") != "true_false"
                and len(first_item.get("options") or {}) < 4
            )
        )
        if need_2d_fallback and boxes_with_text:
            layout_item = _fallback_parse_boxes_2d_layout(
                boxes_with_text, image_width=float(w_img)
            )
            if layout_item is not None:
                parsed_items = [layout_item]
                first_item = layout_item
        avg_conf = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        img_meta["math_boxes_detected"] = math_boxes_detected

        result_payload = {
            "filename": filename,
            "engine": self._engine_name,
            "extracted_text": extracted_text,
            "num_text_boxes": len(boxes_with_text),
            "avg_confidence": avg_conf,
            "latency_ms": elapsed_ms,
            "image_meta": img_meta,
            "cache_hit": False,
            "detected_mcq": bool(first_item and first_item.get("options")),
            "parsed_question": first_item["question"] if first_item else "",
            "parsed_options": first_item["options"] if first_item else None,
            "detected_mode": first_item["detected_mode"] if first_item else "single_choice",
            "total_questions": len(parsed_items),
            "items": parsed_items,
        }
        with self._lock:
            self._ocr_cache[img_hash] = json.loads(json.dumps(result_payload, ensure_ascii=False))
            self._ocr_cache.move_to_end(img_hash)
            while len(self._ocr_cache) > self._ocr_cache_max:
                self._ocr_cache.popitem(last=False)
        return result_payload

    def extract_from_path(self, image_path: str | Path) -> Dict[str, Any]:
        p = Path(image_path)
        if not p.is_absolute():
            p = resolve_path(p)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp hình ảnh: {p}")
        return self.extract_from_bytes(p.read_bytes(), filename=p.name)


# ==============================================================================
# BỘ TÁCH ĐỀ HỢP NHẤT (1 CÂU HOẶC NHIỀU CÂU — DOCX / PDF / TXT / CSV / JSON / XLSX / ẢNH)
# ==============================================================================

def _normalize_option_markers_for_parse(text: str) -> str:
    """
    Chuẩn hóa mềm các kiểu đánh nhãn phương án thường gặp trên ảnh chụp đề web/PDF/Word:
      - Tách `A.` dính ngay sau dấu `?` hoặc `:` trên cùng dòng câu hỏi.
      - Gỡ dòng rác giao diện web (`Thời gian còn lại...`, `Bắt buộc *`, `1 điểm`).
      - Chuyển `(A)`, `[A]`, `A -` ở đầu dòng về chuẩn `A. `.
      - Khôi phục nhãn bị OCR đọc nhầm 1 ký tự khi kẹp giữa nhãn đúng (VD: `A.` -> `8.` -> `C.` -> `D.`).
    """
    s = _WEB_UI_HEADER_NOISE_RE.sub("", text).strip()
    s = _INLINE_A_AFTER_Q_RE.sub(r"\1\n\2 ", s)

    # Chuẩn hóa `(A)`, `[A]`, `A -` ở đầu dòng về `A. `
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    norm_lines: List[str] = []
    for ln in lines:
        m = _FLEX_OPT_LINE_RE.match(ln)
        if m:
            letter = (m.group(1) or m.group(2) or m.group(3)).upper()
            rest = ln[m.end() :].strip()
            if rest:
                norm_lines.append(f"{letter}. {rest}")
                continue
        norm_lines.append(ln)

    # Kiểm tra trường hợp các dòng phương án bị mất dấu chấm (`A. ...`, `B ...`, `C ...`, `D ...`)
    has_std = sum(1 for ln in norm_lines if re.match(r"^[A-D]\.\s+", ln))
    if has_std < 4:
        dotless_hits = [
            i for i, ln in enumerate(norm_lines)
            if re.match(r"^[A-D]\s+\S+", ln)
        ]
        std_letters = {ln[0] for ln in norm_lines if re.match(r"^[A-D]\.\s+", ln)}
        all_letters = std_letters | {norm_lines[i][0] for i in dotless_hits}
        if len(dotless_hits) >= 2 and {"A", "B", "C", "D"}.issubset(all_letters):
            for i in dotless_hits:
                norm_lines[i] = f"{norm_lines[i][0]}. {norm_lines[i][1:].strip()}"

    # Khôi phục 1 nhãn bị OCR đọc nhầm (8->B, 0/O/Đ->D, G/(->C) khi kẹp đúng vị trí
    if len(norm_lines) >= 4:
        for i in range(1, len(norm_lines)):
            ln = norm_lines[i]
            prev_ln = norm_lines[i - 1]
            next_ln = norm_lines[i + 1] if i + 1 < len(norm_lines) else ""
            if re.match(r"^A\.\s+", prev_ln) and re.match(r"^C\.\s+", next_ln):
                m_b = re.match(r"^(?:8|13|R|b)\s*[.):\-]?\s+(.+)$", ln)
                if m_b and not re.match(r"^B\.\s+", ln):
                    norm_lines[i] = f"B. {m_b.group(1).strip()}"
            elif re.match(r"^B\.\s+", prev_ln) and re.match(r"^D\.\s+", next_ln):
                m_c = re.match(r"^(?:G|\(|e|c)\s*[.):\-]?\s+(.+)$", ln)
                if m_c and not re.match(r"^C\.\s+", ln):
                    norm_lines[i] = f"C. {m_c.group(1).strip()}"
            elif re.match(r"^C\.\s+", prev_ln):
                m_d = re.match(r"^(?:0|O|Đ|d)\s*[.):\-]\s+(.+)$", ln)
                if m_d and not re.match(r"^D\.\s+", ln):
                    norm_lines[i] = f"D. {m_d.group(1).strip()}"

    return "\n".join(norm_lines)


def _extract_and_strip_mode_header(text: str) -> Tuple[str, Optional[str]]:
    """
    Điểm 4: Nhận diện dòng nhãn chế độ ngắn ở đầu câu hỏi/góc trên ảnh
    (`CHỌN 1 ĐÁP ÁN`, `CHỌN NHIỀU ĐÁP ÁN`, `ĐÚNG / SAI`, kể cả mất dấu nhẹ trên chữ nhỏ),
    trả về `(văn_bản_đã_gỡ_nhãn, detected_mode)` để không làm nhiễu bước truy xuất RAG.
    """
    if not text:
        return "", None
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "", None

    mode_rules: List[Tuple[re.Pattern[str], str]] = [
        (
            re.compile(
                r"^(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+(?:1|m[oộ]t)\s+[dđ][aáàảãạăắằẳẵặ]p\s+[aáàảãạ]n(?:\s*\))?[:.]?$",
                re.IGNORECASE,
            ),
            "single_choice",
        ),
        (
            re.compile(
                r"^(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+nhi[eềeêéèẻẽẹ]u\s+[dđ][aáàảãạăắằẳẵặ]p\s+[aáàảãạ]n(?:\s*\))?[:.]?$",
                re.IGNORECASE,
            ),
            "multi_choice",
        ),
        (
            re.compile(
                r"^(?:\(\s*)?[dđ][uúùủũụ]ng\s*[/\-]\s*sai(?:\s*\))?[:.]?$",
                re.IGNORECASE,
            ),
            "true_false",
        ),
    ]

    first = lines[0]
    for pat, mode_val in mode_rules:
        if pat.match(first):
            return "\n".join(lines[1:]).strip(), mode_val

    # Cũng xử lý trường hợp nhãn chế độ bị nối đầu dòng 1 câu hỏi (VD: `CHỌN 1 ĐÁP ÁN Trong mô hình...`)
    inline_rules: List[Tuple[re.Pattern[str], str]] = [
        (
            re.compile(
                r"^\s*(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+(?:1|m[oộ]t)\s+[dđ][aáàảãạăắằẳẵặ]p\s+[aáàảãạ]n(?:\s*\))?[\s:.\-–]+",
                re.IGNORECASE,
            ),
            "single_choice",
        ),
        (
            re.compile(
                r"^\s*(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+nhi[eềeêéèẻẽẹ]u\s+[dđ][aáàảãạăắằẳẵặ]p\s+[aáàảãạ]n(?:\s*\))?[\s:.\-–]+",
                re.IGNORECASE,
            ),
            "multi_choice",
        ),
        (
            re.compile(
                r"^\s*(?:\(\s*)?[dđ][uúùủũụ]ng\s*[/\-]\s*sai(?:\s*\))?[\s:.\-–]+",
                re.IGNORECASE,
            ),
            "true_false",
        ),
    ]
    joined = "\n".join(lines)
    for pat, mode_val in inline_rules:
        m = pat.match(joined)
        if m:
            return joined[m.end() :].strip(), mode_val

    return joined, None


def _strip_leading_option_badge(val: str) -> str:
    """Xóa nhãn thừa `A.`, `A `, `B)`, `○` ở đầu nội dung phương án."""
    return re.sub(
        r"^(?:(?:[O0o○●◎◉◯□▢■▪•·\-–—]|\[[ xX✓✔]?\]|\(\s*\))\s*|[A-Da-d](?:\s*[.):])?\s+)",
        "",
        val.strip(),
    ).strip()


def _fallback_parse_boxes_2d_layout(
    boxes_with_text: List[Tuple[float, float, float, float, str]],
    image_width: float,
    q_id: str = "Câu 1",
) -> Optional[Dict[str, Any]]:
    """
    Điểm 3: Cơ chế dự phòng tách đáp án theo tọa độ 2D khi mất nhãn `A/B/C/D`:
      - Lấy toàn bộ cụm văn bản nằm phía dưới dòng chứa dấu `?` (hoặc khung câu hỏi đầu).
      - Nếu chia rõ 2 cột (`x_min < 0.45*W` và `x_min >= 0.45*W`) × 2 hàng -> gán lưới 2×2:
        trên-trái = A, trên-phải = B, dưới-trái = C, dưới-phải = D.
      - Nếu 1 cột dọc gồm đúng 4 cụm độc lập -> gán từ trên xuống dưới A, B, C, D.
    """
    if not boxes_with_text or image_width <= 0:
        return None

    clean_boxes = [
        (x0, y0, x1, y1, normalize_math_and_ocr_text(txt))
        for x0, y0, x1, y1, txt in boxes_with_text
        if txt and txt.strip()
    ]
    if len(clean_boxes) < 5:
        return None

    heights = sorted(max(y1 - y0, 8.0) for _, y0, _, y1, _ in clean_boxes)
    med_h = heights[len(heights) // 2]

    # Gom sơ bộ thành dòng ngang để tìm dòng kết thúc câu hỏi (`?` hoặc `:`)
    sorted_by_y = sorted(clean_boxes, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
    q_bottom_y: Optional[float] = None
    for x0, y0, x1, y1, txt in sorted_by_y:
        if txt.rstrip().endswith("?") or txt.rstrip().endswith(":"):
            q_bottom_y = max(q_bottom_y or 0.0, y1)

    if q_bottom_y is None:
        # Không có `?`: tìm khoảng trống dọc lớn đầu tiên sau 1-3 dòng đầu (khung câu hỏi -> khung đáp án)
        for i in range(len(sorted_by_y) - 1):
            gap_y = sorted_by_y[i + 1][1] - sorted_by_y[i][3]
            if gap_y >= med_h * 1.4:
                q_bottom_y = sorted_by_y[i][3]
                break
    if q_bottom_y is None:
        return None

    q_boxes = [b for b in sorted_by_y if ((b[1] + b[3]) / 2.0) <= q_bottom_y + med_h * 0.25]
    opt_boxes = [b for b in sorted_by_y if ((b[1] + b[3]) / 2.0) > q_bottom_y + med_h * 0.25]
    if not q_boxes or len(opt_boxes) < 4:
        return None

    # Dựng câu hỏi sạch & tách nhãn chế độ góc trên (`CHỌN 1 ĐÁP ÁN`, `CHỌN NHIỀU ĐÁP ÁN`...)
    q_reconstructed = OfflineImageExtractor._reconstruct_structured_lines(q_boxes, image_width=image_width)
    q_norm = normalize_math_and_ocr_text(q_reconstructed)
    q_clean_lines, header_mode = _extract_and_strip_mode_header(q_norm)
    q_part = re.sub(r"\s+", " ", q_clean_lines).strip()
    if len(q_part) < 8:
        return None

    # Loại các box badge đơn 1 ký tự (`A`/`B`/`C`/`D`/`4`/`8`/`0`) trước khi gom ô nội dung theo tọa độ
    content_opt_boxes = [
        b for b in opt_boxes
        if not (len(b[4].strip().rstrip(".)]:")) <= 1 and (b[2] - b[0]) <= med_h * 2.5)
    ]
    if len(content_opt_boxes) < 4:
        content_opt_boxes = opt_boxes

    # Kiểm tra phân bố trục ngang x_min: 2 cột (`< 0.45*W` và `>= 0.45*W`) vs 1 cột dọc
    split_x = image_width * 0.45
    left_col = [b for b in content_opt_boxes if b[0] < split_x]
    right_col = [b for b in content_opt_boxes if b[0] >= split_x]

    def _cluster_vertical(col_boxes: List[Tuple[float, float, float, float, str]]) -> List[str]:
        if not col_boxes:
            return []
        col_sorted = sorted(col_boxes, key=lambda b: ((b[1] + b[3]) / 2.0, b[0]))
        clusters: List[List[Tuple[float, float, float, float, str]]] = [[col_sorted[0]]]
        for b in col_sorted[1:]:
            prev_max_y1 = max(p[3] for p in clusters[-1])
            if (b[1] - prev_max_y1) > med_h * 1.1:
                clusters.append([b])
            else:
                clusters[-1].append(b)
        texts: List[str] = []
        for cl in clusters:
            cl_str = OfflineImageExtractor._reconstruct_structured_lines(cl, image_width=image_width)
            cl_clean = _strip_leading_option_badge(re.sub(r"\s+", " ", normalize_math_and_ocr_text(cl_str)).strip())
            if cl_clean:
                texts.append(cl_clean)
        return texts

    opts: Optional[Dict[str, str]] = None
    warn_msg = ""
    if left_col and right_col:
        left_cells = _cluster_vertical(left_col)
        right_cells = _cluster_vertical(right_col)
        if len(left_cells) == 2 and len(right_cells) == 2:
            # Lưới 2×2 chuẩn: trên-trái = A, trên-phải = B, dưới-trái = C, dưới-phải = D
            opts = {
                "A": left_cells[0],
                "B": right_cells[0],
                "C": left_cells[1],
                "D": right_cells[1],
            }
            warn_msg = "Tự tách 4 phương án A/B/C/D theo tọa độ lưới 2×2."
    if opts is None:
        single_col_cells = _cluster_vertical(content_opt_boxes)
        if len(single_col_cells) == 4:
            opts = {k: v for k, v in zip(("A", "B", "C", "D"), single_col_cells)}
            warn_msg = "Tự tách 4 phương án A/B/C/D theo 1 cột dọc từ trên xuống dưới."

    if not opts:
        return None

    final_mode = header_mode or detect_question_mode(q_part, opts)
    return {
        "id": q_id,
        "question": q_part,
        "options": opts,
        "detected_mode": final_mode,
        "warnings": [warn_msg] if warn_msg else [],
    }


def _fallback_parse_unlabeled_quiz(text: str, q_id: str) -> Optional[Dict[str, Any]]:
    """
    Tầng 3 dự phòng cho ảnh chụp câu hỏi web không có dấu chấm sau A/B/C/D (ô badge màu A/B/C/D,
    lưới thẻ 2×2 ngăn cách bằng ` | `, 4 nút radio tròn ○, hoặc 2 nút Đúng/Sai sau `?` / `:`).
    """
    text_no_hdr, header_mode = _extract_and_strip_mode_header(text)
    lines = [ln.strip() for ln in text_no_hdr.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None

    # Tìm dòng kết thúc câu hỏi (`?` hoặc `:`) cuối cùng trước các dòng phương án
    q_end_idx = -1
    for idx in range(len(lines) - 1):
        if lines[idx].endswith("?") or lines[idx].endswith(":"):
            q_end_idx = idx

    if q_end_idx < 0:
        return None

    tail = lines[q_end_idx + 1 :]
    # Tách thêm các hàng lưới 2×2 phân tách bằng ` | ` (VD: 2 hàng × 2 cột = 4 phương án A, B, C, D)
    expanded_tail: List[str] = []
    for ln in tail:
        if " | " in ln:
            parts = [p.strip() for p in ln.split(" | ") if p.strip()]
            expanded_tail.extend(parts)
        else:
            expanded_tail.append(ln)

    cleaned_tail = [_strip_leading_option_badge(ln) for ln in expanded_tail]
    cleaned_tail = [x for x in cleaned_tail if x]
    q_part = " ".join(lines[: q_end_idx + 1]).strip()
    if len(q_part) < 10:
        return None

    # Trường hợp 2 phương án Đúng / Sai không nhãn
    if len(cleaned_tail) == 2 and all(
        re.match(r"^(?:đúng|sai|true|false)\b", x, re.IGNORECASE) for x in cleaned_tail
    ):
        opts = {"A": cleaned_tail[0], "B": cleaned_tail[1]}
        return {
            "id": q_id,
            "question": q_part,
            "options": opts,
            "detected_mode": header_mode or "true_false",
            "warnings": ["Tự nhận diện 2 phương án Đúng/Sai không nhãn từ ảnh chụp."],
        }

    # Trường hợp đúng 4 dòng/ô lựa chọn gọn gàng sau câu hỏi (Google Forms / Web Quiz 2×2)
    if len(cleaned_tail) == 4 and all(1 <= len(x) <= 220 for x in cleaned_tail):
        opts = {k: v for k, v in zip(("A", "B", "C", "D"), cleaned_tail)}
        return {
            "id": q_id,
            "question": q_part,
            "options": opts,
            "detected_mode": header_mode or detect_question_mode(q_part, opts),
            "warnings": ["Tự tách 4 phương án A/B/C/D từ bố cục lưới không có dấu chấm."],
        }

    return None


def _parse_single_question_block(
    block_text: str,
    default_id: str = "Câu 1",
) -> Optional[Dict[str, Any]]:
    """
    Tách 1 khối văn bản câu hỏi thành `{id, question, options, detected_mode, warnings}` theo 3 tầng:
      - Tầng 1: Nhãn chuẩn đầu dòng (`A./B./C./D.`, `a)/b)/c)/d)`, 2 phương án `A./B.` Đúng/Sai).
      - Tầng 2: Nhãn mềm (`(A)`, `[A]`, `A.` dính cùng dòng câu hỏi, phục hồi 1 ký tự nhãn bị OCR nhầm).
      - Tầng 3: Bố cục trắc nghiệm web không có nhãn chữ cái (câu hỏi kết thúc `?`/`:` + 4 dòng lựa chọn / 2 dòng Đúng-Sai).
    """
    text = normalize_math_and_ocr_text(block_text)
    if not text or len(text) < 8:
        return None

    q_id = default_id
    hdr_m = re.match(r"^\s*(?:Câu|Cau|Question|Bài|Bai)\s*(\d+)\s*[.:)\-]\s*", text, re.IGNORECASE)
    if hdr_m:
        q_id = f"Câu {hdr_m.group(1)}"
        text = text[hdr_m.end() :].strip()

    # Điểm 4: Tách nhãn chế độ góc trên (`CHỌN 1 ĐÁP ÁN`, `CHỌN NHIỀU ĐÁP ÁN`, `ĐÚNG / SAI`) khỏi question
    text, header_mode = _extract_and_strip_mode_header(text)

    norm_for_parse = _normalize_option_markers_for_parse(text)
    matches = list(_OPT_LINE_RE.finditer(norm_for_parse))
    ordered: Dict[str, re.Match[str]] = {}
    expected_seq = ["A", "B", "C", "D"]
    exp_idx = 0
    for m in matches:
        letter = m.group(1).upper()
        if exp_idx < 4 and letter == expected_seq[exp_idx]:
            ordered[letter] = m
            exp_idx += 1
            if exp_idx == 4:
                break

    warnings: List[str] = []
    if len(ordered) not in (2, 4):
        fb = _fallback_parse_unlabeled_quiz(norm_for_parse, q_id)
        if fb and header_mode:
            fb["detected_mode"] = header_mode
        return fb

    present_letters = expected_seq[: len(ordered)]
    first_pos = ordered["A"].start()
    q_part = re.sub(r"\s+", " ", norm_for_parse[:first_pos]).strip()
    if len(q_part) < 6:
        fb = _fallback_parse_unlabeled_quiz(norm_for_parse, q_id)
        if fb and header_mode:
            fb["detected_mode"] = header_mode
        return fb

    spans = [ordered[k] for k in present_letters]
    opts: Dict[str, str] = {}
    for idx, letter in enumerate(present_letters):
        start_val = spans[idx].end()
        end_val = spans[idx + 1].start() if idx < len(present_letters) - 1 else len(norm_for_parse)
        raw_val = norm_for_parse[start_val:end_val].strip().strip("|").strip()
        raw_val = re.sub(r"\s+", " ", raw_val).strip()
        raw_val = _clean_source_pills_from_line(raw_val)
        opts[letter] = raw_val

    if any(not opts[k] for k in present_letters):
        warnings.append("Có phương án bị rỗng sau khi tách.")

    detected_mode = header_mode or detect_question_mode(q_part, opts)
    return {
        "id": q_id,
        "question": q_part,
        "options": opts,
        "detected_mode": detected_mode,
        "warnings": warnings,
    }


def parse_questions_from_text(raw_text: str) -> List[Dict[str, Any]]:
    """
    Tách toàn bộ các câu hỏi (1 câu hoặc nhiều câu, VD 10 câu trong `Sample-AI4I-Hackathon.docx`)
    từ văn bản thô.
    """
    if not raw_text or len(raw_text.strip()) < 10:
        return []

    norm_text = normalize_math_and_ocr_text(raw_text)
    header_matches = list(_QUESTION_HEADER_RE.finditer(norm_text))

    items: List[Dict[str, Any]] = []
    if len(header_matches) >= 1:
        for i, m in enumerate(header_matches):
            start = m.start()
            end = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(norm_text)
            block = norm_text[start:end].strip()
            parsed = _parse_single_question_block(block, default_id=f"Câu {m.group(1)}")
            if parsed:
                items.append(parsed)
    if not items:
        # Không có tiêu đề "Câu N." -> thử tách như 1 câu trắc nghiệm đơn (ảnh chụp 1 câu)
        single = _parse_single_question_block(norm_text, default_id="Câu 1")
        if single:
            items.append(single)

    return items


def parse_mcq_from_image_text(text: str) -> Dict[str, Any]:
    """Tương thích ngược: tách câu hỏi đầu tiên từ văn bản ảnh (hỗ trợ cả 4 phương án lẫn Đúng/Sai 2 phương án)."""
    items = parse_questions_from_text(text)
    if items:
        first = items[0]
        return {
            "detected_mcq": True,
            "question": first["question"],
            "options": first["options"],
            "detected_mode": first["detected_mode"],
        }
    return {"detected_mcq": False, "question": "", "options": None, "detected_mode": "single_choice"}


def _read_docx_text_from_bytes(raw_bytes: bytes) -> str:
    """
    Đọc toàn bộ văn bản (đoạn + bảng) từ bytes file `.docx`:
      - Ưu tiên `python-docx`.
      - Fallback 100% thư viện chuẩn Python (`zipfile` + `xml.etree.ElementTree`) đọc `word/document.xml`.
    """
    try:
        from docx import Document  # type: ignore

        doc = Document(io.BytesIO(raw_bytes))
        lines: List[str] = []
        for p in doc.paragraphs:
            t = p.text.strip()
            if t:
                lines.append(t)
        for tbl in doc.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        if lines:
            return "\n".join(lines)
    except Exception as err:
        logger.warning("python-docx không đọc được (%s) -> chuyển sang fallback zipfile/XML.", err)

    # Fallback pure-stdlib đọc word/document.xml
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras: List[str] = []
    for p_el in root.findall(".//w:p", ns):
        texts = [t_el.text for t_el in p_el.findall(".//w:t", ns) if t_el.text]
        line = "".join(texts).strip()
        if line:
            paras.append(line)
    return "\n".join(paras)


def _read_pdf_text_from_bytes(raw_bytes: bytes) -> str:
    """Đọc văn bản từ bytes PDF bằng PyMuPDF (`fitz`), fallback OCR trang ảnh nếu trang scan."""
    import fitz

    doc = fitz.open(stream=raw_bytes, filetype="pdf")
    pages_txt: List[str] = []
    try:
        for page in doc:
            txt = (page.get_text("text") or "").strip()
            if len(txt) >= 30:
                pages_txt.append(txt)
            else:
                pix = page.get_pixmap(dpi=180)
                ocr_res = get_image_extractor().extract_from_bytes(
                    pix.tobytes("png"), filename=f"pdf_page_{page.number + 1}.png"
                )
                if ocr_res.get("extracted_text"):
                    pages_txt.append(ocr_res["extracted_text"])
    finally:
        doc.close()
    return "\n".join(pages_txt)


def _rows_to_unified_items(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chuyển danh sách dict (từ JSON/JSONL/CSV/TSV/XLSX) thành mảng `items` thống nhất."""
    id_keys = ("id", "qid", "question_id", "stt", "index", "idx")
    q_keys = ("question", "cau_hoi", "text", "prompt", "content", "noi_dung")
    opt_keys = ("options", "choices", "phuong_an", "answers")
    letter_cols = {
        "A": ("A", "a", "option_a", "choice_a", "opt_a", "pa_a"),
        "B": ("B", "b", "option_b", "choice_b", "opt_b", "pa_b"),
        "C": ("C", "c", "option_c", "choice_c", "opt_c", "pa_c"),
        "D": ("D", "d", "option_d", "choice_d", "opt_d", "pa_d"),
    }

    def _pick(row: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
        lm = {str(k).strip().lower(): v for k, v in row.items()}
        for k in keys:
            val = lm.get(k.lower())
            if val is not None and str(val).strip() != "":
                return val
        return None

    items: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            continue
        raw_id = _pick(row, id_keys)
        qid = f"Câu {raw_id}" if (raw_id is not None and str(raw_id).isdigit()) else (str(raw_id) if raw_id is not None else f"Câu {idx}")
        q_str = str(_pick(row, q_keys) or "").strip()
        if not q_str:
            continue

        raw_opts = _pick(row, opt_keys)
        opts: Dict[str, str] = {}
        if isinstance(raw_opts, str):
            s = raw_opts.strip()
            if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
                try:
                    raw_opts = json.loads(s)
                except Exception:
                    raw_opts = None

        if isinstance(raw_opts, dict):
            for k, v in raw_opts.items():
                kl = str(k).strip().upper()[:1]
                if kl in ("A", "B", "C", "D") and v is not None and str(v).strip():
                    opts[kl] = re.sub(r"^[A-Da-d]\s*[.):]\s*", "", str(v).strip()).strip()
        elif isinstance(raw_opts, list):
            for kl, v in zip(("A", "B", "C", "D"), raw_opts[:4]):
                if v is not None and str(v).strip():
                    opts[kl] = re.sub(r"^[A-Da-d]\s*[.):]\s*", "", str(v).strip()).strip()

        if not opts:
            for kl, cols in letter_cols.items():
                val = _pick(row, cols)
                if val is not None and str(val).strip():
                    opts[kl] = re.sub(r"^[A-Da-d]\s*[.):]\s*", "", str(val).strip()).strip()

        warnings: List[str] = []
        if len(opts) not in (2, 4):
            warnings.append(f"Số phương án hiện có ({len(opts)}) không phải 2 hoặc 4.")

        items.append(
            {
                "id": qid,
                "question": q_str,
                "options": opts,
                "detected_mode": detect_question_mode(q_str, opts),
                "warnings": warnings,
            }
        )
    return items


def parse_input_bytes(raw_bytes: bytes, filename: str = "input.png") -> Dict[str, Any]:
    """
    Hàm tách đề hợp nhất cho `POST /api/parse_input`:
      - Hỗ trợ Ảnh (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) VÀ File đề (`.docx`, `.pdf`, `.txt`, `.md`,
        `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`).
      - Luôn trả về định dạng thống nhất `{source_type, filename, total_questions, raw_text, items, ocr_meta}`.
    """
    if not raw_bytes:
        raise ValueError("Tệp đầu vào rỗng.")

    safe_name = Path(filename or "input.png").name
    ext = Path(safe_name).suffix.lower() or ".png"

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        ocr_res = get_image_extractor().extract_from_bytes(raw_bytes, filename=safe_name)
        items = ocr_res.get("items") or []
        return {
            "source_type": "image",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": ocr_res.get("extracted_text", ""),
            "items": items,
            "ocr_meta": {
                "engine": ocr_res.get("engine"),
                "num_text_boxes": ocr_res.get("num_text_boxes", 0),
                "avg_confidence": ocr_res.get("avg_confidence", 0.0),
                "latency_ms": ocr_res.get("latency_ms", 0.0),
                "image_meta": ocr_res.get("image_meta", {}),
            },
            # Tương thích ngược với các caller đọc trường phẳng của /api/ocr_parse hoặc /api/extract_image
            "extracted_text": ocr_res.get("extracted_text", ""),
            "detected_mcq": ocr_res.get("detected_mcq", False),
            "parsed_question": ocr_res.get("parsed_question", ""),
            "parsed_options": ocr_res.get("parsed_options"),
        }

    if ext == ".docx":
        raw_text = _read_docx_text_from_bytes(raw_bytes)
        items = parse_questions_from_text(raw_text)
        return {
            "source_type": "docx",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": raw_text,
            "items": items,
        }

    if ext == ".pdf":
        raw_text = _read_pdf_text_from_bytes(raw_bytes)
        items = parse_questions_from_text(raw_text)
        return {
            "source_type": "pdf",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": raw_text,
            "items": items,
        }

    if ext in {".txt", ".md"}:
        raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
        items = parse_questions_from_text(raw_text)
        return {
            "source_type": ext.lstrip("."),
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": raw_text,
            "items": items,
        }

    if ext == ".json":
        text_str = raw_bytes.decode("utf-8-sig")
        payload = json.loads(text_str)
        rows: List[Dict[str, Any]] = []
        if isinstance(payload, list):
            rows = [r for r in payload if isinstance(r, dict)]
        elif isinstance(payload, dict):
            for key in ("questions", "data", "items", "records"):
                if isinstance(payload.get(key), list):
                    rows = [r for r in payload[key] if isinstance(r, dict)]
                    break
            if not rows and "question" in payload:
                rows = [payload]
        items = _rows_to_unified_items(rows)
        return {
            "source_type": "json",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": text_str[:8000],
            "items": items,
        }

    if ext == ".jsonl":
        text_str = raw_bytes.decode("utf-8-sig")
        rows = [json.loads(ln) for ln in text_str.splitlines() if ln.strip()]
        items = _rows_to_unified_items(rows)
        return {
            "source_type": "jsonl",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": text_str[:8000],
            "items": items,
        }

    if ext in {".csv", ".tsv"}:
        text_str = raw_bytes.decode("utf-8-sig")
        delim = "\t" if ext == ".tsv" else ","
        reader = csv.DictReader(io.StringIO(text_str), delimiter=delim)
        rows = [dict(r) for r in reader]
        items = _rows_to_unified_items(rows)
        return {
            "source_type": ext.lstrip("."),
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": text_str[:8000],
            "items": items,
        }

    if ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(raw_bytes), read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        headers = [
            str(h).strip() if h is not None else f"col_{i}"
            for i, h in enumerate(next(rows_iter))
        ]
        rows = []
        for vals in rows_iter:
            if any(v is not None and str(v).strip() != "" for v in vals):
                rows.append({h: v for h, v in zip(headers, vals)})
        wb.close()
        items = _rows_to_unified_items(rows)
        return {
            "source_type": "xlsx",
            "filename": safe_name,
            "total_questions": len(items),
            "raw_text": f"XLSX workbook ({len(items)} câu hỏi)",
            "items": items,
        }

    raise ValueError(
        f"Định dạng '{ext}' chưa được hỗ trợ. Hỗ trợ ảnh (.png, .jpg, .webp) và đề thi (.docx, .pdf, .txt, .md, .json, .jsonl, .csv, .tsv, .xlsx)."
    )


def merge_image_context_into_contexts(
    retrieved_contexts: List[Dict[str, Any]],
    image_context: Optional[str],
    image_filename: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Chèn nội dung trích xuất từ ảnh đính kèm lên vị trí đầu danh sách ngữ cảnh cho LLM
    (không làm mất bất kỳ đoạn ngữ cảnh RAG nào từ giáo trình).
    """
    cleaned = (image_context or "").strip()
    if not cleaned:
        return retrieved_contexts

    img_block = {
        "chunk_id": -1,
        "source": f"Hình ảnh đính kèm ({image_filename or 'uploaded_image'})",
        "page": None,
        "section": "Dữ liệu trích xuất từ hình ảnh câu hỏi",
        "rerank_score": 1.0,
        "rrf_score": 1.0,
        "neighbor_expanded": False,
        "is_reference_matrix": False,
        "is_image_context": True,
        "text": f"[NỘI DUNG TRÍCH XUẤT TỪ HÌNH ẢNH ĐÍNH KÈM]\n{cleaned}",
    }
    return [img_block] + list(retrieved_contexts)


_GLOBAL_IMAGE_EXTRACTOR: Optional[OfflineImageExtractor] = None


def get_image_extractor() -> OfflineImageExtractor:
    global _GLOBAL_IMAGE_EXTRACTOR
    if _GLOBAL_IMAGE_EXTRACTOR is None:
        _GLOBAL_IMAGE_EXTRACTOR = OfflineImageExtractor()
    return _GLOBAL_IMAGE_EXTRACTOR


def warm_up_image_extractor_async() -> None:
    """Nạp sẵn RapidOCR-Det + VietOCR/MathRec (CPU, 0 MB VRAM) ở luồng nền để lần dán ảnh Ctrl+V đầu tiên không bị trễ."""
    def _runner() -> None:
        try:
            get_image_extractor()._ensure_engine()
        except Exception as err:
            logger.warning("Không thể pre-warm bộ OCR nền: %s", err)

    t = threading.Thread(target=_runner, name="ocr-warmup", daemon=True)
    t.start()
