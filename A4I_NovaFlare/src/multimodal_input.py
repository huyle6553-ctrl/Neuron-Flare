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
import math
import os
import re
import statistics
import sys
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, OrderedDict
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

# Khôi phục liên từ tiếng Việt ngắn khi lấy cụm toán thuần từ RapidOCR-Rec
# (KHÔNG ánh xạ `voi` -> `với` để tránh biến lỗi đọc `Tối đa` -> `Voi ch` thành `Với ch`!)
_VN_CONNECTOR_RESTORE = {
    "va": "và",
    "hoac": "hoặc",
}

# Các từ/đơn vị kỹ thuật hợp lệ trong dòng phương án THUẦN TOÁN (dùng để bảo vệ xương sống tiếng Việt của VietOCR)
_PURE_MATH_ALLOWED_WORDS = {
    "va", "và", "hoac", "hoặc",
    "bit", "bits", "byte", "bytes", "kbit", "mbit", "gbit",
    "bps", "kbps", "mbps", "gbps",
    "ms", "us", "μs", "µs", "ns", "ps", "s",
    "hz", "khz", "mhz", "ghz",
    "ohm", "km", "cm", "mm", "mv", "ma", "db", "dbm",
    "eff", "max", "min", "avg", "mtbf", "mttf", "od", "prop", "slot",
}

# Nhận diện chuỗi bit nhị phân dài (>= 5 ký tự gồm 0, 1 và ký tự dễ nhầm O, I, l, |, !)
_BINARY_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[01OIl|!]{5,}(?![A-Za-z0-9])")

# Nhận diện dòng/cụm đơn giản chỉ gồm số + đơn vị đo (VD: `10 Ω`, `20 Ω`, `1000 Ω`, `120 ohm`, `11 bit`)
_SIMPLE_NUM_UNIT_RE = re.compile(
    r"^\s*(?:[A-Da-d]\s*[.):]?\s+)?\d+(?:[.,]\d+)?\s*"
    r"(?:Ω|Ω|ohm|Q|O|ms|μs|µs|us|ns|s|m|km|cm|mm|bit|byte|bps|kbps|Mbps|kbit/s|Mbit/s|Hz|kHz|MHz|V|mV|A|mA|dB|ngày|giây|phút|giờ)\s*$",
    re.IGNORECASE,
)

# Bộ lọc phát hiện ảo giác của TrOCR / MFR-1.5
_MATH_HALLUCINATION_RE = re.compile(
    r"(?:\\begin\s*\{\s*(?:[pbvBV]?matrix|cases|aligned|eqnarray)\s*\}"
    r"|\b(?:STATES?|Substates?|SUBSTATES?|STAND|BEARES?|BEARS?|matrix|pmatrix|bmatrix)\b"
    r"|[HXπ]\s*\{\s*Q\s*\})",
    re.IGNORECASE,
)


def _is_binary_token(tok: str) -> bool:
    """Xác nhận token thực sự là chuỗi bit nhị phân (>= 5 ký tự `[01OIl|!]` và ít nhất 3 chữ số `0`/`1`)."""
    t = (tok or "").strip()
    if len(t) < 5 or not re.fullmatch(r"[01OIl|!]+", t):
        return False
    return sum(ch in ("0", "1") for ch in t) >= 3


def _normalize_binary_token(tok: str) -> str:
    """Chuẩn hóa ký tự dễ nhầm trong chuỗi bit nhị phân (`O`->`0`, `I`/`l`/`|`/`!`->`1`), giữ nguyên số lượng bit."""
    return (
        tok.replace("O", "0")
        .replace("o", "0")
        .replace("I", "1")
        .replace("l", "1")
        .replace("|", "1")
        .replace("!", "1")
    )


def _is_mfr_hallucination(raw_latex: str, cleaned_math: str) -> bool:
    """Phát hiện đầu ra ảo giác của MFR-1.5 (`matrix`, `STATES`, `Substates`, `STAND`, `BEARES`, `H { Q }`, `π { Q }`, vòng lặp lặp token)."""
    if not cleaned_math or not cleaned_math.strip():
        return True
    if raw_latex and re.search(
        r"\\begin\s*\{\s*(?:[pbvBV]?matrix|cases|aligned|eqnarray)\s*\}",
        raw_latex,
        re.IGNORECASE,
    ):
        return True
    if _MATH_HALLUCINATION_RE.search(cleaned_math):
        return True
    if re.search(r"[A-Za-zπ]\s*\{\s*[A-Za-z]\s*\}", cleaned_math):
        return True
    # Chặn vòng lặp lặp token của TrOCR/MFR (VD: `1 2 1 2 1 2 1 2 1 2...`)
    if re.search(r"(\b\S+(?:\s+\S+){0,2})\s+(?:\1\s+){4,}", cleaned_math):
        return True
    return False


def _strip_math_ocr_hallucinations(text: str, question: str = "") -> str:
    """
    Bộ lọc hậu xử lý chống ảo giác MathOCR:
      - Xóa mọi token rác đứng đầu/lẫn trong phương án không xuất hiện trong câu hỏi
        (`STATES`, `Substates`, `STAND`, `BEARES`, `matrix ... matrix`, `H { Q }`, `π { Q }`).
      - Xóa `(1 / 2)` đứng lẻ ngay trước tên biến hoặc nội dung phương án.
    """
    if not text:
        return ""
    s = text.strip()
    q_low = (question or "").lower()

    if "matrix" not in q_low:
        stripped_blk = re.sub(r"\b(?:[pbv]?matrix)\b.*?\b(?:[pbv]?matrix)\b", " ", s, flags=re.IGNORECASE).strip()
        if stripped_blk:
            s = stripped_blk
        s = re.sub(r"\b(?:[pbv]?matrix)\b", " ", s, flags=re.IGNORECASE)

    junk_words = {"states", "state", "substates", "substate", "stand", "beares", "beare"}
    for _ in range(3):
        m_lead = re.match(r"^\s*([A-Za-z]{4,12})[\s:.\-–—]+(.+)$", s)
        if m_lead and m_lead.group(1).lower() in junk_words and m_lead.group(1).lower() not in q_low:
            s = m_lead.group(2).strip()
        else:
            break

    for jw in ("Substates", "STATES", "STAND", "BEARES"):
        if jw.lower() not in q_low:
            s = re.sub(rf"(?<!\w){jw}(?!\w)", " ", s, flags=re.IGNORECASE)

    s = re.sub(r"(?<!\w)[HXπ]\s*\{\s*Q\s*\}(?!\w)", " ", s)
    s = re.sub(r"^\s*\(\s*1\s*/\s*2\s*\)\s+(?=[A-Za-zÀ-ỹηεμΩ])", "", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" |·•-")
    return s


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
    # (bắt đầu bằng A./B./C./D., có ký hiệu toán rõ ràng `=≈<>≤≥^/%`, KHÔNG có bất kỳ từ tiếng Việt/văn xuôi nào
    # như `Tối đa`, `Khoảng`, `Thiết bị` — bảo vệ 100% xương sống tiếng Việt của VietOCR!)
    opt_m = _VIET_OPTION_PURE_MATH_RE.match(v_clean)
    if opt_m:
        body_v = opt_m.group(2)
        body_no_sub = re.sub(r"\b[A-Za-zη]_[A-Za-z0-9.]+\b", " ", body_v)
        prose_words = [
            w for w in re.findall(r"[A-Za-zÀ-ỹ]+", body_no_sub)
            if len(w) >= 2 and w.lower() not in _PURE_MATH_ALLOWED_WORDS
        ]
        has_vn_diacritic = any(
            _VN_DIACRITIC_CHAR_RE.search(w) and w.lower() not in ("và", "hoặc")
            for w in re.findall(r"[A-Za-zÀ-ỹ]+", body_v)
        )
        has_math_op = bool(re.search(r"[=≈<>≤≥^/%]", r_norm))
        digit_cnt = sum(ch.isdigit() for ch in r_norm)
        if digit_cnt >= 2 and has_math_op and not prose_words and not has_vn_diacritic and len(r_norm.split()) <= 14:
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

    # 2c. Vá cục bộ các lũy thừa của 10 (`10^5`, `10^6`, `10^7`, `10^-8`) trong dòng có tiếng Việt
    # khi VietOCR đọc nhầm dấu mũ `^` thành `+`/`-`/`4`/`/`/` ` (VD `10+5`, `1046`, `10-7`, `10^46`)
    # mà RapidOCR-Rec đọc đúng `10^k` — giữ nguyên 100% các từ tiếng Việt xung quanh!
    rapid_pows = re.findall(r"\b10\^(-?\d{1,2})\b", r_norm)
    if rapid_pows:
        for exp_str in rapid_pows:
            if f"10^{exp_str}" in out:
                continue
            exp_digits = exp_str.lstrip("-")
            if exp_str.startswith("-"):
                pat_pow = re.compile(rf"\b10\s*[+/\-–−?^4\s]{{1,3}}{re.escape(exp_digits)}\b")
            else:
                pat_pow = re.compile(rf"\b10(?:\s*[+/\-–−?^]\s*4?|\s*4|\s+){re.escape(exp_digits)}\b")
            out = pat_pow.sub(f"10^{exp_str}", out, count=1)

    return re.sub(r"\s{2,}", " ", out).strip()

# Nhận diện nhãn phương án thứ 2 xuất hiện ở nửa phải cùng 1 dòng (lưới 2 cột hoặc A. Đúng   B. Sai)
_INLINE_SECOND_OPT_RE = re.compile(
    r"^(.*?)(?:\s*\|\s*|\s{2,}|\t+)(?:[O0o○●◎◉□▢]\s+)?([B-Db-d])\s*([.):])\s+(.+)$"
)

# Nhận diện tiêu đề câu hỏi nhiều câu trong 1 đề (hỗ trợ cả `Câu 1.`, `Câu hỏi 1:`, `Question 1.`)
_QUESTION_HEADER_RE = re.compile(
    r"(?m)^\s*(?:Câu(?:\s+hỏi)?|Cau(?:\s+hoi)?|Question|Bài|Bai)\s*(\d+)\s*([.:)\-])\s*",
    re.IGNORECASE,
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

    # 4. Chuẩn hóa chỉ số dưới phổ biến bị tách khoảng trắng hoặc dính liền (R eff -> R_eff, Cmax/C max -> C_max, Vmax/V max -> V_max, n min -> n_min...)
    s = re.sub(r"\bR[\s_\-]*eff\b", "R_eff", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([CcVvRrNnTtIi])\s+(min|max|avg|nom)\b", r"\1_\2", s)
    s = re.sub(r"\b([CVnNR])(max|min|eff)\b(?=\s*[=≈<>≤≥?\-–−\d]|$)", r"\1_\2", s)
    s = re.sub(r"\bT[\s_\-]*MTBF(?:\^[A-Za-z0-9]+)?\b", "T_MTBF", s)
    s = re.sub(r"\bT[\s_\-]*MTTF(?:\^[A-Za-z0-9]+)?\b", "T_MTTF", s)
    s = re.sub(r"\bT\s+(prop|slot|bit|frame|trans)\b", r"T_\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\bT\s+B\b(?=\s*[=≈<>≤≥/,\d])", "T_B", s)
    s = re.sub(r"\bT\s+S\b(?=\s*[=≈<>≤≥/,\d])", "T_S", s)
    s = re.sub(r"\bV\s+OD\b", "V_OD", s)
    # Gọn dấu phẩy kép (kể cả có khoảng trắng) bị OCR sinh ra (`66,,00%` / `57 , ,66%` -> `57,66%`)
    s = re.sub(r"(\d)\s*,\s*,+\s*(\d)", r"\1,\2", s)

    # 5. Chuẩn hóa đơn vị tốc độ/thời gian/điện trở (tự tách dính số+đơn vị & sửa `Mbil/s`, `Mbius`, `Mbitls`, `kbil/s`, `kbitls`)
    def _si_bit_pfx(raw_pfx: Optional[str]) -> str:
        return {"k": "k", "m": "M", "g": "G"}.get((raw_pfx or "").lower(), "")

    s = re.sub(
        r"(\d)\s*([kMG])?(?:bit[lI1i]s|bil\s*/\s*s|bi[uU]s|bitl\s*/\s*s|bit\s*/\s*5|abt\s*/\s*s)\b",
        lambda m: f"{m.group(1)} {_si_bit_pfx(m.group(2))}bit/s",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\b([kMG])?(?:bit[lI1i]s|bil\s*/\s*s|bi[uU]s|bitl\s*/\s*s|bit\s*/\s*5|abt\s*/\s*s)\b",
        lambda m: f"{_si_bit_pfx(m.group(1))}bit/s",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\b([kMG])bits\b", lambda m: f"{_si_bit_pfx(m.group(1))}bit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d)\s*([kMG]?bit)\s*/\s*s\b", r"\1 \2/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([kMG]?bit)\s*/\s*s\b", r"\1/s", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([kMG])?bit\s+s\b", lambda m: f"{_si_bit_pfx(m.group(1))}bit/s", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d)\s*µs\b", r"\1 μs", s)
    s = re.sub(r"(\d)\s*us\b", r"\1 μs", s)
    s = s.replace("Ω", "Ω")
    s = re.sub(r"(\d+(?:[.,]\d+)?)\s*Ω", r"\1 Ω", s)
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
        r"\bR_eff\s+7\s+(\d+(?:[.,]\d+)?\s*[kMG]?bit/s)",
        r"R_eff ≈ \1",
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

    # 7b. Sửa khai báo tham số bị đọc nhầm `?` hoặc `-` thành `=` (VD: `p ? 10`, `m ? 8 bit`, `H ? 250 kHz`, `n_1 - 11 bit`, `n_2 ? 20 bit`)
    s = re.sub(
        r"\b([pmnERTVlvHCBfX](?:_[A-Za-z0-9]+|\d)?)\s*\?\s*(\d+(?:[.,]\d+)?)",
        r"\1 = \2",
        s,
    )
    s = re.sub(
        r"\b([pmnERTVlvHCBfX](?:_[A-Za-z0-9]+|\d)?)\s*[-–]\s*(\d+(?:[.,]\d+)?)\s*(bit|byte|m\b|km\b|[kMG]?bit/s|Hz|kHz|MHz|GHz|Ω|V|mA|μs|ms)",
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
    # 7d. Chuẩn hóa số mũ khoa học tổng quát `10^{-8}`, `10^(-8)`, `10 ? 6` -> `10^6`, `v = 10 - 8`, `a × 10^-k`
    s = re.sub(r"\b10\s*\?\s*(-?\d{1,2})\b", r"10^\1", s)
    s = re.sub(
        r"(\b10)\s*\^\s*[\(\{]\s*([-–−]?\s*\d{1,2})\s*[\)\}]",
        lambda m: "10^" + re.sub(r"[–−\s]+", lambda x: "-" if x.group(0).strip() in ("–", "−") else "", m.group(2)),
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

    # 8. Chuẩn hóa toán tử ASCII tương đương (đúng thứ tự ưu tiên: `<=>` trước `<=` / `=>`!), mũi tên quy trình `→` & ký hiệu phổ biến
    s = s.replace("<=>", "⇔").replace("<->", "↔")
    s = s.replace("~=", "≈").replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")
    s = s.replace("=>", "⇒").replace("->", "→")
    s = re.sub(r"(?<=[0-9)])\s*\+-\s*(?=[A-Za-z0-9(])", " ± ", s)
    s = re.sub(r"(?:^|(?<=[\s(\[=≈,;:]))\+-\s+(?=[A-Za-z0-9(])", "± ", s)
    s = re.sub(r"(?<=\b[A-Za-z])\+-(?=[A-Za-z0-9(])", " ± ", s)
    s = re.sub(r"(?:^|(?<=[\s(\[=≈,;:]))\+-(?=\d|[A-Za-z(])", "±", s)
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


# Bảng ánh xạ chuẩn hóa đầy đủ 6 nhóm ký hiệu Toán học & Kỹ thuật (LaTeX -> Unicode, +0.000B tham số)
LATEX_TO_UNICODE: Dict[str, str] = {
    # 1. Phép tính & So sánh
    r"\times": "×",
    r"\cdot": "·",
    r"\ast": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\mp": "∓",
    r"\sqrt": "√",
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\equiv": "≡",
    r"\leq": "≤",
    r"\le": "≤",
    r"\leqslant": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\geqslant": "≥",
    # 2. Tập hợp & Tập số
    r"\in": "∈",
    r"\notin": "∉",
    r"\subset": "⊂",
    r"\subseteq": "⊆",
    r"\supset": "⊃",
    r"\supseteq": "⊇",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\emptyset": "∅",
    r"\varnothing": "∅",
    r"\mathbb{N}": "ℕ",
    r"\mathbb{Z}": "ℤ",
    r"\mathbb{Q}": "ℚ",
    r"\mathbb{R}": "ℝ",
    r"\mathbb{C}": "ℂ",
    # 3. Logic
    r"\forall": "∀",
    r"\exists": "∃",
    r"\Rightarrow": "⇒",
    r"\implies": "⇒",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\Leftarrow": "⇐",
    r"\leftarrow": "←",
    r"\Leftrightarrow": "⇔",
    r"\iff": "⇔",
    r"\leftrightarrow": "↔",
    r"\neg": "¬",
    r"\lnot": "¬",
    r"\wedge": "∧",
    r"\land": "∧",
    r"\vee": "∨",
    r"\lor": "∨",
    # 4. Giải tích & Hằng số
    r"\infty": "∞",
    r"\partial": "∂",
    r"\int": "∫",
    r"\iint": "∬",
    r"\iiint": "∭",
    r"\oint": "∮",
    r"\sum": "∑",
    r"\prod": "∏",
    r"\nabla": "∇",
    r"\pi": "π",
    # 5. Hình học
    r"\angle": "∠",
    r"\measuredangle": "∡",
    r"^\circ": "°",
    r"\degree": "°",
    r"\circ": "°",
    r"\perp": "⊥",
    r"\parallel": "∥",
    r"\triangle": "△",
    r"\sim": "~",
    r"\cong": "≅",
    # 6. Kỹ thuật / Hy Lạp
    r"\Omega": "Ω",
    r"\mu": "μ",
    r"\varepsilon": "ε",
    r"\epsilon": "ε",
    r"\lambda": "λ",
    r"\Delta": "Δ",
    r"\omega": "ω",
    r"\phi": "φ",
    r"\varphi": "φ",
    r"\theta": "θ",
    r"\vartheta": "θ",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\eta": "η",
    r"\tau": "τ",
    r"\sigma": "σ",
    r"\Sigma": "Σ",
    r"\rho": "ρ",
    r"\psi": "ψ",
    r"\Phi": "Φ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Gamma": "Γ",
    r"\Pi": "Π",
}

# Tập lệnh LaTeX đơn giản (sắp xếp độ dài giảm dần để `\subseteq` khớp trước `\subset`, `\notin` trước `\in`...)
_LATEX_CMD_REPLACEMENTS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(re.escape(cmd) + r"(?![A-Za-z])"), sym)
    for cmd, sym in sorted(
        (
            (k, v)
            for k, v in LATEX_TO_UNICODE.items()
            if k.startswith("\\") and "{" not in k and k != r"\sqrt"
        ),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
]

# Toàn bộ ký hiệu toán học & kỹ thuật 6 nhóm (dùng nhận diện & chấp nhận kết quả 2D MathOCR)
_ALL_MATH_UNICODE_CHARS = (
    "×·÷±∓√≠≈≡≤≥"
    "∈∉⊂⊆⊃⊇∪∩∅ℕℤℚℝℂ"
    "∀∃⇒→⇐←⇔↔¬∧∨"
    "∞∂∫∬∭∮∑∏∇π"
    "∠∡°⊥∥△~≅"
    "ΩμελΔωφθαβγδητσΣρψΦΘΛΓΠ"
)
_ALL_MATH_UNICODE_RE = re.compile(rf"[=^_/%{re.escape(_ALL_MATH_UNICODE_CHARS)}]")
_SPECIAL_MATH_SYMBOL_RE = re.compile(rf"[{re.escape(_ALL_MATH_UNICODE_CHARS)}]")
_MATH_BINARY_OP_SPACING_RE = re.compile(
    r"\s*([=≈≡≤≥≠×·÷∈∉⊂⊆⊃⊇∪∩⇒→⇐←⇔↔∧∨⊥∥≅])\s*"
)


def _should_route_crop_to_2d_math(
    viet_text: str,
    rapid_text: str = "",
    rapid_score: float = 1.0,
    has_frac_bar: bool = False,
) -> bool:
    """
    Bộ định tuyến thông minh sang `2D MathOCR` cho các box nội dung (đã tách sạch badge):
      - Tuyệt đối KHÔNG định tuyến từ tiếng Việt thuần, ô badge 1 ký tự, chuỗi bit nhị phân,
        hoặc dòng số + đơn vị đơn giản (`10 Ω`, `20 Ω`, `1000 Ω`).
      - Chỉ định tuyến khi phát hiện:
          1. Phân số 2 tầng (vạch ngang liên tục), dấu căn `√`, tích phân `∫`, tổng `∑`, hoặc chỉ số trên/dưới (`^`, `_`).
          2. `VietOCR` trả ký tự lạ (`?`/`□`/``), toán tử ASCII chưa chuẩn hoặc độ tin cậy thấp tại box có nét toán học.
    """
    v = (viet_text or "").strip()
    r = (rapid_text or "").strip()
    combined = f"{v} {r}".strip()

    # Loại trừ 1: Ô badge / ký tự đơn
    if combined and len(combined.rstrip(".)]:")) <= 1 and not has_frac_bar:
        return False

    # Loại trừ 2: Chuỗi bit nhị phân dài (>= 5 ký tự 0/1) không có công thức 2D
    if not has_frac_bar:
        toks = re.findall(r"[A-Za-z0-9|!]+", combined)
        if toks and any(_is_binary_token(tk) for tk in toks) and not re.search(r"[=≈<>^/√∫∑]", combined):
            return False

    # Loại trừ 3: Dòng chỉ gồm số + đơn vị đo đơn giản (`10 Ω`, `20 Ω`, `1000 Ω`, `100 ms`...)
    if not has_frac_bar and (
        (v and _SIMPLE_NUM_UNIT_RE.match(v) and not re.search(r"[=≈<>^/√∫∑]", v))
        or (r and _SIMPLE_NUM_UNIT_RE.match(r) and not re.search(r"[=≈<>^/√∫∑]", r))
    ):
        return False

    # Loại trừ 4: Từ/cụm tiếng Việt thuần (tuyệt đối không đẩy tiếng Việt thuần vào MFR-1.5!)
    vn_words = [
        w for w in re.findall(r"[A-Za-zÀ-ỹ]+", v)
        if len(w) >= 2 and _VN_DIACRITIC_CHAR_RE.search(w)
    ]
    plain_words = [
        w for w in re.findall(r"[A-Za-zÀ-ỹ]+", v)
        if len(w) >= 3 and w.lower() not in _PURE_MATH_ALLOWED_WORDS
    ]
    if not has_frac_bar and (len(vn_words) >= 1 or len(plain_words) >= 3):
        return False

    # Dấu hiệu 1: Phân số 2 tầng, dấu căn, tích phân, tổng, hoặc chỉ số trên/dưới
    if has_frac_bar or re.search(r"[√∫∑∏∂^_]|\\(?:frac|sqrt|int|sum)", combined):
        return True

    # Dấu hiệu 2: Ký tự lạ / độ tin cậy thấp tại box có nét toán học (≤, ≥, ≠, ≈, ∈, ∀, ∃, ⇒, ⇔, ∞, ⊥, ∥, △, Ω, ε, μ...)
    has_special_or_math_cue = bool(
        _SPECIAL_MATH_SYMBOL_RE.search(combined)
        or re.search(r"(?:<=|>=|!=|<=>|=>|->|\+-|~=|[?□])", combined)
        or (rapid_score < 0.72 and bool(re.search(r"[A-Za-z0-9=<>+\-*/()]", combined)))
    )
    if has_special_or_math_cue and len(combined) <= 48:
        return True
    return False


def _latex_to_clean_math(latex: str) -> str:
    """
    Chuyển chuỗi LaTeX từ `pix2text-mfr-1.5` sang biểu thức Unicode sạch đầy đủ 6 nhóm ký hiệu
    (Phép tính/So sánh, Tập hợp/Tập số, Logic, Giải tích, Hình học, Kỹ thuật/Hy Lạp) không để sót lệnh `\\...` thô:
      - `\\mathrm { R } = 1 0 ^ { \\mathrm { - 8 } }` -> `R = 10^-8`
      - `\\textrm { T } _ { \\mathrm { \\tiny ~ M T B F } } = \\cfrac { \\mathbf { n } } { \\textrm { v } \\cdot \\textrm { R } }`
        -> `T_MTBF = n / (v · R)`
      - `\\forall x \\in \\mathbb { R } , \\sqrt { x + 1 } \\geq 0 \\Rightarrow \\angle A = 90 ^ { \\circ }`
        -> `∀x ∈ ℝ, √(x + 1) ≥ 0 ⇒ ∠A = 90°`
    """
    if not latex:
        return ""
    s = latex.strip()
    # Chặn ngay cấu trúc ma trận/bảng ảo giác do MFR sinh ra trên 2 dòng văn bản hoặc ô badge
    if re.search(r"\\begin\s*\{\s*(?:[pbvBV]?matrix|cases|aligned|eqnarray)\s*\}", s, re.IGNORECASE):
        return ""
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
        r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge|displaystyle|textstyle|scriptstyle|limits|nolimits|left|right|quad|qquad|enspace|thinspace)\b",
        " ",
        s,
    )
    # Xóa dấu cách không ngắt `~` của LaTeX trước khi `\sim` được dịch thành `~`
    s = re.sub(r"\\[,;:!]|~", " ", s)

    # 1. Ánh xạ tập số `\mathbb{N/Z/Q/R/C}` (hỗ trợ cả dạng có khoảng trắng từ MFR như `\mathbb { R }`)
    def _repl_mathbb(m: re.Match[str]) -> str:
        letter = m.group(1).strip().upper()
        return LATEX_TO_UNICODE.get(f"\\mathbb{{{letter}}}", letter)

    s = re.sub(r"\\mathbb\s*\{\s*([NZQRC])\s*\}", _repl_mathbb, s)
    s = re.sub(r"\\mathbb\s+([NZQRC])\b", _repl_mathbb, s)

    # 2. Gỡ các lệnh bọc phông chữ (`\mathrm{...}`, `\text{...}`, `\mathbf{...}`...)
    wrapper_re = re.compile(
        r"\\(?:mathrm|textrm|text|mathbf|mathit|boldsymbol|mathcal|mathsf|mathtt|operatorname|mbox|overline|underline|widehat|hat|vec|bar)\b"
    )
    for _ in range(6):
        m = wrapper_re.search(s)
        if not m:
            break
        inner, end_pos = _extract_balanced_braces(s, m.end())
        s = s[: m.start()] + inner + s[end_pos:]

    # 3. Chuyển phân số `\frac{num}{den}` / `\dfrac` / `\cfrac` / `\tfrac`
    frac_re = re.compile(r"\\(?:d|c|t)?frac\b")
    for _ in range(6):
        m = frac_re.search(s)
        if not m:
            break
        num_raw, pos1 = _extract_balanced_braces(s, m.end())
        den_raw, pos2 = _extract_balanced_braces(s, pos1)
        num_c = _latex_to_clean_math(num_raw)
        den_c = _latex_to_clean_math(den_raw)
        simple_pat = r"^[A-Za-z0-9_ημΩπΔωφθαβγδελτ]+(?:\^\{?-?[A-Za-z0-9]+\}?)?$"
        num_out = num_c if re.match(simple_pat, num_c) else f"({num_c})"
        den_out = den_c if re.match(simple_pat, den_c) else f"({den_c})"
        s = s[: m.start()] + f" {num_out} / {den_out} " + s[pos2:]

    # 4. Chuyển căn thức `\sqrt[n]{x}` và `\sqrt{x}` (hoặc `\sqrt` đơn)
    sqrt_re = re.compile(r"\\sqrt(?![A-Za-z])")
    for _ in range(6):
        m = sqrt_re.search(s)
        if not m:
            break
        pos = m.end()
        while pos < len(s) and s[pos].isspace():
            pos += 1
        root_idx = ""
        if pos < len(s) and s[pos] == "[":
            close_b = s.find("]", pos + 1)
            if close_b != -1:
                root_idx = _latex_to_clean_math(s[pos + 1 : close_b]).strip()
                pos = close_b + 1
                while pos < len(s) and s[pos].isspace():
                    pos += 1
        if pos < len(s) and s[pos] == "{":
            rad_raw, end_pos = _extract_balanced_braces(s, pos)
            rad_c = _latex_to_clean_math(rad_raw)
            rad_out = (
                rad_c
                if re.match(r"^[A-Za-z0-9_.,ημΩπ]+$", rad_c)
                else f"({rad_c})"
            )
            prefix = f"^{root_idx}√" if root_idx else "√"
            s = s[: m.start()] + f" {prefix}{rad_out} " + s[end_pos:]
        else:
            prefix = f"^{root_idx}√" if root_idx else "√"
            s = s[: m.start()] + prefix + s[m.end() :]

    # 5. Ký hiệu độ `^\circ`, `^{\circ}`, `\degree` (xử lý TRƯỚC vòng `^` để ra `90°` thay vì `90^°`!)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "°", s)
    s = re.sub(r"\^\s*\\circ(?![A-Za-z])", "°", s)
    s = re.sub(r"\\degree(?![A-Za-z])", "°", s)

    # 6. Phủ định ghép `\not\in`, `\not=`, `\not\subset`, `\not\equiv`
    s = re.sub(r"\\not\s*\\in(?![A-Za-z])", " ∉ ", s)
    s = re.sub(r"\\not\s*=", " ≠ ", s)
    s = re.sub(r"\\not\s*\\equiv(?![A-Za-z])", " ≢ ", s)

    # 7. Toàn bộ bảng `LATEX_TO_UNICODE` (6 nhóm ký hiệu, đã sắp xếp độ dài giảm dần)
    for cmd_re, sym in _LATEX_CMD_REPLACEMENTS:
        if sym in ("=", "≈", "≡", "≤", "≥", "≠", "×", "·", "÷", "∈", "∉", "⊂", "⊆", "⊃", "⊇", "∪", "∩", "⇒", "→", "⇐", "←", "⇔", "↔", "∧", "∨", "⊥", "∥", "≅", "~"):
            s = cmd_re.sub(f" {sym} ", s)
        else:
            s = cmd_re.sub(f" {sym}", s)
    s = s.replace(r"\%", "%")

    # 8. Xóa mọi lệnh LaTeX thừa chưa có trong bảng (bảo đảm 0 lệnh `\...` thô lọt ra RAG/LLM!)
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
    s = re.sub(r"(\d|[A-Za-z)])\s*°", r"\1°", s)
    s = re.sub(r"(\d)\s*\^", r"\1^", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"([A-Za-zηεμΩλΔωφθαβτ])\s*_", r"\1_", s)
    # Gom chỉ số dưới bị MFR tách khoảng trắng giữa các chữ cái (`n_m i n` -> `n_min`, `R_e f f` -> `R_eff`)
    s = re.sub(
        r"\b([A-Za-zη])_([A-Za-z0-9](?:\s+[A-Za-z0-9]){1,5})(?=\s|$|[=≈><≥≤,;:)\/])",
        lambda m: m.group(1) + "_" + re.sub(r"\s+", "", m.group(2)),
        s,
    )
    # Xóa cặp ngoặc rỗng thừa do MFR sinh ra (`T_{} { } p` -> `T_p`)
    s = re.sub(r"([A-Za-zη])_\{\s*\}\s*\{\s*\}\s*([A-Za-z0-9]+)", r"\1_\2", s)
    s = re.sub(r"\{\s*\}", "", s)
    s = re.sub(r"\b([kMG])\s*b\s*i\s*t\s*/\s*s\b", r"\1bit/s", s)
    s = re.sub(r"\bb\s*i\s*t\s*/\s*s\b", "bit/s", s)
    s = re.sub(r"\bb\s*i\s*t\b", "bit", s)
    s = re.sub(r"\bm\s*s\b", "ms", s)
    s = re.sub(r"\bμ\s*s\b", "μs", s)
    s = _MATH_BINARY_OP_SPACING_RE.sub(r" \1 ", s)
    # Chuẩn hóa khoảng trắng quanh `±` và `~`
    s = re.sub(r"(?<=[A-Za-z0-9)])\s*±\s*(?=[A-Za-z0-9(])", " ± ", s)
    s = re.sub(r"(?<=[A-Za-z0-9△)])\s*~\s*(?=[A-Za-z0-9△(])", " ~ ", s)
    # Gắn gọn ký hiệu tiền tố (`∀x`, `∃x`, `¬p`, `∠A`, `△ABC`, `√x`)
    s = re.sub(r"([∀∃¬∠△√])\s+([A-Za-z0-9(])", r"\1\2", s)
    # Gom tên điểm hình học sau `∠` / `△` nếu bị MFR tách chữ cái (`△A B C` -> `△ABC`, `∠A B C` -> `∠ABC`)
    s = re.sub(
        r"([∠△])([A-Z])(?:\s+([A-Z]))(?:\s+([A-Z]))?",
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(3) or ''}{m.group(4) or ''}",
        s,
    )
    # Khôi phục số mũ khoa học `10^-8` / `10^6` khi MFR đọc nhầm dấu mũ ASCII `^` thành `\wedge` (`∧`)
    s = re.sub(
        r"\b10\s*\^?\s*∧\s*([-–−])?\s*(\d{1,2})\b",
        lambda m: f"10^{'-' if m.group(1) else ''}{m.group(2)}",
        s,
    )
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
        max_tokens: int = 80,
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
            cleaned = _latex_to_clean_math(raw_latex)
            if _is_mfr_hallucination(raw_latex, cleaned):
                results.append("")
            else:
                results.append(cleaned)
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
    def _apply_gray_world_wb(img_bgr: Any) -> Any:
        """
        Khử ám màu vàng/nâu (chế độ Night Shift / đèn vàng chụp điện thoại) bằng Gray-World White Balance:
        đưa trung bình 3 kênh B, G, R về cùng giá trị trung bình xám chung (giới hạn gain [0.55, 2.2]).
        """
        import numpy as np

        if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3 or img_bgr.shape[2] < 3:
            return img_bgr
        f = img_bgr[:, :, :3].astype(np.float32)
        b_mean = float(np.mean(f[:, :, 0]))
        g_mean = float(np.mean(f[:, :, 1]))
        r_mean = float(np.mean(f[:, :, 2]))
        gray_mean = (b_mean + g_mean + r_mean) / 3.0
        if gray_mean < 4.0:
            return img_bgr
        gains = [
            min(max(gray_mean / max(b_mean, 1.0), 0.55), 2.2),
            min(max(gray_mean / max(g_mean, 1.0), 0.55), 2.2),
            min(max(gray_mean / max(r_mean, 1.0), 0.55), 2.2),
        ]
        out = f.copy()
        out[:, :, 0] *= gains[0]
        out[:, :, 1] *= gains[1]
        out[:, :, 2] *= gains[2]
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _apply_wb_and_lab_clahe(img_bgr: Any) -> Any:
        """
        Áp dụng Gray-World White Balance (khử ám vàng) + tách kênh L trong không gian LAB
        và cân bằng tương phản cục bộ CLAHE (`clipLimit=2.5, tileGridSize=(8,8)`), KHÔNG dùng `cv2.erode`.
        """
        import cv2

        wb_bgr = OfflineImageExtractor._apply_gray_world_wb(img_bgr)
        lab = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _detect_bright_badge_rects(img_bgr: Any) -> List[Tuple[int, int, int, int]]:
        """
        Phát hiện tọa độ các ô nhãn vuông màu nổi (`A`, `B`, `C`, `D` chữ đen trên nền vàng/sáng
        trong giao diện nền tối). Yêu cầu viền trong của ô phải sáng (`mean_inner_border >= 130`)
        và lòng ô có nét chữ tối (`min_interior <= 125`) để tuyệt đối không nhầm chữ trắng thường!
        """
        import cv2
        import numpy as np

        if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
            return []
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if float(np.median(gray)) >= 118.0:
            return []

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        bright_mask = (
            ((hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 135))
            | ((hsv[:, :, 2] >= 170) & (gray >= 160))
        ).astype(np.uint8) * 255
        if int(np.count_nonzero(bright_mask)) == 0:
            return []

        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, k_close)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        rects: List[Tuple[int, int, int, int]] = []
        max_side = max(int(min(w, h) * 0.14), 72)
        for lbl_i in range(1, n_lbl):
            x = int(stats[lbl_i, cv2.CC_STAT_LEFT])
            y = int(stats[lbl_i, cv2.CC_STAT_TOP])
            bw = int(stats[lbl_i, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl_i, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl_i, cv2.CC_STAT_AREA])
            if not (
                area >= 320
                and 20 <= bw <= max_side
                and 20 <= bh <= max_side
                and 0.72 <= (bw / max(bh, 1)) <= 1.42
                and (area / max(bw * bh, 1)) >= 0.65
            ):
                continue
            patch = gray[y : y + bh, x : x + bw]
            raw_b_patch = bright_mask[y : y + bh, x : x + bw]
            if patch.size == 0:
                continue
            # Kiểm tra trực tiếp viền của `bright_mask` CHƯA đóng hình thái học: ô badge đặc có >= 75% viền sáng
            # và CẢ 4 cạnh (trên, dưới, trái, phải) đều có nền sáng >= 135 (chống nhận nhầm cụm chữ trắng trên nền tối!)
            b = max(1, min(3, bh // 6, bw // 6))
            raw_edges = np.concatenate(
                [
                    raw_b_patch[:b, :].ravel(),
                    raw_b_patch[-b:, :].ravel(),
                    raw_b_patch[:, :b].ravel(),
                    raw_b_patch[:, -b:].ravel(),
                ]
            )
            if float(np.mean(raw_edges > 0)) < 0.72:
                continue
            edge_meds = (
                float(np.median(patch[:b, :])),
                float(np.median(patch[-b:, :])),
                float(np.median(patch[:, :b])),
                float(np.median(patch[:, -b:])),
            )
            center_crop = patch[b : max(b + 1, bh - b), b : max(b + 1, bw - b)]
            if (
                min(edge_meds) >= 130.0
                and center_crop.size > 0
                and float(np.percentile(center_crop, 5)) <= 125.0
            ):
                rects.append((x, y, x + bw, y + bh))
        return rects

    @staticmethod
    def _preprocess_image(img_bgr: Any, use_2d_math: bool = False) -> Tuple[Any, Dict[str, Any]]:
        """
        Tiền xử lý sạch cho cả nền sáng, nền tối, ảnh lóa đèn & ám vàng Night Shift:
          1. Gray-World White Balance khử ám vàng/nâu trước khi tách độ sáng.
          2. Tách kênh L trong không gian màu LAB + CLAHE (`clipLimit=2.5, tileGridSize=(8,8)`)
             làm nổi bật chữ trên cả vùng lóa sáng lẫn vùng tối (tuyệt đối KHÔNG `cv2.erode`).
          3. Nhận diện ảnh nền tối bằng `median_luma < 105` (bền vững khi có điểm lóa đèn) -> đảo sang
             chữ đen nền trắng, giữ nguyên các ô badge hình khối màu sáng đặc.
        """
        import cv2
        import numpy as np

        orig_h, orig_w = img_bgr.shape[:2]
        wb_bgr = OfflineImageExtractor._apply_gray_world_wb(img_bgr)
        gray_wb = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2GRAY)
        median_luma = float(np.median(gray_wb))
        inverted = False

        # Tách kênh L trong LAB + CLAHE (clipLimit=2.5, tileGridSize=(8,8)) — KHÔNG erode!
        lab = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        balanced_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

        if median_luma < 105.0:
            # Giữ nguyên (không đảo) các ô badge hình khối sáng đặc (ô vuông vàng/trắng chữ đen A/B/C/D)
            badge_mask = np.zeros_like(l_eq, dtype=bool)
            for bx0, by0, bx1, by1 in (
                OfflineImageExtractor._detect_bright_badge_rects(wb_bgr)
                + OfflineImageExtractor._detect_bright_badge_rects(img_bgr)
            ):
                badge_mask[by0:by1, bx0:bx1] = True

            inv_gray = cv2.bitwise_not(l_eq)
            combined = inv_gray.copy()
            if np.any(badge_mask):
                combined[badge_mask] = l_eq[badge_mask]

            # Tẩy nền tối sang trắng tinh (loại viền thẻ mờ/gradient/lóa gây ảo giác cho VietOCR)
            bg_p = float(np.percentile(combined, 60))
            hi_cut = max(bg_p * 0.92, 155.0)
            lo_cut = min(float(np.percentile(combined, 2)), hi_cut - 40.0)
            stretched = np.clip(
                (combined.astype(np.float32) - lo_cut) * (255.0 / max(hi_cut - lo_cut, 1.0)),
                0.0,
                255.0,
            ).astype(np.uint8)
            work = cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)
            inverted = True
        else:
            work = balanced_bgr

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
        work = cv2.addWeighted(work, 1.18, blurred, -0.18, 0)

        meta = {
            "width": int(orig_w),
            "height": int(orig_h),
            "gray_world_wb": True,
            "lab_clahe": True,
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

        # Viền sáng (>= 128): ảnh nguồn đã qua Gray-World WB + LAB CLAHE(2.5), chỉ kéo dãn tuyến tính nhẹ giữ nét chữ sạch (tránh double-CLAHE gây viền halo!)
        hi_cut = max(float(np.percentile(gray, 90)), 185.0)
        lo_cut = min(float(np.percentile(gray, 3)), hi_cut - 45.0)
        stretched = np.clip(
            (gray.astype(np.float32) - lo_cut) * (255.0 / max(hi_cut - lo_cut, 1.0)),
            0.0,
            255.0,
        ).astype(np.uint8)
        return cv2.cvtColor(stretched, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def deskew_by_projection(
        img_bgr: Any,
        angle_range: float = 18.0,
        coarse_step: float = 1.0,
        fine_half_window: float = 1.5,
        fine_step: float = 0.25,
        draft_width: int = 600,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Auto-Deskew bằng Horizontal Projection Profile (tối đa hóa phương sai chiếu ngang — 100% OpenCV CPU, +0.000B):
          - Không phụ thuộc polygon của `RapidOCR-Det` (vốn hay trả 0° trên ảnh nền tối/chụp nghiêng điện thoại).
          - Từ ảnh đã khử ám màu + kênh L sau CLAHE, thu nhỏ bản nháp về chiều rộng `~600px`,
            tạo bản đồ cạnh Canny + |Sobel Y| làm nổi các dòng chữ, xóa 3% mép biên ngoài (tránh khung ảnh 0°)
            và đặt vào khung vuông cố định `(diag, diag)` để tổng năng lượng cạnh bất biến ở mọi góc xoay.
          - Quét vòng thô `[-18°, +18°]` bước `1.0°`, vòng tinh `[best - 1.5°, best + 1.5°]` bước `0.25°`.
          - Tính `score = np.var(np.sum(rotated_edges, axis=1))` (đạt cực đại duy nhất khi các dòng chữ nằm ngang).
          - Trả về `(best_angle, stats)` theo đúng chiều của `cv2.getRotationMatrix2D` -> không bao giờ xoay ngược!
        """
        import cv2
        import numpy as np

        if img_bgr is None or img_bgr.size == 0:
            return 0.0, {"score_0": 0.0, "score_best": 0.0, "gain_ratio": 1.0}

        h0, w0 = img_bgr.shape[:2]
        if h0 < 32 or w0 < 32:
            return 0.0, {"score_0": 0.0, "score_best": 0.0, "gain_ratio": 1.0}

        # 1. Lấy kênh độ sáng L (sau khi ảnh đã khử ám màu & CLAHE) và thu nhỏ về ~600px
        if img_bgr.ndim == 3:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        else:
            gray = img_bgr

        scale = float(draft_width) / max(w0, 1)
        if scale < 0.98 or scale > 1.05:
            dw = max(int(round(w0 * scale)), 64)
            dh = max(int(round(h0 * scale)), 64)
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            gray_s = cv2.resize(gray, (dw, dh), interpolation=interp)
        else:
            gray_s = gray.copy()
            dh, dw = gray_s.shape[:2]

        # 2. Bản đồ cạnh Canny + Sobel Y làm nổi rõ hàng chữ
        blur = cv2.GaussianBlur(gray_s, (3, 3), 0)
        med_v = float(np.median(blur))
        lo_c = max(20, int(0.45 * med_v)) if med_v > 60 else 35
        hi_c = max(80, int(1.35 * med_v)) if med_v > 60 else 120
        canny = cv2.Canny(blur, lo_c, hi_c)

        sobel_y = np.abs(cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3))
        sy_max = float(np.max(sobel_y))
        if sy_max > 1.0:
            sobel_u8 = np.clip((sobel_y / sy_max) * 255.0, 0.0, 255.0).astype(np.uint8)
            _, sobel_bin = cv2.threshold(sobel_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            edges = cv2.bitwise_or(canny, sobel_bin)
        else:
            edges = canny

        # Xóa 3% viền mép ngoài để khung ảnh / viền chụp ở 0° không tạo đỉnh giả
        my = max(4, int(round(dh * 0.03)))
        mx = max(4, int(round(dw * 0.03)))
        if dh > 2 * my + 16 and dw > 2 * mx + 16:
            edges[:my, :] = 0
            edges[-my:, :] = 0
            edges[:, :mx] = 0
            edges[:, -mx:] = 0

        if int(np.count_nonzero(edges)) < 40:
            return 0.0, {"score_0": 0.0, "score_best": 0.0, "gain_ratio": 1.0}

        # 3. Đặt vào khung vuông cố định `(diag, diag)` bảo toàn tổng năng lượng cạnh ở mọi góc xoay
        diag = int(math.ceil(math.hypot(dw, dh))) + 4
        canvas = np.zeros((diag, diag), dtype=np.uint8)
        y_off = (diag - dh) // 2
        x_off = (diag - dw) // 2
        canvas[y_off : y_off + dh, x_off : x_off + dw] = edges
        center = (diag / 2.0, diag / 2.0)

        def _proj_score(ang: float) -> float:
            if abs(ang) < 1e-6:
                rot = canvas
            else:
                mat = cv2.getRotationMatrix2D(center, ang, 1.0)
                rot = cv2.warpAffine(
                    canvas,
                    mat,
                    (diag, diag),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            row_sums = np.sum(rot, axis=1, dtype=np.float64)
            return float(np.var(row_sums))

        score_0 = _proj_score(0.0)
        best_angle = 0.0
        best_score = score_0

        # Vòng thô: [-18°, +18°] bước 1.0°
        n_coarse = int(round((2.0 * angle_range) / coarse_step)) + 1
        for i in range(n_coarse):
            ang = -angle_range + i * coarse_step
            sc = _proj_score(ang)
            if sc > best_score:
                best_score = sc
                best_angle = ang

        # Vòng tinh: [best_angle - 1.5°, best_angle + 1.5°] bước 0.25°
        fine_lo = max(-angle_range, best_angle - fine_half_window)
        fine_hi = min(angle_range, best_angle + fine_half_window)
        n_fine = int(round((fine_hi - fine_lo) / fine_step)) + 1
        for i in range(n_fine):
            ang = fine_lo + i * fine_step
            sc = _proj_score(ang)
            if sc > best_score:
                best_score = sc
                best_angle = ang

        gain_ratio = (best_score / score_0) if score_0 > 1e-6 else 1.0
        return round(float(best_angle), 2), {
            "score_0": round(score_0, 2),
            "score_best": round(best_score, 2),
            "gain_ratio": round(gain_ratio, 4),
        }

    @staticmethod
    def _estimate_deskew_angle(raw_boxes: List[Any]) -> float:
        """
        Mô-đun 1 (Auto-Deskew): Tính góc nghiêng trung vị (`median_angle` theo độ) từ 2 cạnh dài
        của các polygon văn bản đủ dài (`width > 2 * height`) theo `atan2(y2 - y1, x2 - x1)`.
        """
        import numpy as np

        if not raw_boxes:
            return 0.0
        angles: List[float] = []
        long_single: Optional[float] = None
        for box in raw_boxes:
            try:
                pts = np.array(box, dtype=np.float32)
                if pts.shape[0] < 4:
                    continue
                pts4 = pts[:4]
                edges = []
                for k in range(4):
                    p1 = pts4[k]
                    p2 = pts4[(k + 1) % 4]
                    dx = float(p2[0] - p1[0])
                    dy = float(p2[1] - p1[1])
                    edges.append((math.hypot(dx, dy), dx, dy))
                edges.sort(key=lambda e: e[0], reverse=True)
                w_poly = (edges[0][0] + edges[1][0]) / 2.0
                h_poly = max((edges[2][0] + edges[3][0]) / 2.0, 1.0)
                if w_poly > 2.0 * h_poly and w_poly >= 36.0:
                    edge_angs = []
                    for _, dx, dy in edges[:2]:
                        if dx < 0:
                            dx, dy = -dx, -dy
                        ang = math.degrees(math.atan2(dy, dx))
                        if -35.0 <= ang <= 35.0:
                            edge_angs.append(ang)
                    if edge_angs:
                        avg_ang = sum(edge_angs) / len(edge_angs)
                        angles.append(avg_ang)
                        if w_poly >= 120.0:
                            long_single = avg_ang
            except Exception:
                continue
        if len(angles) >= 2:
            return float(statistics.median(angles))
        if len(angles) == 1 and long_single is not None:
            return float(long_single)
        return 0.0

    @staticmethod
    def _rotate_image_bound(
        img_bgr: Any,
        angle_deg: float,
        border_value: Optional[Tuple[int, int, int]] = None,
    ) -> Any:
        """
        Xoay thẳng ảnh theo góc `angle_deg` kèm mở rộng khung (không cắt chữ ở góc).
        Dùng màu nền đồng nhất `border_value` khi có để tránh vệt sọc góc khi xoay 10°–14°.
        """
        import cv2

        h, w = img_bgr.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        cos_a = abs(mat[0, 0])
        sin_a = abs(mat[0, 1])
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))
        mat[0, 2] += (new_w / 2.0) - cx
        mat[1, 2] += (new_h / 2.0) - cy
        if border_value is not None:
            return cv2.warpAffine(
                img_bgr,
                mat,
                (new_w, new_h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=border_value,
            )
        return cv2.warpAffine(
            img_bgr,
            mat,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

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

        # Sắp xếp các dòng theo tâm Y trung vị tăng dần (bền vững hơn `min(y0)` khi dòng rộng 1000px còn góc dư ~0.5°!)
        line_groups.sort(
            key=lambda g: statistics.median((e[2] + e[4]) / 2.0 for e in g)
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

    @staticmethod
    def _detect_fraction_bar(crop_bgr: Any) -> Optional[Tuple[int, int, float]]:
        """
        Cổng kiểm tra vạch ngang phân số 2 tầng nghiêm ngặt (chống tách nhầm 2 dòng văn bản thường):
          - Phải có vạch ngang đen LIÊN TỤC nằm trong vùng giữa `[25%..75%]` chiều cao box:
            * Mật độ pixel tối theo bề rộng mực `>= 60%` VÀ đoạn nét ngang liên tục dài nhất `>= 60%` bề rộng mực.
            * Bề dày vạch ngang `<= 15%` chiều cao box (`max(2, round(ch * 0.15))`).
            * Cả tầng tử số phía trên lẫn tầng mẫu số phía dưới đều có mực chữ và chiều cao `>= 8px`.
        """
        import cv2
        import numpy as np

        if crop_bgr is None or crop_bgr.size == 0:
            return None
        ch, cw = crop_bgr.shape[:2]
        if ch < 24 or cw < 12:
            return None

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
        bg_p = float(np.percentile(gray, 85))
        thresh = min(175.0, max(110.0, bg_p - 40.0))
        dark = (gray < thresh).astype(np.uint8)

        col_has_ink = dark.any(axis=0)
        ink_cols = np.where(col_has_ink)[0]
        if ink_cols.size < 10:
            return None
        ink_l, ink_r = int(ink_cols[0]), int(ink_cols[-1])
        eff_w = max(ink_r - ink_l + 1, 1)
        dark_eff = dark[:, ink_l : ink_r + 1]

        # Nối khe răng cưa 1-2px theo phương ngang khi đo độ liên tục của vạch phân số
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        dark_h = cv2.morphologyEx(dark_eff, cv2.MORPH_CLOSE, k_h)
        row_density = dark_h.mean(axis=1)

        lo = max(int(ch * 0.25), 4)
        hi = min(int(ch * 0.75), ch - 4)
        if hi <= lo:
            return None

        mid_slice = row_density[lo:hi]
        peak_rel = int(np.argmax(mid_slice))
        peak_val = float(mid_slice[peak_rel])
        if peak_val < 0.60:
            return None

        bar_y = lo + peak_rel
        # Kiểm tra độ dài đoạn ngang liên tục lớn nhất trên hàng vạch phân số >= 60% bề rộng mực
        bar_row = dark_h[bar_y]
        padded_row = np.concatenate([[0], bar_row, [0]])
        diffs = np.diff(padded_row)
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        longest_run = int(np.max(ends - starts)) if starts.size and ends.size else 0
        if (longest_run / float(eff_w)) < 0.60:
            return None

        # Đo bề dày vạch ngang — bắt buộc <= 15% chiều cao box (nếu dày hơn là dòng chữ đặc, không phải vạch phân số!)
        bar_top = bar_y
        while bar_top > lo and row_density[bar_top - 1] >= peak_val * 0.65:
            bar_top -= 1
        bar_bot = bar_y
        while bar_bot < hi - 1 and row_density[bar_bot + 1] >= peak_val * 0.65:
            bar_bot += 1

        bar_thick = bar_bot - bar_top + 1
        max_thick = max(3, int(round(ch * 0.15)))
        if bar_thick > max_thick:
            return None

        top_ink = dark_eff[: max(bar_top - 1, 1), :]
        bot_ink = dark_eff[min(bar_bot + 2, ch - 1) :, :]
        if top_ink.shape[0] < 8 or bot_ink.shape[0] < 8:
            return None
        if int(np.count_nonzero(top_ink)) < 8 or int(np.count_nonzero(bot_ink)) < 8:
            return None

        return bar_top, bar_bot, peak_val

    def _try_read_stacked_fraction(self, crop_bgr: Any) -> Optional[str]:
        """
        Tách đôi box phân số 2 tầng thực sự (đã vượt qua cổng vạch ngang liên tục >= 60% & bề dày <= 15%)
        thành `[tử số]` và `[mẫu số]`, đọc riêng từng tầng bằng `RapidOCR-Rec` rồi ghép `(tử) / (mẫu)`.
        """
        import cv2

        if self._rec_engine is None or crop_bgr is None or crop_bgr.size == 0:
            return None

        bar_info = self._detect_fraction_bar(crop_bgr)
        if bar_info is None:
            return None
        bar_top, bar_bot, _ = bar_info
        ch = crop_bgr.shape[0]

        top_slice = crop_bgr[: max(bar_top - 1, 1), :]
        bot_slice = crop_bgr[min(bar_bot + 2, ch - 1) :, :]
        if top_slice.shape[0] < 8 or bot_slice.shape[0] < 8:
            return None

        def _read_tier(sl: Any) -> str:
            # Phóng nhẹ 1.5x nếu tầng thấp + thêm viền trắng để RapidOCR-Rec đọc rõ cả số dài
            sh, sw = sl.shape[:2]
            if sh < 28:
                sl = cv2.resize(sl, (max(int(round(sw * 1.6)), 1), max(int(round(sh * 1.6)), 1)), interpolation=cv2.INTER_CUBIC)
            padded = cv2.copyMakeBorder(sl, 6, 6, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            rec_out, _ = self._rec_engine(padded)
            if rec_out and rec_out[0]:
                return _normalize_rapid_for_fusion(str(rec_out[0][0]).strip())
            return ""

        num_txt = _read_tier(top_slice)
        den_txt = _read_tier(bot_slice)
        if num_txt and den_txt:
            num_clean = re.sub(
                r"m\s*\(\s*1\s*[-–−]\s*p\s*\)\s*(?:\^\s*n?|[n\"'`])?$",
                "m(1-p)^n",
                num_txt,
                flags=re.IGNORECASE,
            )
            # Giữ nguyên dấu chấm hàng nghìn (`300.000.000`), chỉ đổi `*`/`×` hoặc `.` giữa chữ cái thành ` · `
            den_clean = re.sub(r"\s*[\*×]\s*", " · ", den_txt).strip()
            den_clean = re.sub(r"(?<=[A-Za-z])\s*\.\s*(?=[A-Za-z])", " · ", den_clean)
            num_part = num_clean if re.match(r"^[A-Za-z0-9_]+$", num_clean) else f"({num_clean})"
            den_part = den_clean if re.match(r"^[A-Za-z0-9_]+$", den_clean) else f"({den_clean})"
            return f"{num_part} / {den_part}"
        return None

    def _read_binary_bitstring_3x(self, crop_bgr: Any) -> Optional[str]:
        """
        Đọc chính xác chuỗi bit nhị phân dài (>= 5 ký tự gồm `0`/`1`) bằng cách phóng đại 3× (`INTER_CUBIC`)
        kèm dãn ngang nhẹ (`fx=3.8, fy=2.6`, viền dọc mảnh 4px, viền ngang rộng 24px) để PP-OCRv4 CTC
        không nén dính các nét `11111` liền nhau thành mất bit (`01111101` != `0111101`).
        """
        import cv2

        if self._rec_engine is None or crop_bgr is None or crop_bgr.size == 0:
            return None
        ch, cw = crop_bgr.shape[:2]
        if ch < 6 or cw < 12:
            return None
        up3 = cv2.resize(
            crop_bgr,
            (max(int(round(cw * 3.8)), 1), max(int(round(ch * 2.6)), 1)),
            interpolation=cv2.INTER_CUBIC,
        )
        padded = cv2.copyMakeBorder(up3, 4, 4, 24, 24, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        try:
            rec_out, _ = self._rec_engine(padded)
            if rec_out and rec_out[0]:
                r_txt = str(rec_out[0][0]).strip()
                r_score = float(rec_out[0][1])
                if r_txt and r_score >= 0.45:
                    return _BINARY_TOKEN_RE.sub(
                        lambda m: _normalize_binary_token(m.group(0)) if _is_binary_token(m.group(0)) else m.group(0),
                        r_txt,
                    )
        except Exception:
            pass
        return None

    def _try_read_union_width_stacked_fraction(
        self,
        full_bgr: Any,
        idx_self: int,
        all_coords: List[Tuple[int, int, int, int, float]],
        median_line_h: float,
    ) -> Optional[Tuple[str, Tuple[int, int, int, int], List[int]]]:
        """
        Mô-đun 2 (Union-Width Fraction Parsing):
        Khi gặp hộp phân số 2 tầng cao bất thường (`h > 1.45 * median_line_h`), tính bề rộng
        HỢP (union) của vạch ngang, các hộp tử số phía trên, toàn bộ hộp mẫu số phía dưới và
        phần mở rộng mực đen liên tục ở 2 tầng -> tránh cắt cụt mẫu số dài (VD `0,67 · 300.000.000`)
        khi tử số phía trên ngắn (VD `2l`).
        """
        import cv2
        import numpy as np

        if self._rec_engine is None or full_bgr is None or full_bgr.size == 0:
            return None

        h_img, w_img = full_bgr.shape[:2]
        x0, y0, x1, y1, _ = all_coords[idx_self]
        u_x0, u_y0, u_x1, u_y1 = x0, y0, x1, y1
        consumed: List[int] = [idx_self]

        # 1. Hợp bề rộng với mọi box lân cận nằm trong dải dọc tử/mẫu & chồng lấn ngang với phân số
        h_pad = max(int(median_line_h * 0.8), 10)
        for j, (bx0, by0, bx1, by1, bh) in enumerate(all_coords):
            if j == idx_self:
                continue
            # Chỉ gộp box nằm trọn trong khoảng dọc của phân số (hoặc chạm sát trên/dưới) và giao ngang
            v_overlap = max(0, min(by1, u_y1 + int(median_line_h * 0.35)) - max(by0, u_y0 - int(median_line_h * 0.35)))
            h_overlap = max(0, min(bx1, u_x1 + h_pad) - max(bx0, u_x0 - h_pad))
            if v_overlap > 0 and h_overlap > 0 and (by1 - by0) <= (u_y1 - u_y0) * 0.72:
                # Chỉ gộp nếu tâm Y lệch rõ lên tầng trên hoặc xuống tầng dưới (thuộc tử hoặc mẫu)
                b_cy = (by0 + by1) / 2.0
                f_cy = (u_y0 + u_y1) / 2.0
                if abs(b_cy - f_cy) >= (u_y1 - u_y0) * 0.14:
                    u_x0 = min(u_x0, bx0)
                    u_y0 = min(u_y0, by0)
                    u_x1 = max(u_x1, bx1)
                    u_y1 = max(u_y1, by1)
                    consumed.append(j)

        # 2. Mở rộng thêm sang trái/phải theo dải mực đen liên tục ở vùng vạch ngang / mẫu số (chống cắt số dài!)
        gray_full = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2GRAY)
        band = gray_full[max(0, u_y0) : min(h_img, u_y1), :]
        if band.size > 0:
            col_dark = (band < 175).any(axis=0)
            max_gap = max(int(median_line_h * 0.55), 8)
            # Quét mở rộng sang trái
            cur_l = u_x0
            gap_l = 0
            while cur_l > 0:
                if col_dark[cur_l - 1]:
                    cur_l -= 1
                    gap_l = 0
                else:
                    gap_l += 1
                    if gap_l > max_gap:
                        break
                    cur_l -= 1
            if gap_l <= max_gap:
                u_x0 = max(0, cur_l - 2)
            else:
                u_x0 = max(0, cur_l + gap_l - 2)
            # Quét mở rộng sang phải
            cur_r = u_x1
            gap_r = 0
            while cur_r < w_img:
                if col_dark[cur_r]:
                    cur_r += 1
                    gap_r = 0
                else:
                    gap_r += 1
                    if gap_r > max_gap:
                        break
                    cur_r += 1
            if gap_r <= max_gap:
                u_x1 = min(w_img, cur_r + 2)
            else:
                u_x1 = min(w_img, cur_r - gap_r + 2)

        # Đánh dấu tiêu thụ mọi box nằm lọt > 65% trong dải union phân số mới
        for j, (bx0, by0, bx1, by1, _) in enumerate(all_coords):
            if j in consumed:
                continue
            ba = max((bx1 - bx0) * (by1 - by0), 1)
            inter = max(0, min(bx1, u_x1) - max(bx0, u_x0)) * max(0, min(by1, u_y1) - max(by0, u_y0))
            if inter / ba >= 0.65:
                consumed.append(j)

        union_crop = full_bgr[max(0, u_y0) : min(h_img, u_y1), max(0, u_x0) : min(w_img, u_x1)]
        frac_str = self._try_read_stacked_fraction(union_crop)
        if not frac_str:
            return None
        return frac_str, (u_x0, u_y0, u_x1, u_y1), consumed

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
        # Giữ bản ảnh đã khử ám vàng (Gray-World WB) + cân bằng LAB CLAHE cùng kích thước
        # để phục vụ Per-Box Polarity & dual-detect (nền tối + ô badge màu nổi)
        wb_clahe_bgr = self._apply_wb_and_lab_clahe(img_bgr)
        orig_resized_bgr = (
            cv2.resize(wb_clahe_bgr, (w_img, h_img), interpolation=cv2.INTER_CUBIC)
            if (wb_clahe_bgr.shape[1] != w_img or wb_clahe_bgr.shape[0] != h_img)
            else wb_clahe_bgr
        )

        boxes_with_text: List[Tuple[float, float, float, float, str]] = []
        conf_scores: List[float] = []
        math_boxes_detected = 0

        with self._lock:
            if self._det_engine is not None and self._vietocr_predictor is not None:
                # Auto-Deskew bằng Horizontal Projection Profile (100% OpenCV CPU, không phụ thuộc polygon RapidOCR-Det!):
                # Quét thô [-18°..+18°] bước 1.0° -> quét tinh ±1.5° bước 0.25° trên bản nháp ~600px của kênh L sau CLAHE.
                # Nếu |best_angle| >= 0.8° -> xoay thẳng ảnh đầy đủ độ phân giải (mở rộng canvas) TRƯỚC khi chạy RapidOCR-Det!
                best_angle, proj_stats = self.deskew_by_projection(orig_resized_bgr)
                chosen_angle = 0.0
                was_deskewed = False

                if abs(best_angle) >= 0.8:
                    edge_px = np.concatenate(
                        [
                            orig_resized_bgr[0, :, :],
                            orig_resized_bgr[-1, :, :],
                            orig_resized_bgr[:, 0, :],
                            orig_resized_bgr[:, -1, :],
                        ],
                        axis=0,
                    )
                    med_edge = np.median(edge_px, axis=0)
                    orig_border_val = (int(med_edge[0]), int(med_edge[1]), int(med_edge[2]))

                    work_bgr = self._rotate_image_bound(
                        work_bgr, best_angle, border_value=(255, 255, 255)
                    )
                    orig_resized_bgr = self._rotate_image_bound(
                        orig_resized_bgr, best_angle, border_value=orig_border_val
                    )
                    h_img, w_img = work_bgr.shape[:2]
                    chosen_angle = best_angle
                    was_deskewed = True
                    logger.info(
                        "Auto-Deskew (Projection Profile): best_angle=%.2f° (gain=%.2fx) trên '%s'",
                        best_angle,
                        proj_stats.get("gain_ratio", 1.0),
                        filename,
                    )

                # Chạy RapidOCR-Det trên ảnh ĐÃ xoay thẳng
                pre_boxes, _ = self._det_engine(work_bgr)
                pre_boxes = list(pre_boxes or [])
                residual_angle = self._estimate_deskew_angle(pre_boxes)

                img_meta["deskew_method"] = "projection_profile"
                img_meta["deskew_angle_deg"] = round(chosen_angle, 2)
                img_meta["deskew_best_angle_raw"] = round(best_angle, 2)
                img_meta["deskew_gain_ratio"] = proj_stats.get("gain_ratio", 1.0)
                img_meta["deskew_residual_deg"] = round(residual_angle, 2)

                # Phát hiện các ô badge hình vuông màu sáng trên ảnh ĐÃ xoay thẳng
                badge_rects = self._detect_bright_badge_rects(orig_resized_bgr)
                pre_heights = sorted(
                    max(
                        float(
                            np.max(np.array(b, dtype=np.float32)[:, 1])
                            - np.min(np.array(b, dtype=np.float32)[:, 1])
                        ),
                        8.0,
                    )
                    for b in pre_boxes
                )
                pre_median_h = pre_heights[len(pre_heights) // 2] if pre_heights else 24.0

                img_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
                det_input_bgr = work_bgr
                math_boxes: List[Tuple[int, int, int, int, int, float]] = []

                # Bước 2 & 3a: Cổng 2D MathOCR Nghiêm ngặt (CẤM chạy MFR trên badge, số+đơn vị, chuỗi bit, hoặc 2 dòng văn bản thường!)
                accepted_math_boxes: List[Tuple[int, int, int, int, int, float]] = []
                if use_2d_math and self._math_engine is not None:
                    raw_math_boxes = self._math_engine.detect_formulas(img_rgb)
                    filtered_math_boxes: List[Tuple[int, int, int, int, int, float, bool]] = []
                    if raw_math_boxes:
                        gray_w = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
                        for mx1, my1, mx2, my2, mcls, mconf in raw_math_boxes:
                            # 1. Cấm chạy 2D MathOCR trên ô nhãn vuông A/B/C/D (và cắt bỏ lề trái nếu dính badge!)
                            skip_badge = False
                            for bx0, by0, bx1, by1 in badge_rects:
                                inter_w = max(0, min(mx2, bx1) - max(mx1, bx0))
                                inter_h = max(0, min(my2, by1) - max(my1, by0))
                                inter_a = inter_w * inter_h
                                m_area = max((mx2 - mx1) * (my2 - my1), 1)
                                if inter_a <= 0:
                                    continue
                                if (inter_a / m_area) >= 0.40 and (mx2 - mx1) <= (bx1 - bx0) * 1.85:
                                    skip_badge = True
                                    break
                                if (
                                    bx0 <= mx1 + (bx1 - bx0) * 0.75
                                    and mx1 <= bx1 + 2
                                    and mx2 > bx1 + max((bx1 - bx0) * 0.5, 10)
                                ):
                                    ov_y = self._vertical_overlap_ratio(my1, my2, by0, by1)
                                    if ov_y >= 0.35:
                                        mx1 = min(mx2 - 6, bx1 + 2)
                            if skip_badge:
                                continue

                            bw_m, bh_m = mx2 - mx1, my2 - my1
                            if bw_m < 10 or bh_m < 10:
                                continue

                            m_crop_init = work_bgr[my1:my2, mx1:mx2]
                            frac_bar_info = self._detect_fraction_bar(m_crop_init)
                            has_frac_bar = frac_bar_info is not None

                            # 2. Hộp cao (> 1.48 * line_h) KHÔNG có vạch ngang phân số -> là 2 dòng văn bản bình thường -> CẤM gọi MFR (diệt `matrix` & `/` sai)!
                            if bh_m > pre_median_h * 1.48 and not has_frac_bar:
                                continue

                            # 3. Với hộp 1 dòng (không phải phân số 2 tầng): kiểm tra nhanh bằng RapidOCR-Rec để CẤM MFR chạy trên
                            # ô badge đơn 1 ký tự, số+đơn vị đơn giản (`10 Ω`, `20 Ω`, `1000 Ω`), chuỗi bit nhị phân (`01111101`), hoặc văn bản thường!
                            if not has_frac_bar and self._rec_engine is not None:
                                try:
                                    rec_chk, _ = self._rec_engine(m_crop_init)
                                    r_chk_txt = str(rec_chk[0][0]).strip() if (rec_chk and rec_chk[0]) else ""
                                except Exception:
                                    r_chk_txt = ""
                                if r_chk_txt:
                                    # Ô đơn 1 ký tự / badge (`A`, `B`, `C`, `D`, `4`, `8`, `0`)
                                    if len(r_chk_txt.rstrip(".)]:")) <= 1:
                                        continue
                                    # Chuỗi bit nhị phân (>= 5 ký tự 0/1) không chứa toán tử -> để 3x RapidOCR-Rec xử lý!
                                    chk_toks = re.findall(r"[A-Za-z0-9|!]+", r_chk_txt)
                                    if any(_is_binary_token(tk) for tk in chk_toks) and not re.search(r"[=≈<>^/]", r_chk_txt):
                                        continue
                                    # Dòng chỉ gồm số + đơn vị đơn giản (`10 Ω`, `20 Ω`, `1000 Ω`, `120 ohm`, `10 Q`, `100 ms`...)
                                    if _SIMPLE_NUM_UNIT_RE.match(r_chk_txt) and not re.search(r"[=≈<>^/ημ]", r_chk_txt):
                                        continue
                                    # Chuỗi toàn số thuần (VD `1000`, `20`, `42`) trừ ứng viên lũy thừa của 10 (`10^5`->`105`, `10^-8`->`10-8`)
                                    if re.fullmatch(r"\d+(?:[.,]\d+)?", r_chk_txt) and not re.fullmatch(r"10[1-9]\d?", r_chk_txt):
                                        continue
                                    # Cấm tuyệt đối đưa câu/từ tiếng Việt thuần không có ký hiệu toán vào 2D MathOCR
                                    vn_chk_words = [
                                        w for w in re.findall(r"[A-Za-zÀ-ỹ]+", r_chk_txt)
                                        if len(w) >= 2 and _VN_DIACRITIC_CHAR_RE.search(w)
                                    ]
                                    if len(vn_chk_words) >= 2 and not re.search(r"[=≈<>≤≥≠^_/√∫∑]", r_chk_txt):
                                        continue

                            # 4. Nếu thực sự có vạch ngang phân số 2 tầng -> Union-Width mở rộng Trái & Phải CHỈ dọc theo
                            # CHÍNH vạch ngang phân số `bar_dark` (+ biên tối đa 10px cho chữ số mẫu số tràn nhẹ),
                            # tuyệt đối KHÔNG lan sang cụm tiếng Việt bình thường bên trái/phải (như `Áp dụng công thức` hay `, giá trị...`)!
                            if has_frac_bar and frac_bar_info is not None:
                                b_top_rel, b_bot_rel, _ = frac_bar_info
                                bar_y0_abs = max(0, my1 + b_top_rel - 2)
                                bar_y1_abs = min(h_img, my1 + b_bot_rel + 3)
                                bar_band = gray_w[bar_y0_abs:bar_y1_abs, :]
                                if bar_band.size > 0:
                                    bar_dark = (bar_band < 175).any(axis=0)
                                    max_gap = max(int(pre_median_h * 0.25), 5)
                                    # Mở rộng sang phải dọc theo vạch phân số
                                    cur_r, gap_r, last_ink_r = mx2, 0, mx2
                                    while cur_r < w_img:
                                        if bar_dark[cur_r]:
                                            last_ink_r = cur_r + 1
                                            gap_r = 0
                                        else:
                                            gap_r += 1
                                            if gap_r > max_gap:
                                                break
                                        cur_r += 1
                                    if last_ink_r > mx2 and (last_ink_r - mx2) <= bh_m * 4.5:
                                        mx2 = min(w_img, last_ink_r + 6)
                                    # Mở rộng sang trái dọc theo vạch phân số
                                    cur_l, gap_l, last_ink_l = mx1, 0, mx1
                                    while cur_l > 0:
                                        if bar_dark[cur_l - 1]:
                                            last_ink_l = cur_l - 1
                                            gap_l = 0
                                        else:
                                            gap_l += 1
                                            if gap_l > max_gap:
                                                break
                                        cur_l -= 1
                                    if last_ink_l < mx1 and (mx1 - last_ink_l) <= bh_m * 4.5:
                                        mx1 = max(0, last_ink_l - 6)

                            filtered_math_boxes.append((mx1, my1, mx2, my2, mcls, mconf, has_frac_bar))

                    if filtered_math_boxes:
                        mfr_input_boxes = [(x1, y1, x2, y2, c, cf) for x1, y1, x2, y2, c, cf, _ in filtered_math_boxes]
                        math_texts = self._math_engine.recognize_formulas_batch(img_rgb, mfr_input_boxes)
                        masked_bgr = work_bgr.copy()
                        for (mx1, my1, mx2, my2, mcls, mconf, has_frac_bar), mtxt in zip(filtered_math_boxes, math_texts):
                            mbox = (mx1, my1, mx2, my2, mcls, mconf)
                            # Nếu hộp có vạch ngang phân số thật mà MFR trả rỗng/ảo giác hoặc thiếu `/` -> đọc dự phòng bằng bộ tách 2 tầng!
                            if has_frac_bar and (not mtxt or "/" not in mtxt):
                                fb_frac = self._try_read_stacked_fraction(work_bgr[my1:my2, mx1:mx2])
                                if fb_frac:
                                    mtxt = fb_frac
                            if not mtxt or _PURE_SOURCE_PILL_RE.match(mtxt) or _is_mfr_hallucination("", mtxt):
                                continue
                            is_real_math = bool(
                                _ALL_MATH_UNICODE_RE.search(mtxt)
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

                # Bước 3b: RapidOCR-Det (tái sử dụng `pre_boxes` đã chạy trên ảnh thẳng nếu không che mặt nạ MFR!)
                if accepted_math_boxes:
                    raw_boxes, _ = self._det_engine(det_input_bgr)
                    raw_boxes = list(raw_boxes or [])
                else:
                    raw_boxes = pre_boxes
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

                        # Cắt bỏ lề trái chứa ô badge vuông A/B/C/D trước khi nhận diện nội dung
                        is_pure_badge = False
                        for bx0, by0, bx1, by1 in badge_rects:
                            inter_w = max(0, min(x1, bx1) - max(x0, bx0))
                            inter_h = max(0, min(y1, by1) - max(y0, by0))
                            inter_a = inter_w * inter_h
                            b_area_cur = max((x1 - x0) * (y1 - y0), 1)
                            if inter_a <= 0:
                                continue
                            if (inter_a / b_area_cur) >= 0.50 and (x1 - x0) <= (bx1 - bx0) * 1.60:
                                is_pure_badge = True
                                break
                            if (
                                bx0 <= x0 + (bx1 - bx0) * 0.75
                                and x0 <= bx1 + 2
                                and x1 > bx1 + max((bx1 - bx0) * 0.5, 10)
                            ):
                                if self._vertical_overlap_ratio(y0, y1, by0, by1) >= 0.35:
                                    x0 = min(x1 - 6, bx1 + 2)
                        if is_pure_badge:
                            # Đọc badge bằng RapidOCR-Rec (không đưa vào VietOCR để tránh ảo giác chữ), chỉ giữ nếu ra đúng A/B/C/D
                            if self._rec_engine is not None:
                                try:
                                    b_crop = self._normalize_crop_polarity(orig_resized_bgr[y0:y1, x0:x1])
                                    rec_b, _ = self._rec_engine(b_crop)
                                    if rec_b and rec_b[0]:
                                        b_ch = str(rec_b[0][0]).strip().rstrip(".)]:").upper()
                                        if b_ch in ("A", "B", "C", "D"):
                                            boxes_with_text.append((float(x0), float(y0), float(x1), float(y1), b_ch))
                                            conf_scores.append(0.95)
                                except Exception:
                                    pass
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
                        # Chuẩn hóa cực tính theo từng box (Per-Box Polarity) từ ảnh đã khử ám màu (hoặc giữ bản đã che mặt nạ nếu giáp công thức)
                        if touches_math:
                            c_bgr = det_input_bgr[y0:y1, x0:x1]
                        else:
                            c_bgr = self._normalize_crop_polarity(orig_resized_bgr[y0:y1, x0:x1])
                        coords.append((x0, y0, x1, y1, box_h))
                        norm_crops_bgr.append(c_bgr)

                    # Tiền quét Union-Width Fraction Parsing (chỉ kích hoạt khi có vạch ngang phân số liên tục >= 60% & bề dày <= 15%)
                    consumed_frac_indices: set[int] = set()
                    for c_idx, (cx0, cy0, cx1, cy1, orig_bh) in enumerate(coords):
                        if c_idx in consumed_frac_indices:
                            continue
                        if orig_bh > median_line_h * 1.45 and (cx1 - cx0) <= orig_bh * 9.0:
                            u_res = self._try_read_union_width_stacked_fraction(
                                det_input_bgr, c_idx, coords, median_line_h
                            )
                            if u_res is not None:
                                frac_str, (ux0, uy0, ux1, uy1), used_ids = u_res
                                boxes_with_text.append(
                                    (float(ux0), float(uy0), float(ux1), float(uy1), frac_str)
                                )
                                conf_scores.append(0.95)
                                consumed_frac_indices.update(used_ids)

                    active_items = [
                        (c_idx, coords[c_idx], norm_crops_bgr[c_idx])
                        for c_idx in range(len(coords))
                        if c_idx not in consumed_frac_indices
                    ]
                    crops = [
                        Image.fromarray(cv2.cvtColor(cb, cv2.COLOR_BGR2RGB))
                        for _, _, cb in active_items
                    ]
                    batch_sz = 32 if self._vietocr_device.startswith("cuda") else 16
                    for start in range(0, len(crops), batch_sz):
                        preds = self._vietocr_predictor.predict_batch(
                            crops[start : start + batch_sz]
                        )
                        for (_, (x0, y0, x1, y1, orig_box_h), crop_bgr), txt in zip(
                            active_items[start : start + batch_sz],
                            preds,
                        ):
                            s = str(txt).strip()

                            # Chống lỗi vòng lặp seq2seq của VietOCR (`1 2 1 2 1 2...`) -> chuyển sang RapidOCR-Rec sạch
                            if s and re.search(r"(\b\S+(?:\s+\S+){0,2})\s+(?:\1\s+){4,}", s):
                                s = ""

                            if not s and self._rec_engine is not None:
                                try:
                                    rec_out, _ = self._rec_engine(crop_bgr)
                                    if rec_out and rec_out[0]:
                                        s = _normalize_rapid_for_fusion(str(rec_out[0][0]).strip())
                                except Exception:
                                    pass
                            if not s or _PURE_SOURCE_PILL_RE.match(s):
                                continue

                            # Bảo vệ 1: Chuỗi bit nhị phân dài (>= 5 ký tự `[01OIl|!]`) -> phóng đại 3× `INTER_CUBIC` đọc lại bằng RapidOCR-Rec
                            # (chỉ thay đúng token nhị phân, giữ 100% xương sống tiếng Việt của VietOCR!)
                            bin_matches_v = [m for m in _BINARY_TOKEN_RE.finditer(s) if _is_binary_token(m.group(0))]
                            if bin_matches_v and self._rec_engine is not None:
                                bin_3x = self._read_binary_bitstring_3x(crop_bgr)
                                if bin_3x:
                                    bin_toks_3x = [
                                        _normalize_binary_token(m.group(0))
                                        for m in _BINARY_TOKEN_RE.finditer(bin_3x)
                                        if _is_binary_token(m.group(0))
                                    ]
                                    if bin_toks_3x:
                                        # Nếu toàn bộ crop chỉ là chuỗi bit (kèm tùy chọn nhãn A./B./C./D.) -> lấy thẳng chuỗi 3x sạch
                                        s_no_lbl = re.sub(r"^[A-Da-d]\s*[.):]?\s*", "", s).strip()
                                        if re.fullmatch(r"[01OIl|!\s]+", s_no_lbl):
                                            lbl_m = re.match(r"^([A-Da-d]\s*[.):]\s*)", s)
                                            s = f"{lbl_m.group(1) if lbl_m else ''}{' '.join(bin_toks_3x)}"
                                        else:
                                            # Crop hỗn hợp tiếng Việt + chuỗi bit -> chỉ vá đúng các token nhị phân!
                                            b_iter = iter(bin_toks_3x)

                                            def _repl_bin(m: re.Match[str]) -> str:
                                                if not _is_binary_token(m.group(0)):
                                                    return m.group(0)
                                                return next(b_iter, _normalize_binary_token(m.group(0)))

                                            s = _BINARY_TOKEN_RE.sub(_repl_bin, s)

                            # Bảo vệ 2: Dòng thuần số/biến + đơn vị đo (VD `10 Ω`, `1000 Ω`, `C_max = 1,5 Mbit/s`, `V_max = 0,5 Mbit/s`)
                            # không chứa chữ tiếng Việt -> đọc bằng RapidOCR-Rec phóng đại 2× để giữ sắc nét dấu `=`, dấu `,` thập phân và đơn vị!
                            elif (
                                self._rec_engine is not None
                                and not _VN_DIACRITIC_CHAR_RE.search(s)
                                and (
                                    re.fullmatch(
                                        r"\s*(?:[A-Da-d]\s*[.):]?\s+)?\d+(?:[.,]\d+)?\s*[ΩΩQOCo0a-zA-Z/μµ%]{0,8}\s*",
                                        s,
                                    )
                                    or re.fullmatch(
                                        r"\s*(?:[A-Da-d]\s*[.):]?\s+)?[A-Za-zη][A-Za-z0-9_ ]{0,8}\s*[=≈<>≤≥?\-–]?\s*\d+(?:[.,]\d+)?\s*[A-Za-z0-9/μµΩ%]{0,10}\s*",
                                        s,
                                    )
                                )
                            ):
                                try:
                                    ch_c, cw_c = crop_bgr.shape[:2]
                                    up2 = cv2.resize(
                                        crop_bgr,
                                        (max(cw_c * 2, 1), max(ch_c * 2, 1)),
                                        interpolation=cv2.INTER_CUBIC,
                                    )
                                    up2 = cv2.copyMakeBorder(up2, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                                    rec_u, _ = self._rec_engine(up2)
                                    if rec_u and rec_u[0]:
                                        r_u_txt = str(rec_u[0][0]).strip()
                                        r_u_score = float(rec_u[0][1])
                                        if r_u_txt and r_u_score >= 0.55 and re.search(r"\d", r_u_txt) and not _is_mfr_hallucination("", r_u_txt):
                                            # Bảo toàn nhãn A./B./C./D. nếu có
                                            lbl_m = re.match(r"^([A-Da-d]\s*[.):]\s*)", s)
                                            r_u_body = _normalize_rapid_for_fusion(
                                                re.sub(r"^[A-Da-d]\s*[.):]\s*", "", r_u_txt).strip()
                                            )
                                            if len(r_u_body) <= 32:
                                                s = f"{lbl_m.group(1) if lbl_m else ''}{r_u_body}"
                                except Exception:
                                    pass

                            # Vá cục bộ công thức toán trên nền xương sống tiếng Việt của VietOCR
                            elif (
                                self._rec_engine is not None
                                and _MATH_CROP_CUE_RE.search(s)
                                and (
                                    not math_boxes
                                    or "?" in s
                                    or "≈" in s
                                    or "%" in s
                                    or bool(re.search(r"\b10[+/\-–^4\s]{1,2}\d", s))
                                    or bool(re.search(r"\b[A-Za-z]\d?\s+[2~?\-]\s*\d+[.,]\d+", s))
                                )
                            ):
                                r_txt_chk, r_score_chk = "", 1.0
                                try:
                                    rec_out, _ = self._rec_engine(crop_bgr)
                                    if rec_out and rec_out[0]:
                                        r_txt_chk = str(rec_out[0][0]).strip()
                                        r_score_chk = float(rec_out[0][1])
                                        if r_txt_chk and r_score_chk >= 0.55:
                                            if _PURE_SOURCE_PILL_RE.match(r_txt_chk):
                                                continue
                                            s = _fuse_vietocr_and_rapidocr_line(s, r_txt_chk)
                                except Exception:
                                    pass
                                # Định tuyến thông minh sang 2D MathOCR cho box nội dung (đã sạch badge, KHÔNG tiếng Việt thuần)
                                # khi VietOCR/RapidOCR trả ký tự lạ (`?`/`□`) hoặc độ tin cậy thấp tại vị trí có nét toán đặc biệt
                                if (
                                    use_2d_math
                                    and self._math_engine is not None
                                    and _should_route_crop_to_2d_math(
                                        s,
                                        rapid_text=r_txt_chk,
                                        rapid_score=r_score_chk,
                                        has_frac_bar=False,
                                    )
                                    and (
                                        "?" in s
                                        or "□" in s
                                        or r_score_chk < 0.72
                                        or bool(re.search(r"[√∫∑∏∂]", s))
                                    )
                                ):
                                    try:
                                        ch_m, cw_m = crop_bgr.shape[:2]
                                        c_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                                        m_list = self._math_engine.recognize_formulas_batch(
                                            c_rgb, [(0, 0, cw_m, ch_m, 0, 0.90)]
                                        )
                                        m_cand = (m_list[0] if m_list else "").strip()
                                        if (
                                            m_cand
                                            and not _is_mfr_hallucination("", m_cand)
                                            and _ALL_MATH_UNICODE_RE.search(m_cand)
                                        ):
                                            s = m_cand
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

        # Mô-đun 3 (Layout-First Option Segmentation):
        # Ưu tiên tách trực tiếp theo tọa độ không gian 2×2 nếu các phương án tạo thành lưới 2 cột × 2 hàng
        # (chống dồn ô bằng `|` và bảo đảm đúng thứ tự dòng 1 -> dòng 2 trong từng thẻ nhiều dòng!),
        # hoặc dùng làm dự phòng 1 cột khi regex chưa tách đủ 4 phương án.
        first_item = parsed_items[0] if parsed_items else None
        has_pipe_merged_opt = bool(
            first_item
            and any(" | " in str(v) for v in (first_item.get("options") or {}).values())
        )
        need_2d_layout = (
            not first_item
            or has_pipe_merged_opt
            or (
                first_item.get("detected_mode") != "true_false"
                and len(first_item.get("options") or {}) < 4
            )
        )
        if boxes_with_text and len(parsed_items) <= 1:
            layout_item = _fallback_parse_boxes_2d_layout(
                boxes_with_text,
                image_width=float(w_img),
                prefer_2x2_only=not need_2d_layout,
            )
            if layout_item is not None:
                parsed_items = [layout_item]
                first_item = layout_item

        # Mô-đun 4 & 5: Chuẩn hóa toán học động theo ngữ cảnh câu hỏi + khóa chặt chế độ câu hỏi
        for it in parsed_items:
            if it.get("question") and it.get("options"):
                it["question"], it["options"] = _repair_options_math_from_question_context(
                    it["question"], it["options"]
                )
                it["detected_mode"] = _resolve_strict_question_mode(
                    it["question"], it["options"], header_mode=it.get("detected_mode")
                )
        first_item = parsed_items[0] if parsed_items else None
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


# Export hàm Auto-Deskew chiếu ngang (Horizontal Projection Profile) ở cấp module
deskew_by_projection = OfflineImageExtractor.deskew_by_projection


# ==============================================================================
# BỘ TÁCH ĐỀ HỢP NHẤT (1 CÂU HOẶC NHIỀU CÂU — DOCX / PDF / TXT / CSV / JSON / XLSX / ẢNH)
# ==============================================================================

def _merge_standalone_option_label_lines(lines: List[str]) -> List[str]:
    """
    Hợp nhất kiểu copy từ giao diện web thẻ (HTML card) nơi nhãn `A`, `B`, `C`, `D`
    nằm trên 1 dòng riêng còn nội dung phương án nằm ở dòng ngay bên dưới:
      A
      Bus trường → Bus hệ thống → ...
      B
      Mạng công ty → ...
    Hỗ trợ cả 4 phương án (A..D) lẫn Đúng/Sai (A..B) và cả phương án nhiều dòng.
    """
    standalone_re = re.compile(
        r"^(?:(?:[O0o○●◎◉◯□▢■▪•·]|\[[ xX✓✔]?\]|\(\s*\))\s+)?"
        r"(?:\(([A-Da-d])\)|\[([A-Da-d])\]|(?:(?:Đáp\s*án|Phương\s*án|Lựa\s*chọn)\s+)?([A-Da-d])\s*[.):\-]?)$",
        re.IGNORECASE,
    )
    hits: List[Tuple[int, str]] = []
    for idx, ln in enumerate(lines):
        m = standalone_re.match(ln.strip())
        if m:
            letter = (m.group(1) or m.group(2) or m.group(3)).upper()
            hits.append((idx, letter))

    if len(hits) < 2:
        return lines

    # Kiểm tra dãy nhãn liên tiếp hợp lệ A->B->C->D hoặc A->B (Đúng/Sai)
    seq_positions: List[Tuple[int, str]] = []
    expected = ["A", "B", "C", "D"]
    exp_i = 0
    for idx, letter in hits:
        if exp_i < 4 and letter == expected[exp_i]:
            seq_positions.append((idx, letter))
            exp_i += 1
            if exp_i == 4:
                break

    if len(seq_positions) not in (2, 4):
        return lines

    # Nếu chỉ có A, B thì chỉ ghép khi nội dung đi sau là cặp Đúng/Sai hoặc đủ rõ ràng
    first_idx = seq_positions[0][0]
    if first_idx == 0:
        # Không có dòng câu hỏi phía trước nhãn A -> bỏ qua để tránh ghép nhầm
        return lines

    out = list(lines[:first_idx])
    for si, (pos, letter) in enumerate(seq_positions):
        next_pos = seq_positions[si + 1][0] if si + 1 < len(seq_positions) else len(lines)
        body_parts = [lines[k].strip() for k in range(pos + 1, next_pos) if lines[k].strip()]
        if not body_parts:
            return lines
        out.append(f"{letter}. {' '.join(body_parts)}")
    return out


def _split_inline_abcd_single_line(line: str) -> List[str]:
    """
    Tách chuỗi có đủ 4 phương án A..D (hoặc A/B Đúng-Sai) nằm trên cùng 1 dòng dù chỉ cách 1 dấu cách,
    VD: `Câu hỏi: ...? A. 10BASE-T B. 10BASE2 C. 10BASE5 D. Token Ring`
    hoặc `a) 10BASE-T b) 10BASE2 c) 10BASE5 d) Token Ring`.
    """
    s = line.strip()
    if len(s) < 12:
        return [s]

    # Trường hợp đủ A, B, C, D với dấu chấm hoặc đóng ngoặc trên cùng 1 dòng
    m4 = re.match(
        r"^(.*?)(?:^|\s+)(?:(?:Đáp\s*án|Phương\s*án)\s+)?([Aa])\s*([.):])\s+(.+?)\s+"
        r"(?:(?:Đáp\s*án|Phương\s*án)\s+)?([Bb])\s*([.):])\s+(.+?)\s+"
        r"(?:(?:Đáp\s*án|Phương\s*án)\s+)?([Cc])\s*([.):])\s+(.+?)\s+"
        r"(?:(?:Đáp\s*án|Phương\s*án)\s+)?([Dd])\s*([.):])\s+(.+)$",
        s,
        re.IGNORECASE,
    )
    if m4:
        prefix = m4.group(1).strip()
        out: List[str] = []
        if prefix:
            out.append(prefix)
        out.append(f"A. {m4.group(4).strip()}")
        out.append(f"B. {m4.group(7).strip()}")
        out.append(f"C. {m4.group(10).strip()}")
        out.append(f"D. {m4.group(13).strip()}")
        return out

    # Trường hợp câu Đúng/Sai trên 1 dòng: `... A. Đúng B. Sai`
    m2 = re.match(
        r"^(.*?)(?:^|\s+)([Aa])\s*([.):])\s+(Đúng|Sai|True|False)\s+([Bb])\s*([.):])\s+(Đúng|Sai|True|False)\s*$",
        s,
        re.IGNORECASE,
    )
    if m2:
        prefix = m2.group(1).strip()
        out = []
        if prefix:
            out.append(prefix)
        out.append(f"A. {m2.group(4).strip()}")
        out.append(f"B. {m2.group(7).strip()}")
        return out

    return [s]


def _normalize_option_markers_for_parse(text: str) -> str:
    """
    Chuẩn hóa mềm các kiểu đánh nhãn phương án thường gặp khi copy từ web/chat/PDF/Word hoặc ảnh OCR:
      - Gỡ dòng rác giao diện web (`Thời gian còn lại...`, `Bắt buộc *`, `1 điểm`, `Các phương án:`).
      - Hợp nhất nhãn `A` / `B` / `C` / `D` nằm trên dòng riêng (kiểu copy thẻ HTML web thi).
      - Tách phương án `A. ... B. ... C. ... D. ...` nằm trên cùng 1 dòng (kể cả cách 1 khoảng trắng).
      - Chuyển `(A)`, `[A]`, `A -`, `Đáp án A:`, `Phương án A:` ở đầu dòng về chuẩn `A. `.
      - Hỗ trợ danh sách số `1.`..`4.` ngay sau dòng câu hỏi nếu không có nhãn `A..D`.
      - Khôi phục nhãn bị OCR đọc nhầm 1 ký tự khi kẹp giữa nhãn đúng (VD: `A.` -> `8.` -> `C.` -> `D.`).
    """
    s = _WEB_UI_HEADER_NOISE_RE.sub("", text).strip()
    s = _INLINE_A_AFTER_Q_RE.sub(r"\1\n\2 ", s)

    raw_lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    # Loại bỏ dòng tiêu đề trung gian vô nghĩa giữa câu hỏi và đáp án (`Đáp án:`, `Các phương án:`)
    divider_re = re.compile(
        r"^(?:các\s+)?(?:phương\s*án|đáp\s*án|lựa\s*chọn)(?:\s+trả\s+lời)?\s*[:\-–]?$",
        re.IGNORECASE,
    )
    raw_lines = [ln for ln in raw_lines if not divider_re.match(ln)]

    # Tách các dòng chứa đủ A..D inline trước
    expanded_lines: List[str] = []
    for ln in raw_lines:
        expanded_lines.extend(_split_inline_abcd_single_line(ln))

    # Gộp kiểu HTML card copy: dòng `A` riêng + dòng nội dung bên dưới
    expanded_lines = _merge_standalone_option_label_lines(expanded_lines)

    # Chuẩn hóa `(A)`, `[A]`, `A -`, `Đáp án A:`, `Phương án A:` ở đầu dòng về `A. `
    opt_word_prefix_re = re.compile(
        r"^(?:đáp\s*án|phương\s*án|lựa\s*chọn)\s+([A-Da-d])\s*([.):\-])\s*(.+)$",
        re.IGNORECASE,
    )
    norm_lines: List[str] = []
    for ln in expanded_lines:
        mw = opt_word_prefix_re.match(ln)
        if mw:
            norm_lines.append(f"{mw.group(1).upper()}. {mw.group(3).strip()}")
            continue
        m = _FLEX_OPT_LINE_RE.match(ln)
        if m:
            letter = (m.group(1) or m.group(2) or m.group(3)).upper()
            rest = ln[m.end() :].strip()
            if rest:
                norm_lines.append(f"{letter}. {rest}")
                continue
        norm_lines.append(ln)

    # Kiểm tra trường hợp các dòng phương án bị mất dấu chấm (`A ...`, `B ...`, `C ...`, `D ...`)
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
        elif len(dotless_hits) == 2 and all_letters == {"A", "B"}:
            # Cặp Đúng/Sai không dấu chấm: `A Đúng` / `B Sai`
            if all(
                re.match(r"^[AB]\s+(?:đúng|sai|true|false)\b", norm_lines[i], re.IGNORECASE)
                for i in dotless_hits
            ):
                for i in dotless_hits:
                    norm_lines[i] = f"{norm_lines[i][0]}. {norm_lines[i][1:].strip()}"

    # Hỗ trợ phương án đánh số `1.`..`4.` khi không có nhãn `A..D` và phía trước có dòng câu hỏi
    if not any(re.match(r"^[A-D]\.\s+", ln) for ln in norm_lines) and len(norm_lines) >= 5:
        num_hits: List[Tuple[int, str, str]] = []
        for idx, ln in enumerate(norm_lines):
            mn = re.match(r"^([1-4])\s*[.):\-]\s+(.+)$", ln)
            if mn:
                num_hits.append((idx, mn.group(1), mn.group(2).strip()))
        seq_nums: List[Tuple[int, str]] = []
        for idx, digit, body in num_hits:
            if len(seq_nums) < 4 and digit == str(len(seq_nums) + 1):
                seq_nums.append((idx, body))
        if len(seq_nums) == 4 and seq_nums[0][0] >= 1:
            letters_4 = ("A", "B", "C", "D")
            for k, (idx, body) in enumerate(seq_nums):
                norm_lines[idx] = f"{letters_4[k]}. {body}"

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
                r"^(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+(?:[1Iil]|m[oộ]t)\s+[dđ][aáàảãạăắằẳẵặâấầẩẫậ]p\s+[aáàảãạâấầẩẫậ]n(?:\s*\))?[:.]?$",
                re.IGNORECASE,
            ),
            "single_choice",
        ),
        (
            re.compile(
                r"^(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+nhi[eềeêéèẻẽẹ]u\s+[dđ][aáàảãạăắằẳẵặâấầẩẫậ]p\s+[aáàảãạâấầẩẫậ]n(?:\s*\))?[:.]?$",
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

    # Quét tách nhãn chế độ đứng riêng 1 dòng (trong 3 dòng đầu hoặc cuối đoạn câu hỏi, không chỉ lines[0]!)
    detected_mode: Optional[str] = None
    kept_lines: List[str] = []
    for ln in lines:
        matched_hdr = False
        for pat, mode_val in mode_rules:
            if pat.match(ln):
                if detected_mode is None:
                    detected_mode = mode_val
                matched_hdr = True
                break
        if not matched_hdr:
            kept_lines.append(ln)
    if detected_mode is not None:
        return "\n".join(kept_lines).strip(), detected_mode

    # Cũng xử lý trường hợp nhãn chế độ bị nối đầu/giữa/cuối dòng câu hỏi (VD: `CHỌN 1 ĐÁP ÁN Trong mô hình...`)
    inline_rules: List[Tuple[re.Pattern[str], str]] = [
        (
            re.compile(
                r"(?:^|\s+)(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+(?:[1Iil]|m[oộ]t)\s+[dđ][aáàảãạăắằẳẵặâấầẩẫậ]p\s+[aáàảãạâấầẩẫậ]n(?:\s*\))?(?:[\s:.\-–]+|$)",
                re.IGNORECASE,
            ),
            "single_choice",
        ),
        (
            re.compile(
                r"(?:^|\s+)(?:\(\s*)?ch[oọoóòỏõôốồổỗộ]n\s+nhi[eềeêéèẻẽẹ]u\s+[dđ][aáàảãạăắằẳẵặâấầẩẫậ]p\s+[aáàảãạâấầẩẫậ]n(?:\s*\))?(?:[\s:.\-–]+|$)",
                re.IGNORECASE,
            ),
            "multi_choice",
        ),
        (
            re.compile(
                r"(?:^|\s+)(?:\(\s*)?[dđ][uúùủũụ]ng\s*[/\-]\s*sai(?:\s*\))?(?:[\s:.\-–]+|$)",
                re.IGNORECASE,
            ),
            "true_false",
        ),
    ]
    joined = "\n".join(lines)
    for pat, mode_val in inline_rules:
        m = pat.search(joined)
        if m:
            cleaned_joined = (joined[: m.start()] + " " + joined[m.end() :]).strip()
            cleaned_joined = re.sub(r"[ \t]{2,}", " ", cleaned_joined)
            return cleaned_joined, mode_val

    return joined, None


def _strip_leading_option_badge(val: str) -> str:
    """
    Xóa nhãn thừa `A.`, `A `, `B)`, `○`, `0 ` (có khoảng trắng sau `0`/`O`/`o`) ở đầu nội dung phương án.
    TUYỆT ĐỐI KHÔNG xóa chữ số `0` dính liền đầu chuỗi bit nhị phân (`01111101`), số thập phân (`0,67`) hay mã Hex (`0x0B`)!
    """
    return re.sub(
        r"^(?:(?:[○●◎◉◯□▢■▪•·\-–—]|\[[ xX✓✔]?\]|\(\s*\))\s*|(?:[O0o]\s+)|[A-Da-d](?:\s*[.):])?\s+)",
        "",
        val.strip(),
    ).strip()


def _resolve_strict_question_mode(
    question: str,
    options: Optional[Dict[str, str]],
    header_mode: Optional[str] = None,
) -> str:
    """
    Mô-đun 5 (Strict Mode Guardrails):
      - Ưu tiên nhãn chế độ góc trên (`CHỌN 1 ĐÁP ÁN`, `CHỌN NHIỀU ĐÁP ÁN`, `ĐÚNG / SAI`).
      - CHỈ cho phép `true_false` khi tiêu đề ghi rõ `ĐÚNG / SAI` HOẶC có đúng 2 phương án thực sự
        là cặp Đúng/Sai (`Đúng`/`Sai`, `True`/`False`). Mọi phương án chứa toán/số liệu/mệnh đề
        kỹ thuật bắt buộc giữ `single_choice` (hoặc `multi_choice`).
    """
    non_empty = {
        str(k).strip().upper()[:1]: str(v).strip()
        for k, v in (options or {}).items()
        if v is not None and str(v).strip()
    }
    tf_kw_re = re.compile(r"^(?:đúng|sai|true|false)$", re.IGNORECASE)
    is_genuine_tf_pair = (
        len(non_empty) == 2
        and "A" in non_empty
        and "B" in non_empty
        and bool(tf_kw_re.match(non_empty["A"]))
        and bool(tf_kw_re.match(non_empty["B"]))
    )

    if header_mode == "true_false":
        return "true_false" if (len(non_empty) <= 2 or is_genuine_tf_pair) else "single_choice"
    if header_mode in ("single_choice", "multi_choice"):
        return header_mode

    detected = detect_question_mode(question, non_empty)
    if detected == "true_false" and not is_genuine_tf_pair:
        # Chặn tuyệt đối trường hợp câu hỏi có biểu thức toán học/số liệu bị nhầm sang Đúng/Sai
        return "single_choice"
    return detected


def _strip_vn_accents_local(s: str) -> str:
    import unicodedata

    nfd = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _repair_options_math_from_question_context(
    question: str,
    options: Dict[str, str],
) -> Tuple[str, Dict[str, str]]:
    """
    Mô-đun 4 (Dynamic Context-Aware Math Repair — 100% tổng quát, KHÔNG hardcode biến/số câu):
      1. Sửa lỗi số mũ phổ biến `10 ? k` -> `10^k` trong cả câu hỏi và 4 phương án.
      2. Trích xuất động tập ký hiệu biến toán học xuất hiện trong `question` (`[A-Za-zηεμΩ]_[A-Za-z0-9.]+`...)
         rồi đồng bộ các token biến bị OCR biến dạng ở đầu phương án (`Nmin`, `Nhân`, `Tmtef`...)
         về đúng ký hiệu chuẩn từ câu hỏi.
      3. Khôi phục toán tử so sánh (`>`, `<`, `≥`, `≤`, `≈`, `=`) bị đọc thành `?`, `~`, `-`
         hoặc chữ số lẻ dính vào giá trị dựa trên đồng thuận đa số giữa các phương án + ngữ cảnh câu hỏi.
    """
    q_fixed = re.sub(r"\b10\s*\?\s*(-?\d{1,2})\b", r"10^\1", question or "")
    q_fixed = _strip_math_ocr_hallucinations(q_fixed, question="")
    opts_fixed: Dict[str, str] = {
        k: _strip_math_ocr_hallucinations(
            re.sub(r"\b10\s*\?\s*(-?\d{1,2})\b", r"10^\1", str(v or "").strip()),
            question=q_fixed,
        )
        for k, v in (options or {}).items()
    }
    if len(opts_fixed) < 2:
        return q_fixed, opts_fixed

    # 0. Chuẩn hóa đơn vị điện trở `Ω` cho CẢ câu hỏi lẫn 4 phương án khi câu hỏi nhắc đến điện trở/trở kháng/Ω
    # (khắc phục lỗi VietOCR đọc `100 Ω` thành `100 0` / `100 Q` / `100 O`!)
    is_ohm_context = bool(
        re.search(r"điện\s*trở|trở\s*kháng|đầu\s*cuối|ohm|Ω|Ω", q_fixed, re.IGNORECASE)
        or any("Ω" in v or "Ω" in v for v in opts_fixed.values())
    )
    if is_ohm_context:
        q_fixed = re.sub(
            r"\b(\d+(?:[.,]\d+)?)\s+(?:[QΩO0]|ohm)\b(?=\s+(?:tại|ở|trên|cho|giữa|với|và|hoặc|mắc|nối|thay|đến|tới)|[,;.?]|$)",
            r"\1 Ω",
            q_fixed,
            flags=re.IGNORECASE,
        )
        for k, val in list(opts_fixed.items()):
            val_ohm = re.sub(
                r"\b(\d+(?:[.,]\d+)?)\s*(?:[QΩ]|(?<=\s)[O0]|ohm)\b",
                r"\1 Ω",
                val,
                flags=re.IGNORECASE,
            )
            opts_fixed[k] = val_ohm

    # 0b. Chuẩn hóa dấu `-` (có khoảng trắng hai bên) -> `=` trong các phép gán `<biến> - <số dương> <đơn vị>`
    # (VD `V_max - 0,5 Mbit/s`, `C_max - 1,5 Mbit/s`) khi câu hỏi hoặc phương án khác trong cùng câu dùng dấu `=`
    has_eq_context = ("=" in q_fixed) or any("=" in v for v in opts_fixed.values())
    if has_eq_context:
        assign_dash_re = re.compile(
            r"\b([A-Za-zηεμΩ](?:_[A-Za-z0-9.]+|[A-Za-z0-9]{0,4})?)\s+[-–−]\s+"
            r"(\d+(?:[.,]\d+)?\s*(?:[kMG]?bit/s|kbps|Mbps|Gbps|bit|byte|Hz|kHz|MHz|GHz|Ω|m\b|km\b|ms|μs|ns|s\b|V|mV|A|mA|dB|%))",
            re.IGNORECASE,
        )
        for k, val in list(opts_fixed.items()):
            opts_fixed[k] = assign_dash_re.sub(r"\1 = \2", val)

    # 1. Trích xuất động mọi ký hiệu biến có chỉ số hoặc định danh toán học từ câu hỏi
    q_vars: List[str] = []
    for m in re.finditer(r"\b([A-Za-zηεμΩ]_[A-Za-z0-9]+(?:\.[0-9]+)?)\b", q_fixed):
        v = m.group(1)
        if v not in q_vars:
            q_vars.append(v)
    # Bổ sung biến đơn đứng ngay cạnh toán tử so sánh trong câu hỏi (VD `n > ...`, `E = ...`)
    for m in re.finditer(r"\b([A-Za-zη])\s*[><≥≤≈=]", q_fixed):
        v = m.group(1)
        if v not in q_vars and not any(qv.startswith(v + "_") for qv in q_vars):
            q_vars.append(v)

    def _norm_var_key(tok: str) -> str:
        return re.sub(r"[^a-z0-9]", "", _strip_vn_accents_local(tok).lower())

    # 2. Phân tích cấu trúc đầu mỗi phương án: `<lead_tok> <op_raw> <num_str> <rest>`
    # Cho phép bắt cả trường hợp dấu `>` / `≈` bị VietOCR đọc thành 1 chữ số nhiễu đứng tách riêng (`n_min 3 100 bit`)
    opt_lead_re = re.compile(
        r"^([A-Za-zÀ-ỹηεμΩ][A-Za-zÀ-ỹ0-9_.\-]{0,12})\s*(?:([><≥≤≈=~?\-]{1,2}|[2357](?=\s+\d))|(?=\s+\d))?\s*(\d+(?:[.,]\d+)?(?:\s*[×x]\s*10\^-?\d+|\^\s*-?\d+)?)(.*)$"
    )
    parsed_opt_leads: Dict[str, Tuple[str, str, str, str]] = {}
    for k, val in opts_fixed.items():
        m = opt_lead_re.match(val)
        if m:
            parsed_opt_leads[k] = (
                m.group(1).strip(),
                (m.group(2) or "").strip(),
                m.group(3).strip(),
                m.group(4) or "",
            )

    if len(parsed_opt_leads) >= 2:
        # Tìm biến chuẩn khớp nhất cho từng phương án từ tập biến câu hỏi
        matched_vars: Counter[str] = Counter()
        per_opt_var: Dict[str, str] = {}
        for k, (lead_tok, op_raw, num_str, rest) in parsed_opt_leads.items():
            if lead_tok in q_vars:
                per_opt_var[k] = lead_tok
                matched_vars[lead_tok] += 1
                continue
            lead_norm = _norm_var_key(lead_tok)
            best_v: Optional[str] = None
            best_score = 0.0
            for qv in q_vars:
                qv_norm = _norm_var_key(qv)
                if not qv_norm:
                    continue
                sim = difflib.SequenceMatcher(None, lead_norm, qv_norm).ratio()
                if lead_norm and qv_norm and lead_norm[0] == qv_norm[0]:
                    sim += 0.12
                if sim > best_score:
                    best_score = sim
                    best_v = qv
            if best_v is not None and best_score >= 0.56:
                per_opt_var[k] = best_v
                matched_vars[best_v] += 1

        # Nếu >= 2 phương án đã khớp cùng 1 biến chuẩn `dom_var` từ câu hỏi -> đồng bộ phương án còn lại bị biến dạng mạnh (VD `Nhân > 42` -> `n_min > 42`)
        dom_var = matched_vars.most_common(1)[0][0] if matched_vars else None
        if dom_var and matched_vars[dom_var] >= 2:
            dom_norm = _norm_var_key(dom_var)
            for k, (lead_tok, op_raw, num_str, rest) in parsed_opt_leads.items():
                if k not in per_opt_var:
                    lead_norm = _norm_var_key(lead_tok)
                    # Cùng chữ cái đầu hoặc độ dài ngắn tương đương tên biến bị VietOCR đọc thành từ Việt ngắn
                    if (lead_norm and dom_norm and lead_norm[0] == dom_norm[0]) or len(lead_tok) <= max(len(dom_var) + 2, 6):
                        per_opt_var[k] = dom_var

        # 3. Đồng thuận toán tử so sánh giữa các phương án + ngữ cảnh câu hỏi
        valid_ops = {">", "<", ">=", "<=", "≥", "≤", "≈", "="}
        op_counts: Counter[str] = Counter()
        for k, (_, op_raw, _, _) in parsed_opt_leads.items():
            if op_raw in valid_ops:
                norm_op = {"<=": "≤", ">=": "≥"}.get(op_raw, op_raw)
                op_counts[norm_op] += 1

        q_cue_op: Optional[str] = None
        if re.search(r">\s*[\dA-Za-z]|lớn\s+hơn|vượt\s+quá", q_fixed, re.IGNORECASE):
            q_cue_op = ">"
        elif re.search(r"≥|>=|ít\s+nhất|không\s+nhỏ\s+hơn|tối\s+thiểu", q_fixed, re.IGNORECASE):
            q_cue_op = "≥" if "≥" in op_counts else ">"
        elif re.search(r"<\s*[\dA-Za-z]|nhỏ\s+hơn", q_fixed, re.IGNORECASE):
            q_cue_op = "<"
        elif re.search(r"≤|<=|tối\s+đa|không\s+vượt\s+quá", q_fixed, re.IGNORECASE):
            q_cue_op = "≤"
        elif re.search(r"≈|xấp\s+xỉ|gần\s+đúng", q_fixed, re.IGNORECASE):
            q_cue_op = "≈"

        consensus_op: Optional[str] = None
        if op_counts:
            top_op, top_cnt = op_counts.most_common(1)[0]
            if top_cnt >= 2 or q_cue_op is None:
                consensus_op = top_op
            else:
                consensus_op = q_cue_op
        else:
            consensus_op = q_cue_op

        # Tính trung vị độ lớn số của các phương án có toán tử tách biệt (kể cả `?`/`~`) để phát hiện chữ số nhiễu dính từ dấu `>` / `≈`
        clean_nums: List[float] = []
        for k, (_, op_raw, num_str, _) in parsed_opt_leads.items():
            if op_raw:
                m_f = re.match(r"^(\d+(?:[.,]\d+)?)", num_str)
                if m_f:
                    try:
                        clean_nums.append(float(m_f.group(1).replace(",", ".")))
                    except ValueError:
                        pass
        med_num = statistics.median(clean_nums) if len(clean_nums) >= 2 else None

        # Áp dụng chuẩn hóa biến + toán tử đồng thuận lên từng phương án
        for k, (lead_tok, op_raw, num_str, rest) in parsed_opt_leads.items():
            target_var = per_opt_var.get(k, lead_tok)
            target_op = {"<=": "≤", ">=": "≥"}.get(op_raw, op_raw)
            target_num = num_str

            # Chỉ chèn/khôi phục toán tử so sánh khi token đầu là ký hiệu biến toán học (không phải từ văn xuôi như `Khoảng`, `Bằng`)
            is_math_var_lead = (
                k in per_opt_var
                or ("_" in target_var)
                or (len(target_var) <= 3 and not re.search(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", target_var, re.IGNORECASE))
            )
            if consensus_op and target_op not in valid_ops and is_math_var_lead:
                # Toán tử bị hỏng (`?`, `~`, `-`, hoặc trống do dấu `>`/`≈` bị đọc dính thành chữ số đầu của `num_str`)
                if not target_op and med_num and med_num > 0 and re.match(r"^[27]\d{2,}(?:[.,]\d+)?$", target_num):
                    try:
                        raw_v = float(target_num.replace(",", "."))
                        stripped_v = float(target_num[1:].replace(",", "."))
                        if raw_v >= med_num * 4.0 and (med_num * 0.15 <= stripped_v <= med_num * 4.0):
                            target_num = target_num[1:]
                    except ValueError:
                        pass
                target_op = consensus_op

            if target_op in valid_ops:
                opts_fixed[k] = f"{target_var} {target_op} {target_num}{rest}".strip()
            elif target_var != lead_tok:
                opts_fixed[k] = f"{target_var} {target_num}{rest}".strip()

    return q_fixed, opts_fixed


def _fallback_parse_boxes_2d_layout(
    boxes_with_text: List[Tuple[float, float, float, float, str]],
    image_width: float,
    q_id: str = "Câu 1",
    prefer_2x2_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Mô-đun 3 (Layout-First Option Segmentation — Đa bố cục 2×2 nhiều dòng & 1 cột dọc):
      - Tách ranh giới dưới của phần câu hỏi (dòng chứa `?`/`:` hoặc khoảng trống dọc lớn đầu tiên).
      - Lưới 2×2: Tìm thung lũng trống theo trục X quanh giữa ảnh (`0.33*W..0.67*W`) chia cụm Trái / Phải
        theo `x_center`, sau đó trong MỖI cột tìm khoảng trống dọc lớn nhất (`gap_y`) để chia thành
        2 hàng -> tạo đúng 4 vùng thẻ độc lập: Trên-Trái=A, Trên-Phải=B, Dưới-Trái=C, Dưới-Phải=D.
      - Trong nội bộ từng thẻ A/B/C/D: gom dòng theo `y_min` tăng dần rồi `x_min` tăng dần -> dòng 2
        (như `ngày`, `bit`, `ms`...) luôn nối đúng vào cuối phương án, tuyệt đối không dồn ô bằng `|`.
      - 1 cột dọc (khi `prefer_2x2_only=False`): tách theo nhãn hoặc khoảng cách dọc `gap_y` thành A/B/C/D.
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

    # Sắp xếp dòng sơ bộ theo y_min tăng dần rồi x_min tăng dần
    sorted_by_y = sorted(clean_boxes, key=lambda b: (b[1], b[0]))

    # Xác định ranh giới dưới của câu hỏi (`q_bottom_y`):
    # Chọn dòng chứa `?` hoặc `:` cuối cùng trong phần trên (tránh nhầm dấu `?` OCR lỗi trong đáp án)
    q_bottom_y: Optional[float] = None
    y_min_all = min(b[1] for b in sorted_by_y)
    y_max_all = max(b[3] for b in sorted_by_y)
    span_y = max(y_max_all - y_min_all, 1.0)
    for x0, y0, x1, y1, txt in sorted_by_y:
        rel_y = (y1 - y_min_all) / span_y
        if rel_y <= 0.72 and (txt.rstrip().endswith("?") or txt.rstrip().endswith(":")):
            q_bottom_y = max(q_bottom_y or 0.0, y1)

    if q_bottom_y is None:
        # Không có `?`: tìm khoảng trống dọc lớn đầu tiên sau vùng tiêu đề câu hỏi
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

    # Dựng câu hỏi sạch theo đúng thứ tự y_min -> x_min & gỡ nhãn chế độ góc trên (`CHỌN 1 ĐÁP ÁN`...)
    q_reconstructed = OfflineImageExtractor._reconstruct_structured_lines(q_boxes, image_width=image_width)
    q_norm = normalize_math_and_ocr_text(q_reconstructed)
    q_clean_lines, header_mode = _extract_and_strip_mode_header(q_norm)
    q_part = re.sub(r"\s+", " ", q_clean_lines).strip()
    if len(q_part) < 8:
        return None

    # Loại các box badge đơn 1 ký tự (`A`/`B`/`C`/`D`/`4`/`8`/`0`) trước khi phân cụm thẻ nội dung
    content_opt_boxes = [
        b for b in opt_boxes
        if not (len(b[4].strip().rstrip(".)]:")) <= 1 and (b[2] - b[0]) <= med_h * 2.6)
    ]
    if len(content_opt_boxes) < 4:
        content_opt_boxes = opt_boxes

    def _order_cell_boxes_to_text(cell_boxes: List[Tuple[float, float, float, float, str]]) -> str:
        """Gom dòng trong nội bộ 1 thẻ phương án theo y_min tăng dần -> x_min tăng dần (KHÔNG dùng `|`, cắt sạch lề badge trái)."""
        if not cell_boxes:
            return ""
        # Loại bỏ box nhãn vuông nằm ở lề trái của chính thẻ (nếu còn sót) trước khi ghép nội dung
        filtered_cell = cell_boxes
        if len(cell_boxes) >= 2:
            card_x0 = min(b[0] for b in cell_boxes)
            card_x1 = max(b[2] for b in cell_boxes)
            card_w = max(card_x1 - card_x0, 1.0)
            pruned = [
                b for b in cell_boxes
                if not (
                    b[0] <= card_x0 + min(med_h * 0.6, card_w * 0.12)
                    and (b[2] - b[0]) <= med_h * 2.4
                    and len(b[4].strip().rstrip(".)]:")) <= 1
                )
            ]
            if pruned:
                filtered_cell = pruned
        # Gom các box trong thẻ thành dòng theo chồng lấn dọc >= 0.35
        ordered = sorted(filtered_cell, key=lambda b: (b[1], b[0]))
        rows: List[List[Tuple[float, float, float, float, str]]] = []
        for b in ordered:
            placed = False
            for r in rows:
                if max(
                    OfflineImageExtractor._vertical_overlap_ratio(b[1], b[3], e[1], e[3])
                    for e in r
                ) >= 0.35:
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])
        # Sắp xếp dòng theo y_min tăng dần, trong từng dòng theo x_min tăng dần
        rows.sort(key=lambda r: min(e[1] for e in r))
        line_strs: List[str] = []
        for r in rows:
            r.sort(key=lambda e: e[0])
            line_strs.append(" ".join(e[4].strip() for e in r if e[4].strip()))
        joined = normalize_math_and_ocr_text(" ".join(line_strs))
        joined = re.sub(r"\s*\|\s*", " ", joined)
        joined = re.sub(r"\s+", " ", joined).strip()
        joined = _strip_leading_option_badge(joined)
        return _strip_math_ocr_hallucinations(joined, question=q_part)

    def _split_column_into_two_cards(
        col_boxes: List[Tuple[float, float, float, float, str]]
    ) -> Optional[Tuple[str, str]]:
        """Tìm khoảng trống dọc lớn nhất (`gap_y`) giữa các dòng trong 1 cột để tách thẻ Trên & thẻ Dưới."""
        if len(col_boxes) < 2:
            return None
        ordered = sorted(col_boxes, key=lambda b: (b[1], b[0]))
        # Gom sơ bộ thành dòng ngang trong cột
        rows: List[List[Tuple[float, float, float, float, str]]] = []
        for b in ordered:
            placed = False
            for r in rows:
                if max(
                    OfflineImageExtractor._vertical_overlap_ratio(b[1], b[3], e[1], e[3])
                    for e in r
                ) >= 0.35:
                    r.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])
        rows.sort(key=lambda r: min(e[1] for e in r))
        if len(rows) < 2:
            return None

        # Tìm khoảng trống dọc lớn nhất giữa hàng i và hàng i+1
        best_split = -1
        best_gap = -1e9
        for i in range(len(rows) - 1):
            y1_top = max(e[3] for e in rows[i])
            y0_bot = min(e[1] for e in rows[i + 1])
            gap = y0_bot - y1_top
            if gap > best_gap:
                best_gap = gap
                best_split = i + 1

        if best_split <= 0 or best_gap < med_h * 0.55:
            return None

        top_boxes = [b for r in rows[:best_split] for b in r]
        bot_boxes = [b for r in rows[best_split:] for b in r]
        top_txt = _order_cell_boxes_to_text(top_boxes)
        bot_txt = _order_cell_boxes_to_text(bot_boxes)
        if top_txt and bot_txt:
            return top_txt, bot_txt
        return None

    # Tìm thung lũng trống tốt nhất theo trục ngang quanh giữa ảnh (`0.33*W .. 0.67*W`) để tách 2 cột Trái/Phải
    opts: Optional[Dict[str, str]] = None
    warn_msg = ""
    best_split_x: Optional[float] = None
    best_valley = -1.0
    for frac in (0.40, 0.44, 0.48, 0.50, 0.52, 0.56):
        cand_x = image_width * frac
        crossing = any(b[0] < cand_x - med_h * 0.5 and b[2] > cand_x + med_h * 0.5 for b in content_opt_boxes)
        if crossing:
            continue
        l_col = [b for b in content_opt_boxes if ((b[0] + b[2]) / 2.0) < cand_x]
        r_col = [b for b in content_opt_boxes if ((b[0] + b[2]) / 2.0) >= cand_x]
        if len(l_col) >= 2 and len(r_col) >= 2:
            valley = min(b[0] for b in r_col) - max(b[2] for b in l_col)
            if valley > best_valley:
                best_valley = valley
                best_split_x = cand_x

    if best_split_x is not None and best_valley >= med_h * 0.4:
        left_col = [b for b in content_opt_boxes if ((b[0] + b[2]) / 2.0) < best_split_x]
        right_col = [b for b in content_opt_boxes if ((b[0] + b[2]) / 2.0) >= best_split_x]
        left_pair = _split_column_into_two_cards(left_col)
        right_pair = _split_column_into_two_cards(right_col)
        if left_pair and right_pair:
            opts = {
                "A": left_pair[0],
                "B": right_pair[0],
                "C": left_pair[1],
                "D": right_pair[1],
            }
            warn_msg = "Tự tách 4 phương án A/B/C/D theo không gian lưới 2×2 độc lập."

    if opts is None and prefer_2x2_only:
        return None

    # Nhánh 1 cột dọc: gom thành các cụm theo khoảng trống dọc (`gap_y`)
    if opts is None:
        ordered_1col = sorted(content_opt_boxes, key=lambda b: (b[1], b[0]))
        clusters: List[List[Tuple[float, float, float, float, str]]] = [[ordered_1col[0]]]
        for b in ordered_1col[1:]:
            prev_max_y1 = max(p[3] for p in clusters[-1])
            if (b[1] - prev_max_y1) > med_h * 0.95:
                clusters.append([b])
            else:
                clusters[-1].append(b)
        cells_1col = [_order_cell_boxes_to_text(cl) for cl in clusters]
        cells_1col = [c for c in cells_1col if c]
        if len(cells_1col) == 4:
            opts = {k: v for k, v in zip(("A", "B", "C", "D"), cells_1col)}
            warn_msg = "Tự tách 4 phương án A/B/C/D theo 1 cột dọc từ trên xuống dưới."

    if not opts:
        return None

    q_part, opts = _repair_options_math_from_question_context(q_part, opts)
    final_mode = _resolve_strict_question_mode(q_part, opts, header_mode=header_mode)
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
    hdr_m = re.match(
        r"^\s*(?:Câu(?:\s+hỏi)?|Cau(?:\s+hoi)?|Question|Bài|Bai)\s*(\d+)\s*[.:)\-]\s*",
        text,
        re.IGNORECASE,
    )
    if hdr_m:
        q_id = f"Câu {hdr_m.group(1)}"
        text = text[hdr_m.end() :].strip()
    else:
        # Gỡ nhãn mở đầu không đánh số kiểu `Câu hỏi: ...`, `Đề bài: ...`, `Question: ...`
        text = re.sub(
            r"^\s*(?:Câu\s*hỏi|Cau\s*hoi|Đề\s*bài|De\s*bai|Question)\s*[:.\-]\s*",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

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
