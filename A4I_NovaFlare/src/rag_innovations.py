"""
Module src/rag_innovations.py
-----------------------------
Bộ kỹ thuật RAG sáng tạo 0-tham-số (Giai đoạn B — A4I_NovaFlare):
  1. Contextual Retrieval (Zero-LLM-Cost): Trích xuất thực thể kỹ thuật & bảng/hình để làm giàu
     ngữ cảnh tìm kiếm cho từng chunk, đồng thời lọc bỏ trang nhiễu (Mục lục / Danh mục hình vẽ).
  2. Query Decomposition: Tự động tách truy vấn phụ cho câu hỏi so sánh nhiều giao thức/chuẩn
     hoặc câu hỏi loại trừ giữa 4 phương án A/B/C/D.
  3. Neighbor Chunk Expansion (±1): Tự động mở rộng ngữ cảnh liền kề cùng mục (prev/next chunk)
     để không bao giờ mất tiêu đề bảng, công thức hay câu giải thích bị cắt đôi giữa 2 đoạn.
  4. Question-Type Router: Phân loại câu hỏi (Tính toán/Công thức, Phủ định/Loại trừ, So sánh
     giao thức, Chẩn đoán sự cố, Tra cứu thông số) và chèn chỉ dẫn suy luận chuyên biệt vào
     User Prompt (giữ nguyên System Prompt để bảo toàn 100% Prefix Caching trên vLLM A30/L40S).
"""

from __future__ import annotations

import ast
import datetime
import json
import math
import operator
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src import resolve_path, strip_accents, tokenize_technical_text

# Các mục chỉ mục đầu sách không chứa tri thức giải thích (gây nhiễu BM25 & FAISS)
NOISE_SECTION_LEAVES = {
    "muc luc",
    "danh muc hinh ve",
}

# Từ điển thực thể kỹ thuật cốt lõi (Chuẩn hóa tên hiển thị -> regex nhận diện)
TECHNICAL_ENTITY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("PROFIBUS-DP", re.compile(r"\bprofibus[\s\-]*dp\b", re.IGNORECASE)),
    ("PROFIBUS-PA", re.compile(r"\bprofibus[\s\-]*pa\b", re.IGNORECASE)),
    ("PROFIBUS-FMS", re.compile(r"\bprofibus[\s\-]*fms\b", re.IGNORECASE)),
    ("PROFIBUS", re.compile(r"\bprofibus\b", re.IGNORECASE)),
    ("CAN", re.compile(r"\bcan(?:\s*2\.0[ab]?|\s*open|\s*bus)?\b", re.IGNORECASE)),
    ("DeviceNet", re.compile(r"\bdevicenet\b", re.IGNORECASE)),
    ("Modbus", re.compile(r"\bmodbus(?:\s*(?:rtu|ascii|tcp))?\b", re.IGNORECASE)),
    ("INTERBUS", re.compile(r"\binterbus(?:\-s)?\b", re.IGNORECASE)),
    ("AS-i", re.compile(r"\bas[\-\s]?i\b|actuator[\-\s]sensor\s+interface", re.IGNORECASE)),
    ("Foundation Fieldbus", re.compile(r"\bfoundation\s+fieldbus\b|\bff[\-\s]?(?:h1|hse)\b|\bhse\b", re.IGNORECASE)),
    ("Industrial Ethernet", re.compile(r"\bindustrial\s+ethernet\b|\bfast\s+ethernet\b|\b100base[\-\w]+\b|\b10base[\-\w]+\b", re.IGNORECASE)),
    ("Ethernet", re.compile(r"\bethernet\b|\bieee\s*802\.3\b", re.IGNORECASE)),
    ("RS-232", re.compile(r"\brs[\-\s]?232[a-z]?\b|\beia/tia[\-\s]?232", re.IGNORECASE)),
    ("RS-422", re.compile(r"\brs[\-\s]?422\b", re.IGNORECASE)),
    ("RS-485", re.compile(r"\brs[\-\s]?485(?:is)?\b", re.IGNORECASE)),
    ("MBP (IEC 1158-2)", re.compile(r"\bmbp\b|\biec\s*6?1158[\-\s]?2\b|\bfisco\b|\bfde\b", re.IGNORECASE)),
    ("Cáp quang", re.compile(r"cáp\s+quang|sợi\s+thủy\s+tinh|sợi\s+(?:đa|đơn)\s+chế\s+độ|\bmmf\b|\bsmf\b", re.IGNORECASE)),
    ("Master/Slave", re.compile(r"master\s*/\s*slave|chủ\s*/\s*tớ", re.IGNORECASE)),
    ("Token Passing", re.compile(r"token\s+passing|chuyển\s+thẻ\s+bài", re.IGNORECASE)),
    ("TDMA", re.compile(r"\btdma\b|khung\s+tổng|summation\s+frame", re.IGNORECASE)),
    ("CSMA/CD", re.compile(r"\bcsma\s*/\s*cd\b", re.IGNORECASE)),
    ("CSMA/CA", re.compile(r"\bcsma\s*/\s*ca\b", re.IGNORECASE)),
    ("CRC", re.compile(r"\bcrc(?:[\-\s]?\d+)?\b|đa\s+thức\s+sinh", re.IGNORECASE)),
    ("Parity / LRC", re.compile(r"\bparity\b|bit\s+chẵn\s+lẻ|\blrc\b|hamming", re.IGNORECASE)),
    ("Bit Stuffing", re.compile(r"bit\s+stuffing|nhồi\s+bit", re.IGNORECASE)),
    ("Mã hóa bit", re.compile(r"\bmanchester\b|\bnrz\b|\brz\b|\bapm\b|\bafp\b|\bfsk\b|\b4b5b\b", re.IGNORECASE)),
    ("Repeater / Hub", re.compile(r"\brepeater\b|bộ\s+lặp|\bhub\b|bộ\s+chia", re.IGNORECASE)),
    ("Bridge / Switch", re.compile(r"\bbridge\b|cầu\s+nối|\bswitch\b|bộ\s+chuyển\s+mạch", re.IGNORECASE)),
    ("Router", re.compile(r"\brouter\b|bộ\s+định\s+tuyến|\bvlan\b", re.IGNORECASE)),
    ("Gateway", re.compile(r"\bgateway\b|cổng\s+chuyển\s+đổi", re.IGNORECASE)),
    ("OSI / TCP-IP", re.compile(r"\bosi\b|\btcp\s*/\s*ip\b|\budp\b", re.IGNORECASE)),
    ("ControlNet / WorldFIP", re.compile(r"\bcontrolnet\b|\bworldfip\b|\bfip\b", re.IGNORECASE)),
    ("TCP/IP App (FTP/SMTP/SNMP/DNS)", re.compile(r"\b(?:ftp|telnet|smtp|snmp|dns|http)\b", re.IGNORECASE)),
    ("TCP/IP Net (ARP/RARP/ICMP)", re.compile(r"\b(?:arp|rarp|icmp|igmp)\b", re.IGNORECASE)),
    ("WAN/LAN (ATM/FDDI/IPX)", re.compile(r"\batm\b|\bfddi\b|\bipx(?:/spx)?\b", re.IGNORECASE)),
    ("MMS", re.compile(r"\bmms\b|\bvmd\b|iso\s*9506", re.IGNORECASE)),
    ("OPC", re.compile(r"\bopc(?:\s*(?:da|hda|a&e|ua))?\b", re.IGNORECASE)),
    ("IEC 61131-5 (CFB)", re.compile(r"iec\s*6?1131[\-\s]?5|\bcfb\b|\busend\b|\burcv\b", re.IGNORECASE)),
    ("PLC / SCADA", re.compile(r"\bplc\b|\bscada\b|\bhmi\b|\bcim\b", re.IGNORECASE)),
]

# Nhóm thực thể chính để kích hoạt Query Decomposition khi xuất hiện >= 2 thực thể khác nhau
DECOMPOSABLE_ENTITIES = {
    "PROFIBUS-DP",
    "PROFIBUS-PA",
    "PROFIBUS-FMS",
    "PROFIBUS",
    "CAN",
    "DeviceNet",
    "Modbus",
    "INTERBUS",
    "AS-i",
    "Foundation Fieldbus",
    "Industrial Ethernet",
    "Ethernet",
    "RS-232",
    "RS-422",
    "RS-485",
    "MBP (IEC 1158-2)",
    "Cáp quang",
    "Repeater / Hub",
    "Bridge / Switch",
    "Router",
    "Gateway",
    "MMS",
    "OPC",
    "IEC 61131-5 (CFB)",
}

_TABLE_FIG_RE = re.compile(r"\b(?:Bảng|Hình)\s+\d+\.\d+\b", re.IGNORECASE)


def is_noise_section(section_path: str) -> bool:
    """Kiểm tra mục có phải Mục lục / Danh mục hình vẽ (nhiễu chỉ mục đầu sách) hay không."""
    parts = [strip_accents(p.strip()) for p in section_path.split(">") if p.strip()]
    return any(p in NOISE_SECTION_LEAVES for p in parts)


def extract_technical_entities(text: str, max_entities: int = 8) -> List[str]:
    """Trích xuất danh sách thực thể kỹ thuật chuẩn hóa (giao thức, chuẩn, thiết bị, bảng/hình)."""
    if not text:
        return []
    found: List[str] = []
    for name, pat in TECHNICAL_ENTITY_PATTERNS:
        if pat.search(text):
            # Tránh lặp 'PROFIBUS' khi đã có 'PROFIBUS-DP/PA/FMS'
            if name == "PROFIBUS" and any(x.startswith("PROFIBUS-") for x in found):
                continue
            if name == "Ethernet" and "Industrial Ethernet" in found:
                continue
            found.append(name)
            if len(found) >= max_entities:
                break
    return found


def build_contextual_search_text(
    text: str,
    section: str,
    source: str,
    page: Optional[int],
    entities: Optional[List[str]] = None,
) -> str:
    """
    Contextual Retrieval (0-LLM-cost): Tạo văn bản giàu ngữ cảnh dùng riêng cho Embedding & BM25,
    giữ nguyên `text` gốc gọn gàng khi nạp vào cửa sổ ngữ cảnh LLM.
    """
    ents = entities if entities is not None else extract_technical_entities(f"{section}\n{text}")
    refs = sorted(set(_TABLE_FIG_RE.findall(text)))[:4]
    meta_parts: List[str] = []
    if section:
        meta_parts.append(f"Chủ đề: {section}")
    if ents:
        meta_parts.append(f"Thực thể kỹ thuật: {', '.join(ents)}")
    if refs:
        meta_parts.append(f"Tham chiếu: {', '.join(refs)}")
    if not meta_parts:
        return text
    prefix = "[" + " | ".join(meta_parts) + "]\n"
    return prefix + text


# ==============================================================================
# 2A. QUESTION MODE DETECTOR (SINGLE_CHOICE / MULTI_CHOICE / TRUE_FALSE)
# ==============================================================================

_EXPLICIT_TF_RE = re.compile(
    r"\(\s*(?:đúng\s*/\s*sai|đúng\s*-\s*sai|true\s*/\s*false|đ/s)\s*\)"
    r"|\b(?:đúng\s+hay\s+sai|phát\s+biểu\s+sau\s+(?:đây\s+)?đúng\s+hay\s+sai|nhận\s+định\s+sau\s+(?:đây\s+)?đúng\s+hay\s+sai)\b",
    re.IGNORECASE,
)

_EXPLICIT_SINGLE_RE = re.compile(
    r"\(\s*(?:chọn\s*1\s*đáp\s*án|chọn\s*một\s*đáp\s*án|1\s*đáp\s*án|single\s*choice)\s*\)",
    re.IGNORECASE,
)

_EXPLICIT_MULTI_RE = re.compile(
    r"\(\s*(?:chọn\s*nhiều\s*đáp\s*án|chọn\s*nhiều|nhiều\s*đáp\s*án|multi[\-\s]*select|multiple\s*choice)\s*\)"
    r"|\b(?:chọn\s+tất\s+cả|chọn\s+các\s+đáp\s+án\s+đúng|chọn\s+những\s+đáp\s+án\s+đúng)\b",
    re.IGNORECASE,
)

# Nhận diện câu hỏi số nhiều tiếng Việt tự nhiên (chỉ khớp "những ... nào" hoặc "các <danh từ> nào sau/dưới đây")
_NATURAL_MULTI_RE = re.compile(
    r"\bnhững\s+[^?.:;]{2,50}\s+nào\b"
    r"|\bcác\s+[^?.:;]{2,45}\s+nào\s+(?:sau\s+đây|dưới\s+đây|thuộc|là|được|có)\b",
    re.IGNORECASE,
)

_TF_VALUE_RE = re.compile(r"^(?:đúng|sai|true|false)$", re.IGNORECASE)


# Nhận diện ràng buộc số lượng đáp án tường minh (exact_k) trong câu Chọn nhiều đáp án
_EXACT_K_WORD_MAP: Dict[str, int] = {
    "2": 2, "hai": 2, "two": 2,
    "3": 3, "ba": 3, "three": 3,
    "4": 4, "bốn": 4, "bon": 4, "four": 4,
}
_EXACT_K_RE = re.compile(
    r"(?:(?:lựa\s+)?chọn(?:\s+đúng|\s+chính\s+xác|\s+ra|\s+tất\s+cả)?\s+|có\s+(?:đúng\s+)?|select(?:\s+exactly)?\s+|choose(?:\s+exactly)?\s+)"
    r"([234]|hai|ba|bốn|bon|two|three|four)\s+"
    r"(?:đáp\s+án|phương\s+án|ý(?:\s+đúng)?|phát\s+biểu|lựa\s+chọn|nhận\s+định|câu(?:\s+đúng)?|answers?|options?|choices?)\b",
    re.IGNORECASE,
)


def extract_exact_k(question: str) -> Optional[int]:
    """
    Trích động ràng buộc số lượng đáp án cần chọn `exact_k` (VD: 'Chọn 2 đáp án' -> 2, 'Chọn 3 ý đúng' -> 3).
    Trả về `None` nếu đề không chỉ rõ số lượng cố định.
    """
    if not question:
        return None
    m = _EXACT_K_RE.search(question)
    if not m:
        return None
    return _EXACT_K_WORD_MAP.get(m.group(1).strip().lower())


def detect_question_mode(
    question: str,
    options: Optional[Dict[str, str]] = None,
) -> str:
    """
    Nhận diện chuẩn xác 1 trong 3 dạng câu hỏi của AI4Industry Challenge 2026:
      - 'true_false'   : Câu Đúng/Sai (chỉ khi tiêu đề ghi Đúng/Sai HOẶC có đúng 2 phương án Đúng/Sai thực sự)
      - 'multi_choice' : Câu Chọn nhiều đáp án (tag tường minh, có `exact_k >= 2`, hoặc cấu trúc 'những/các ... nào')
      - 'single_choice': Câu Chọn 1 đáp án truyền thống (mặc định)
    """
    q_str = (question or "").strip()

    # 1. Khóa chặt nhận diện Đúng / Sai: CHỈ true_false khi tiêu đề ghi rõ Đúng/Sai
    # HOẶC có đúng 2 phương án thực sự là cặp từ khóa Đúng/Sai (True/False), tránh nhầm biểu thức toán học!
    non_empty_opts: Dict[str, str] = {}
    if options:
        for k, v in options.items():
            if v is not None and str(v).strip():
                non_empty_opts[str(k).strip().upper()[:1]] = str(v).strip()

    both_ab_tf = (
        "A" in non_empty_opts
        and "B" in non_empty_opts
        and bool(_TF_VALUE_RE.match(non_empty_opts["A"]))
        and bool(_TF_VALUE_RE.match(non_empty_opts["B"]))
    )
    if len(non_empty_opts) == 2 and both_ab_tf:
        return "true_false"
    if _EXPLICIT_TF_RE.search(q_str):
        if len(non_empty_opts) == 0 or (len(non_empty_opts) <= 2 and both_ab_tf) or both_ab_tf:
            return "true_false"

    # 2. Tag tường minh '(Chọn 1 đáp án)' ưu tiên hơn heuristic câu chữ
    if _EXPLICIT_SINGLE_RE.search(q_str):
        return "single_choice"

    # 3. Tag tường minh '(Chọn nhiều đáp án)', có ràng buộc số lượng exact_k >= 2, hoặc câu chữ số nhiều rõ ràng
    if _EXPLICIT_MULTI_RE.search(q_str):
        return "multi_choice"
    ek = extract_exact_k(q_str)
    if ek is not None and ek >= 2:
        return "multi_choice"
    if _NATURAL_MULTI_RE.search(q_str):
        return "multi_choice"

    return "single_choice"


# ==============================================================================
# 2B. QUESTION-TYPE ROUTER (PHÂN LOẠI CÂU HỎI & CHỈ DẪN SUY LUẬN CHUYÊN BIỆT)
# ==============================================================================

_NEGATION_RE = re.compile(
    r"\b(?:không\s+đúng|không\s+phải|không\s+thuộc|không\s+hỗ\s+trợ|không\s+có|ngoại\s+trừ|"
    r"sai\s+về|phát\s+biểu\s+sai|nhận\s+định\s+sai|đáp\s+án\s+sai|trừ\s+trường\s+hợp|"
    r"nào\s+(?:sau\s+đây|dưới\s+đây)\s+(?:là\s+)?sai|sai\s+khi\s+nói\s+về)\b",
    re.IGNORECASE,
)

_CALC_RE = re.compile(
    r"\b(?:công\s+thức|áp\s+dụng\s+công\s+thức|tính\s+toán|giá\s+trị\s+gần\s+đúng|xấp\s+xỉ|"
    r"bằng\s+bao\s+nhiêu|tỉ\s+số|tỷ\s+số|tỉ\s+lệ\s+bit\s+lỗi|tỷ\s+lệ\s+bit\s+lỗi|hiệu\s+suất|"
    r"hệ\s+số|tần\s+số|băng\s+thông|thời\s+gian\s+lan\s+truyền|tốc\s+độ\s+tối\s+đa|"
    r"chiều\s+dài\s+tối\s+đa|khoảng\s+cách\s+hamming|điện\s+áp|điện\s+trở|trở\s+kháng|"
    r"tiết\s+diện|dòng\s+điện|nhiệt\s+độ)\b"
    r"|(?:\d+\s*(?:kbit/s|mbit/s|kbps|mbps|hz|khz|mhz|ghz|ω|ohm|ma|mv|vdc|vac|pf|μm|mm²|awg|ms|ns))"
    r"|(?:10\s*\^\s*[-–]?\s*\d+)",
    re.IGNORECASE,
)

# Nhóm dấu hiệu yêu cầu TÍNH GIÁ TRỊ SỐ CỤ THỂ -> ưu tiên cao hơn "So sánh đa giao thức"
# (VD: "so sánh hai cách đóng gói... áp dụng công thức... tỉ lệ bit lỗi... xấp xỉ bằng bao nhiêu?")
_EXPLICIT_NUMERIC_CALC_RE = re.compile(
    r"\b(?:áp\s+dụng\s+công\s+thức|xấp\s+xỉ\s+(?:bằng\s+)?bao\s+nhiêu|tỉ\s+lệ\s+bit\s+lỗi|"
    r"tỷ\s+lệ\s+bit\s+lỗi|hiệu\s+suất\s+(?:truyền|khung|kênh|truyền\s+dẫn|đạt|của)|"
    r"tính\s+(?:giá\s+trị|hiệu\s+suất|tốc\s+độ|thời\s+gian|tỉ\s+số|tỷ\s+số)|"
    r"giá\s+trị\s+(?:xấp\s+xỉ|gần\s+đúng)\s+(?:bằng\s+)?bao\s+nhiêu)\b"
    r"|(?:(?:p|m|n_?\d?|E_?\d?|R_?eff|T_?[BS])\s*[=≈]\s*\d)",
    re.IGNORECASE,
)

_COMPARE_RE = re.compile(
    r"\b(?:so\s+sánh|khác\s+nhau|khác\s+biệt|giống\s+nhau|điểm\s+chung|phân\s+biệt|"
    r"vượt\s+trội\s+hơn|cao\s+hơn|thấp\s+hơn|lớn\s+hơn|nhỏ\s+hơn|ưu\s+điểm\s+so\s+với)\b",
    re.IGNORECASE,
)

_TROUBLESHOOT_RE = re.compile(
    r"\b(?:sự\s+cố|mã\s+lỗi|0x[0-9a-f]+|không\s+thể\s+kết\s+nối|timeout|timed\s+out|"
    r"nguyên\s+nhân|khắc\s+phục|xử\s+lý\s+lỗi|đứt\s+cáp|báo\s+lỗi|chẩn\s+đoán|ping|vlan|"
    r"default\s+gateway|tê\s+liệt|xung\s+đột)\b|"
    r"(?<!trên\s)(?<!có\s)(?<!không\s)\bnhiễu\b(?!\s*(?:snr|trắng|gauss|nhiệt|nền))",
    re.IGNORECASE,
)

_CALC_UNIT_OR_ASSIGN_RE = re.compile(
    r"(?:\d\s*(?:%|kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|gbps|bps|khz|mhz|ghz|hz|dbm|db|"
    r"ms|μs|µs|us|ns|ps|s\b|km|m\b|cm|mm|kω|mω|ω|ohm|kv|mv|v\b|ma|μa|a\b|kw|mw|w\b|"
    r"bit\b|byte\b|khung|mức|trạng\s+thái|mẫu))|"
    r"(?:[A-Za-zητλΩ][A-Za-z0-9_]{0,6}\s*[=≈]\s*[-+]?\d)|"
    r"(?:10\s*\^\s*[-+]?\d)",
    re.IGNORECASE,
)

_CALC_ASK_CUE_RE = re.compile(
    r"\b(?:bao\s+nhiêu|bằng\s+mấy|tính|xác\s+định|tối\s+đa|tối\s+thiểu|hiệu\s+suất|"
    r"tốc\s+độ|thông\s+lượng|dung\s+lượng\s+kênh|thời\s+gian|độ\s+trễ|chiều\s+dài|"
    r"kết\s+quả|giá\s+trị|xấp\s+xỉ|gần\s+đúng|phần\s+dư|chuỗi\s+bit|khung\s+sau|"
    r"mã\s+crc|fcs|parity|chuyển\s+đổi|hệ\s+số|tỉ\s+lệ|tỷ\s+lệ|tỉ\s+số|tỷ\s+số)\b|[=≈]",
    re.IGNORECASE,
)

_BINARY_DISCRETE_CALC_RE = re.compile(
    r"\b(?:crc|xor|bit[\s\-]?stuffing|nhồi\s+bit|chèn\s+bit|đa\s+thức\s+sinh|"
    r"chia\s+modulo|modulo[\s\-]?2|parity|bit\s+chẵn\s+lẻ|đổi\s+sang\s+hệ|"
    r"thập\s+lục\s+phân|nhị\s+phân|mã\s+hamming|khoảng\s+cách\s+hamming)\b",
    re.IGNORECASE,
)


_STRUCTURAL_REF_STRIP_RE = re.compile(
    r"(?:\b(?:mục|bảng|hình|chương|phần|trang|lớp|tầng|chuẩn|tiêu\s+chuẩn|"
    r"iec|ieee|iso|ansi|tia|eia|rs|profibus|modbus|can)\s*[\-]?\s*\d+(?:[.\-]\d+)*\b)|"
    r"(?:\(\s*\d+\s*[–\-]\s*\d+\s*(?:byte|bit|trạm|thiết\s+bị|kênh)[^)]*\))",
    re.IGNORECASE,
)


def has_multi_numeric_calculation_signal(
    question: str,
    options: Optional[Dict[str, str]] = None,
) -> bool:
    """
    Phần 2.1 — Nhận diện tổng quát bài toán cần TÍNH TOÁN TẤT ĐỊNH (ZERO hardcoding):
      - Loại trừ số hiệu mục/bảng/lớp/tiêu chuẩn (`Mục 4.2.4`, `Bảng 4.2`, `lớp 2`, `RS-485`, dải mô tả `(1–246 byte)`)
        để KHÔNG kéo nhầm câu tra cứu đặc tả giao thức thuần lý thuyết vào Python Sandbox.
      - Kích hoạt khi có >= 2 đại lượng số tính toán kèm đơn vị/phép gán/công thức + yêu cầu tính giá trị số,
        hoặc bài toán rời rạc có toán hạng nhị phân/hex/đa thức thực sự (`[01]{4,}`, `0x...`, `x^k`).
    """
    q = (question or "").strip()
    if not q:
        return False

    # Kiểm tra phương án có mang giá trị số / bit rời rạc không (loại trừ câu hỏi thuần chữ)
    opt_vals = [str(v or "").strip() for v in (options or {}).values() if str(v or "").strip()]
    if opt_vals:
        # Nếu phương án chủ yếu là mã định danh giao thức (`SD1 = 10H`, `SD2 = 68H`...) -> câu tra cứu đặc tả!
        if sum(1 for v in opt_vals if re.search(r"\bSD\d\s*=|\bED\s*=\s*[0-9A-F]{2}H\b", v)) >= 2:
            return False
        numeric_opt_cnt = sum(
            1
            for v in opt_vals
            if re.search(r"\d|0x[0-9a-fA-F]+|\b[01]{4,}\b", v)
        )
        opts_are_numeric = numeric_opt_cnt >= max(2, len(opt_vals) - 1)
    else:
        opts_are_numeric = True

    if not opts_are_numeric:
        return False

    # Loại bỏ số mục/bảng/tầng/tiêu chuẩn khỏi bản sao dùng để đếm dữ kiện số đầu vào
    q_math = _STRUCTURAL_REF_STRIP_RE.sub(" ", q)

    # Nhánh 1: Bài toán rời rạc nhị phân / XOR / CRC / bit-stuffing / đổi hệ cơ số (PHẢI có toán hạng nhị phân/hex/đa thức thật!)
    if _BINARY_DISCRETE_CALC_RE.search(q) and (
        re.search(r"\b[01]{4,}\b|0x[0-9a-fA-F]+|x\s*\^\s*\d|(?:đổi|chuyển)\s+(?:số\s+)?\d+\s+sang\s+hệ", q_math, re.IGNORECASE)
    ):
        return True

    # Nhánh 2: Có >= 2 đại lượng số thực sự kèm đơn vị vật lý / gán biến và có yêu cầu tính toán
    unit_hits = _CALC_UNIT_OR_ASSIGN_RE.findall(q_math)
    num_tokens = re.findall(r"(?<![A-Za-z_])\d+(?:[.,]\d+)?(?:\s*[×x*·]\s*10\s*\^\s*[-+]?\d+)?", q_math)
    if len(num_tokens) >= 2 and len(unit_hits) >= 1 and _CALC_ASK_CUE_RE.search(q):
        return True
    if len(unit_hits) >= 2 and _CALC_ASK_CUE_RE.search(q):
        return True
    # Nhánh 3: Câu hỏi có công thức tường minh + ít nhất 1 số liệu đầu vào cần thay số tính
    if (
        re.search(r"\b(?:áp\s+dụng\s+công\s+thức|cho\s+công\s+thức|tính\s+(?:giá\s+trị|hiệu\s+suất|tốc\s+độ|thời\s+gian))\b", q, re.IGNORECASE)
        and len(num_tokens) >= 1
    ):
        return True
    return False


def requires_deterministic_python_calc(
    question: str,
    options: Optional[Dict[str, str]] = None,
    q_type: Optional[str] = None,
) -> bool:
    """
    Khóa cứng Phần 2.1: Trả về True khi bài toán BẮT BUỘC chạy Safe Python Math Sandbox +
    Deterministic Numeric Alignment (vô hiệu hóa 1-token và margin short-circuit kể cả ở chế độ Fast/Adaptive).
    Không kích hoạt trên câu tra cứu đặc tả giao thức / hằng số không có dữ kiện tính toán.
    """
    if has_multi_numeric_calculation_signal(question, options):
        return True
    if q_type == "CALCULATION_FORMULA":
        q_math = _STRUCTURAL_REF_STRIP_RE.sub(" ", (question or "").strip())
        opt_vals = [str(v or "").strip() for v in (options or {}).values() if str(v or "").strip()]
        opts_are_numeric = (
            not opt_vals
            or sum(1 for v in opt_vals if re.search(r"\d|0x[0-9a-fA-F]+", v)) >= max(2, len(opt_vals) - 1)
        )
        if opts_are_numeric and (
            _EXPLICIT_NUMERIC_CALC_RE.search(q_math)
            or len(re.findall(r"(?<![A-Za-z_])\d+(?:[.,]\d+)?", q_math)) >= 2
        ):
            return True
    return False


def classify_question_type(
    question: str, options: Optional[Dict[str, str]] = None
) -> Tuple[str, List[str]]:
    """
    Phân loại câu hỏi trắc nghiệm thành 1 trong 5 nhóm chiến lược và trả về kèm danh sách thực thể:
      - NEGATIVE_ELIMINATION : Câu hỏi phủ định / loại trừ (cảnh báo đảo cực logic!)
      - CALCULATION_FORMULA  : Công thức, tính giá trị số cụ thể (ưu tiên trước so sánh & sự cố khi có số liệu tính toán!)
      - COMPARISON_PROTOCOL  : So sánh nhiều giao thức / chuẩn / thiết bị
      - TROUBLESHOOT_SCENARIO: Tình huống chẩn đoán lỗi / vận hành thực tế
      - FACTUAL_SPEC         : Tra cứu kiến thức chuẩn
    """
    opts_joined = " ".join(options.values()) if options else ""
    q_entities = extract_technical_entities(question)
    all_entities = extract_technical_entities(f"{question}\n{opts_joined}", max_entities=10)
    q_decomp_ents = [e for e in q_entities if e in DECOMPOSABLE_ENTITIES]

    if _NEGATION_RE.search(question):
        return "NEGATIVE_ELIMINATION", all_entities
    # Ưu tiên Công thức & Số liệu lên trước So sánh đa giao thức / Sự cố khi câu hỏi yêu cầu tính giá trị số cụ thể
    if has_multi_numeric_calculation_signal(question, options):
        return "CALCULATION_FORMULA", all_entities
    if _EXPLICIT_NUMERIC_CALC_RE.search(question) and (
        re.search(r"\d", question) or re.search(r"\b(?:công\s+thức|bao\s+nhiêu|xấp\s+xỉ)\b", question, re.IGNORECASE)
    ):
        return "CALCULATION_FORMULA", all_entities
    if _COMPARE_RE.search(question):
        return "COMPARISON_PROTOCOL", all_entities
    if _TROUBLESHOOT_RE.search(question):
        return "TROUBLESHOOT_SCENARIO", all_entities
    if len(q_decomp_ents) >= 2:
        return "COMPARISON_PROTOCOL", all_entities
    if _CALC_RE.search(question):
        return "CALCULATION_FORMULA", all_entities
    return "FACTUAL_SPEC", all_entities


def get_router_hint(q_type: str) -> str:
    """Trả về dòng chỉ dẫn chuyên biệt chèn vào User Prompt (giữ nguyên System Prompt cho Prefix Cache)."""
    hints = {
        "NEGATIVE_ELIMINATION": (
            "LƯU Ý QUAN TRỌNG (Câu hỏi PHỦ ĐỊNH/LOẠI TRỪ): Hãy đối chiếu từng phương án A, B, C, D với ngữ cảnh; "
            "chọn DUY NHẤT phương án SAI / KHÔNG ĐÚNG / NGOẠI LỆ so với tài liệu."
        ),
        "COMPARISON_PROTOCOL": (
            "LƯU Ý (So sánh giao thức/thiết bị): Đối chiếu chính xác từng cặp thông số "
            "(lớp OSI, truy nhập bus, tốc độ, khoảng cách, mã hóa, cấu trúc khung) của đúng đối tượng được hỏi."
        ),
        "CALCULATION_FORMULA": (
            "LƯU Ý (Công thức & Số liệu — Nguyên lý Vật lý & Đơn vị SI): "
            "1) Kiểm tra đủ mọi ràng buộc vật lý và điều kiện biên đồng thời trong đề (nếu có nhiều giới hạn đồng thời, lấy min/max đúng bản chất trước khi trừ overhead/tỉ lệ). "
            "2) Quy đổi đồng nhất mọi đại lượng về chuẩn SI trước khi tính toán và đối chiếu chính xác số mũ/đơn vị đo với A, B, C, D."
        ),
        "TROUBLESHOOT_SCENARIO": (
            "LƯU Ý (Chẩn đoán sự cố): Phân tích nguyên nhân gốc theo từng lớp OSI "
            "(Vật lý/Cáp/Trở kết thúc -> Liên kết/Khung -> Mạng/IP/VLAN/Gateway -> Ứng dụng/Mã lỗi)."
        ),
        "FACTUAL_SPEC": (
            "LƯU Ý: Đối chiếu trực tiếp thuật ngữ và thông số chính xác trong các đoạn ngữ cảnh trên."
        ),
    }
    return hints.get(q_type, hints["FACTUAL_SPEC"])


def _parse_vn_float(raw: str) -> Optional[float]:
    try:
        return float(raw.strip().replace(",", "."))
    except Exception:
        return None


def compute_formula_verification_hint(
    question: str,
    options: Optional[Dict[str, str]] = None,
) -> str:
    """
    Máy tính kỹ thuật xác minh công thức (+0.000B tham số, 100% Python `math` thuần):
    Tự động nhận diện các đại lượng định lượng chuẩn trong Giáo trình Mạng truyền thông công nghiệp
    (thời gian lan truyền T_S, thời gian bit T_B, tỉ số T_S/T_B, hiệu suất khung η, tốc độ hiệu dụng R_eff,
    băng thông Nyquist/Shannon) để loại bỏ triệt để sai số tính nhẩm số thực của LLM 4B.
    """
    q = (question or "").strip()
    if not q:
        return ""

    notes: List[str] = []

    # 1. Tốc độ truyền bit (bit/s, kbit/s, Mbit/s, kbps, Mbps)
    rate_bps: Optional[float] = None
    m_rate = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(Gbit/s|Mbit/s|kbit/s|bit/s|Gbps|Mbps|kbps|bps)\b",
        q,
        re.IGNORECASE,
    )
    if m_rate:
        val = _parse_vn_float(m_rate.group(1))
        unit = m_rate.group(2).lower()
        if val is not None and val > 0:
            mult = 1.0
            if unit.startswith("k"):
                mult = 1e3
            elif unit.startswith("m"):
                mult = 1e6
            elif unit.startswith("g"):
                mult = 1e9
            rate_bps = val * mult

    # 2. Chiều dài cáp l (m hoặc km) & hằng số điện môi ε (hoặc hệ số tốc độ k)
    length_m: Optional[float] = None
    m_len = re.search(
        r"(?:chiều\s+dài|độ\s+dài|tuyến\s+cáp|khoảng\s+cách|\bl\b)\s*(?:=|là|dài|bằng)?\s*(\d+(?:[.,]\d+)?)\s*(km|m)\b",
        q,
        re.IGNORECASE,
    )
    if m_len:
        lv = _parse_vn_float(m_len.group(1))
        if lv is not None and lv > 0:
            length_m = lv * (1000.0 if m_len.group(2).lower() == "km" else 1.0)

    eps_val: Optional[float] = None
    m_eps = re.search(
        r"(?:ε|epsilon|điện\s+môi(?:\s+tương\s+đối)?)\s*(?:=|≈|là|bằng)?\s*(\d+(?:[.,]\d+)?)",
        q,
        re.IGNORECASE,
    )
    if m_eps:
        ev = _parse_vn_float(m_eps.group(1))
        if ev is not None and ev >= 1.0:
            eps_val = ev

    # Tính thời gian bit T_B, tốc độ lan truyền v_p, thời gian lan truyền T_S và tỉ số T_S / T_B
    if rate_bps is not None:
        tb_us = 1e6 / rate_bps
        if length_m is not None and eps_val is not None:
            c = 3e8
            k_vel = 1.0 / math.sqrt(eps_val)
            vp = k_vel * c
            ts_us = (length_m / vp) * 1e6
            ratio = ts_us / tb_us
            notes.append(
                f"- Tốc độ lan truyền tín hiệu: v_p = c / √ε = 3×10^8 / √{eps_val:g} ≈ {vp / 1e8:.3f}×10^8 m/s (k ≈ {k_vel:.3f})."
            )
            notes.append(
                f"- Thời gian lan truyền: T_S = l / v_p = {length_m:g} / ({vp:.3e}) ≈ {ts_us:.2f} μs (làm tròn ≈ {round(ts_us, 1):g} μs)."
            )
            notes.append(
                f"- Chu kỳ bit: T_B = 1 / v = 1 / {rate_bps:g} = {tb_us:.4g} μs."
            )
            notes.append(
                f"- Tỉ số T_S / T_B = {ts_us:.2f} / {tb_us:.4g} ≈ {ratio:.2f} (làm tròn ≈ {round(ratio, 1):g})."
            )
        elif re.search(r"\b(?:thời\s+gian\s+bit|chu\s+kỳ\s+bit|T_?B)\b", q, re.IGNORECASE):
            notes.append(f"- Chu kỳ bit: T_B = 1 / v = {tb_us:.4g} μs ({tb_us / 1000.0:.6g} ms).")

    # 3. Hiệu suất truyền khung (η) & Tốc độ dữ liệu hiệu dụng (R_eff)
    m_data_bits = re.search(
        r"(\d+(?:[.,]\d+)?)\s*(bit|byte)\s*(?:dữ\s+liệu|payload|có\s+ích|thông\s+tin)",
        q,
        re.IGNORECASE,
    )
    m_total_bits = re.search(
        r"(?:tổng(?:\s+số)?|chiều\s+dài\s+tổng|khung\s+dài|toàn\s+khung)\s*(?:là|bằng|=|gồm)?\s*(\d+(?:[.,]\d+)?)\s*(bit|byte)",
        q,
        re.IGNORECASE,
    )
    if m_data_bits and m_total_bits:
        d_val = _parse_vn_float(m_data_bits.group(1))
        t_val = _parse_vn_float(m_total_bits.group(1))
        if d_val and t_val:
            d_bits = d_val * (8.0 if m_data_bits.group(2).lower() == "byte" else 1.0)
            t_bits = t_val * (8.0 if m_total_bits.group(2).lower() == "byte" else 1.0)
            if 0 < d_bits <= t_bits:
                eta = (d_bits / t_bits) * 100.0
                line = f"- Hiệu suất truyền khung: η = {d_bits:g} / {t_bits:g} × 100% = {eta:.2f}%."
                if rate_bps is not None:
                    r_eff_kbps = (rate_bps * (d_bits / t_bits)) / 1e3
                    t_frame_us = (t_bits / rate_bps) * 1e6
                    line += (
                        f" Tốc độ dữ liệu hiệu dụng R_eff = η × R = {r_eff_kbps:.2f} kbit/s "
                        f"(≈ {r_eff_kbps:.1f} kbit/s); Thời gian truyền khung T_frame = {t_frame_us:.2f} μs."
                    )
                notes.append(line)

    # 4. Hiệu suất truyền khung có tỉ lệ bit lỗi: E = m * (1 - p)^n / n
    # Nhận diện p (10^-k hoặc số thập phân), m (bit dữ liệu) và danh sách n / n_1 / n_2 (bit)
    p_err: Optional[float] = None
    m_p_pow = re.search(
        r"\bp\s*[=≈]\s*10\s*\^?\s*\{?\s*[-–]\s*(\d+)\s*\}?",
        q,
        re.IGNORECASE,
    )
    if m_p_pow:
        exp_k = int(m_p_pow.group(1))
        if 1 <= exp_k <= 12:
            p_err = 10.0 ** (-exp_k)
    else:
        m_p_dec = re.search(
            r"(?:t[ỉỷ]\s+lệ\s+bit\s+lỗi[^0-9]{0,15}|(?:\bp\b\s*[=≈]\s*))(0[.,]\d+)",
            q,
            re.IGNORECASE,
        )
        if m_p_dec:
            pv = _parse_vn_float(m_p_dec.group(1))
            if pv is not None and 0.0 < pv < 0.5:
                p_err = pv

    m_bits_match = re.search(r"\bm\s*[=≈]\s*(\d+(?:[.,]\d+)?)\s*(?:bit)?", q, re.IGNORECASE)
    n_matches = re.findall(r"\bn(?:_?(\d+))?\s*[=≈]\s*(\d+(?:[.,]\d+)?)\s*(?:bit)?", q, re.IGNORECASE)
    if p_err is not None and m_bits_match and n_matches:
        m_val = _parse_vn_float(m_bits_match.group(1))
        if m_val and m_val > 0:
            calc_e_parts: List[str] = []
            seen_n = set()
            for sub_idx, n_raw in n_matches:
                n_val = _parse_vn_float(n_raw)
                if not n_val or n_val < m_val:
                    continue
                key_label = f"n_{sub_idx}" if sub_idx else "n"
                if (key_label, n_val) in seen_n:
                    continue
                seen_n.add((key_label, n_val))
                e_val = (m_val * ((1.0 - p_err) ** n_val)) / n_val
                e_label = f"E_{sub_idx}" if sub_idx else "E"
                calc_e_parts.append(
                    f"{e_label} ({key_label}={n_val:g} bit) = {m_val:g}×(1−{p_err:g})^{n_val:g}/{n_val:g} ≈ {e_val:.4f} (≈ {e_val:.3f} hay {e_val * 100:.1f}%)"
                )
            if calc_e_parts:
                notes.append(
                    "- Áp dụng công thức E = m(1−p)^n / n với "
                    f"p={p_err:g}, m={m_val:g} bit: " + "; ".join(calc_e_parts) + "."
                )

    # 5. Thời gian trung bình giữa hai lỗi dư không phát hiện được: T_MTBF = n / (v * R)
    if re.search(r"\b(?:T_?MTBF|MTBF|lỗi\s+dư)\b", q, re.IGNORECASE):
        m_n_mtbf = re.search(r"\bn\s*[=≈]\s*(\d+(?:[.,]\d+)?)\s*(?:bit)?", q, re.IGNORECASE)
        m_r_pow = re.search(
            r"\bR\s*[=≈]\s*(?:(\d+(?:[.,]\d+)?)\s*[xX×*·]\s*)?10\s*\^?\s*\{?\s*[-–−]\s*(\d{1,2})\s*\}?",
            q,
            re.IGNORECASE,
        )
        r_res: Optional[float] = None
        if m_r_pow:
            coeff = _parse_vn_float(m_r_pow.group(1)) if m_r_pow.group(1) else 1.0
            exp_r = int(m_r_pow.group(2))
            if coeff and 1 <= exp_r <= 15:
                r_res = coeff * (10.0 ** (-exp_r))
        # Tốc độ bit v (kbit/s, Mbit/s, bit/s hoặc 10^k bit/s)
        v_bps = rate_bps
        if v_bps is None:
            m_v_pow = re.search(
                r"\bv\s*[=≈][^.\n]{0,20}10\s*\^?\s*\{?\s*(\d{1,2})\s*\}?\s*bit/s",
                q,
                re.IGNORECASE,
            )
            if m_v_pow:
                v_bps = 10.0 ** int(m_v_pow.group(1))
        if m_n_mtbf and v_bps and v_bps > 0 and r_res and r_res > 0:
            n_mtbf_val = _parse_vn_float(m_n_mtbf.group(1))
            if n_mtbf_val and n_mtbf_val > 0:
                t_mtbf_s = n_mtbf_val / (v_bps * r_res)
                sci_exp = int(round(math.log10(t_mtbf_s))) if t_mtbf_s > 0 else 0
                notes.append(
                    f"- Áp dụng công thức T_MTBF = n / (v · R) = {n_mtbf_val:g} / ({v_bps:g} × {r_res:g}) "
                    f"= {t_mtbf_s:,.2f} giây (≈ 10^{sci_exp} giây nếu làm tròn theo bậc 10)."
                )

    if not notes:
        return ""

    return (
        "[KẾT QUẢ TÍNH TOÁN KIỂM CHỨNG CHÍNH XÁC (PYTHON MATH)]:\n"
        + "\n".join(notes)
        + "\nHãy đối chiếu trực tiếp kết quả tính toán trên với các phương án để chọn đáp án khớp nhất.\n\n"
    )


# ==============================================================================
# 2B. SAFE PYTHON MATH EVALUATOR (AST WHITELIST SANDBOX — +0.000B THAM SỐ)
# ==============================================================================

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
def _safe_range(*args: Any) -> range:
    r = range(*[int(a) for a in args])
    if len(r) > 512:
        raise ValueError("Range size exceeds safe sandbox limit")
    return r


def _safe_pow(a: Any, b: Any, mod: Any = None) -> Any:
    if abs(float(b)) > 1000:
        raise ValueError("Exponent out of safe bounds")
    return pow(a, b) if mod is None else pow(int(a), int(b), int(mod))


_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
    ast.Not: operator.not_,
}
_SAFE_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": _safe_pow,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
    "str": str,
    "bin": bin,
    "hex": hex,
    "oct": oct,
    "format": format,
    "range": _safe_range,
    "list": list,
    "tuple": tuple,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "all": all,
    "any": any,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "gcd": math.gcd,
    "comb": math.comb,
    "perm": math.perm,
}
_SAFE_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}

_SAFE_STR_METHODS = frozenset({
    "count", "replace", "lstrip", "rstrip", "strip", "zfill",
    "upper", "lower", "startswith", "endswith", "split", "join",
})
_SAFE_INT_METHODS = frozenset({"bit_length", "bit_count"})


class _SandboxBreak(Exception):
    pass


class _SandboxContinue(Exception):
    pass


def safe_exec_math_script(
    code: str,
    timeout_sec: float = 0.5,
    max_nodes: int = 1500,
) -> Optional[Dict[str, Any]]:
    """
    Phần 2.2 — Sandbox thực thi kịch bản toán học Python (4–24 dòng) cô lập 100% bằng trình diễn giải AST thuần (+0.000B):
      - Hỗ trợ đầy đủ: đồng nhất đơn vị SI, kiểm tra đồng thời các ràng buộc vật lý (`min`/`max`/`if`),
        phép toán rời rạc/nhị phân (chia đa thức modulo-2 XOR/CRC, bit-stuffing, đếm parity, đổi Hex/Bin/Dec
        với vòng lặp có chặn ngân sách), và lời gọi `print(...)` (kể cả f-string) để thu thập chính xác kết quả cuối.
      - TUYỆT ĐỐI cấm `import` ngoài `math`, cấm `open`/I-O/network/eval/exec/dunder, chặn giới hạn bước AST và timeout 0.5s.
      - Trả về `{"vars", "results", "printed_values", "printed_strings", "stdout", "final_value", "script"}`.
    """
    import time as _time

    if not code or not isinstance(code, str):
        return None

    # Ưu tiên tách khối ```python ... ``` nếu LLM có kèm giải thích ngắn ngoài code block
    raw_src = code.replace("\r\n", "\n")
    m_fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", raw_src, re.IGNORECASE | re.DOTALL)
    if m_fence:
        raw_src = m_fence.group(1)

    has_bitwise_cue = bool(
        re.search(r"\b(?:0b[01]+|0x[0-9a-f]+|bin|hex|xor|crc|poly|parity|bit_length)\b|<<|>>", raw_src, re.IGNORECASE)
    )

    lines_clean: List[str] = []
    for raw_ln in raw_src.splitlines():
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("```"):
            continue
        if re.match(r"^(?:import\s+math\b|from\s+math\s+import\b)", stripped):
            continue
        if re.match(r"^(?:import|from)\s+", stripped):
            return None
        # Bảo toàn thụt đầu dòng (indentation) cho `if` / `for` / `while`!
        indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip(" \t"))].replace("\t", "    ")
        ln = stripped.replace("×", "*").replace("·", "*").replace("−", "-").replace("–", "-")
        if not has_bitwise_cue and "^" in ln:
            ln = re.sub(r"(?<=[\d\)])\s*\^\s*(?=[-+\d\(])", "**", ln)
        lines_clean.append(indent + ln)

    if not lines_clean or len(lines_clean) > 32:
        return None
    script_src = "\n".join(lines_clean)
    if len(script_src) > 2600:
        return None

    try:
        tree = ast.parse(script_src, mode="exec")
    except SyntaxError:
        return None

    deadline = _time.perf_counter() + max(timeout_sec, 0.05)
    node_count = 0
    env: Dict[str, Any] = dict(_SAFE_MATH_CONSTS)
    ordered_values: List[float] = []
    printed_values: List[float] = []
    printed_strings: List[str] = []
    stdout_lines: List[str] = []

    def _check_budget() -> None:
        nonlocal node_count
        node_count += 1
        if node_count > max_nodes:
            raise ValueError("AST node budget exceeded")
        if _time.perf_counter() > deadline:
            raise TimeoutError("Math sandbox timeout")

    def _collect_floats(val: Any) -> List[float]:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fv = float(val)
            return [fv] if (not math.isnan(fv) and not math.isinf(fv)) else []
        if isinstance(val, (list, tuple)):
            out: List[float] = []
            for item in val:
                out.extend(_collect_floats(item))
            return out
        return []

    def _collect_discrete_tokens(val: Any) -> List[str]:
        if isinstance(val, str):
            toks: List[str] = []
            for m in re.finditer(r"(?:0x[0-9a-fA-F]{2,}|\b[01]{4,}\b)", val):
                toks.append(m.group(0))
            return toks
        return []

    def _eval_expr(node: ast.AST) -> Any:
        _check_budget()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool)) or node.value is None:
                return node.value
            if isinstance(node.value, str) and len(node.value) <= 512:
                return node.value
            raise ValueError("Disallowed constant type")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("Disallowed dunder")
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Undefined variable: {node.id}")
        if isinstance(node, ast.JoinedStr):
            parts = []
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    fv = _eval_expr(v.value)
                    fmt_spec = _eval_expr(v.format_spec) if v.format_spec is not None else ""
                    parts.append(format(fv, str(fmt_spec)) if fmt_spec else str(fv))
                else:
                    raise ValueError("Disallowed f-string element")
            res_s = "".join(parts)
            if len(res_s) > 1024:
                raise ValueError("Formatted string too long")
            return res_s
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError("Disallowed private attribute")
            if isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.attr]
            raise ValueError(f"Disallowed attribute access: {node.attr}")
        if isinstance(node, (ast.Tuple, ast.List)):
            elts = [_eval_expr(elt) for elt in node.elts]
            if len(elts) > 512:
                raise ValueError("Sequence too large")
            return tuple(elts) if isinstance(node, ast.Tuple) else elts
        if isinstance(node, ast.Subscript):
            target = _eval_expr(node.value)
            if not isinstance(target, (str, list, tuple)):
                raise ValueError("Disallowed subscript target")
            sl = node.slice
            if isinstance(sl, ast.Slice):
                lo = _eval_expr(sl.lower) if sl.lower is not None else None
                hi = _eval_expr(sl.upper) if sl.upper is not None else None
                st = _eval_expr(sl.step) if sl.step is not None else None
                return target[slice(lo, hi, st)]
            idx = _eval_expr(sl)
            return target[idx]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            val = _eval_expr(node.operand)
            if isinstance(node.op, ast.Invert):
                return int(_SAFE_UNARY_OPS[type(node.op)](int(val)))
            return _SAFE_UNARY_OPS[type(node.op)](val)
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in node.values:
                    res = _eval_expr(v)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = _eval_expr(v)
                    if res:
                        return res
                return res
            raise ValueError("Disallowed boolop")
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_expr(node.left)
            right = _eval_expr(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 1000:
                    raise ValueError("Exponent out of safe bounds")
            if isinstance(node.op, ast.Mult) and (isinstance(left, (str, list, tuple)) or isinstance(right, (str, list, tuple))):
                rep_n = right if isinstance(right, int) else (left if isinstance(left, int) else 0)
                seq_v = left if isinstance(left, (str, list, tuple)) else right
                if abs(rep_n) * len(seq_v) > 512:
                    raise ValueError("Sequence repetition out of bounds")
            if isinstance(node.op, (ast.BitXor, ast.BitAnd, ast.BitOr, ast.LShift, ast.RShift)):
                if isinstance(node.op, ast.LShift) and abs(int(right)) > 64:
                    raise ValueError("Bit shift out of bounds")
                return int(_SAFE_BIN_OPS[type(node.op)](int(left), int(right)))
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.IfExp):
            cond = _eval_expr(node.test)
            return _eval_expr(node.body if cond else node.orelse)
        if isinstance(node, ast.Compare):
            cmp_map = {
                ast.Lt: operator.lt, ast.LtE: operator.le,
                ast.Gt: operator.gt, ast.GtE: operator.ge,
                ast.Eq: operator.eq, ast.NotEq: operator.ne,
                ast.In: lambda a, b: a in b,
                ast.NotIn: lambda a, b: a not in b,
            }
            cur_left = _eval_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                if type(op) not in cmp_map:
                    raise ValueError("Disallowed compare op")
                cur_right = _eval_expr(comp)
                if not cmp_map[type(op)](cur_left, cur_right):
                    return False
                cur_left = cur_right
            return True
        if isinstance(node, ast.ListComp) and len(node.generators) == 1:
            gen = node.generators[0]
            if not isinstance(gen.target, ast.Name) or gen.target.id.startswith("__"):
                raise ValueError("Disallowed listcomp target")
            it_vals = _eval_expr(gen.iter)
            if not isinstance(it_vals, (list, tuple, str, range)) or len(it_vals) > 512:
                raise ValueError("Disallowed listcomp iter")
            out_lc: List[Any] = []
            saved_present = gen.target.id in env
            saved_val = env.get(gen.target.id)
            try:
                for elem in it_vals:
                    _check_budget()
                    env[gen.target.id] = elem
                    if all(_eval_expr(cond) for cond in gen.ifs):
                        out_lc.append(_eval_expr(node.elt))
            finally:
                if saved_present:
                    env[gen.target.id] = saved_val
                else:
                    env.pop(gen.target.id, None)
            return out_lc
        if isinstance(node, ast.Call):
            if node.keywords:
                # Chỉ cho phép keyword `sep`/`end` của `print(...)` hoặc `reverse` của `sorted(...)`
                allowed_kw = {"sep", "end"} if (isinstance(node.func, ast.Name) and node.func.id == "print") else set()
                if any(kw.arg not in allowed_kw for kw in node.keywords):
                    raise ValueError("Disallowed call keywords")

            # 1. Xử lý `print(...)` chuyên biệt để thu thập chính xác đầu ra cuối cùng!
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                p_args = [_eval_expr(a) for a in node.args]
                sep_s = " "
                for kw in node.keywords:
                    if kw.arg == "sep":
                        sep_s = str(_eval_expr(kw.value))
                line_str = sep_s.join(str(x) for x in p_args)
                stdout_lines.append(line_str)
                got_num_arg = False
                for x in p_args:
                    flts = _collect_floats(x)
                    if flts:
                        printed_values.extend(flts)
                        ordered_values.extend(flts)
                        got_num_arg = True
                    toks = _collect_discrete_tokens(x)
                    if toks:
                        printed_strings.extend(toks)
                # Nếu print chỉ truyền chuỗi định dạng (VD `print(f"R = {R:.2f} bit/s")`), rút số từ stdout!
                if not got_num_arg and line_str:
                    for raw_v, _ in extract_numeric_quantities(line_str):
                        printed_values.append(raw_v)
                return None

            # 2. Gọi hàm toán học/chuẩn trong whitelist hoặc `math.*`
            fn_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"
            ):
                fn_name = node.func.attr
            if fn_name in _SAFE_MATH_FUNCS:
                args = [_eval_expr(a) for a in node.args]
                return _SAFE_MATH_FUNCS[fn_name](*args)

            # 3. Phương thức an toàn trên `str` / `int` / `list` (VD `bits.count('1')`, `val.bit_length()`)
            if isinstance(node.func, ast.Attribute) and not node.func.attr.startswith("_"):
                recv = _eval_expr(node.func.value)
                mname = node.func.attr
                args = [_eval_expr(a) for a in node.args]
                if isinstance(recv, str) and mname in _SAFE_STR_METHODS:
                    res_m = getattr(recv, mname)(*args)
                    if isinstance(res_m, str) and len(res_m) > 1024:
                        raise ValueError("String method result too large")
                    return res_m
                if isinstance(recv, int) and not isinstance(recv, bool) and mname in _SAFE_INT_METHODS:
                    return getattr(recv, mname)(*args)
                if isinstance(recv, list) and mname == "append" and len(args) == 1 and len(recv) < 512:
                    recv.append(args[0])
                    return None

            raise ValueError(f"Disallowed call: {fn_name}")
        raise ValueError(f"Disallowed AST expr: {type(node).__name__}")

    user_vars: Dict[str, float] = {}

    def _assign_target(tgt: ast.AST, val: Any) -> None:
        if isinstance(tgt, ast.Name) and not tgt.id.startswith("__"):
            env[tgt.id] = val
            flts = _collect_floats(val)
            if len(flts) == 1:
                user_vars[tgt.id] = flts[0]
            ordered_values.extend(flts)
        elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (list, tuple)) and len(tgt.elts) == len(val):
            for sub_t, sub_v in zip(tgt.elts, val):
                _assign_target(sub_t, sub_v)
        else:
            raise ValueError("Disallowed assign target")

    def _exec_stmts(stmts: List[ast.stmt]) -> None:
        for stmt in stmts:
            _check_budget()
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                val = _eval_expr(stmt.value)
                _assign_target(stmt.targets[0], val)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                var_name = stmt.target.id
                if var_name not in env or type(stmt.op) not in _SAFE_BIN_OPS:
                    raise ValueError("Disallowed augassign")
                rhs = _eval_expr(stmt.value)
                if isinstance(stmt.op, (ast.BitXor, ast.BitAnd, ast.BitOr, ast.LShift, ast.RShift)):
                    val = int(_SAFE_BIN_OPS[type(stmt.op)](int(env[var_name]), int(rhs)))
                else:
                    val = _SAFE_BIN_OPS[type(stmt.op)](env[var_name], rhs)
                _assign_target(stmt.target, val)
            elif isinstance(stmt, ast.Expr):
                val = _eval_expr(stmt.value)
                if val is not None:
                    ordered_values.extend(_collect_floats(val))
                    printed_strings.extend(_collect_discrete_tokens(val))
            elif isinstance(stmt, ast.If):
                if _eval_expr(stmt.test):
                    _exec_stmts(stmt.body)
                elif stmt.orelse:
                    _exec_stmts(stmt.orelse)
            elif isinstance(stmt, ast.For):
                if not isinstance(stmt.target, (ast.Name, ast.Tuple)):
                    raise ValueError("Disallowed for target")
                it_vals = _eval_expr(stmt.iter)
                if not isinstance(it_vals, (list, tuple, str, range)):
                    raise ValueError("Disallowed for iter")
                if len(it_vals) > 512:
                    raise ValueError("For loop exceeds safe length")
                for elem in it_vals:
                    _check_budget()
                    _assign_target(stmt.target, elem)
                    try:
                        _exec_stmts(stmt.body)
                    except _SandboxContinue:
                        continue
                    except _SandboxBreak:
                        break
            elif isinstance(stmt, ast.While):
                while _eval_expr(stmt.test):
                    _check_budget()
                    try:
                        _exec_stmts(stmt.body)
                    except _SandboxContinue:
                        continue
                    except _SandboxBreak:
                        break
            elif isinstance(stmt, ast.Break):
                raise _SandboxBreak()
            elif isinstance(stmt, ast.Continue):
                raise _SandboxContinue()
            elif isinstance(stmt, ast.Pass):
                continue
            else:
                raise ValueError(f"Disallowed statement: {type(stmt).__name__}")

    try:
        _exec_stmts(tree.body)
    except Exception:
        return None

    if not ordered_values and not printed_values and not printed_strings and not user_vars:
        return None

    # Kiểm tra tĩnh AST tổng quát (ZERO hardcoding): phát hiện biến dữ kiện đầu vào đã khai báo
    # nhưng KHÔNG ĐƯỢC DÙNG (`ast.Load`) ở bất kỳ công thức nào (dấu hiệu LLM bỏ sót 1 ràng buộc vật lý!)
    loaded_names: set[str] = {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }
    unused_inputs: List[str] = []
    n_body = len(tree.body)
    for idx_st, stmt in enumerate(tree.body):
        # Bỏ qua câu lệnh cuối cùng (thường là biến kết quả cuối nếu không có `print`)
        if idx_st == n_body - 1 and not printed_values and not printed_strings:
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            vname = stmt.targets[0].id
            # Chỉ đánh dấu biến khai báo từ hằng số/quy đổi đơn vị (không phụ thuộc biến khác -> dữ kiện đầu vào!)
            rhs_loads = {
                n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            } - {"math"}
            if not rhs_loads and vname not in loaded_names:
                unused_inputs.append(vname)

    final_val = (
        printed_values[-1]
        if printed_values
        else (ordered_values[-1] if ordered_values else None)
    )
    return {
        "vars": user_vars,
        "results": ordered_values,
        "printed_values": printed_values,
        "printed_strings": list(dict.fromkeys(printed_strings)),
        "stdout": "\n".join(stdout_lines),
        "final_value": final_val,
        "script": script_src,
        "unused_inputs": unused_inputs,
    }


# ==============================================================================
# 2C. ĐỐI CHIẾU SỐ HỌC HẬU KIỂM (DETERMINISTIC NUMERIC ALIGNMENT — +0.000B)
# ==============================================================================

_SI_UNIT_SCALE_MAP: Dict[str, float] = {
    "gbit/s": 1e9, "gbps": 1e9, "ghz": 1e9, "gb": 1e9, "gω": 1e9,
    "mbit/s": 1e6, "mbps": 1e6, "mhz": 1e6, "mb": 1e6, "mω": 1e6,
    "kbit/s": 1e3, "kbps": 1e3, "khz": 1e3, "kb": 1e3, "kω": 1e3, "km": 1e3, "kv": 1e3, "kw": 1e3,
    "bit/s": 1.0, "bps": 1.0, "hz": 1.0, "ω": 1.0, "ohm": 1.0, "m": 1.0, "v": 1.0, "a": 1.0, "w": 1.0, "s": 1.0, "giây": 1.0,
    "ms": 1e-3, "mv": 1e-3, "ma": 1e-3, "mw": 1e-3, "mm": 1e-3,
    "cm": 1e-2,
    "μs": 1e-6, "µs": 1e-6, "us": 1e-6, "μa": 1e-6, "µa": 1e-6, "μm": 1e-6, "µm": 1e-6,
    "ns": 1e-9,
    "ps": 1e-12,
    "%": 1e-2,
    "phút": 60.0, "giờ": 3600.0, "ngày": 86400.0, "tháng": 2592000.0, "năm": 31536000.0,
}

_THOUSANDS_DISCRETE_UNITS = frozenset({
    "bit/s", "bps", "bit", "byte", "bytes", "hz", "khz", "mhz", "ghz",
    "m", "m/s", "ohm", "ω", "khung", "gói", "ký tự",
})

_NUM_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([-+]?(?:\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,]\d+)?))"
    r"(?:\s*(?:[×x*·]\s*10\s*\^\s*([-+]?\d{1,2})|[eE]([-+]?\d{1,2}))|\s*\^\s*([-+]?\d{1,2}))?"
    r"(?:\s*(%|Gbit/s|Mbit/s|kbit/s|bit/s|Gbps|Mbps|kbps|bps|GHz|MHz|kHz|Hz|GΩ|MΩ|kΩ|Ω|ohm|km|cm|mm|μm|µm|m/s|m\b|kV|mV|V\b|mA|μA|µA|A\b|kW|mW|W\b|ms|μs|µs|us|ns|ps|s\b|dBm|dB|bit\b|byte\b|năm|tháng|ngày|giờ|phút|giây))?",
    re.IGNORECASE,
)


def _parse_general_number(
    raw: str,
    unit_raw: str = "",
    text_has_comma_decimal: bool = False,
) -> Optional[float]:
    s = (raw or "").strip()
    if not s:
        return None
    # Dấu chấm phân tách hàng nghìn kiểu Việt/Châu Âu (`300.000.000` hoặc `45.000 bit/s`, KHÔNG đụng `0.0075`!)
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3}){2,}", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"[-+]?[1-9]\d{0,2}\.\d{3}", s) and (
        s.endswith(".000")
        or unit_raw.lower() in _THOUSANDS_DISCRETE_UNITS
        or text_has_comma_decimal
    ):
        s = s.replace(".", "")
    else:
        s = s.replace(",", ".")
    try:
        v = float(s)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except ValueError:
        return None


def _extract_numeric_quantities_detailed(text: str) -> List[Tuple[float, float, str]]:
    """Trả về danh sách `(raw_value, si_scaled_value, unit_lower)` chuẩn xác (bảo vệ hàng nghìn & chỉ số biến)."""
    if not text:
        return []
    # Loại bỏ chỉ số biến dính số (`n_1`, `E_2`, `T_3.5`, `C_1`) và chuỗi nhị phân dài (`01111101`) khỏi parser số thực!
    cleaned = re.sub(r"\b[A-Za-zηεμΩ]_[A-Za-z0-9.]+", " VAR ", text)
    cleaned = re.sub(r"\b0x[0-9a-fA-F]+\b", " HEX ", cleaned)
    cleaned = re.sub(r"\b[01]{5,}\b", " BIN ", cleaned)
    text_has_comma_dec = bool(re.search(r"\d,\d+", cleaned))
    out: List[Tuple[float, float, str]] = []
    for m in _NUM_QUANTITY_RE.finditer(cleaned):
        unit_raw = (m.group(5) or "").strip().lower()
        base = _parse_general_number(
            m.group(1),
            unit_raw=unit_raw,
            text_has_comma_decimal=text_has_comma_dec,
        )
        if base is None:
            continue
        exp_sci = m.group(2) or m.group(3)
        exp_pow = m.group(4)
        if exp_sci is not None:
            val = base * (10.0 ** int(exp_sci))
        elif exp_pow is not None:
            if abs(int(exp_pow)) > 18:
                continue
            val = base ** int(exp_pow)
        else:
            val = base
        scale = _SI_UNIT_SCALE_MAP.get(unit_raw, 1.0)
        si_val = val * scale
        if not math.isnan(si_val) and not math.isinf(si_val):
            out.append((val, si_val, unit_raw))
    return out


def extract_numeric_quantities(text: str) -> List[Tuple[float, float]]:
    """
    Trích xuất toàn bộ đại lượng số từ văn bản toán/kỹ thuật, trả về danh sách cặp `(raw_value, si_scaled_value)`:
      - Chuẩn hóa `,` -> `.`, phân tách hàng nghìn `45.000` / `300.000.000`, ký hiệu khoa học `a × 10^k`, `10^k`, `1e-6`.
      - Quy đổi hệ số đơn vị SI (`k=10^3, M=10^6, G=10^9, m=10^-3, μ=10^-6, %=10^-2`, `phút/giờ/ngày`).
    """
    return [(r, s) for r, s, _ in _extract_numeric_quantities_detailed(text)]


def _numbers_match_rel(a: float, b: float, rel_tol: float = 0.015) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b), 1e-15)
    return (abs(a - b) / denom) < rel_tol


def _pair_relative_error(
    o_raw: float,
    o_si: float,
    o_unit: str,
    t_raw: float,
    t_si: float,
    t_unit: str,
) -> Tuple[float, int]:
    """
    Tính `(rel_error, scale_penalty)` giữa 1 số trong phương án và 1 số tính được:
      - `scale_penalty = 0` khi khớp đúng hệ đơn vị (hoặc tỷ lệ `0..1` khớp `o_si` của `%`).
      - `scale_penalty = 1` khi chỉ khớp số thô `o_raw == t_raw` khác quy ước `%` (tránh `0,9852%` thắng nhầm `98,52%`).
      - Bảo vệ phân biệt lệch bậc độ lớn (`0.0075` vs `0.0750` -> sai số 90% >> 1.5%).
    """
    def _err(a: float, b: float) -> float:
        return abs(a - b) / max(abs(a), abs(b), 1e-15)

    # Cả hai đều cùng đơn vị `%` hoặc cả hai đều có đơn vị SI tường minh
    if o_unit == "%" and t_unit == "%":
        return _err(o_si, t_si), 0
    if o_unit == "%" and not t_unit:
        e_si = _err(o_si, t_raw)
        e_raw = _err(o_raw, t_raw)
        # Nếu giá trị Python nằm trong (0, 1.05] (tỷ lệ không đơn vị, VD 0.9852 hoặc 1.0), ưu tiên so với o_si (`98.52%` -> 0.9852)!
        if 0.0 <= t_raw <= 1.05:
            return (e_si, 0) if e_si <= e_raw else (e_raw, 1)
        return (e_raw, 0) if e_raw <= e_si else (e_si, 1)
    if t_unit == "%" and not o_unit:
        e_si = _err(o_raw, t_si)
        e_raw = _err(o_raw, t_raw)
        return (e_si, 0) if e_si <= e_raw else (e_raw, 1)

    cands = [
        (_err(o_si, t_si), 0),
        (_err(o_raw, t_raw), 0 if (o_unit == t_unit or not o_unit or not t_unit) else 1),
        (_err(o_si, t_raw), 0 if not t_unit else 1),
        (_err(o_raw, t_si), 0 if not o_unit else 1),
    ]
    cands.sort(key=lambda x: (x[0] > 0.015, x[1], x[0]))
    return cands[0]


def align_answer_with_options_numerically(
    computed_values: List[float],
    options: Dict[str, str],
    computed_text: str = "",
    rel_tol: float = 0.015,
    computed_tokens: Optional[List[str]] = None,
) -> Optional[Tuple[str, str]]:
    """
    Phần 2.2.3 — Đối chiếu Số học & Rời rạc Tất định (Deterministic Numeric Alignment — ZERO hardcoding):
      - Tập hợp các giá trị số (và chuỗi nhị phân/hex rời rạc nếu có) từ Python Sandbox và/hoặc `KET_QUA:`.
      - Quy đổi `,` -> `.`, hàng nghìn `45.000`, hệ số SI/`%` về cùng hệ quy chiếu, bảo vệ lệch hàng thập phân (`0.0075` vs `0.0750`).
      - So khớp 1-đối-1 toàn bộ các đại lượng trong từng phương án A/B/C/D với dung sai làm tròn `< 1.5%`.
      - Nếu duy nhất 1 phương án khớp trọn vẹn -> trả về `(letter, explanation)` để chốt cứng!
    """
    if not options:
        return None

    # Ưu tiên 1: Đối chiếu chính xác chuỗi rời rạc nhị phân / hex (CRC, XOR, bit-stuffing, đổi cơ số)
    clean_tokens = [
        t.strip().lower()
        for t in (computed_tokens or [])
        if re.fullmatch(r"(?:0x[0-9a-fA-F]{2,}|[01]{4,})", t.strip())
    ]
    if clean_tokens:
        tok_matches: List[str] = []
        for letter in ("A", "B", "C", "D"):
            opt_txt = options.get(letter, "")
            if not opt_txt:
                continue
            opt_toks = {
                m.group(0).lower()
                for m in re.finditer(r"(?:0x[0-9a-fA-F]{2,}|\b[01]{4,}\b)", opt_txt)
            }
            if opt_toks and any(ct in opt_toks for ct in clean_tokens):
                # Bảo đảm toàn bộ chuỗi bit/hex trong phương án khớp với tập tính được
                if opt_toks.issubset(set(clean_tokens)) or len(opt_toks) == 1:
                    tok_matches.append(letter)
        if len(tok_matches) == 1:
            wl = tok_matches[0]
            return (
                wl,
                f"Đối chiếu rời rạc Python Sandbox khớp chính xác phương án {wl} ({', '.join(clean_tokens[:2])}).",
            )

    target_triples: List[Tuple[float, float, str]] = []
    if computed_text:
        target_triples.extend(_extract_numeric_quantities_detailed(computed_text))
    for v in computed_values:
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v) and not math.isinf(v):
            fv = float(v)
            target_triples.append((fv, fv, ""))

    if not target_triples:
        return None

    # Khử trùng lặp mục tiêu giống hệt nhau (giữ nguyên bản có đơn vị tường minh nếu trùng)
    dedup_targets: List[Tuple[float, float, str]] = []
    for raw_t, si_t, u_t in target_triples:
        if not any(
            _numbers_match_rel(si_t, x_si, 0.0005)
            and _numbers_match_rel(raw_t, x_raw, 0.0005)
            and u_t == x_u
            for x_raw, x_si, x_u in dedup_targets
        ):
            dedup_targets.append((raw_t, si_t, u_t))

    matched_letters: List[Tuple[str, int, int, float]] = []
    for letter in ("A", "B", "C", "D"):
        opt_txt = options.get(letter, "")
        if not opt_txt:
            continue
        opt_triples = _extract_numeric_quantities_detailed(opt_txt)
        if not opt_triples:
            continue

        # Khớp 1-đối-1 (nếu phương án có >= 2 số, yêu cầu mỗi số trong phương án khớp 1 giá trị trong tập kết quả!)
        hits = 0
        total_penalty = 0
        max_err = 0.0
        used_target_idxs: set[int] = set()
        for o_raw, o_si, o_unit in opt_triples:
            best_t_idx = -1
            best_err = 1e9
            best_pen = 9
            for ti, (t_raw, t_si, t_unit) in enumerate(dedup_targets):
                err, pen = _pair_relative_error(o_raw, o_si, o_unit, t_raw, t_si, t_unit)
                if err < rel_tol:
                    # Ưu tiên target chưa dùng trước, sau đó penalty thấp, rồi sai số nhỏ
                    reuse_pen = 1 if (ti in used_target_idxs and len(dedup_targets) >= len(opt_triples)) else 0
                    key_cur = (reuse_pen, pen, err)
                    key_best = (
                        1 if (best_t_idx in used_target_idxs and len(dedup_targets) >= len(opt_triples)) else 0,
                        best_pen,
                        best_err,
                    )
                    if best_t_idx == -1 or key_cur < key_best:
                        best_t_idx = ti
                        best_err = err
                        best_pen = pen
            if best_t_idx != -1:
                hits += 1
                total_penalty += best_pen
                used_target_idxs.add(best_t_idx)
                if best_err > max_err:
                    max_err = best_err

        # Yêu cầu MỌI đại lượng số trong phương án đều khớp trọn vẹn (bảo vệ cặp/bộ 3 như `(a, U_SW, U_GBN)`)
        if hits == len(opt_triples) and hits >= 1:
            matched_letters.append((letter, hits, total_penalty, max_err))

    if len(matched_letters) == 1:
        win_letter, n_hits, _, err = matched_letters[0]
        return (
            win_letter,
            f"Đối chiếu số học tất định khớp trọn vẹn phương án {win_letter} ({n_hits} đại lượng, sai số {err * 100:.2f}% < {rel_tol * 100:.1f}%).",
        )
    # Nếu có > 1 ứng viên cùng lọt ngưỡng rộng (< rel_tol):
    #   1) Ưu tiên ứng viên duy nhất khớp đúng hệ đơn vị (`scale_penalty == 0`).
    #   2) Nếu nhiều phương án nhiễu cố tình đặt sát nhau (VD 98,52% vs 99,25% vs 100%), chọn phương án
    #      khớp sát tuyệt đối hơn hẳn (best_err <= 0.25% và second_err >= max(best_err * 3, 0.5%)).
    if len(matched_letters) > 1:
        zero_pen = [m for m in matched_letters if m[2] == 0]
        if len(zero_pen) == 1:
            win_letter, n_hits, _, err = zero_pen[0]
            return (
                win_letter,
                f"Đối chiếu số học tất định (đúng hệ đơn vị) khớp phương án {win_letter} ({n_hits} đại lượng, sai số {err * 100:.2f}%).",
            )
        ranked_m = sorted(zero_pen if zero_pen else matched_letters, key=lambda x: (x[2], x[3], -x[1]))
        b_l, b_hits, b_pen, b_err = ranked_m[0]
        _, _, s_pen, s_err = ranked_m[1]
        if (b_pen < s_pen) or (
            b_err <= 0.003 and s_err >= max(b_err * 3.0, 0.005)
        ) or (
            b_err <= 0.005 and s_err >= max(b_err * 4.0, 0.01)
        ):
            return (
                b_l,
                f"Đối chiếu số học tất định khớp chính xác vượt trội phương án {b_l} ({b_hits} đại lượng, sai số {b_err * 100:.2f}% vs kế tiếp {s_err * 100:.2f}%).",
            )

    # Trường hợp giáo trình làm tròn số nguyên (sai số 1.5%–3%) nhưng phương án gần nhất bỏ xa mọi phương án khác (>= 5x)
    if not matched_letters and rel_tol <= 0.02:
        loose_candidates: List[Tuple[str, int, float]] = []
        for letter in ("A", "B", "C", "D"):
            opt_txt = options.get(letter, "")
            if not opt_txt:
                continue
            opt_triples = _extract_numeric_quantities_detailed(opt_txt)
            if not opt_triples:
                continue
            max_err = 0.0
            for o_raw, o_si, o_unit in opt_triples:
                per_val_best = min(
                    _pair_relative_error(o_raw, o_si, o_unit, t_raw, t_si, t_unit)[0]
                    for t_raw, t_si, t_unit in dedup_targets
                )
                if per_val_best > max_err:
                    max_err = per_val_best
            loose_candidates.append((letter, len(opt_triples), max_err))
        loose_candidates.sort(key=lambda x: x[2])
        if len(loose_candidates) >= 2:
            best_l, best_n, best_e = loose_candidates[0]
            second_e = loose_candidates[1][2]
            if best_e <= 0.03 and second_e >= max(best_e * 5.0, 0.15):
                return (
                    best_l,
                    f"Đối chiếu số học tất định khớp làm tròn phương án {best_l} ({best_n} đại lượng, sai số {best_e * 100:.2f}%, vượt xa phương án kế {second_e * 100:.1f}%).",
                )
    return None


def safe_eval_math_expression(expr: str, max_len: int = 180) -> Optional[float]:
    """
    Tính toán biểu thức số học / bitwise Python trong sandbox AST thuần (+0.000B tham số):
      - Chỉ cho phép hằng số, toán tử số học/bitwise cơ bản và các hàm `math.*` trong whitelist.
      - Tuyệt đối cấm `import`, truy cập file/network/thuộc tính lạ, và giới hạn số mũ tránh treo CPU.
    """
    if not expr or not isinstance(expr, str):
        return None
    cleaned = expr.strip()
    if not cleaned or len(cleaned) > max_len:
        return None
    # Bóc phần sau dấu `=` nếu LLM viết `result = ...`
    if "=" in cleaned and "==" not in cleaned:
        cleaned = cleaned.split("=")[-1].strip()
    cleaned = cleaned.replace("×", "*").replace("·", "*").replace("−", "-").replace("–", "-")
    # Chuyển `10^6` -> `10**6` khi không phải bitwise XOR hai số nguyên kiểu hex
    if "0x" not in cleaned.lower():
        cleaned = re.sub(r"(?<=[\d\)])\s*\^\s*(?=[-+\d\(])", "**", cleaned)

    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    node_count = 0

    def _eval_node(node: ast.AST) -> float | int:
        nonlocal node_count
        node_count += 1
        if node_count > 64:
            raise ValueError("Expression too complex")
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.id]
            raise ValueError(f"Disallowed name: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            val = _eval_node(node.operand)
            if isinstance(node.op, ast.Invert):
                return int(_SAFE_UNARY_OPS[type(node.op)](int(val)))
            return _SAFE_UNARY_OPS[type(node.op)](val)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow) and abs(float(right)) > 1000:
                raise ValueError("Exponent out of safe bounds")
            if isinstance(node.op, (ast.BitXor, ast.BitAnd, ast.BitOr, ast.LShift, ast.RShift)):
                return int(_SAFE_BIN_OPS[type(node.op)](int(left), int(right)))
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call):
            fn_name: Optional[str] = None
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"
            ):
                fn_name = node.func.attr
            if fn_name in _SAFE_MATH_FUNCS and not node.keywords:
                args = [_eval_node(a) for a in node.args]
                return _SAFE_MATH_FUNCS[fn_name](*args)
            raise ValueError(f"Disallowed call: {fn_name}")
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    try:
        res = _eval_node(tree)
        val = float(res)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    except Exception:
        return None


# ==============================================================================
# 3. QUERY DECOMPOSITION (TÁCH TRUY VẤN CHO CÂU HỎI SO SÁNH / ĐA THỰC THỂ)
# ==============================================================================

def decompose_query(
    question: str,
    options: Optional[Dict[str, str]] = None,
    max_subqueries: int = 3,
    question_mode: str = "single_choice",
) -> List[str]:
    """
    Phân rã câu hỏi phức hợp thành các truy vấn phụ gọn nhẹ khi phát hiện:
      - Câu hỏi Chọn nhiều đáp án (`multi_choice`): tạo truy vấn nhận thức phương án (Option-Aware)
        cho từng nhóm phương án A/B/C/D để bảo đảm phủ đủ bằng chứng mọi thành phần!
      - Câu hỏi so sánh / phân biệt (COMPARISON_PROTOCOL) hoặc phủ định (NEGATIVE_ELIMINATION).
      - Hoặc chính câu hỏi đề cập >= 2 giao thức/chuẩn truyền dẫn/thiết bị mạng khác nhau.
    Không phân rã tràn lan theo phương án nhiễu cho câu `single_choice` để giữ tốc độ cực nhanh.
    """
    q_core = question.strip()
    if len(q_core) > 150:
        q_core = q_core[:150]

    # Nhánh Option-Aware Retrieval chuyên dụng cho câu Chọn nhiều đáp án (multi_choice)
    if question_mode == "multi_choice" and options:
        opt_subqueries: List[str] = []
        # Ưu tiên truy vấn từng phương án ghép với trọng tâm câu hỏi
        for letter in ("A", "B", "C", "D"):
            val = str(options.get(letter, "")).strip()
            if val:
                opt_subqueries.append(f"{q_core} | {val[:120]}")
        # Thêm 1 truy vấn thực thể tổng hợp nếu có >= 2 thực thể kỹ thuật
        _, all_ents = classify_question_type(question, options)
        if len(all_ents) >= 2:
            opt_subqueries.insert(0, f"{' '.join(all_ents[:5])} {q_core[:100]}")
        return opt_subqueries[: max(max_subqueries, 4)]

    q_type, all_entities = classify_question_type(question, options)
    q_entities = extract_technical_entities(question)
    q_decomp = [e for e in q_entities if e in DECOMPOSABLE_ENTITIES]
    all_decomp = [e for e in all_entities if e in DECOMPOSABLE_ENTITIES]

    if q_type not in {"COMPARISON_PROTOCOL", "NEGATIVE_ELIMINATION"} and len(q_decomp) < 2:
        return []

    target_ents = q_decomp if len(q_decomp) >= 2 else all_decomp
    if not target_ents:
        return []

    subqueries: List[str] = []
    # 1. Truy vấn thẳng vào Ma trận so sánh tổng hợp
    if len(target_ents) >= 2:
        joined_ents = " ".join(target_ents[:4])
        subqueries.append(f"Ma trận so sánh {joined_ents} đặc trưng thông số kỹ thuật")

    # 2. Tách trọng tâm ngắn cho các thực thể tiêu biểu kết hợp lõi câu hỏi
    for ent in target_ents[: max(0, max_subqueries - len(subqueries))]:
        subqueries.append(f"{ent}: {q_core}")

    return subqueries[:max_subqueries]


# ==============================================================================
# 4. NEIGHBOR CHUNK EXPANSION (±1 CÙNG TÀI LIỆU & CÙNG MỤC)
# ==============================================================================

def expand_chunks_with_neighbors(
    reranked_chunks: List[Dict[str, Any]],
    all_chunks: List[Dict[str, Any]],
    max_expand_top: int = 2,
    max_neighbor_chars: int = 420,
) -> List[Dict[str, Any]]:
    """
    Mở rộng ngữ cảnh liền kề (±1) cho Top-N đoạn điểm cao nhất (chỉ ghép cùng tài liệu & cùng mục,
    không ghép lặp đoạn đã nằm sẵn trong danh sách Top-K).
    Giúp bảo toàn 100% tiêu đề bảng, điều kiện công thức hoặc phần giải thích bị cắt giữa 2 trang.
    """
    if not reranked_chunks or not all_chunks:
        return reranked_chunks

    selected_ids = {int(c["chunk_id"]) for c in reranked_chunks}
    by_id = {int(c["chunk_id"]): c for c in all_chunks}

    def _strip_header(raw: str) -> str:
        lines = raw.splitlines()
        if lines and lines[0].startswith("[Tài liệu:"):
            return "\n".join(lines[1:]).strip()
        return raw.strip()

    expanded_out: List[Dict[str, Any]] = []
    for idx, ch in enumerate(reranked_chunks):
        ch_copy = dict(ch)
        if idx >= max_expand_top:
            expanded_out.append(ch_copy)
            continue

        # Không cần mở rộng các đoạn từ Ma trận so sánh tổng hợp (đã tự đầy đủ từng bảng)
        if ch_copy.get("is_reference_matrix"):
            expanded_out.append(ch_copy)
            continue

        prev_id = ch_copy.get("prev_chunk_id")
        next_id = ch_copy.get("next_chunk_id")
        add_parts_before: List[str] = []
        add_parts_after: List[str] = []

        if prev_id is not None and prev_id not in selected_ids and prev_id in by_id:
            prev_ch = by_id[prev_id]
            if prev_ch.get("source") == ch_copy.get("source") and prev_ch.get("section") == ch_copy.get("section"):
                prev_body = _strip_header(prev_ch["text"])
                if prev_body:
                    snippet = prev_body[-max_neighbor_chars:]
                    if len(prev_body) > max_neighbor_chars:
                        snippet = "..." + snippet
                    add_parts_before.append(snippet)

        if next_id is not None and next_id not in selected_ids and next_id in by_id:
            next_ch = by_id[next_id]
            if next_ch.get("source") == ch_copy.get("source") and next_ch.get("section") == ch_copy.get("section"):
                next_body = _strip_header(next_ch["text"])
                if next_body:
                    snippet = next_body[:max_neighbor_chars]
                    if len(next_body) > max_neighbor_chars:
                        snippet = snippet + "..."
                    add_parts_after.append(snippet)

        if add_parts_before or add_parts_after:
            orig_lines = ch_copy["text"].splitlines()
            if orig_lines and orig_lines[0].startswith("[Tài liệu:"):
                header = orig_lines[0]
                body = "\n".join(orig_lines[1:]).strip()
            else:
                header = ""
                body = ch_copy["text"].strip()

            merged_sections = []
            if add_parts_before:
                merged_sections.append("[Đoạn liền trước] " + " ".join(add_parts_before))
            merged_sections.append(body)
            if add_parts_after:
                merged_sections.append("[Đoạn liền sau] " + " ".join(add_parts_after))

            merged_text = "\n".join(merged_sections)
            ch_copy["text"] = f"{header}\n{merged_text}" if header else merged_text
            ch_copy["neighbor_expanded"] = True

        expanded_out.append(ch_copy)

    return expanded_out


# ==============================================================================
# 5. KEYWORD-TO-CHUNK RETRIEVAL TRACER & FEEDBACK LOG (0 THAM SỐ, KHÔNG CACHE ĐÁP ÁN)
# ==============================================================================

_TRACE_STOPWORDS = {
    "trong", "cua", "cho", "khi", "nao", "sau", "day", "duoi", "la", "cac", "nhung",
    "mot", "hai", "ba", "bon", "hay", "hoac", "voi", "ve", "bang", "tu", "den",
    "khong", "phai", "dung", "sai", "dap", "an", "cau", "hoi", "chon", "nhieu",
    "phuong", "theo", "nhu", "the", "nao", "co", "duoc", "su", "dung", "gia", "tri",
    "bao", "nhieu", "bieu", "phat", "nhan", "dinh", "giua", "va", "tai", "lieu",
}


def extract_trace_keywords(
    question: str,
    options: Optional[Dict[str, str]] = None,
    max_keywords: int = 8,
) -> List[str]:
    """
    Trích xuất bộ từ khóa kỹ thuật chuẩn hóa (thực thể chuẩn + mã kỹ thuật/bảng/cụm token đặc trưng)
    phục vụ Keyword-to-Chunk Trace. Tuyệt đối KHÔNG chứa đáp án hay con số tính toán cụ thể.
    """
    opts_text = " ".join(str(v) for v in (options or {}).values() if v)
    combined = f"{question}\n{opts_text}"

    keywords: List[str] = []
    seen = set()

    # 1. Thực thể kỹ thuật chuẩn hóa từ từ điển chuyên ngành
    for ent in extract_technical_entities(combined, max_entities=6):
        norm_e = strip_accents(ent).lower().strip()
        if norm_e and norm_e not in seen:
            seen.add(norm_e)
            keywords.append(norm_e)

    # 2. Tham chiếu Bảng/Hình hoặc thuật ngữ kỹ thuật viết tắt / mã chuẩn
    for ref in _TABLE_FIG_RE.findall(question or ""):
        norm_r = strip_accents(ref).lower().strip()
        if norm_r and norm_r not in seen:
            seen.add(norm_r)
            keywords.append(norm_r)

    # 3. Token kỹ thuật giàu ngữ nghĩa từ câu hỏi (bỏ số thuần túy để chống bẫy đổi số liệu!)
    for tok in tokenize_technical_text(question or ""):
        clean_tok = strip_accents(tok).lower().strip()
        if len(clean_tok) < 3 or clean_tok in _TRACE_STOPWORDS:
            continue
        if clean_tok.isdigit() or re.fullmatch(r"[\d.,]+", clean_tok):
            continue
        if clean_tok not in seen:
            seen.add(clean_tok)
            keywords.append(clean_tok)
        if len(keywords) >= max_keywords:
            break

    return keywords[:max_keywords]


class KeywordChunkTracer:
    """
    Lưu vết an toàn (Từ khóa kỹ thuật chuẩn hóa -> Top winning chunk_ids) trong `data/learned_keywords.json`.
    NGUYÊN TẮC AN TOÀN:
      - Tuyệt đối KHÔNG lưu/cache đáp án trắc nghiệm (A/B/C/D).
      - Chỉ cộng nhẹ điểm ứng viên trước Cross-Encoder Rerank để LLM luôn đọc lại sách và tính toán mới 100%.
      - Thread-safe, ghi nguyên tử, giới hạn số mục `max_entries`, hỗ trợ cờ `read_only` cho Docker thi đấu.
    """

    def __init__(
        self,
        file_path: str | Path = "data/learned_keywords.json",
        enabled: bool = True,
        read_only: bool = False,
        max_entries: int = 500,
    ) -> None:
        self.file_path = resolve_path(file_path)
        self.enabled = bool(enabled)
        env_ro = os.environ.get("NOVAFLARE_READONLY", "").strip().lower() in {"1", "true", "yes"}
        self.read_only = bool(read_only) or env_ro
        self.max_entries = max(20, int(max_entries))
        self._lock = threading.Lock()
        self._store: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.enabled or not self.file_path.exists():
            return
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                entries = raw.get("keywords", raw)
                if isinstance(entries, dict):
                    self._store = {
                        str(k): v for k, v in entries.items() if isinstance(v, dict)
                    }
        except Exception:
            self._store = {}

    def _save_locked(self) -> None:
        if self.read_only or not self.enabled:
            return
        # Giữ tối đa max_entries mục được sử dụng nhiều/gần nhất
        if len(self._store) > self.max_entries:
            sorted_keys = sorted(
                self._store.keys(),
                key=lambda k: (
                    int(self._store[k].get("hits", 1)),
                    str(self._store[k].get("updated_at", "")),
                ),
                reverse=True,
            )[: self.max_entries]
            self._store = {k: self._store[k] for k in sorted_keys}

        payload = {
            "schema_version": 1,
            "note": "Keyword-to-Chunk retrieval trace ONLY (never caches answers).",
            "total_keywords": len(self._store),
            "keywords": self._store,
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        try:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file_path.with_suffix(".json.tmp")
            tmp.write_text(serialized, encoding="utf-8")
            tmp.replace(self.file_path)
        except OSError:
            # Fallback an toàn sang /tmp nếu thư mục code trong Docker được gắn read-only (:ro)
            try:
                fb_dir = Path(tempfile.gettempdir()) / "novaflare_runtime"
                fb_dir.mkdir(parents=True, exist_ok=True)
                fb_path = fb_dir / self.file_path.name
                fb_tmp = fb_path.with_suffix(".json.tmp")
                fb_tmp.write_text(serialized, encoding="utf-8")
                fb_tmp.replace(fb_path)
            except OSError:
                pass

    def lookup_boosted_chunks(
        self,
        question: str,
        options: Optional[Dict[str, str]] = None,
        max_chunks: int = 6,
    ) -> Dict[int, float]:
        """Trả về map {chunk_id: boost_strength (0..1)} cho các chunk khớp từ khóa đã học."""
        if not self.enabled or not self._store:
            return {}
        kws = extract_trace_keywords(question, options=options)
        if not kws:
            return {}

        scores: Dict[int, float] = {}
        with self._lock:
            for kw in kws:
                entry = self._store.get(kw)
                if not entry:
                    continue
                cids = entry.get("chunk_ids", [])
                for rank, cid in enumerate(cids[:4]):
                    try:
                        cid_int = int(cid)
                    except (TypeError, ValueError):
                        continue
                    if cid_int < 0:
                        continue
                    # Ưu tiên chunk đứng đầu vết, giảm dần theo hạng
                    scores[cid_int] = scores.get(cid_int, 0.0) + (1.0 / (rank + 1.0))

        if not scores:
            return {}
        max_s = max(scores.values()) or 1.0
        top_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max_chunks]
        return {cid: round(val / max_s, 4) for cid, val in top_items}

    def record_trace(
        self,
        question: str,
        chunk_ids: List[int],
        options: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Ghi nhận vết (từ khóa chuẩn hóa -> top winning chunk_ids)."""
        if not self.enabled:
            return {"saved": False, "reason": "disabled", "keywords": []}
        if self.read_only:
            return {"saved": False, "reason": "read_only", "keywords": []}

        valid_cids: List[int] = []
        for cid in chunk_ids:
            try:
                ci = int(cid)
                if ci >= 0 and ci not in valid_cids:
                    valid_cids.append(ci)
            except (TypeError, ValueError):
                continue
        valid_cids = valid_cids[:4]
        if not valid_cids:
            return {"saved": False, "reason": "no_valid_chunks", "keywords": []}

        kws = extract_trace_keywords(question, options=options)
        if not kws:
            return {"saved": False, "reason": "no_keywords", "keywords": []}

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            for kw in kws:
                existing = self._store.get(kw)
                if existing:
                    merged_cids = list(valid_cids)
                    for old_cid in existing.get("chunk_ids", []):
                        if old_cid not in merged_cids:
                            merged_cids.append(old_cid)
                    existing["chunk_ids"] = merged_cids[:6]
                    existing["hits"] = int(existing.get("hits", 1)) + 1
                    existing["updated_at"] = now_iso
                else:
                    self._store[kw] = {
                        "chunk_ids": valid_cids,
                        "hits": 1,
                        "updated_at": now_iso,
                    }
            self._save_locked()

        return {"saved": True, "keywords": kws, "chunk_ids": valid_cids, "total_keywords": len(self._store)}


_FEEDBACK_LOCK = threading.Lock()


def append_feedback_entry(
    entry: Dict[str, Any],
    feedback_file: str | Path = "data/feedback_review.jsonl",
    read_only: bool = False,
) -> Dict[str, Any]:
    """Ghi nhật ký phản hồi có kiểm duyệt (JSONL) — tự fallback sang `/tmp` nếu volume `:ro`."""
    env_ro = os.environ.get("NOVAFLARE_READONLY", "").strip().lower() in {"1", "true", "yes"}
    if read_only or env_ro:
        return {"saved": False, "reason": "read_only", "path": str(resolve_path(feedback_file))}
    target = resolve_path(feedback_file)
    record = dict(entry)
    record.setdefault(
        "timestamp",
        datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    )
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _FEEDBACK_LOCK:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as f:
                f.write(line)
            return {"saved": True, "path": str(target)}
        except OSError:
            try:
                fb_dir = Path(tempfile.gettempdir()) / "novaflare_runtime"
                fb_dir.mkdir(parents=True, exist_ok=True)
                fb_target = fb_dir / target.name
                with fb_target.open("a", encoding="utf-8") as f:
                    f.write(line)
                return {"saved": True, "path": str(fb_target), "fallback_tmp": True}
            except OSError as err:
                return {"saved": False, "reason": f"os_error: {err}", "path": str(target)}
