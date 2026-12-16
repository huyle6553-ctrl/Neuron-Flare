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
    r"(?:chọn(?:\s+đúng|\s+chính\s+xác|\s+ra)?\s+|có\s+(?:đúng\s+)?|select(?:\s+exactly)?\s+|choose(?:\s+exactly)?\s+)"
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
    r"default\s+gateway|tê\s+liệt|xung\s+đột|nhiễu)\b",
    re.IGNORECASE,
)


def classify_question_type(
    question: str, options: Optional[Dict[str, str]] = None
) -> Tuple[str, List[str]]:
    """
    Phân loại câu hỏi trắc nghiệm thành 1 trong 5 nhóm chiến lược và trả về kèm danh sách thực thể:
      - NEGATIVE_ELIMINATION : Câu hỏi phủ định / loại trừ (cảnh báo đảo cực logic!)
      - CALCULATION_FORMULA  : Công thức, tính giá trị số cụ thể (ưu tiên trước so sánh chung khi có tính toán!)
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
    # Ưu tiên Công thức & Số liệu lên trước So sánh đa giao thức khi câu hỏi yêu cầu tính giá trị số cụ thể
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
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}
_SAFE_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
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


def safe_exec_math_script(
    code: str,
    timeout_sec: float = 0.5,
    max_nodes: int = 256,
) -> Optional[Dict[str, Any]]:
    """
    Sandbox thực thi kịch bản toán học Python 1–10 dòng cô lập 100% bằng trình diễn giải AST thuần (+0.000B):
      - Chỉ cho phép gán biến (`x = ...`), toán tử số học/bitwise (`+ - * / // % ** ^ & | << >>`),
        hằng số/hàm `math.*` và `min/max/abs/round/pow/sum` trong whitelist.
      - TUYỆT ĐỐI cấm `import`, `open`, truy cập thuộc tính ngoài `math.*`, vòng lặp, lambda, dunder.
      - Áp đặt giới hạn số nút AST (`<= 256`) và thời gian thực thi (`<= 0.5s`).
      - Trả về `{"vars": {tên_biến: float}, "results": [float, ...], "final_value": float | None}`.
    """
    import time as _time

    if not code or not isinstance(code, str):
        return None

    # Làm sạch markdown code fence & chuẩn hóa dấu toán học cơ bản
    lines_clean: List[str] = []
    for raw_ln in code.replace("\r\n", "\n").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#") or ln.startswith("```"):
            continue
        if re.match(r"^(?:import|from)\s+math\b", ln):
            continue
        if re.match(r"^(?:import|from)\s+", ln):
            return None
        ln = ln.replace("×", "*").replace("·", "*").replace("−", "-").replace("–", "-")
        # Bóc lời gọi `print(...)` thành biểu thức thuần để lấy giá trị
        m_pr = re.match(r"^print\s*\((.+)\)$", ln)
        if m_pr:
            ln = m_pr.group(1).strip()
        if "0x" not in ln.lower() and "^" in ln and "xor" not in code.lower():
            ln = re.sub(r"(?<=[\d\)])\s*\^\s*(?=[-+\d\(])", "**", ln)
        lines_clean.append(ln)

    if not lines_clean or len(lines_clean) > 16:
        return None
    script_src = "\n".join(lines_clean)
    if len(script_src) > 1200:
        return None

    try:
        tree = ast.parse(script_src, mode="exec")
    except SyntaxError:
        return None

    deadline = _time.perf_counter() + max(timeout_sec, 0.05)
    node_count = 0
    env: Dict[str, Any] = dict(_SAFE_MATH_CONSTS)
    ordered_values: List[float] = []

    def _check_budget() -> None:
        nonlocal node_count
        node_count += 1
        if node_count > max_nodes:
            raise ValueError("AST node budget exceeded")
        if _time.perf_counter() > deadline:
            raise TimeoutError("Math sandbox timeout")

    def _eval_expr(node: ast.AST) -> Any:
        _check_budget()
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return node.value
            raise ValueError("Disallowed constant type")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("Disallowed dunder")
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Undefined variable: {node.id}")
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _SAFE_MATH_CONSTS
        ):
            return _SAFE_MATH_CONSTS[node.attr]
        if isinstance(node, (ast.Tuple, ast.List)):
            return [_eval_expr(elt) for elt in node.elts]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            val = _eval_expr(node.operand)
            if isinstance(node.op, ast.Invert):
                return int(_SAFE_UNARY_OPS[type(node.op)](int(val)))
            return _SAFE_UNARY_OPS[type(node.op)](val)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_expr(node.left)
            right = _eval_expr(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(float(right)) > 1000:
                    raise ValueError("Exponent out of safe bounds")
            if isinstance(node.op, (ast.BitXor, ast.BitAnd, ast.BitOr, ast.LShift, ast.RShift)):
                if isinstance(node.op, ast.LShift) and abs(int(right)) > 64:
                    raise ValueError("Bit shift out of bounds")
                return int(_SAFE_BIN_OPS[type(node.op)](int(left), int(right)))
            return _SAFE_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.IfExp):
            cond = _eval_expr(node.test)
            return _eval_expr(node.body if cond else node.orelse)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            lv = _eval_expr(node.left)
            rv = _eval_expr(node.comparators[0])
            op = node.ops[0]
            cmp_map = {
                ast.Lt: operator.lt, ast.LtE: operator.le,
                ast.Gt: operator.gt, ast.GtE: operator.ge,
                ast.Eq: operator.eq, ast.NotEq: operator.ne,
            }
            if type(op) in cmp_map:
                return cmp_map[type(op)](lv, rv)
            raise ValueError("Disallowed compare op")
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
                args = [_eval_expr(a) for a in node.args]
                return _SAFE_MATH_FUNCS[fn_name](*args)
            raise ValueError(f"Disallowed call: {fn_name}")
        raise ValueError(f"Disallowed AST expr: {type(node).__name__}")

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

    user_vars: Dict[str, float] = {}
    try:
        for stmt in tree.body:
            _check_budget()
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                val = _eval_expr(stmt.value)
                if isinstance(tgt, ast.Name) and not tgt.id.startswith("__"):
                    env[tgt.id] = val
                    flts = _collect_floats(val)
                    if len(flts) == 1:
                        user_vars[tgt.id] = flts[0]
                    ordered_values.extend(flts)
                elif isinstance(tgt, ast.Tuple) and isinstance(val, list) and len(tgt.elts) == len(val):
                    for sub_t, sub_v in zip(tgt.elts, val):
                        if not isinstance(sub_t, ast.Name) or sub_t.id.startswith("__"):
                            raise ValueError("Disallowed tuple target")
                        env[sub_t.id] = sub_v
                        flts = _collect_floats(sub_v)
                        if len(flts) == 1:
                            user_vars[sub_t.id] = flts[0]
                        ordered_values.extend(flts)
                else:
                    raise ValueError("Disallowed assign target")
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                var_name = stmt.target.id
                if var_name not in env or type(stmt.op) not in _SAFE_BIN_OPS:
                    raise ValueError("Disallowed augassign")
                val = _SAFE_BIN_OPS[type(stmt.op)](env[var_name], _eval_expr(stmt.value))
                env[var_name] = val
                flts = _collect_floats(val)
                if len(flts) == 1:
                    user_vars[var_name] = flts[0]
                ordered_values.extend(flts)
            elif isinstance(stmt, ast.Expr):
                val = _eval_expr(stmt.value)
                ordered_values.extend(_collect_floats(val))
            else:
                raise ValueError(f"Disallowed statement: {type(stmt).__name__}")
    except Exception:
        return None

    if not ordered_values and not user_vars:
        return None
    final_val = ordered_values[-1] if ordered_values else None
    return {
        "vars": user_vars,
        "results": ordered_values,
        "final_value": final_val,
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

_NUM_QUANTITY_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"([-+]?(?:\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,]\d+)?))"
    r"(?:\s*(?:[×x*·]\s*10\s*\^\s*([-+]?\d{1,2})|[eE]([-+]?\d{1,2}))|\s*\^\s*([-+]?\d{1,2}))?"
    r"(?:\s*(%|Gbit/s|Mbit/s|kbit/s|bit/s|Gbps|Mbps|kbps|bps|GHz|MHz|kHz|Hz|GΩ|MΩ|kΩ|Ω|ohm|km|cm|mm|μm|µm|m\b|kV|mV|V\b|mA|μA|µA|A\b|kW|mW|W\b|ms|μs|µs|us|ns|ps|s\b|dBm|dB|năm|tháng|ngày|giờ|phút|giây))?",
    re.IGNORECASE,
)


def _parse_general_number(raw: str) -> Optional[float]:
    s = (raw or "").strip()
    if not s:
        return None
    # Dấu chấm phân tách hàng nghìn kiểu Việt/Châu Âu (`300.000.000` hoặc `1.200.000`)
    if re.fullmatch(r"[-+]?\d{1,3}(?:\.\d{3}){2,}", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", ".")
    try:
        v = float(s)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except ValueError:
        return None


def extract_numeric_quantities(text: str) -> List[Tuple[float, float]]:
    """
    Trích xuất toàn bộ đại lượng số từ văn bản toán/kỹ thuật, trả về danh sách cặp `(raw_value, si_scaled_value)`:
      - Chuẩn hóa `,` -> `.`, phân tách hàng nghìn `300.000.000`, ký hiệu khoa học `a × 10^k`, `10^k`, `1e-6`.
      - Quy đổi hệ số đơn vị SI (`k=10^3, M=10^6, G=10^9, m=10^-3, μ=10^-6, %=10^-2`, `phút/giờ/ngày`).
    """
    if not text:
        return []
    # Loại bỏ chỉ số biến dính số (`n_1`, `E_2`, `T_3.5`, `C_1`) để không trích nhầm chỉ số thành giá trị số!
    cleaned = re.sub(r"\b[A-Za-zηεμΩ]_[A-Za-z0-9.]+", " VAR ", text)
    out: List[Tuple[float, float]] = []
    for m in _NUM_QUANTITY_RE.finditer(cleaned):
        base = _parse_general_number(m.group(1))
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
        unit_raw = (m.group(5) or "").strip().lower()
        scale = _SI_UNIT_SCALE_MAP.get(unit_raw, 1.0)
        si_val = val * scale
        if not math.isnan(si_val) and not math.isinf(si_val):
            out.append((val, si_val))
    return out


def _numbers_match_rel(a: float, b: float, rel_tol: float = 0.01) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b), 1e-15)
    return (abs(a - b) / denom) < rel_tol


def align_answer_with_options_numerically(
    computed_values: List[float],
    options: Dict[str, str],
    computed_text: str = "",
    rel_tol: float = 0.01,
) -> Optional[Tuple[str, str]]:
    """
    Đối chiếu Số học Hậu kiểm tất định (Deterministic Numeric Alignment — ZERO hardcoding):
      - Tập hợp các giá trị số tính được (từ Python Sandbox và/hoặc dòng `KET_QUA:` của CoT).
      - So khớp với đại lượng số (kể cả đã quy đổi đơn vị SI & `%`) trong 4 phương án A/B/C/D với sai số tương đối < 1%.
      - Nếu DUY NHẤT 1 phương án khớp hoàn toàn về mặt số học -> trả về `(letter, explanation)` để tự động chốt đúng!
    """
    target_pairs: List[Tuple[float, float]] = []
    if computed_text:
        target_pairs.extend(extract_numeric_quantities(computed_text))
    for v in computed_values:
        if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v):
            target_pairs.append((float(v), float(v)))

    if not target_pairs or not options:
        return None

    # Khử trùng lặp các giá trị mục tiêu gần giống nhau (< 0.1%)
    dedup_targets: List[Tuple[float, float]] = []
    for raw_t, si_t in target_pairs:
        if not any(_numbers_match_rel(si_t, x_si, 0.001) and _numbers_match_rel(raw_t, x_raw, 0.001) for x_raw, x_si in dedup_targets):
            dedup_targets.append((raw_t, si_t))

    matched_letters: List[Tuple[str, int, float]] = []
    for letter in ("A", "B", "C", "D"):
        opt_txt = options.get(letter, "")
        if not opt_txt:
            continue
        opt_pairs = extract_numeric_quantities(opt_txt)
        if not opt_pairs:
            continue

        # Đếm bao nhiêu số trong phương án khớp (< rel_tol) với tập mục tiêu (so cả raw lẫn SI-scaled!)
        hits = 0
        best_err = 1.0
        for o_raw, o_si in opt_pairs:
            opt_hit = False
            for t_raw, t_si in dedup_targets:
                for a, b in ((o_si, t_si), (o_raw, t_raw), (o_si, t_raw), (o_raw, t_si)):
                    denom = max(abs(a), abs(b), 1e-15)
                    err = abs(a - b) / denom
                    if err < rel_tol:
                        opt_hit = True
                        if err < best_err:
                            best_err = err
            if opt_hit:
                hits += 1

        # Yêu cầu MỌI số chính trong phương án đều khớp (tránh khớp 1 nửa cặp giá trị `(E_1, E_2)` hoặc `(C_max, V_max)`!)
        if hits == len(opt_pairs) and hits >= 1:
            matched_letters.append((letter, hits, best_err))

    if len(matched_letters) == 1:
        win_letter, n_hits, err = matched_letters[0]
        return (
            win_letter,
            f"Đối chiếu số học hậu kiểm khớp tuyệt đối phương án {win_letter} ({n_hits} đại lượng, sai số {err * 100:.2f}% < 1%).",
        )
    # Trường hợp giáo trình làm tròn số nguyên (sai số 1%–3%) nhưng phương án gần nhất bỏ xa mọi phương án khác (>= 5x)
    if not matched_letters and rel_tol <= 0.015:
        loose_candidates: List[Tuple[str, int, float]] = []
        for letter in ("A", "B", "C", "D"):
            opt_txt = options.get(letter, "")
            if not opt_txt:
                continue
            opt_pairs = extract_numeric_quantities(opt_txt)
            if not opt_pairs:
                continue
            max_err = 0.0
            for o_raw, o_si in opt_pairs:
                per_val_best = min(
                    abs(a - b) / max(abs(a), abs(b), 1e-15)
                    for t_raw, t_si in dedup_targets
                    for a, b in ((o_si, t_si), (o_raw, t_raw), (o_si, t_raw), (o_raw, t_si))
                )
                if per_val_best > max_err:
                    max_err = per_val_best
            loose_candidates.append((letter, len(opt_pairs), max_err))
        loose_candidates.sort(key=lambda x: x[2])
        if len(loose_candidates) >= 2:
            best_l, best_n, best_e = loose_candidates[0]
            second_e = loose_candidates[1][2]
            if best_e <= 0.03 and second_e >= max(best_e * 5.0, 0.15):
                return (
                    best_l,
                    f"Đối chiếu số học hậu kiểm khớp làm tròn phương án {best_l} ({best_n} đại lượng, sai số {best_e * 100:.2f}%, vượt xa phương án kế {second_e * 100:.1f}%).",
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
