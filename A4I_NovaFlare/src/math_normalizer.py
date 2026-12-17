"""
Module: src/math_normalizer.py
------------------------------
Tầng 1 — Module Chuẩn hóa Ngôn ngữ & Toán học Tổng quát (+0.000B tham số, 100% Offline CPU).
Áp dụng thống nhất cho 100% đầu vào:
  - Text gõ tay, Ctrl+V text / LaTeX / Markdown / HTML
  - File .docx / .pdf / .txt / .md / .json / .jsonl / .csv / .tsv / .xlsx
  - Kết quả OCR hình ảnh & 2D MathOCR

Bao gồm 3 khối xử lý hoàn toàn tổng quát (ZERO hardcoding):
  1. `clean_raw_markup`: gỡ dấu bao công thức, thẻ HTML/Markdown, lệnh giãn cách LaTeX,
     xử lý số thập phân `{,}`, phân số lồng nhau bằng bộ đếm ngoặc cân bằng,
     chỉ số trên/dưới và bảo toàn ngoặc tập hợp `{...}`.
  2. Ánh xạ đủ 7 nhóm ký tự toán học & khoa học (`LATEX_TO_UNICODE`, `UNICODE_NORMALIZE`).
  3. `normalize_visual_ambiguity`: chuẩn hóa chống trùng lặp thị giác (dấu trừ, `×` vs `x`,
     `·` vs `.`, đồng dạng chữ Hy Lạp hoa -> Latin chuẩn, biến thể ký hiệu Hy Lạp/toán tử).
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# 1. BẢNG ÁNH XẠ ĐẦY ĐỦ 7 NHÓM KÝ TỰ TOÁN HỌC & KHOA HỌC
# ==============================================================================

# Nhóm 1: Chỉ số trên / chỉ số dưới Unicode & phân số ký tự đơn
UNICODE_SUPERSCRIPT_MAP: Dict[str, str] = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁼": "=", "⁽": "(", "⁾": ")",
    "ⁿ": "n", "ⁱ": "i",
}

UNICODE_SUBSCRIPT_MAP: Dict[str, str] = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-", "₌": "=", "₍": "(", "₎": ")",
    "ₐ": "a", "ₑ": "e", "ᵢ": "i", "ⱼ": "j", "ₒ": "o", "ᵣ": "r",
    "ᵤ": "u", "ᵥ": "v", "ₓ": "x", "ₕ": "h",
    "ₖ": "k", "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₚ": "p",
    "ₛ": "s", "ₜ": "t",
}

VULGAR_FRACTION_MAP: Dict[str, str] = {
    "½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4",
    "⅕": "1/5", "⅖": "2/5", "⅗": "3/5", "⅘": "4/5",
    "⅙": "1/6", "⅚": "5/6", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
}

# Bảng ánh xạ LaTeX -> Unicode bao phủ trọn vẹn 7 nhóm ký hiệu Toán học & Khoa học
LATEX_TO_UNICODE: Dict[str, str] = {
    # --- Nhóm 2: Phép toán cơ bản, dấu ngoặc & chấm câu ---
    r"\times": "×",
    r"\cdot": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\mp": "∓",
    r"\percent": "%",
    r"\%": "%",
    r"\permil": "‰",
    r"\textperthousand": "‰",
    r"\textpertenthousand": "‱",
    r"\langle": "⟨",
    r"\rangle": "⟩",
    r"\lceil": "⌈",
    r"\rceil": "⌉",
    r"\lfloor": "⌊",
    r"\rfloor": "⌋",
    r"\Vert": "‖",
    r"\lVert": "‖",
    r"\rVert": "‖",
    r"\|": "‖",
    r"\ldots": "…",
    r"\dots": "…",
    r"\cdots": "⋯",
    r"\vdots": "⋮",
    r"\ddots": "⋱",
    r"\trprime": "‴",
    r"\dprime": "″",
    r"\prime": "′",

    # --- Nhóm 3: Quan hệ so sánh & tương đương ---
    r"\neq": "≠",
    r"\ne": "≠",
    r"\approx": "≈",
    r"\simeq": "≃",
    r"\cong": "≅",
    r"\equiv": "≡",
    r"\nequiv": "≢",
    r"\doteq": "≐",
    r"\triangleq": "≜",
    r"\propto": "∝",
    r"\backsim": "∽",
    r"\sim": "~",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\leqq": "≦",
    r"\geqq": "≧",
    r"\ll": "≪",
    r"\gg": "≫",
    r"\nless": "≮",
    r"\ngtr": "≯",
    r"\nleq": "≰",
    r"\ngeq": "≱",
    r"\lesssim": "≲",
    r"\gtrsim": "≳",

    # --- Nhóm 4: Đại số, giải tích & toán tử lớn ---
    r"\sqrt": "√",
    r"\sum": "∑",
    r"\prod": "∏",
    r"\coprod": "∐",
    r"\infty": "∞",
    r"\longrightarrow": "⟶",
    r"\mapsto": "↦",
    r"\lim": "lim",
    r"\min": "min",
    r"\max": "max",
    r"\sup": "sup",
    r"\inf": "inf",
    r"\log": "log",
    r"\ln": "ln",
    r"\lg": "lg",
    r"\exp": "exp",
    r"\arcsin": "arcsin",
    r"\arccos": "arccos",
    r"\arctan": "arctan",
    r"\sinh": "sinh",
    r"\cosh": "cosh",
    r"\tanh": "tanh",
    r"\sin": "sin",
    r"\cos": "cos",
    r"\tan": "tan",
    r"\cot": "cot",
    r"\sec": "sec",
    r"\csc": "csc",
    r"\det": "det",
    r"\gcd": "gcd",
    r"\arg": "arg",
    r"\bmod": "mod",
    r"\pmod": "mod",
    r"\mod": "mod",
    r"\partial": "∂",
    r"\nabla": "∇",
    r"\iiint": "∭",
    r"\iint": "∬",
    r"\int": "∫",
    r"\oiiint": "∰",
    r"\oiint": "∯",
    r"\oint": "∮",
    r"\circ": "∘",
    r"\oplus": "⊕",
    r"\ominus": "⊖",
    r"\otimes": "⊗",
    r"\oslash": "⊘",
    r"\odot": "⊙",
    r"\star": "⋆",
    r"\ddagger": "‡",
    r"\dagger": "†",

    # --- Nhóm 5: Tập hợp, tập số chuẩn & Logic ---
    r"\notin": "∉",
    r"\in": "∈",
    r"\notni": "∌",
    r"\ni": "∋",
    r"\subsetneq": "⊊",
    r"\supsetneq": "⊋",
    r"\nsubseteq": "⊈",
    r"\nsupseteq": "⊉",
    r"\subseteq": "⊆",
    r"\supseteq": "⊇",
    r"\nsubset": "⊄",
    r"\nsupset": "⊅",
    r"\subset": "⊂",
    r"\supset": "⊃",
    r"\cup": "∪",
    r"\cap": "∩",
    r"\setminus": "∖",
    r"\emptyset": "∅",
    r"\varnothing": "∅",
    r"\wp": "℘",
    r"\mathbb{N}": "ℕ",
    r"\mathbb{Z}": "ℤ",
    r"\mathbb{Q}": "ℚ",
    r"\mathbb{R}": "ℝ",
    r"\mathbb{C}": "ℂ",
    r"\mathbb{P}": "ℙ",
    r"\mathbb{H}": "ℍ",
    r"\mathbb{E}": "𝔼",
    r"\forall": "∀",
    r"\nexists": "∄",
    r"\exists": "∃",
    r"\neg": "¬",
    r"\lnot": "¬",
    r"\veebar": "⊻",
    r"\barwedge": "⊼",
    r"\wedge": "∧",
    r"\land": "∧",
    r"\vee": "∨",
    r"\lor": "∨",
    r"\Leftrightarrow": "⇔",
    r"\iff": "⇔",
    r"\Rightarrow": "⇒",
    r"\implies": "⇒",
    r"\Leftarrow": "⇐",
    r"\leftrightarrow": "↔",
    r"\rightarrow": "→",
    r"\to": "→",
    r"\leftarrow": "←",
    r"\gets": "←",
    r"\vdash": "⊢",
    r"\models": "⊨",
    r"\top": "⊤",
    r"\bot": "⊥",
    r"\therefore": "∴",
    r"\because": "∵",

    # --- Nhóm 6: Hình học & lượng giác ---
    r"^\circ": "°",
    r"\degree": "°",
    r"\deg": "°",
    r"\measuredangle": "∡",
    r"\sphericalangle": "∢",
    r"\angle": "∠",
    r"\perp": "⊥",
    r"\nparallel": "∦",
    r"\parallel": "∥",
    r"\bigtriangleup": "△",
    r"\triangle": "△",
    r"\square": "□",
    r"\Box": "□",
    r"\bigcirc": "◯",
    r"\uparrow": "↑",
    r"\downarrow": "↓",
    r"\nearrow": "↗",
    r"\searrow": "↘",
    r"\swarrow": "↙",
    r"\nwarrow": "↖",

    # --- Nhóm 7: Bảng chữ cái Hy Lạp (đủ 24 chữ thường + chữ hoa phân biệt) ---
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\delta": "δ",
    r"\varepsilon": "ε",
    r"\epsilon": "ε",
    r"\zeta": "ζ",
    r"\eta": "η",
    r"\vartheta": "θ",
    r"\theta": "θ",
    r"\iota": "ι",
    r"\kappa": "κ",
    r"\lambda": "λ",
    r"\mu": "μ",
    r"\nu": "ν",
    r"\xi": "ξ",
    r"\omicron": "ο",
    r"\varpi": "π",
    r"\pi": "π",
    r"\varrho": "ρ",
    r"\rho": "ρ",
    r"\varsigma": "σ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\upsilon": "υ",
    r"\varphi": "φ",
    r"\phi": "φ",
    r"\chi": "χ",
    r"\psi": "ψ",
    r"\omega": "ω",
    r"\Gamma": "Γ",
    r"\Delta": "Δ",
    r"\Theta": "Θ",
    r"\Lambda": "Λ",
    r"\Xi": "Ξ",
    r"\Pi": "Π",
    r"\Sigma": "Σ",
    r"\Phi": "Φ",
    r"\Psi": "Ψ",
    r"\Omega": "Ω",
}

# Ánh xạ đồng nhất biến thể ký tự Unicode & chống trùng lặp thị giác (Visual Ambiguity)
UNICODE_NORMALIZE: Dict[str, str] = {
    # Biến thể Hy Lạp thường -> dạng chuẩn
    "ϵ": "ε",
    "ϑ": "θ",
    "ϕ": "φ",
    "ϖ": "π",
    "ϱ": "ρ",
    "ς": "σ",
    "µ": "μ",  # MICRO SIGN (00B5) -> GREEK SMALL LETTER MU (03BC)
    # Ký hiệu toán học biến thể -> dạng chuẩn
    "∆": "Δ",  # INCREMENT (2206) -> GREEK CAPITAL LETTER DELTA (0394)
    "Ω": "Ω",  # OHM SIGN (2126) -> GREEK CAPITAL LETTER OMEGA (03A9)
    "⋅": "·",  # DOT OPERATOR (22C5) -> MIDDLE DOT (00B7)
    # Chữ Hy Lạp hoa giống hệt Latin về mặt thị giác -> Latin chuẩn
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Ζ": "Z",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Χ": "X",
}

_LATEX_SORTED_KEYS: List[str] = sorted(
    [k for k in LATEX_TO_UNICODE.keys() if not k.startswith(r"\mathbb")],
    key=len,
    reverse=True,
)

_MATHBB_LETTER_MAP: Dict[str, str] = {
    "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "R": "ℝ",
    "C": "ℂ", "P": "ℙ", "H": "ℍ", "E": "𝔼",
}

_SUPER_SEQ_RE = re.compile("[" + "".join(UNICODE_SUPERSCRIPT_MAP.keys()) + "]+")
_SUB_SEQ_RE = re.compile("[" + "".join(UNICODE_SUBSCRIPT_MAP.keys()) + "]+")
_VULGAR_RE = re.compile("[" + "".join(VULGAR_FRACTION_MAP.keys()) + "]")

_TEXT_WRAP_CMDS = (
    r"\operatorname",
    r"\boldsymbol",
    r"\mathbf",
    r"\mathrm",
    r"\mathit",
    r"\mathsf",
    r"\mathtt",
    r"\mathcal",
    r"\textbf",
    r"\textit",
    r"\textrm",
    r"\text",
    r"\mbox",
    r"\hbox",
    r"\bm",
    r"\rm",
    r"\bf",
    r"\it",
)

_ZERO_WIDTH_LATEX_RE = re.compile(
    r"\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle|nolimits|limits|"
    r"left\.?|right\.?|Bigg|bigg|Big|big|!)(?![A-Za-z])"
)
_SPACING_LATEX_RE = re.compile(r"\\(?:qquad|quad|,|;|:|\s)(?![A-Za-z])")

_SET_LEADER_CHARS = frozenset("∈∉∋∌⊂⊃⊄⊅⊆⊇⊈⊉⊊⊋∪∩∖=≠")


# ==============================================================================
# 2. TIỆN ÍCH ĐỌC NGOẶC CÂN BẰNG (HỖ TRỢ LỒNG NHAU TÙY Ý)
# ==============================================================================

def extract_balanced_braces(s: str, start_idx: int) -> Tuple[str, int]:
    """Đọc nội dung trong cặp `{...}` cân bằng bắt đầu từ `start_idx`."""
    n = len(s)
    i = start_idx
    while i < n and s[i] == " ":
        i += 1
    if i >= n or s[i] != "{":
        return "", start_idx
    depth = 0
    buf: List[str] = []
    j = i
    while j < n:
        ch = s[j]
        if ch == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
            if depth > 1:
                buf.append(ch)
        elif ch == "}" and (j == 0 or s[j - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return "".join(buf), j + 1
            buf.append(ch)
        else:
            buf.append(ch)
        j += 1
    return "".join(buf), n


def _is_simple_monomial(expr: str) -> bool:
    t = expr.strip()
    if not t:
        return True
    if len(t) > 12:
        return False
    return bool(re.match(r"^[A-Za-z0-9α-ωΑ-ΩΔΩμϵεηπρστφθλ_.,^]+$", t))


def _replace_frac_commands(s: str) -> str:
    r"""Chuyển đổi đệ quy mọi `\frac`, `\dfrac`, `\tfrac`, `\cfrac` (kể cả lồng nhau)."""
    frac_re = re.compile(r"\\(?:d|t|c)?frac\b")
    for _ in range(12):
        m = frac_re.search(s)
        if not m:
            break
        num, pos1 = extract_balanced_braces(s, m.end())
        if pos1 == m.end():
            # Không có `{...}` sau \frac -> tránh vòng lặp vô hạn
            s = s[: m.start()] + s[m.end() :]
            continue
        den, pos2 = extract_balanced_braces(s, pos1)
        if pos2 == pos1:
            s = s[: m.start()] + num + s[pos1:]
            continue
        num_c = _replace_frac_commands(num).strip()
        den_c = _replace_frac_commands(den).strip()
        num_fmt = num_c if _is_simple_monomial(num_c) else f"({num_c})"
        den_fmt = den_c if _is_simple_monomial(den_c) else f"({den_c})"
        s = s[: m.start()] + f"{num_fmt}/{den_fmt}" + s[pos2:]
    return s


def _replace_sqrt_commands(s: str) -> str:
    r"""Chuyển đổi `\sqrt[n]{x}` và `\sqrt{x}` (hỗ trợ lồng nhau)."""
    sqrt_re = re.compile(r"\\sqrt\b")
    for _ in range(10):
        m = sqrt_re.search(s)
        if not m:
            break
        pos = m.end()
        while pos < len(s) and s[pos] == " ":
            pos += 1
        root_deg: Optional[str] = None
        if pos < len(s) and s[pos] == "[":
            close_b = s.find("]", pos + 1)
            if close_b != -1:
                root_deg = s[pos + 1 : close_b].strip()
                pos = close_b + 1
        inner, end_pos = extract_balanced_braces(s, pos)
        if end_pos == pos:
            s = s[: m.start()] + "√" + s[m.end() :]
            continue
        inner_c = _replace_sqrt_commands(inner).strip()
        if root_deg == "3":
            rep = f"∛({inner_c})" if not _is_simple_monomial(inner_c) else f"∛{inner_c}"
        elif root_deg == "4":
            rep = f"∜({inner_c})" if not _is_simple_monomial(inner_c) else f"∜{inner_c}"
        elif root_deg:
            rep = f"({inner_c})^(1/{root_deg})"
        else:
            rep = f"√{inner_c}" if _is_simple_monomial(inner_c) else f"√({inner_c})"
        s = s[: m.start()] + rep + s[end_pos:]
    return s


def _unwrap_text_wrappers(s: str) -> str:
    r"""Gỡ các lệnh bọc chữ LaTeX (`\text{...}`, `\mathrm{...}`, `\mathbf{...}`, `\operatorname{...}`)."""
    for _ in range(8):
        changed = False
        for cmd in _TEXT_WRAP_CMDS:
            idx = 0
            while True:
                pos = s.find(cmd, idx)
                if pos == -1:
                    break
                after = pos + len(cmd)
                if after < len(s) and s[after].isalpha():
                    idx = after
                    continue
                if cmd == r"\operatorname" and after < len(s) and s[after] == "*":
                    after += 1
                inner, end_pos = extract_balanced_braces(s, after)
                if end_pos > after:
                    s = s[:pos] + inner + s[end_pos:]
                    changed = True
                    idx = pos + len(inner)
                else:
                    idx = after
        if not changed:
            break
    # Xóa lệnh \phantom{...}
    while r"\phantom" in s:
        pos = s.find(r"\phantom")
        _, end_pos = extract_balanced_braces(s, pos + len(r"\phantom"))
        if end_pos > pos + len(r"\phantom"):
            s = s[:pos] + s[end_pos:]
        else:
            break
    return s


def _convert_sup_sub_braces(s: str) -> str:
    """Chuẩn hóa `X^{abc}` -> `X^abc` / `X^(abc)` và `X_{abc}` -> `X_abc`."""
    # Trước tiên xử lý `^{\circ}` -> `°`
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "°", s)
    s = re.sub(r"\^\s*\\circ\b", "°", s)

    # Xử lý `^{...}` bằng bộ đếm ngoặc cân bằng
    for _ in range(16):
        m = re.search(r"\^\s*\{", s)
        if not m:
            break
        inner, end_pos = extract_balanced_braces(s, m.end() - 1)
        inner_c = re.sub(r"\s+", "", inner.strip())
        if re.match(r"^[+-]?[A-Za-z0-9]+$", inner_c):
            rep = f"^{inner_c}"
        else:
            rep = f"^({inner.strip()})"
        s = s[: m.start()] + rep + s[end_pos:]

    # Xử lý `_{...}` bằng bộ đếm ngoặc cân bằng
    for _ in range(16):
        m = re.search(r"_\s*\{", s)
        if not m:
            break
        inner, end_pos = extract_balanced_braces(s, m.end() - 1)
        inner_trim = inner.strip()
        inner_compact = re.sub(r"\s+", "", inner_trim)
        if not inner_compact:
            rep = ""
        elif re.match(r"^[A-Za-z0-9.,+\-]+$", inner_compact):
            rep = f"_{inner_compact}"
        else:
            rep = f"_({inner_trim})"
        s = s[: m.start()] + rep + s[end_pos:]

    return s


def _strip_non_set_braces(s: str) -> str:
    """
    Gỡ bỏ các cặp `{...}` thừa của LaTeX, CHỈ giữ `{...}` khi là ký hiệu tập hợp
    (đứng sau ∈, ∉, ⊂, ⊆, ∪, ∩, = ... và chứa danh sách `,` hoặc điều kiện `|` / `:` hoặc rỗng `{}`).
    """
    out: List[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch == "{":
            inner, end_pos = extract_balanced_braces(s, i)
            if end_pos <= i + 1:
                i += 1
                continue
            # Kiểm tra ký tự có nghĩa ngay trước `{`
            prev_sig = ""
            for k in range(len(out) - 1, -1, -1):
                if out[k] not in (" ", "\t"):
                    prev_sig = out[k]
                    break
            inner_strip = inner.strip()
            is_set = (
                prev_sig in _SET_LEADER_CHARS
                and (
                    not inner_strip
                    or "," in inner_strip
                    or "|" in inner_strip
                    or ":" in inner_strip
                )
            )
            if is_set:
                out.append("{" + inner_strip + "}")
            else:
                out.append(_strip_non_set_braces(inner))
            i = end_pos
        elif ch == "}":
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# ==============================================================================
# 3. KHỐI 1.1: LÀM SẠCH MARKUP THÔ (LATEX / MARKDOWN / HTML)
# ==============================================================================

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u00ad]")
_WEIRD_SPACES_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ．，：；！？（）［］｛｝＋－＝＜＞／％",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz.,:;!?()[]{}+-=<>/" + "%",
)


def clean_raw_markup(text: str) -> str:
    """
    Chuẩn hóa Unicode NFC, xóa ký tự ẩn/BOM/fullwidth, gỡ dấu bao công thức LaTeX
    (`\\(...\\)`, `\\[...\\]`, `$$...$$`, `$...$`), thẻ HTML/Markdown thừa, lệnh định dạng font/khoảng cách,
    `{,}` thập phân, phân số lồng nhau và chỉ số trên/dưới.
    """
    if not text:
        return ""
    s = html.unescape(str(text))
    s = unicodedata.normalize("NFC", s)
    s = _INVISIBLE_UNICODE_RE.sub("", s)
    s = _WEIRD_SPACES_RE.sub(" ", s)
    s = s.translate(_FULLWIDTH_TRANS)
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # Thẻ HTML cơ bản -> dạng toán học / xuống dòng sạch
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"(?is)<sup[^>]*>(.*?)</sup>", lambda m: f"^{{{m.group(1).strip()}}}", s)
    s = re.sub(r"(?is)<sub[^>]*>(.*?)</sub>", lambda m: f"_{{{m.group(1).strip()}}}", s)
    s = re.sub(r"(?i)</?(?:b|strong|i|em|u|span|p|div|font|code|pre|math|mrow|mi|mn|mo)\b[^>]*>", "", s)

    # Dấu bao công thức LaTeX
    s = re.sub(r"\\\[|\\\]|\\\(|\\\)", "", s)
    s = s.replace("$$", "")
    # Gỡ cặp `$...$` an toàn (không đụng ký hiệu tiền tệ đơn lẻ như `$100`)
    s = re.sub(r"\$([^$\n]{1,240}?)\$", r"\1", s)

    # Gỡ Markdown emphasis (**bold**, __bold__, `inline`) nhưng giữ nguyên bảng Markdown `| col |`
    s = re.sub(r"\*\*([^\n*]{1,200}?)\*\*", r"\1", s)
    s = re.sub(r"__([^\n_]{1,200}?)__", r"\1", s)
    s = re.sub(r"`([^`\n]{1,160})`", r"\1", s)

    # Xóa lệnh co giãn/định cỡ (không chèn khoảng trắng dư quanh ngoặc) và đổi lệnh giãn cách thành 1 khoảng trắng
    s = _ZERO_WIDTH_LATEX_RE.sub("", s)
    s = _SPACING_LATEX_RE.sub(" ", s)

    # Số thập phân kiểu LaTeX: `0{,}0075` hoặc `0\{,\}0075` -> `0,0075`
    s = re.sub(r"(?<=\d)\s*\\?\{\s*,\s*\\?\}\s*(?=\d)", ",", s)

    # Gỡ lệnh bọc văn bản (`\text{}`, `\mathrm{}`, `\mathbf{}`, `\operatorname{}`)
    s = _unwrap_text_wrappers(s)

    # Tập số `\mathbb{...}` (kể cả có khoảng trắng như `\mathbb { R }`)
    s = re.sub(
        r"\\mathbb\s*\{\s*([A-Z])\s*\}",
        lambda m: _MATHBB_LETTER_MAP.get(m.group(1), m.group(1)),
        s,
    )

    # Phân số lồng nhau & căn thức
    s = _replace_frac_commands(s)
    s = _replace_sqrt_commands(s)

    # Ký hiệu đặc biệt dạng lệnh ghép (`\not\equiv`, `\not\in`, `\not=`)
    s = re.sub(r"\\not\s*\\equiv\b", "≢", s)
    s = re.sub(r"\\not\s*\\in\b", "∉", s)
    s = re.sub(r"\\not\s*=", "≠", s)

    # Ánh xạ bảng `LATEX_TO_UNICODE` theo thứ tự độ dài khóa giảm dần
    for cmd in _LATEX_SORTED_KEYS:
        if cmd in s:
            if cmd.startswith("\\") and cmd[1:].isalpha():
                s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", LATEX_TO_UNICODE[cmd], s)
            else:
                s = s.replace(cmd, LATEX_TO_UNICODE[cmd])

    # Xóa dấu `\` thừa trước ký hiệu/dấu câu còn sót (`\{`, `\}`, `\_`, `\%`)
    s = s.replace(r"\{", "{").replace(r"\}", "}").replace(r"\_", "_")
    s = re.sub(r"\\([%#&$])", r"\1", s)

    # Chỉ số trên/dưới dạng `^{...}` / `_{...}`
    s = _convert_sup_sub_braces(s)

    # Chuyển đổi chỉ số trên/dưới Unicode & phân số ký tự đơn (Nhóm 1)
    s = _SUPER_SEQ_RE.sub(
        lambda m: "^" + "".join(UNICODE_SUPERSCRIPT_MAP[c] for c in m.group(0)),
        s,
    )
    s = _SUB_SEQ_RE.sub(
        lambda m: "_" + "".join(UNICODE_SUBSCRIPT_MAP[c] for c in m.group(0)),
        s,
    )
    s = _VULGAR_RE.sub(lambda m: VULGAR_FRACTION_MAP[m.group(0)], s)

    # Gỡ `{...}` thừa nhưng bảo toàn ngoặc tập hợp
    s = _strip_non_set_braces(s)

    # Gộp tên hàm toán bị tách khoảng trắng kiểu `l i m` -> `lim`
    s = re.sub(r"(?i)(?<![A-Za-z])l\s+i\s+m(?=\s*(?:_|\(|[A-Za-z0-9→]))", "lim", s)

    # Phục hồi lỗi `10 ∧ -k` (do OCR đọc `^` thành `\wedge`) về `10^-k`
    s = re.sub(
        r"\b10\s*\^?\s*∧\s*([-–−])?\s*(\d{1,2})\b",
        lambda m: "10^" + ("-" if m.group(1) else "") + m.group(2),
        s,
    )

    return s


# ==============================================================================
# 4. KHỐI 1.3: CHUẨN HÓA CHỐNG TRÙNG LẶP THỊ GIÁC (VISUAL AMBIGUITY)
# ==============================================================================

def normalize_visual_ambiguity(text: str) -> str:
    """
    Chuẩn hóa chống trùng lặp thị giác (hoàn toàn tổng quát theo ngữ cảnh toán học):
      1. Đồng nhất biến thể Unicode (chữ Hy Lạp hoa giống Latin -> Latin chuẩn,
         `∆`->`Δ`, `Ω`->`Ω`, `µ`->`μ`, `⋅`->`·`, `ϵ`->`ε`, `ϕ`->`φ`, `ϑ`->`θ`...).
      2. Gộp các dấu trừ (`−`, `–`, `—`) bên trong biểu thức toán học về `-` (U+002D).
      3. Phân biệt `×` và `x` theo ngữ cảnh: giữa hai số hoặc số với `10^k` -> `×`,
         còn trong biến/hàm/đa thức (`f(x)`, `x^2 + 1`) -> giữ nguyên `x`.
      4. Đồng bộ các toán tử ASCII tương đương (`<=`, `>=`, `!=`, `<=>`, `=>`, `->`, `+-`, `~=`).
    """
    if not text:
        return ""
    s = text

    # 1. Ánh xạ trực tiếp bảng đồng nhất ký tự thị giác
    for src_ch, dst_ch in UNICODE_NORMALIZE.items():
        if src_ch in s:
            s = s.replace(src_ch, dst_ch)

    # 2. Gộp dấu trừ (U+2212, U+2013, U+2014) trong biểu thức toán về ASCII `-` (U+002D)
    #    - Trong số mũ: `10^−8` -> `10^-8`
    s = re.sub(r"\^\s*[−–—]\s*(\d)", r"^-\1", s)
    #    - Giữa hai toán hạng số/biến/ngoặc hoặc ngay trước chữ số âm sau toán tử/ngoặc
    s = re.sub(r"(?<=[0-9)\]])\s*[−–]\s*(?=[0-9(A-Za-zα-ωΔΩ])", " - ", s)
    s = re.sub(r"(?<=[=≈<>≤≥(,+\s^])[−](?=\d)", "-", s)
    s = s.replace("−", "-")

    # 3. Phân biệt `×` và `x` theo ngữ cảnh:
    #    Chỉ đổi `x`/`X` -> `×` khi kẹp giữa hai số hoặc giữa số với `10^k` (không đụng `0x...`, `f(x)`, `x^2`)
    s = re.sub(
        r"(?<!0)(?<=\d)\s+[xX]\s+(?=(?:10\s*\^|\d))",
        " × ",
        s,
    )
    s = re.sub(
        r"(?<!0)(?<=\d)[xX](?=10\s*\^)",
        " × ",
        s,
    )

    # 4. Đồng bộ hóa các dạng viết ASCII tương đương an toàn
    s = re.sub(r"(?<![<>=!])<=>(?![<>=!])", "⇔", s)
    s = re.sub(r"(?<![<>=!])<->(?![<>=!])", "↔", s)
    s = re.sub(r"(?<![<>=!])~=(?![<>=!])", "≈", s)
    s = re.sub(r"(?<![<>=!])<=(?![<>=!])", "≤", s)
    s = re.sub(r"(?<![<>=!])>=(?![<>=!])", "≥", s)
    s = re.sub(r"(?<![<>=!])!=(?![<>=!])", "≠", s)
    s = re.sub(r"(?<![<>=!])=>(?![<>=!])", "⇒", s)
    s = re.sub(r"(?<![<\-])->(?![>\-])", "→", s)
    s = re.sub(r"(?<!\+)\+-(?=\s*\d)", "±", s)

    # Gộp khoảng trắng thừa trên từng dòng nhưng bảo toàn cấu trúc xuống dòng
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(lines).strip()


# ==============================================================================
# 5. ĐIỂM VÀO TRUNG TÂM (`normalize_math_text` & `normalize_mcq_payload`)
# ==============================================================================

def normalize_math_text(text: str) -> str:
    """
    Điểm vào chuẩn hóa tổng quát cho mọi chuỗi văn bản/công thức toán học trong A4I_NovaFlare.
    Thực hiện tuần tự: `clean_raw_markup` -> `normalize_visual_ambiguity`.
    """
    if not text:
        return ""
    s = clean_raw_markup(text)
    s = normalize_visual_ambiguity(s)
    # Làm gọn khoảng trắng trước ký hiệu đơn vị `%`, `°` và quanh dấu phẩy thập phân (tránh gộp danh sách tập hợp `{1, 2, 3}`)
    s = re.sub(r"(\d)\s+([%°])", r"\1\2", s)
    if "{" not in s:
        s = re.sub(r"(?<=\d),\s+(?=\d)", ",", s)
    else:
        parts = re.split(r"(\{[^}]*\})", s)
        for pi in range(0, len(parts), 2):
            parts[pi] = re.sub(r"(?<=\d),\s+(?=\d)", ",", parts[pi])
        s = "".join(parts)
    s = re.sub(r"\b([a-zA-Z]+)\s*/\s*([a-zA-Z]+)\b", lambda m: (
        f"{m.group(1)}/{m.group(2)}"
        if m.group(2).lower() in ("s", "hz", "khz", "mhz", "ghz", "bit", "byte", "m", "km", "v", "a", "w")
        else m.group(0)
    ), s)
    return s


def normalize_mcq_payload(
    question: str,
    options: Optional[Dict[str, str]] = None,
) -> Tuple[str, Optional[Dict[str, str]]]:
    """Chuẩn hóa đồng bộ cả câu hỏi lẫn các phương án A/B/C/D trước Retrieval / LLM."""
    q_clean = normalize_math_text(question or "")
    if options is None:
        return q_clean, None
    opts_clean = {k: normalize_math_text(str(v or "")) for k, v in options.items()}
    return q_clean, opts_clean
