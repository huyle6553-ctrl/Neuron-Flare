r"""
Unit Test Suite: `scripts/test_math_normalizer.py`
--------------------------------------------------
Kiểm chứng toàn diện Tầng 1 (`src/math_normalizer.py` + `normalize_math_and_ocr_text` + `repair_technical_standard_codes`):
  1. Đủ 7 nhóm ký tự toán học & khoa học (Chỉ số trên/dưới & phân số ký tự đơn, Phép toán/ngoặc,
     Quan hệ so sánh, Đại số/Giải tích/Toán tử lớn, Tập hợp/Tập số/Logic, Hình học, Bảng chữ cái Hy Lạp).
  2. Đủ 4 quy tắc chống trùng lặp thị giác (Visual Ambiguity): dấu trừ, `×` vs `x`, `·` vs `.`,
     chữ Hy Lạp hoa trùng hình dạng Latin, biến thể ký hiệu Hy Lạp/toán tử.
  3. Phân số lồng nhau (stack-based parser), `{,}` thập phân, xóa lệnh LaTeX thừa (`\min`/`\max`/`\log`/`\ln`/`\sin`/`\cos`),
     bảo toàn `{...}` khi là tập hợp và không làm mất nội dung.
  4. Guardrails nghiêm ngặt:
     - CẤM đổi dấu gạch ngang văn bản (`—`, `–`) thành mũi tên `→` (chỉ `->` / `\rightarrow` / `\to` -> `→`).
     - CẤM biến từ viết tắt in hoa (`HD`, `CRC`, `STP`, `ACK`, `TCP`, `UDP`, `DIN`, `PIN`, `CAN`, `LIN`) thành chỉ số dưới (`H_D`).
     - Sửa tổng quát `1 ↔ I/l` trong mã chuẩn kỹ thuật (`802.IQ` -> `802.1Q`, `IEC 6I158` -> `IEC 61158`, `1EEE 802` -> `IEEE 802`, `DP-Vl` -> `DP-V1`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.math_normalizer import clean_raw_markup, normalize_math_text, normalize_visual_ambiguity
from src.multimodal_input import normalize_math_and_ocr_text, repair_technical_standard_codes


def test_01_all_7_math_symbol_groups() -> None:
    # Nhóm 1: Chỉ số trên/dưới Unicode & phân số ký tự đơn
    g1 = normalize_math_text("10⁻⁹ + 2ⁿ + xⁱ + yᵢ + a₀ + f₁ + ½ + ⅓ + ¼ + ¾ + ⅝")
    for tok in ("10^-9", "2^n", "x^i", "y_i", "a_0", "f_1", "1/2", "1/3", "1/4", "3/4", "5/8"):
        assert tok in g1, f"Missing Group 1 '{tok}' in: {g1}"

    # Nhóm 2: Phép toán cơ bản, dấu ngoặc & chấm câu
    g2 = normalize_math_text(
        r"\pm \mp \times \cdot \div \% \permil \langle a \rangle \lceil x \rceil \lfloor y \rfloor \Vert v \Vert \ldots \cdots \vdots \ddots \prime \dprime"
    )
    for ch in ("±", "∓", "×", "·", "÷", "%", "‰", "⟨", "⟩", "⌈", "⌉", "⌊", "⌋", "‖", "…", "⋯", "⋮", "⋱", "′", "″"):
        assert ch in g2, f"Missing Group 2 '{ch}' in: {g2}"

    # Nhóm 3: Quan hệ so sánh & tương đương + ASCII sync
    g3 = normalize_math_text(
        r"a \neq b, c \approx d, e \simeq f, g \cong h, u \equiv v, p \propto q, r \leq s, t \geq w, m \ll n, k \gg 1"
    )
    for ch in ("≠", "≈", "≃", "≅", "≡", "∝", "≤", "≥", "≪", "≫"):
        assert ch in g3, f"Missing Group 3 '{ch}' in: {g3}"
    assert normalize_math_text("a <= b, c >= d, e != f, g ~= h") == "a ≤ b, c ≥ d, e ≠ f, g ≈ h"

    # Nhóm 4: Đại số, Giải tích & Toán tử lớn (kể cả `l i m` và `\min`/`\max`/`\log`/`\ln`/`\sin`/`\cos`)
    g4 = normalize_math_text(
        r"l i m_{x \to \infty} \sum_{i=1}^{n} \prod_{j=1}^{m} \int \iint \oint \partial f \nabla g \oplus \otimes \sqrt{a+b} \sqrt[3]{27} \sqrt[4]{16}"
    )
    for tok in ("lim_", "→", "∞", "∑", "∏", "∫", "∬", "∮", "∂", "∇", "⊕", "⊗", "√(a+b)", "∛27", "∜16"):
        assert tok in g4, f"Missing Group 4 '{tok}' in: {g4}"
    funcs = normalize_math_text(r"\min(a, \max(b, \log_2(1 + \ln(e) + \sin(\theta) + \cos(\varphi))))")
    assert "\\" not in funcs
    for fn in ("min(", "max(", "log_2", "ln(", "sin(", "cos("):
        assert fn in funcs, f"Missing func '{fn}' in: {funcs}"

    # Nhóm 5: Tập hợp, Tập số chuẩn & Logic
    g5 = normalize_math_text(
        r"\forall x \in \mathbb{N}, \exists y \in \mathbb{Z}: \neg(A \cup B = \emptyset) \Rightarrow A \subseteq \mathbb{Q} \wedge B \setminus \mathbb{R} \subset \mathbb{C} \Leftrightarrow \mathbb{P} \vdash \models \therefore \because"
    )
    for ch in ("∀", "∈", "ℕ", "∃", "ℤ", "¬", "∪", "∅", "⇒", "⊆", "ℚ", "∧", "∖", "ℝ", "⊂", "ℂ", "⇔", "ℙ", "⊢", "⊨", "∴", "∵"):
        assert ch in g5, f"Missing Group 5 '{ch}' in: {g5}"
    assert normalize_math_text("p <=> q, a => b, u -> v, w <-> z") == "p ⇔ q, a ⇒ b, u → v, w ↔ z"

    # Nhóm 6: Hình học & lượng giác
    g6 = normalize_math_text(
        r"\angle ABC = 90^\circ, AB \perp CD, EF \parallel GH, \triangle PQR \cong \triangle STU, \uparrow \downarrow \nearrow"
    )
    for ch in ("∠", "°", "⊥", "∥", "△", "≅", "↑", "↓", "↗"):
        assert ch in g6, f"Missing Group 6 '{ch}' in: {g6}"

    # Nhóm 7: Bảng chữ cái Hy Lạp (24 chữ thường + chữ hoa phân biệt)
    g7 = normalize_math_text(
        r"\alpha \beta \gamma \delta \varepsilon \zeta \eta \theta \iota \kappa \lambda \mu \nu \xi \pi \rho \sigma \tau \upsilon \varphi \chi \psi \omega \Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Phi \Psi \Omega"
    )
    for ch in "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ":
        assert ch in g7, f"Missing Group 7 '{ch}' in: {g7}"
    print("  [PASS] (1) Đầy đủ 7 nhóm ký tự toán học & khoa học")


def test_02_visual_ambiguity_4_rules() -> None:
    # Quy tắc 1: Gộp dấu trừ trong biểu thức toán về `-` (U+002D)
    assert normalize_visual_ambiguity("10^−8 + (a − b) = c") == "10^-8 + (a - b) = c"
    # Quy tắc 2: Phân biệt `×` và `x` theo ngữ cảnh (số với số / 10^k -> `×`; hàm/đa thức/hex -> giữ `x`)
    v2 = normalize_visual_ambiguity("f(x) = x^2 + 0x1A + 3 x 10^-5 + 4 x 5")
    assert "f(x) = x^2" in v2 and "0x1A" in v2 and "3 × 10^-5" in v2 and "4 × 5" in v2, v2
    # Quy tắc 3: Phân biệt `·` và `.`
    v3 = normalize_visual_ambiguity("a ⋅ b + 3.14159")
    assert "a · b" in v3 and "3.14159" in v3, v3
    # Quy tắc 4: Chữ Hy Lạp hoa giống hệt Latin -> Latin chuẩn & đồng nhất biến thể
    assert normalize_visual_ambiguity("ΑΒΕΖΗΙΚΜΝΟΡΤΧ") == "ABEZHIKMNOPTX"
    assert normalize_visual_ambiguity("∆ ϵ ϑ ϕ ϖ ϱ ς µ Ω") == "Δ ε θ φ π ρ σ μ Ω"
    print("  [PASS] (2) Đủ 4 quy tắc chống trùng lặp thị giác (Visual Ambiguity)")


def test_03_nested_frac_markup_and_sets() -> None:
    # Phân số lồng nhau (stack-based parser) + không mất nội dung trong \text/\mathrm/\mathbf/\operatorname
    nested = normalize_math_text(r"$$Z_{\text{eq}} = \frac{1}{\frac{1}{R_1} + \frac{1}{R_2}} + \operatorname{arg}\left(0{,}0075\right)$$")
    assert "\\" not in nested, nested
    assert "Z_eq = 1/(1/R_1 + 1/R_2)" in nested and "0,0075" in nested and "arg(0,0075)" in nested, nested

    # Gỡ dấu bao `\(...\)`, `\[...\]`, `$...$`, giữ nguyên ngoặc tập hợp `{...}`
    s_set = normalize_math_text(r"\(A = \{1, 2, 3\} \cup \{x \in \mathbb{R} | x > 0\}\)")
    assert "{1, 2, 3}" in s_set and "{x ∈ ℝ | x > 0}" in s_set, s_set
    # Bảo toàn `{,}` -> `,` kể cả `\{,\}`
    assert normalize_math_text(r"p = 0\{,\}0075") == "p = 0,0075"
    print("  [PASS] (3) Phân số lồng nhau, markup LaTeX/HTML, `{,}` & bảo toàn ngoặc tập hợp")


def test_04_strict_guardrails_dashes_and_acronyms() -> None:
    # CẤM đổi dấu gạch ngang văn bản (`—`, `–`) thành mũi tên `→`!
    prose_em = "Mạng công nghiệp — Chuẩn RS-485 — Giao thức PROFIBUS"
    prose_en = "Truyền thông số – Lớp vật lý – Cáp xoắn đôi"
    for fn in (normalize_math_text, normalize_math_and_ocr_text):
        out_em = fn(prose_em)
        out_en = fn(prose_en)
        assert "→" not in out_em and "—" in out_em, f"{fn.__name__} turned em-dash into arrow: {out_em}"
        assert "→" not in out_en and "–" in out_en, f"{fn.__name__} turned en-dash into arrow: {out_en}"

    # Chỉ `->` / `\rightarrow` / `\to` mới đổi thành `→`
    assert normalize_math_text("Bus trường -> Bus hệ thống") == "Bus trường → Bus hệ thống"
    assert normalize_math_text(r"A \rightarrow B \to C") == "A → B → C"

    # CẤM biến từ viết tắt in hoa (`HD`, `CRC`, `STP`, `ACK`, `TCP`, `UDP`, `DIN`, `PIN`, `CAN`, `LIN`) thành chỉ số dưới (`H_D`...)!
    acronyms_line = "So sánh HD = 4, CRC = 16, STP = 120 Ω, ACK = 1, TCP = 502, UDP = 500, CAN = 1, LIN = 20, DIN = 2, PIN = 5"
    for fn in (normalize_math_text, normalize_math_and_ocr_text):
        out_ac = fn(acronyms_line)
        for bad in ("H_D", "C_RC", "S_TP", "A_CK", "T_CP", "U_DP", "D_IN", "P_IN", "C_AN", "L_IN"):
            assert bad not in out_ac, f"{fn.__name__} wrongly subscripted acronym ({bad}): {out_ac}"
        for good in ("HD = 4", "CRC = 16", "STP = 120 Ω", "ACK = 1", "TCP = 502"):
            assert good in out_ac, f"{fn.__name__} altered acronym '{good}': {out_ac}"

    # Kiểm tra `H D = 4` (tách khoảng trắng) cũng KHÔNG bị biến thành `H_D = 4`!
    assert "H_D" not in normalize_math_and_ocr_text("Khoảng cách Hamming H D = 4")
    print("  [PASS] (4) Guardrails: cấm `—`/`–` -> `→` và cấm `HD`/`CRC`/`STP`/`ACK`/`TCP` -> chỉ số dưới")


def test_05_technical_standard_code_1_I_repair() -> None:
    s1 = repair_technical_standard_codes("Theo chuẩn 1EEE 802.IQ và 1EC 6I158, ISO/IEC 8802-I chạy trên 1Pv4 và DP-Vl.")
    assert "IEEE 802.1Q" in s1, s1
    assert "IEC 61158" in s1, s1
    assert "ISO/IEC 8802-1" in s1, s1
    assert "IPv4" in s1, s1
    assert "DP-V1" in s1, s1

    s2 = repair_technical_standard_codes("PROFIBUS DP-V0, DP-VI và DP-V2 hỗ trợ giao tiếp chu kỳ.")
    assert "DP-V1" in s2 and "DP-V0" in s2 and "DP-V2" in s2, s2
    print("  [PASS] (5) Sửa tổng quát lỗi OCR `1 ↔ I/l` trong mã chuẩn kỹ thuật")


def main() -> None:
    print("=== KIỂM CHỨNG TOÀN DIỆN TẦNG 1: MATH NORMALIZER & GUARDRAILS ===")
    test_01_all_7_math_symbol_groups()
    test_02_visual_ambiguity_4_rules()
    test_03_nested_frac_markup_and_sets()
    test_04_strict_guardrails_dashes_and_acronyms()
    test_05_technical_standard_code_1_I_repair()
    print("=== ALL 5/5 MATH NORMALIZER TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
