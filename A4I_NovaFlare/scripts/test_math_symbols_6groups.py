"""
Unit test kiểm chứng đầy đủ 6 nhóm ký hiệu Toán học & Kỹ thuật (LaTeX -> Unicode),
định tuyến thông minh sang 2D MathOCR, chống ảo giác và chuẩn hóa ASCII tương đương
(+0.000B tham số, 100% Offline CPU).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.multimodal_input import (
    LATEX_TO_UNICODE,
    _is_mfr_hallucination,
    _latex_to_clean_math,
    _should_route_crop_to_2d_math,
    _strip_math_ocr_hallucinations,
    normalize_math_and_ocr_text,
)


def test_all_6_groups_latex_to_unicode() -> None:
    groups = {
        "1. Phép tính & So sánh": [
            (r"a \times b", "×"),
            (r"v \cdot R", "·"),
            (r"a \div b", "÷"),
            (r"x \pm 5", "±"),
            (r"\sqrt{x + 1}", "√(x + 1)"),
            (r"\sqrt{2}", "√2"),
            (r"a \neq b", "≠"),
            (r"a \ne b", "≠"),
            (r"\eta \approx 57,66\%", "≈"),
            (r"a \equiv b", "≡"),
            (r"x \leq 10", "≤"),
            (r"x \le 10", "≤"),
            (r"x \geq 0", "≥"),
            (r"x \ge 0", "≥"),
        ],
        "2. Tập hợp & Tập số": [
            (r"x \in A", "∈"),
            (r"x \notin B", "∉"),
            (r"A \subset B", "⊂"),
            (r"A \subseteq B", "⊆"),
            (r"A \cup B", "∪"),
            (r"A \cap B", "∩"),
            (r"A \cap B = \emptyset", "∅"),
            (r"A = \varnothing", "∅"),
            (r"n \in \mathbb{N}", "ℕ"),
            (r"k \in \mathbb{Z}", "ℤ"),
            (r"q \in \mathbb{Q}", "ℚ"),
            (r"x \in \mathbb { R }", "ℝ"),
            (r"z \in \mathbb{C}", "ℂ"),
        ],
        "3. Logic": [
            (r"\forall x \in \mathbb{R}", "∀"),
            (r"\exists x \in \mathbb{Z}", "∃"),
            (r"p \Rightarrow q", "⇒"),
            (r"A \rightarrow B", "→"),
            (r"x \to \infty", "→"),
            (r"p \Leftrightarrow q", "⇔"),
            (r"p \leftrightarrow q", "↔"),
            (r"\neg p", "¬"),
            (r"\lnot q", "¬"),
            (r"p \wedge q", "∧"),
            (r"p \land q", "∧"),
            (r"p \vee q", "∨"),
            (r"p \lor q", "∨"),
        ],
        "4. Giải tích & Hằng số": [
            (r"\lim_{x \to \infty}", "∞"),
            (r"\frac{\partial f}{\partial x}", "∂"),
            (r"\int_0^1 f(x) dx", "∫"),
            (r"\sum_{i=1}^{n} x_i", "∑"),
            (r"f = \frac{1}{2 \pi R C}", "π"),
        ],
        "5. Hình học": [
            (r"\angle ABC = 90^\circ", "∠ABC = 90°"),
            (r"45^{\circ}", "45°"),
            (r"60\degree", "60°"),
            (r"AB \perp CD", "⊥"),
            (r"AB \parallel CD", "∥"),
            (r"\triangle ABC \sim \triangle DEF", "△ABC ~ △DEF"),
            (r"\triangle ABC \cong \triangle DEF", "△ABC ≅ △DEF"),
        ],
        "6. Kỹ thuật / Hy Lạp": [
            (r"R = 120 \Omega", "Ω"),
            (r"T = 51,2 \mu s", "μ"),
            (r"\varepsilon_r = 2,25", "ε"),
            (r"\epsilon_0", "ε"),
            (r"\lambda = 1550", "λ"),
            (r"\Delta V = 0,2 V", "Δ"),
            (r"\omega = 2 \pi f", "ω"),
            (r"\phi = 30^\circ", "φ"),
            (r"\varphi_0", "φ"),
            (r"\theta = 45^\circ", "θ"),
            (r"\alpha + \beta = 90^\circ", "α"),
            (r"\alpha + \beta = 90^\circ", "β"),
            (r"\eta \approx 64,00\%", "η"),
            (r"\tau = R \cdot C", "τ"),
        ],
    }

    total_cases = 0
    for grp_name, cases in groups.items():
        for raw_latex, expected_sub in cases:
            out = _latex_to_clean_math(raw_latex)
            assert "\\" not in out, f"Còn sót lệnh LaTeX thô trong '{raw_latex}' -> '{out}'"
            assert expected_sub in out, f"[{grp_name}] '{raw_latex}' -> '{out}' (thiếu '{expected_sub}')"
            total_cases += 1
        print(f"  [PASS] {grp_name} ({len(cases)} mục)")

    # Xác nhận bảng LATEX_TO_UNICODE chứa đủ các khóa tiêu biểu của cả 6 nhóm
    required_keys = [
        r"\times", r"\cdot", r"\div", r"\pm", r"\sqrt", r"\neq", r"\ne", r"\approx", r"\equiv", r"\leq", r"\le", r"\geq", r"\ge",
        r"\in", r"\notin", r"\subset", r"\subseteq", r"\cup", r"\cap", r"\emptyset", r"\varnothing",
        r"\mathbb{N}", r"\mathbb{Z}", r"\mathbb{Q}", r"\mathbb{R}", r"\mathbb{C}",
        r"\forall", r"\exists", r"\Rightarrow", r"\rightarrow", r"\to", r"\Leftrightarrow", r"\leftrightarrow", r"\neg", r"\lnot", r"\wedge", r"\land", r"\vee", r"\lor",
        r"\infty", r"\partial", r"\int", r"\sum", r"\pi",
        r"\angle", r"^\circ", r"\degree", r"\perp", r"\parallel", r"\triangle", r"\sim", r"\cong",
        r"\Omega", r"\mu", r"\varepsilon", r"\epsilon", r"\lambda", r"\Delta", r"\omega", r"\phi", r"\varphi", r"\theta", r"\alpha", r"\beta", r"\eta", r"\tau",
    ]
    missing = [k for k in required_keys if k not in LATEX_TO_UNICODE]
    assert not missing, f"Thiếu khóa trong LATEX_TO_UNICODE: {missing}"
    print(f"  [PASS] Tổng {total_cases} biểu thức + {len(required_keys)} khóa LATEX_TO_UNICODE chuẩn sạch (0 lệnh '\\...' sót).")


def test_smart_2d_routing_and_anti_hallucination() -> None:
    # PHẢI định tuyến sang 2D MathOCR
    assert _should_route_crop_to_2d_math("", has_frac_bar=True) is True
    assert _should_route_crop_to_2d_math("√(x+1)") is True
    assert _should_route_crop_to_2d_math("∫ f(x) dx") is True
    assert _should_route_crop_to_2d_math("∑ x_i") is True
    assert _should_route_crop_to_2d_math("x ? y", rapid_text="x <= y", rapid_score=0.60) is True
    assert _should_route_crop_to_2d_math("AB ? CD", rapid_text="AB ⊥ CD", rapid_score=0.65) is True

    # TUYỆT ĐỐI KHÔNG định tuyến sang 2D MathOCR (tiếng Việt thuần, badge, nhị phân, số+đơn vị đơn giản)
    assert _should_route_crop_to_2d_math("Tối đa 32 tải đơn vị") is False
    assert _should_route_crop_to_2d_math("Trong mô hình phân cấp chức năng") is False
    assert _should_route_crop_to_2d_math("A") is False
    assert _should_route_crop_to_2d_math("B.") is False
    assert _should_route_crop_to_2d_math("01111101") is False
    assert _should_route_crop_to_2d_math("10 Ω") is False
    assert _should_route_crop_to_2d_math("1000 Ω") is False

    # Chống ảo giác MathOCR
    assert _is_mfr_hallucination(r"\begin{matrix} a \\ b \end{matrix}", "matrix a b matrix") is True
    assert _is_mfr_hallucination("", "STATES n_min") is True
    assert _is_mfr_hallucination("", "BEARES 10") is True
    assert _is_mfr_hallucination("", "Substates x") is True
    assert _is_mfr_hallucination("", "H { Q }") is True
    assert _is_mfr_hallucination("", "∀x ∈ ℝ, x^2 ≥ 0") is False
    assert _strip_math_ocr_hallucinations("STATES ∀x ∈ ℝ", "Mệnh đề nào đúng?") == "∀x ∈ ℝ"
    print("  [PASS] Định tuyến thông minh 2D MathOCR & bộ lọc chống ảo giác đạt 100%.")


def test_ascii_to_unicode_postprocessing() -> None:
    cases = [
        ("x <= 10 và y >= 5", "x ≤ 10 và y ≥ 5"),
        ("a != b", "a ≠ b"),
        ("p <=> q", "p ⇔ q"),
        ("p => q", "p ⇒ q"),
        ("A -> B -> C", "A → B → C"),
        ("V = 5 +- 0,5 V", "V = 5 ± 0,5 V"),
        ("Điện áp +-15 V", "Điện áp ±15 V"),
        ("y ~= 3,14", "y ≈ 3,14"),
        ("Ngôn ngữ C++ chuẩn", "Ngôn ngữ C++ chuẩn"),
    ]
    for src, exp in cases:
        got = normalize_math_and_ocr_text(src)
        assert got == exp, f"ASCII norm lỗi: '{src}' -> '{got}' != '{exp}'"
    print(f"  [PASS] Chuẩn hóa {len(cases)} dạng viết ASCII tương đương đạt 100%.")


def main() -> None:
    print("=== KIỂM THỬ 6 NHÓM KÝ HIỆU TOÁN HỌC & KỸ THUẬT (+0.000B, 100% OFFLINE) ===")
    test_all_6_groups_latex_to_unicode()
    test_smart_2d_routing_and_anti_hallucination()
    test_ascii_to_unicode_postprocessing()
    print("=== ALL 6-GROUP MATH SYMBOL UNIT TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
