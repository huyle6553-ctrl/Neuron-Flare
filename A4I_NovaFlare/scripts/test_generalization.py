"""
Script: scripts/test_generalization.py
--------------------------------------
Tầng 5.1 — Bộ Kiểm chứng Chống Học Vẹt (Anti-Overfitting Generalization Test Suite).
Kiểm tra toàn bộ 4 tầng trên DỮ LIỆU GIẢ LẬP HOÀN TOÀN MỚI (biến, đơn vị, số liệu, góc xoay,
bảng biểu, công thức chưa từng xuất hiện trong đề mẫu):
  1. `src/math_normalizer.py`: đủ 7 nhóm ký tự toán học + 4 quy tắc Visual Ambiguity + LaTeX lồng nhau.
  2. `deskew_by_projection`: tự xoay ảnh văn bản tổng hợp ở -15°, -8°, +6°, +14° -> sai số < 1.0°.
  3. Cross-Option Consensus, General Hallucination Filter, Fuzzy SI Unit Matching, Markdown Table.
  4. Multi-line Safe Python Math Sandbox + Deterministic Numeric Alignment (SI scale < 1%).
  5. `exact_k`, Strict Mode Guardrails, Probability Synchronization (`_sync_option_scores`).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ["OFFLINE_MODE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_engine import _sync_option_scores, compute_negation_softmax_scores
from src.math_normalizer import clean_raw_markup, normalize_math_text, normalize_visual_ambiguity
from src.multimodal_input import (
    _is_mfr_hallucination,
    _repair_options_math_from_question_context,
    _strip_math_ocr_hallucinations,
    deskew_by_projection,
    fuzzy_repair_si_units,
    reconstruct_markdown_table_from_boxes,
)
from src.rag_innovations import (
    align_answer_with_options_numerically,
    classify_question_type,
    detect_question_mode,
    extract_exact_k,
    safe_exec_math_script,
)
from src.retriever import should_use_per_option_evidence


def test_tier1_math_normalizer_7_groups() -> None:
    # 1.1 Markup + nested \frac + decimal comma + set braces preservation
    assert normalize_math_text(r"$$Z = \frac{1}{\frac{a}{b} + c}$$") == "Z = 1/(a/b + c)"
    assert normalize_math_text(r"\(P_{\text{err}} = 0{,}0075 \times 10^{-9}\)") == "P_err = 0,0075 × 10^-9"
    set_out = normalize_math_text(r"S = \{1, 2, 3\} \subset \mathbb{N}, \; x \in \{x \in \mathbb{R} | x \geq 0\}")
    assert "{1, 2, 3}" in set_out and "⊂ ℕ" in set_out and "{x ∈ ℝ | x ≥ 0}" in set_out
    assert normalize_math_text("<b>f<sub>cut</sub></b> &le; 10<sup>-6</sup>") == "f_cut ≤ 10^-6"

    # 1.2 All 7 groups
    # Group 1: Unicode superscripts/subscripts + vulgar fractions
    g1 = normalize_math_text("10⁻⁹ + ½ + ¾ + f₀ + xⁿ")
    assert "10^-9" in g1 and "1/2" in g1 and "3/4" in g1 and "f_0" in g1 and "x^n" in g1
    # Group 2: Arithmetic, brackets, punctuation
    g2 = normalize_math_text(r"\pm \mp \times \cdot \div \permil \langle x \rangle \lceil a \rceil \lfloor b \rfloor \Vert v \Vert \ldots")
    for ch in ("±", "∓", "×", "·", "÷", "‰", "⟨", "⟩", "⌈", "⌉", "⌊", "⌋", "‖", "…"):
        assert ch in g2, f"Missing Group 2 char {ch} in {g2}"
    # Group 3: Comparisons + ASCII sync
    g3 = normalize_math_text(r"a \neq b, c \approx d, e \simeq f, g \cong h, u \equiv v, p \propto q, r \ll s, t \gg 1")
    for ch in ("≠", "≈", "≃", "≅", "≡", "∝", "≪", "≫"):
        assert ch in g3, f"Missing Group 3 char {ch} in {g3}"
    assert normalize_math_text("a <= b, c >= d, e != f, g ~= h") == "a ≤ b, c ≥ d, e ≠ f, g ≈ h"
    # Group 4: Algebra, Calculus, Big ops + spaced `l i m`
    g4 = normalize_math_text(r"l i m_{x \to \infty} \sum_{i=1}^{n} \prod_{j=1}^{m} \int \partial f \nabla g \oplus \otimes \sqrt[3]{8}")
    for ch in ("lim_", "→", "∞", "∑", "∏", "∫", "∂", "∇", "⊕", "⊗", "∛8"):
        assert ch in g4, f"Missing Group 4 token {ch} in {g4}"
    # Group 5: Sets, Number sets, Logic + ASCII sync
    g5 = normalize_math_text(r"\forall x \in \mathbb{R}, \exists y \in \mathbb{C}: \neg(A \cup B = \emptyset) \Rightarrow A \subseteq \mathbb{Q} \wedge B \setminus \mathbb{Z} \vdash \therefore")
    for ch in ("∀", "∈", "ℝ", "∃", "ℂ", "¬", "∪", "∅", "⇒", "⊆", "ℚ", "∧", "∖", "ℤ", "⊢", "∴"):
        assert ch in g5, f"Missing Group 5 char {ch} in {g5}"
    assert normalize_math_text("p <=> q, a => b, u -> v") == "p ⇔ q, a ⇒ b, u → v"
    # Group 6: Geometry & Trig
    g6 = normalize_math_text(r"\angle ABC = 45^\circ, AB \perp CD, EF \parallel GH, \triangle XYZ \cong \triangle UVW")
    for ch in ("∠", "°", "⊥", "∥", "△", "≅"):
        assert ch in g6, f"Missing Group 6 char {ch} in {g6}"
    # Group 7: Full Greek
    g7 = normalize_math_text(r"\alpha \beta \gamma \delta \varepsilon \zeta \eta \theta \iota \kappa \lambda \mu \nu \xi \pi \rho \sigma \tau \upsilon \varphi \chi \psi \omega \Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Phi \Psi \Omega")
    for ch in "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ":
        assert ch in g7, f"Missing Group 7 char {ch} in {g7}"

    # 1.3 Visual Ambiguity Normalization (all 4 rules)
    assert normalize_visual_ambiguity("10^−9") == "10^-9"
    assert normalize_visual_ambiguity("f(x) = x^2 + 3 x 10^-5") == "f(x) = x^2 + 3 × 10^-5"
    assert normalize_visual_ambiguity("a ⋅ b + 3.14") == "a · b + 3.14"
    assert normalize_visual_ambiguity("ΑΒΕΖΗΙΚΜΝΟΡΤΧ") == "ABEZHIKMNOPTX"
    assert normalize_visual_ambiguity("∆ ϵ ϑ ϕ ϖ ϱ ς µ Ω") == "Δ ε θ φ π ρ σ μ Ω"
    print("  [PASS] Tier 1: src/math_normalizer.py (7 groups + 4 visual rules + nested LaTeX)")


def test_tier2_projection_deskew_unseen_angles() -> None:
    # Build synthetic clean multi-line document image (unseen content!)
    canvas = np.full((620, 960, 3), 245, dtype=np.uint8)
    lines = [
        "Filter cutoff frequency f_cut = 1 / (2 * pi * R * C)",
        "Given R = 10 kOhm, C = 1 nF, attenuation = -3 dB",
        "Line 3: Signal transmission analysis with BER = 10^-9",
        "Line 4: Evaluate steady-state gain eta_sys >= 85.5%",
        "A. f_cut = 15.92 kHz         B. f_cut = 31.83 kHz",
        "C. f_cut = 7.96 kHz          D. f_cut = 159.15 kHz",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(canvas, ln, (55, 90 + i * 82), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (20, 20, 20), 2, cv2.LINE_AA)

    for true_angle in (-15.0, -8.0, 6.0, 14.0):
        h, w = canvas.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), true_angle, 1.0)
        tilted = cv2.warpAffine(canvas, m, (w, h), borderValue=(245, 245, 245))
        applied_angle, proj_stats = deskew_by_projection(tilted)
        # Rotation by +true_angle should be undone by -true_angle
        err = abs(applied_angle - (-true_angle))
        assert err < 1.0, f"Deskew angle={true_angle:+.1f}° -> applied={applied_angle:+.2f}° (err={err:.2f}° >= 1.0°, stats={proj_stats})"
        print(f"    angle={true_angle:+6.1f}° -> recovered={applied_angle:+6.2f}° (err={err:.2f}°, gain={proj_stats.get('gain', 0):.2f}x)")
    print("  [PASS] Tier 2.1: deskew_by_projection (< 1.0° error on -15°, -8°, +6°, +14°)")


def test_tier2_consensus_fuzzy_units_table_unseen() -> None:
    # Unseen variables: P_err, f_cut, η_sys; unseen typos & negative exponent outlier
    q_unseen = "Với mạch lọc có tần số cắt f_cut và xác suất lỗi P_err, chọn giá trị đúng:"
    opts_unseen = {
        "A": "FOOBAR P_err = 10^-9 và f_cut = 15,9 kHz",
        "B": "Perr C 10^-8 và fcut - 31,8 kHzz",
        "C": "P_err = 10^7 và f_cut = 7,96 kHz",
        "D": "P_err = 10^-10 và f_cut = 159,2 kHz",
    }
    q_out, opts_out = _repair_options_math_from_question_context(q_unseen, opts_unseen)
    assert "FOOBAR" not in opts_out["A"], f"Failed to strip unseen ALL-CAPS hallucination: {opts_out['A']}"
    assert "P_err = 10^-8" in opts_out["B"], f"Failed Levenshtein var/op consensus: {opts_out['B']}"
    assert "kHz" in opts_out["B"] and "kHzz" not in opts_out["B"], f"Failed fuzzy SI unit repair: {opts_out['B']}"
    assert "10^-7" in opts_out["C"], f"Failed negative exponent consensus: {opts_out['C']}"

    # General hallucination detector: unseen ALL-CAPS & repetitive numeric loop vs valid acronyms
    assert _is_mfr_hallucination("", "0 = 0.12 = 0.34 = 0.56 = 0.78") is True
    assert _is_mfr_hallucination("", "RANDOMWORD x = 5") is True
    assert _is_mfr_hallucination("", "CRC = 0x1A") is False
    assert _strip_math_ocr_hallucinations("UNKNOWNTAG η_sys = 92,5%", "Tính hiệu suất η_sys") == "η_sys = 92,5%"
    assert "SCADA" in _strip_math_ocr_hallucinations("SCADA kết nối PLC", "Hệ thống nào?")

    # Fuzzy unit repair on unseen typos
    u_fixed = fuzzy_repair_si_units("Tốc độ 1,5 Mbil/s, tần số 250 kHzz, công suất 20 dBm", peer_context="Mbit/s kHz dBm")
    assert "1,5 Mbit/s" in u_fixed and "250 kHz" in u_fixed and "20 dBm" in u_fixed

    # Markdown table reconstruction from synthetic 3x3 grid boxes
    table_boxes = [
        (40, 20, 620, 48, "Cho bảng thông số đo thực nghiệm sau:"),
        (40, 80, 180, 108, "Kênh"), (260, 80, 420, 108, "f_cut (kHz)"), (500, 80, 660, 108, "Gain (dB)"),
        (40, 125, 180, 153, "CH1"), (260, 125, 420, 153, "15,9"), (500, 125, 660, 153, "-3,0"),
        (40, 170, 180, 198, "CH2"), (260, 170, 420, 198, "31,8"), (500, 170, 660, 198, "-6,0"),
        (40, 225, 580, 253, "Giá trị suy hao của CH2 là bao nhiêu?"),
    ]
    md = reconstruct_markdown_table_from_boxes(table_boxes, image_width=800.0)
    assert md is not None and "| Kênh | f_cut (kHz) | Gain (dB) |" in md and "| CH2 | 31,8 | -6,0 |" in md
    print("  [PASS] Tier 2.2–2.3: Cross-Option Consensus, Fuzzy SI Units, Hallucination Filter & Markdown Table")


def test_tier4_sandbox_numeric_alignment_modes_sync() -> None:
    # Multi-line Safe Python Math Sandbox on unseen RC filter formula + bitwise XOR + security block
    script_ok = """
R = 10e3
C = 1e-9
f_cut = 1 / (2 * math.pi * R * C)
f_cut
"""
    res = safe_exec_math_script(script_ok, timeout_sec=0.5)
    assert res is not None and abs(res["final_value"] - 15915.4943) < 0.05
    xor_res = safe_exec_math_script("a = 0b101101\nb = 0b110011\nc = a ^ b\nc")
    assert xor_res is not None and xor_res["final_value"] == float(0b101101 ^ 0b110011)
    assert safe_exec_math_script("import os\nos.system('dir')") is None
    assert safe_exec_math_script("open('/etc/passwd').read()") is None
    assert safe_exec_math_script("x = 0\nwhile True:\n    x += 1\nprint(x)") is None

    # LaTeX math functions & `{,}` cleanup (Part 1.2)
    raw_ltx = r"\(\min(C_{\text{Nyq}}, \max(0, B \cdot \log_2(1 + \text{SNR}))) = 0{,}0075 + \ln(e) + \sin(0) + \cos(0)\)"
    clean_ltx = normalize_math_text(raw_ltx)
    assert "\\" not in clean_ltx and "{,}" not in clean_ltx and "0,0075" in clean_ltx, clean_ltx
    assert "min(" in clean_ltx and "max(" in clean_ltx and "log_2" in clean_ltx and "ln(" in clean_ltx and "sin(" in clean_ltx and "cos(" in clean_ltx, clean_ltx

    # 2 simultaneous physical limits (min before overhead) + Vietnamese thousands `45.000 bit/s`
    script_limits = """```python
import math
B = 10e3
M = 16
snr_lin = 63
c_nyq = 2 * B * math.log2(M)
c_sha = B * math.log2(1 + snr_lin)
r_raw = min(c_nyq, c_sha)
r_eff = r_raw * (1 - 0.25)
print(r_eff)
```"""
    res_lim = safe_exec_math_script(script_limits, timeout_sec=0.5)
    assert res_lim is not None and res_lim["printed_values"] == [45000.0], res_lim
    opts_lim = {
        "A": "80.000 bit/s",
        "B": "45.000 bit/s",
        "C": "60.000 bit/s",
        "D": "30.000 bit/s",
    }
    aligned_lim = align_answer_with_options_numerically(res_lim["printed_values"], opts_lim, computed_text=res_lim["stdout"], rel_tol=0.015)
    assert aligned_lim is not None and aligned_lim[0] == "B", aligned_lim

    # Modulo-2 CRC / XOR bounded loop + discrete binary token alignment
    script_crc = """```python
data = int("110101", 2) << 3
poly = int("1011", 2)
rem = data
while rem.bit_length() >= poly.bit_length():
    rem ^= poly << (rem.bit_length() - poly.bit_length())
fcs = format(rem, "03b")
print("110101" + fcs)
```"""
    res_crc = safe_exec_math_script(script_crc, timeout_sec=0.5)
    assert res_crc is not None and res_crc["printed_strings"], res_crc
    crc_bin = res_crc["printed_strings"][0]
    opts_crc = {"A": "110101000", "B": "110101111", "C": crc_bin, "D": "110101101"}
    if len(set(opts_crc.values())) < 4:
        opts_crc = {"A": "100101000", "B": "100101111", "C": crc_bin, "D": "100101101"}
    aligned_crc = align_answer_with_options_numerically(
        res_crc["printed_values"], opts_crc, computed_text=res_crc["stdout"], computed_tokens=res_crc["printed_strings"], rel_tol=0.015
    )
    assert aligned_crc is not None and aligned_crc[0] == "C", aligned_crc

    # Decimal magnitude distinction (`0,0075` vs `0,0750` & `98,52%` vs `0,9852%`)
    opts_sw_gbn = {
        "A": "a = 0,0075; U_SW ≈ 98,52%; U_GBN = 100%",
        "B": "a = 0,0750; U_SW ≈ 98,52%; U_GBN = 100%",
        "C": "a = 0,0075; U_SW ≈ 0,9852%; U_GBN = 100%",
        "D": "a = 0,0075; U_SW ≈ 86,96%; U_GBN = 100%",
    }
    aligned_sw = align_answer_with_options_numerically([0.0075, 0.98522, 1.0], opts_sw_gbn, rel_tol=0.015)
    assert aligned_sw is not None and aligned_sw[0] == "A", aligned_sw

    # Router priority: SNR ("nhiễu") + 2 numeric values MUST route to CALCULATION_FORMULA (not TROUBLESHOOT!)
    q_snr = "Một kênh có băng thông B = 10 kHz, điều chế M = 16 mức, tỉ số tín hiệu trên nhiễu SNR = 18 dB và overhead 25%. Tốc độ hữu ích tối đa là bao nhiêu?"
    assert classify_question_type(q_snr, opts_lim)[0] == "CALCULATION_FORMULA"

    # Deterministic Numeric Alignment across SI units (Hz vs kHz, < 1% tolerance)
    opts_rc = {
        "A": "f_cut = 7,96 kHz",
        "B": "f_cut = 15,92 kHz",
        "C": "f_cut = 31,83 kHz",
        "D": "f_cut = 159,15 kHz",
    }
    aligned = align_answer_with_options_numerically([res["final_value"]], opts_rc, rel_tol=0.01)
    assert aligned is not None and aligned[0] == "B", f"Expected B via SI alignment, got {aligned}"

    # Multi-value tuple alignment (unseen variables η_sys & delay τ_d in ms vs s)
    opts_tuple = {
        "A": "η_sys ≈ 82,5% và τ_d = 4,5 ms",
        "B": "η_sys ≈ 91,2% và τ_d = 2,5 ms",
        "C": "η_sys ≈ 74,0% và τ_d = 6,0 ms",
        "D": "η_sys ≈ 95,0% và τ_d = 1,2 ms",
    }
    aligned2 = align_answer_with_options_numerically([0.912, 0.0025], opts_tuple, rel_tol=0.01)
    assert aligned2 is not None and aligned2[0] == "B", f"Expected B tuple alignment, got {aligned2}"

    # Mode guardrails & exact_k
    assert extract_exact_k("(Chọn 2 đáp án) Các phát biểu nào đúng về bộ lọc thông thấp?") == 2
    assert extract_exact_k("Chọn đúng ba ý đúng sau đây:") == 3
    assert extract_exact_k("Chọn đáp án đúng nhất:") is None
    assert detect_question_mode("Chọn 2 phát biểu đúng sau đây:", {"A": "x", "B": "y", "C": "z", "D": "w"}) == "multi_choice"
    assert detect_question_mode("Tính tần số cắt f_cut?", {"A": "15,9 kHz", "B": "31,8 kHz"}) == "single_choice"
    assert detect_question_mode("Phát biểu sau đúng hay sai?", {"A": "Đúng", "B": "Sai"}) == "true_false"
    assert classify_question_type("Phát biểu nào sau đây KHÔNG ĐÚNG?")[0] == "NEGATIVE_ELIMINATION"

    # Probability synchronization (no contradiction between green winner & progress bars!)
    broken_probe = {
        "A": {"prob": 0.00, "margin": -5.2},
        "B": {"prob": 0.62, "margin": 1.1},
        "C": {"prob": 0.28, "margin": -0.8},
        "D": {"prob": 0.10, "margin": -2.1},
    }
    synced = _sync_option_scores(broken_probe, final_answer="A", mode="single_choice", force_winner_prob=0.99)
    assert abs(synced["A"]["prob"] - 0.99) < 0.002 and synced["A"]["prob"] > synced["B"]["prob"]
    assert synced["A"]["margin"] > 0 and abs(sum(v["prob"] for v in synced.values()) - 1.0) < 0.01

    mc_raw = {
        "A": {"prob": 0.85, "margin": 1.7},
        "B": {"prob": 0.44, "margin": -0.24},
        "C": {"prob": 0.20, "margin": -1.4},
        "D": {"prob": 0.10, "margin": -2.2},
    }
    mc_synced = _sync_option_scores(mc_raw, final_answer="A", mode="multi_choice", selected_options=["A", "B"])
    assert mc_synced["A"]["prob"] >= 0.55 and mc_synced["B"]["prob"] >= 0.55
    assert mc_synced["C"]["prob"] < 0.50 and mc_synced["D"]["prob"] < 0.50

    # Part 3.1: Per-Option Evidence Packing triggers (multi_choice, negation, comparison, long options > 55 chars)
    short_opts = {"A": "10 Ω", "B": "20 Ω", "C": "50 Ω", "D": "120 Ω"}
    long_opts = {
        "A": "Sử dụng cặp dây xoắn vi sai đối xứng với điện trở kết thúc 120 Ω ở mỗi đầu cáp chính.",
        "B": "Sử dụng đường truyền đơn cực không đối xứng nên giới hạn chiều dài dưới 15 mét ở mọi tốc độ.",
        "C": "Sử dụng vòng thẻ bài vật lý chỉ cho phép truyền một chiều không hỗ trợ giao tiếp song công.",
        "D": "Sử dụng cáp đồng trục dải rộng có yêu cầu bộ tách tần số tại mỗi trạm cuối trong nhà máy.",
    }
    assert should_use_per_option_evidence("Chọn nhiều đáp án đúng:", short_opts, question_mode="multi_choice") is True
    assert should_use_per_option_evidence("Phát biểu nào KHÔNG ĐÚNG về RS-485?", short_opts) is True
    assert should_use_per_option_evidence("So sánh INTERBUS và CAN:", short_opts) is True
    assert should_use_per_option_evidence("Khẳng định nào đúng về RS-485?", long_opts) is True
    assert should_use_per_option_evidence("Tính điện trở tương đương R_eq = 100 / 2?", short_opts) is False

    # Part 3.3: Decomposed Negation `argmin(m_i)` & `softmax(-m_i / T)` verification
    neg_winner, neg_scores = compute_negation_softmax_scores(
        {"A": +4.8, "B": +3.9, "C": -5.4, "D": +4.2}, temperature=2.0
    )
    assert neg_winner == "C", f"Expected C (min fact margin), got {neg_winner}"
    assert neg_scores["C"]["prob"] > 0.90 and neg_scores["C"]["margin"] > 0, neg_scores
    assert abs(sum(v["prob"] for v in neg_scores.values()) - 1.0) < 0.01, neg_scores
    # Verify winner beats every other option monotonically
    for k in ("A", "B", "D"):
        assert neg_scores["C"]["prob"] > neg_scores[k]["prob"], neg_scores

    print("  [PASS] Tier 4: Multi-line Math Sandbox, SI Alignment, Per-Option Evidence, Decomposed Negation, exact_k & Prob Sync")


def main() -> None:
    print("=== TẦNG 5.1: KIỂM CHỨNG CHỐNG HỌC VẸT (ANTI-OVERFITTING GENERALIZATION SUITE) ===")
    test_tier1_math_normalizer_7_groups()
    test_tier2_projection_deskew_unseen_angles()
    test_tier2_consensus_fuzzy_units_table_unseen()
    test_tier4_sandbox_numeric_alignment_modes_sync()
    print("=== ALL ANTI-OVERFITTING GENERALIZATION TESTS PASSED 100%! ===")


if __name__ == "__main__":
    main()
