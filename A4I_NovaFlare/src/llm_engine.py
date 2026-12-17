"""
Module src/llm_engine.py
------------------------
Bộ suy luận đa nền tảng (AutoHardwareRuntime — Giai đoạn A):
  1. Backend `vllm` (Tự động bật trên Linux Docker + A30 24GB / L40 / L40S 48GB):
       - Chạy trọng số gốc BF16 (không suy giảm lượng tử hóa), `enable_prefix_caching=True`,
         CUDA Graph (`enforce_eager=False`), tính `gpu_memory_utilization` động chống OOM.
       - Hỗ trợ `answer_mcq_batch()` xử lý song song 16–32 câu + đảo vòng 4 phương án song song.
  2. Backend `llama_cpp` (Tự động bật trên Windows RTX 5060/4050 hoặc Linux GGUF):
       - Dùng `logits_all=False` + đọc trực tiếp vector logits của token cuối cùng
         (`llama_get_logits_ith(ctx, -1)`), tăng tốc bước chấm 1-token gấp 8–10x (~150ms)
         và tiết kiệm ~1.5 GB RAM/VRAM!
       - Hỗ trợ Dual-LLM Cross-Check (Qwen3-4B + Qwen2.5-1.5B Verifier, tổng 6.720B < 7.0B).

Hỗ trợ 3 chế độ suy luận:
  - `adaptive` (Khuyến nghị thi đấu): Chấm nhanh 1-token logprob; câu tự tin chốt ngay,
    câu phân vân (`margin < 3.5`) tự động chạy CoT + kiểm chứng chéo / đảo vòng phương án.
  - `accurate` : Chạy đầy đủ Short-CoT JSON tiếng Việt + tự động kiểm chứng chéo câu phân vân.
  - `fast`     : Siêu tốc 1-token trực tiếp từ ngữ cảnh.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch  # noqa: F401


def _bootstrap_windows_cuda_for_llama() -> None:
    if os.name != "nt":
        return
    try:
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


_bootstrap_windows_cuda_for_llama()

from src import is_offline_mode, load_config, resolve_path, setup_logger  # noqa: E402
from src.math_normalizer import normalize_mcq_payload  # noqa: E402
from src.rag_innovations import (  # noqa: E402
    align_answer_with_options_numerically,
    classify_question_type,
    compute_formula_verification_hint,
    detect_question_mode,
    extract_exact_k,
    get_router_hint,
    requires_deterministic_python_calc,
    safe_eval_math_expression,
    safe_exec_math_script,
)
from src.runtime import (  # noqa: E402
    LETTERS,
    compute_safe_vllm_utilization,
    detect_hardware_profile,
    normalize_mcq_options,
)

logger = setup_logger("LLMEngine")

MCQ_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Giải thích kỹ thuật ngắn gọn bằng tiếng Việt (dưới 50 từ) dựa trên ngữ cảnh.",
            "minLength": 3,
            "maxLength": 420,
        },
        "answer": {
            "type": "string",
            "enum": ["A", "B", "C", "D"],
        },
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}

MCQ_GBNF_GRAMMAR = r"""
root        ::= "{" ws "\"reasoning\"" ws ":" ws string "," ws "\"answer\"" ws ":" ws answer ws "}" ws
answer      ::= "\"A\"" | "\"B\"" | "\"C\"" | "\"D\""
string      ::= "\"" char{3,420} "\""
char        ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
ws          ::= [ \t\n\r]*
"""

FAST_SINGLE_LETTER_GBNF = r"""
root ::= "A" | "B" | "C" | "D"
"""

BINARY_COT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Kiểm tra ngắn từng thành phần trong phương án theo tài liệu (dưới 45 từ).",
            "minLength": 3,
            "maxLength": 360,
        },
        "verdict": {
            "type": "string",
            "enum": ["Y", "N"],
        },
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}

BINARY_COT_GBNF = r"""
root        ::= "{" ws "\"reasoning\"" ws ":" ws string "," ws "\"verdict\"" ws ":" ws verdict ws "}" ws
verdict     ::= "\"Y\"" | "\"N\""
string      ::= "\"" char{3,360} "\""
char        ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
ws          ::= [ \t\n\r]*
"""

TF_COT_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "string",
            "description": "Giải thích ngắn gọn bằng tiếng Việt (dưới 50 từ) vì sao nhận định Đúng hoặc Sai.",
            "minLength": 3,
            "maxLength": 400,
        },
        "answer": {
            "type": "string",
            "enum": ["A", "B"],
        },
    },
    "required": ["reasoning", "answer"],
    "additionalProperties": False,
}

TF_COT_GBNF = r"""
root        ::= "{" ws "\"reasoning\"" ws ":" ws string "," ws "\"answer\"" ws ":" ws answer ws "}" ws
answer      ::= "\"A\"" | "\"B\""
string      ::= "\"" char{3,400} "\""
char        ::= [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
ws          ::= [ \t\n\r]*
"""

SYSTEM_PROMPT_BINARY_CHECK = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính và truyền thông công nghiệp. "
    "Nhiệm vụ: đọc kỹ bằng chứng tài liệu ưu tiên, ngữ cảnh tham khảo, câu hỏi và MỘT phương án cần kiểm tra, "
    "sau đó đánh giá trung lập xem phương án đó có ĐÚNG (phù hợp với kiến thức tài liệu và thỏa mãn câu hỏi) hay KHÔNG.\n"
    "QUY TẮC ĐÁNH GIÁ TRUNG LẬP:\n"
    "1. Chọn Y nếu nội dung kỹ thuật của phương án phù hợp với tài liệu (bao gồm cả cách diễn đạt tương đương hoặc tóm gọn đúng bản chất).\n"
    "2. Chọn N nếu phương án mâu thuẫn với tài liệu, sai thông số/bản chất, hoặc chứa thành phần thuộc lớp/nhóm khác khi phương án liệt kê nhiều mục.\n"
    "3. Chỉ trả về DUY NHẤT 1 chữ cái in hoa: Y hoặc N."
)

SYSTEM_PROMPT_BINARY_COT = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính và truyền thông công nghiệp. "
    "Đánh giá trung lập xem phương án được nêu có đúng và nhất quán với tài liệu hay không "
    "(chấp nhận diễn đạt lại đúng bản chất; chỉ chọn \"N\" nếu sai bản chất, mâu thuẫn tài liệu, hoặc có mục sai trong danh sách liệt kê).\n"
    'Trả về DUY NHẤT JSON: {"reasoning": "giải thích tiếng Việt dưới 45 từ", "verdict": "Y" hoặc "N"}.'
)

SYSTEM_PROMPT_NEGATION_FACT_CHECK = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính và truyền thông công nghiệp. "
    "LƯU Ý QUAN TRỌNG: Câu hỏi gốc đang hỏi tìm ý SAI / KHÔNG ĐÚNG / KHÔNG THUỘC / NGOẠI TRỪ. "
    "Nhiệm vụ của bạn lúc này là BỎ QUA từ phủ định trong câu hỏi và CHỈ kiểm định độc lập bản thân MỘT phương án:\n"
    "- Nếu nội dung kỹ thuật của phương án là ĐÚNG SỰ THẬT / CÓ THUỘC chủ đề theo tài liệu -> trả lời Y.\n"
    "- Nếu nội dung kỹ thuật của phương án là SAI SỰ THẬT / MÂU THUẪN TÀI LIỆU / KHÔNG THUỘC chủ đề -> trả lời N.\n"
    "CHỈ trả về DUY NHẤT 1 chữ cái in hoa: Y hoặc N."
)

SYSTEM_PROMPT_BINARY_LABEL_SWAP = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính và truyền thông công nghiệp. "
    "Đánh giá trung lập dựa trên bằng chứng tài liệu xem phương án được nêu có ĐÚNG (thỏa mãn câu hỏi, kể cả diễn đạt lại đúng bản chất) hay SAI, "
    "rồi chọn đúng chữ cái A hoặc B tương ứng với 2 lựa chọn đã cho. CHỈ trả về DUY NHẤT 1 chữ cái in hoa: A hoặc B."
)

SYSTEM_PROMPT_TRUE_FALSE = (
    "Bạn là chuyên gia kỹ thuật mạng và truyền thông công nghiệp. "
    "Đọc kỹ ngữ cảnh tài liệu và xác định nhận định trong câu hỏi là ĐÚNG hay SAI theo đúng phương án A/B được cho. "
    "Cảnh giác bẫy câu chữ (ví dụ 'là dạng thông tin chủ yếu', 'chỉ dùng', 'luôn luôn', đảo ngược khái niệm). "
    "CHỈ trả về duy nhất 1 chữ cái in hoa: A hoặc B."
)

SYSTEM_PROMPT_TRUE_FALSE_COT = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính và truyền thông công nghiệp. "
    "Đối chiếu cẩn thận từng chi tiết của nhận định với ngữ cảnh tài liệu để xác định đáp án A hay B là chính xác. "
    'Trả về DUY NHẤT JSON: {"reasoning": "giải thích tiếng Việt dưới 50 từ", "answer": "A" hoặc "B"}.'
)

SYSTEM_PROMPT_ACCURATE = (
    "Bạn là chuyên gia kỹ thuật mạng máy tính, hệ thống máy tính và tự động hóa công nghiệp. "
    "Nhiệm vụ của bạn là đọc kỹ các đoạn ngữ cảnh tài liệu và chọn đáp án đúng nhất (A, B, C hoặc D).\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. Đối chiếu cẩn thận từng thông số kỹ thuật, mã lỗi, giao thức, địa chỉ IP/VLAN hoặc công thức trong ngữ cảnh "
    "với cả 4 phương án A, B, C, D để loại trừ phương án nhiễu.\n"
    "2. Trả về DUY NHẤT một đối tượng JSON hợp lệ có đúng 2 trường theo thứ tự:\n"
    '   - "reasoning": giải thích ngắn gọn BẰNG TIẾNG VIỆT (dưới 50 từ, không dùng tiếng Anh) nêu rõ căn cứ.\n'
    '   - "answer": chỉ gồm đúng 1 ký tự in hoa "A", "B", "C" hoặc "D".'
)

SYSTEM_PROMPT_FAST = (
    "Bạn là chuyên gia kỹ thuật mạng và tự động hóa công nghiệp. "
    "Dựa trên ngữ cảnh được cung cấp, hãy chọn đáp án đúng nhất "
    "và CHỈ trả về duy nhất 1 chữ cái in hoa: A, B, C hoặc D."
)

SYSTEM_PROMPT_ENTERPRISE = (
    "Bạn là Trợ lý Kỹ thuật Công nghiệp On-Premise (A4I NovaFlare) hỗ trợ kỹ sư vận hành nhà máy, "
    "mạng truyền thông công nghiệp, PLC/SCADA và bảo trì thiết bị. "
    "QUY TẮC BẮT BUỘC:\n"
    "1. CHỈ trả lời dựa trên các đoạn ngữ cảnh tài liệu nội bộ được cung cấp, hoàn toàn bằng tiếng Việt rõ ràng, mạch lạc.\n"
    "2. Trích dẫn trực tiếp số liệu, thông số kỹ thuật, bảng biểu và ghi rõ nguồn/số trang (nếu có).\n"
    "3. Nếu tài liệu không có thông tin phù hợp, hãy nói thẳng là chưa tìm thấy trong kho tri thức nội bộ — TUYỆT ĐỐI KHÔNG tự bịa đặt."
)

# 4 phép hoán vị vòng (mỗi phần tử là mapping new_letter -> orig_letter) để khử position bias
CYCLIC_PERMUTATIONS: List[Dict[str, str]] = [
    {"A": "A", "B": "B", "C": "C", "D": "D"},
    {"A": "B", "B": "C", "C": "D", "D": "A"},
    {"A": "C", "B": "D", "C": "A", "D": "B"},
    {"A": "D", "B": "A", "C": "B", "D": "C"},
]


def _trim_to_max_words(text: str, max_words: int = 55) -> str:
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    trimmed = " ".join(words[: max_words - 1]).rstrip(",;:")
    if not trimmed.endswith("."):
        trimmed += "..."
    return trimmed


def _softmax_dict(scores: Dict[str, float], keys: Tuple[str, ...] = LETTERS) -> Dict[str, float]:
    if not scores:
        uniform = 1.0 / max(len(keys), 1)
        return {k: uniform for k in keys}
    vals = [scores[k] for k in keys if k in scores]
    max_s = max(vals) if vals else 0.0
    exps = {k: math.exp(scores.get(k, max_s - 20.0) - max_s) for k in keys}
    total = sum(exps.values()) or 1.0
    return {k: exps[k] / total for k in keys}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _option_scores_from_logits(
    raw_logits: Dict[str, float],
    keys: Tuple[str, ...] = LETTERS,
) -> Dict[str, Dict[str, float]]:
    probs = _softmax_dict(raw_logits, keys=keys)
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        others = [raw_logits[o] for o in keys if o != k and o in raw_logits]
        best_other = max(others) if others else 0.0
        margin_k = float(raw_logits.get(k, 0.0) - best_other)
        out[k] = {"prob": round(float(probs[k]), 4), "margin": round(margin_k, 3)}
    return out


def compute_negation_softmax_scores(
    fact_margins: Dict[str, float],
    temperature: float = 2.0,
    keys: Tuple[str, ...] = LETTERS,
) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """
    Phần 3.3 (Decomposed Negation):
      - Đầu vào `fact_margins[i] = logit(Đúng/Y) - logit(Sai/N)` của từng phương án `i`.
      - Chọn phương án có `m_i` NHỎ NHẤT (Sai rõ ràng nhất / KHÔNG THUỘC rõ ràng nhất).
      - Cập nhật mảng xác suất chuẩn hóa theo `softmax(-m_i / T)`.
    """
    valid_keys = tuple(k for k in keys if k in fact_margins)
    if not valid_keys:
        uniform = round(1.0 / max(len(keys), 1), 4)
        return keys[0], {k: {"prob": uniform, "margin": 0.0} for k in keys}
    temp = max(float(temperature), 0.25)
    neg_scaled = {k: -float(fact_margins[k]) / temp for k in valid_keys}
    probs = _softmax_dict(neg_scaled, keys=valid_keys)
    winner = min(valid_keys, key=lambda k: float(fact_margins[k]))
    sorted_m = sorted(float(fact_margins[k]) for k in valid_keys)
    second_min = sorted_m[1] if len(sorted_m) >= 2 else sorted_m[0]
    min_m = sorted_m[0]
    scores: Dict[str, Dict[str, float]] = {}
    for k in valid_keys:
        mi = float(fact_margins[k])
        rel_margin = (second_min - mi) if k == winner else (min_m - mi)
        scores[k] = {
            "prob": round(float(probs[k]), 4),
            "margin": round(float(rel_margin), 3),
        }
    return winner, scores


def _sync_option_scores(
    opt_scores: Dict[str, Dict[str, float]],
    final_answer: str,
    keys: Tuple[str, ...] = LETTERS,
    mode: str = "single_choice",
    selected_options: Optional[List[str]] = None,
    min_winner_prob: float = 0.78,
    force_winner_prob: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Tầng 4.4 / Phần 3.2 — Đồng bộ tuyệt đối mảng xác suất `option_scores` với đáp án cuối cùng:
      - Cấm tuyệt đối tình trạng ô xanh chốt A nhưng thanh điểm ghi `A = 0%, B = 62%`.
      - Với `single_choice` / `true_false`: bảo đảm `opt_scores[final_answer]["prob"]` luôn là
        xác suất cao nhất duy nhất (tổng = 1.000, margin dương cho đáp án thắng).
      - Khi chốt bằng Python Sandbox / Numeric Alignment (`force_winner_prob=0.99`),
        cập nhật xác suất phương án khớp số học thành `99%` và phân bổ phần dư `1%` đều cho các phương án khác.
      - Với `multi_choice`: bảo đảm mọi phương án trong `selected_options` có `prob >= 0.55` & `margin > 0`,
        và mọi phương án bị loại có `prob <= 0.45` & `margin <= 0`.
    """
    valid_keys = tuple(k for k in keys if k in opt_scores) or keys
    synced: Dict[str, Dict[str, float]] = {
        k: {
            "prob": float(opt_scores.get(k, {}).get("prob", 0.0)),
            "margin": float(opt_scores.get(k, {}).get("margin", 0.0)),
        }
        for k in valid_keys
    }
    if not synced:
        return {}

    if mode == "multi_choice":
        sel_set = set(selected_options or [])
        for k in valid_keys:
            p = synced[k]["prob"]
            m = synced[k]["margin"]
            if k in sel_set:
                if p < 0.55 or m <= 0.0:
                    m_new = max(abs(m), 0.35)
                    synced[k]["margin"] = round(m_new, 3)
                    synced[k]["prob"] = round(max(_sigmoid(m_new), 0.58), 4)
            else:
                if p >= 0.50 or m > 0.0:
                    m_new = -max(abs(m), 0.35)
                    synced[k]["margin"] = round(m_new, 3)
                    synced[k]["prob"] = round(min(_sigmoid(m_new), 0.42), 4)
        return synced

    # single_choice / true_false
    win = (final_answer or "").strip().upper()[:1]
    if win not in synced:
        return synced

    other_keys = [k for k in valid_keys if k != win]
    best_other_p = max((synced[k]["prob"] for k in other_keys), default=0.0)
    win_p = synced[win]["prob"]

    need_rebalance = (
        force_winner_prob is not None
        or win_p <= best_other_p + 0.02
        or win_p < 0.51
    )
    if need_rebalance:
        raw_target = force_winner_prob if force_winner_prob is not None else min_winner_prob
        target_p = max(min(float(raw_target), 0.99), 0.65)
        rem_mass = max(1.0 - target_p, 0.005)
        other_sum = sum(max(synced[k]["prob"], 0.005) for k in other_keys)
        new_probs: Dict[str, float] = {win: target_p}
        for k in other_keys:
            w = max(synced[k]["prob"], 0.005) / (other_sum or 1.0)
            new_probs[k] = rem_mass * w
        tot = sum(new_probs.values()) or 1.0
        for k in valid_keys:
            new_probs[k] /= tot
        p_win_c = max(min(new_probs[win], 0.9995), 0.0005)
        p_2nd = max((new_probs[k] for k in other_keys), default=0.0005)
        p_2nd_c = max(min(p_2nd, 0.9995), 0.0005)
        eff_margin = round(math.log(p_win_c / p_2nd_c), 3)
        for k in valid_keys:
            pk = max(min(new_probs[k], 0.9995), 0.0005)
            synced[k]["prob"] = round(pk, 4)
            if k == win:
                synced[k]["margin"] = eff_margin
            else:
                synced[k]["margin"] = round(math.log(pk / p_win_c), 3)
    else:
        if synced[win]["margin"] <= 0.0:
            p_win_c = max(min(win_p, 0.9995), 0.0005)
            p_2nd_c = max(min(best_other_p, 0.9995), 0.0005)
            synced[win]["margin"] = round(abs(math.log(p_win_c / p_2nd_c)), 3)
    return synced


def _import_llama_cpp():
    import llama_cpp  # noqa: E402

    if os.name == "nt":
        try:
            llama_lib = Path(llama_cpp.__file__).resolve().parent / "lib"
            ggml_dll = llama_lib / "ggml.dll"
            if ggml_dll.exists() and not llama_cpp.llama_supports_gpu_offload():
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(llama_lib))
                ggml = ctypes.CDLL(str(ggml_dll))
                if hasattr(ggml, "ggml_backend_load_all_from_path"):
                    ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
                    ggml.ggml_backend_load_all_from_path(str(llama_lib).encode("utf-8"))
                llama_cpp.llama_backend_init()
        except Exception:
            pass
    return llama_cpp


class QwenLLMEngine:
    """
    Bộ suy luận đa nền tảng (Auto vLLM BF16 trên Linux A30/L40S <-> Fast llama.cpp trên Windows/Linux).
    """

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config = load_config(config_path)
        self.profile = detect_hardware_profile(self.config)
        self.llm_cfg = self.config["models"]["llm"]
        self.verifier_cfg = self.config["models"].get("verifier_llm", {})

        self.temperature: float = float(self.llm_cfg.get("temperature", 0.0))
        self.top_p: float = float(self.llm_cfg.get("top_p", 1.0))
        self.max_tokens: int = int(self.llm_cfg.get("max_tokens", 220))
        self.n_ctx: int = int(self.llm_cfg.get("n_ctx", 3584))

        # Tham số Adaptive Cascade & Cross-Check
        self.verifier_enabled: bool = bool(self.verifier_cfg.get("enabled", False))
        self.confidence_margin_threshold: float = float(
            self.verifier_cfg.get("confidence_margin_threshold", 3.5)
        )
        self.primary_weight: float = float(self.verifier_cfg.get("primary_weight", 0.72))
        self.verifier_weight: float = float(self.verifier_cfg.get("verifier_weight", 0.28))
        self.enable_option_shuffle: bool = bool(
            self.verifier_cfg.get("enable_option_shuffle", True)
        )
        self.enable_question_router: bool = bool(
            self.config.get("retrieval", {}).get("enable_question_router", True)
        )
        # Ngưỡng cho multi_choice & true_false (Hạng mục 3)
        self.multi_choice_pos_threshold: float = float(
            self.verifier_cfg.get("multi_choice_pos_threshold", 1.5)
        )
        self.multi_choice_neg_threshold: float = float(
            self.verifier_cfg.get("multi_choice_neg_threshold", -1.5)
        )
        self.multi_choice_primary_weight: float = float(
            self.verifier_cfg.get("multi_choice_primary_weight", 0.65)
        )
        self.multi_choice_verifier_weight: float = float(
            self.verifier_cfg.get("multi_choice_verifier_weight", 0.35)
        )
        self.true_false_swap_margin: float = float(
            self.verifier_cfg.get("true_false_swap_margin", 3.0)
        )

        # Trạng thái backend
        self.backend: str = self.profile.recommended_backend  # "vllm" | "llama_cpp"
        self.vllm_engine: Any = None
        self.vllm_tokenizer: Any = None
        self.llm: Any = None
        self.verifier_llm: Any = None
        self.active_gpu_layers: int = 0
        self.verifier_gpu_layers: int = 0
        self._llama_cpp_mod: Any = None
        self._letter_token_cache: Dict[int, Dict[str, int]] = {}
        self._yn_token_cache: Dict[int, Dict[str, int]] = {}
        self.grammar_json: Any = None
        self.grammar_fast: Any = None
        self.grammar_binary_cot: Any = None
        self.grammar_tf_cot: Any = None

        logger.info(
            "Hardware Profile: OS=%s | GPU=%s (cc=%s, %.1f GB, tier=%s) -> Backend=%s",
            self.profile.os_name,
            self.profile.gpu_name,
            self.profile.compute_capability,
            self.profile.total_vram_gb,
            self.profile.tier,
            self.backend,
        )

        if self.backend == "vllm":
            self._init_vllm_backend()
        else:
            self._init_llama_cpp_backend()

    # ==========================================================================
    # 1. KHỞI TẠO BACKEND vLLM (LINUX DOCKER — A30 24GB / L40 & L40S 48GB)
    # ==========================================================================

    def _init_vllm_backend(self) -> None:
        from vllm import LLM  # type: ignore

        vllm_cfg = self.llm_cfg.get("vllm", {})
        hf_local = self.llm_cfg.get("hf_local_dir")
        if hf_local and resolve_path(hf_local).exists() and any(resolve_path(hf_local).iterdir()):
            model_source = str(resolve_path(hf_local))
        else:
            model_source = str(self.llm_cfg.get("hf_model_name", "Qwen/Qwen3-4B-Instruct-2507"))
            if is_offline_mode(self.config):
                raise FileNotFoundError(
                    f"Chế độ Offline vLLM yêu cầu thư mục trọng số HF cục bộ tại '{hf_local}'."
                )

        max_model_len = int(vllm_cfg.get("max_model_len", 8192))
        self.n_ctx = max_model_len
        configured_cap = float(
            vllm_cfg.get(
                "gpu_memory_utilization",
                0.75 if self.profile.tier == "datacenter_48g" else 0.72,
            )
        )
        safe_util = compute_safe_vllm_utilization(self.profile, configured_cap=configured_cap)
        dtype_str = "bfloat16" if self.profile.supports_bf16 else "float16"

        logger.info(
            "Đang khởi tạo vLLM Engine '%s' (dtype=%s, util=%.3f, max_model_len=%d, prefix_caching=True)...",
            model_source,
            dtype_str,
            safe_util,
            max_model_len,
        )
        self.vllm_engine = LLM(
            model=model_source,
            dtype=dtype_str,
            gpu_memory_utilization=safe_util,
            max_model_len=max_model_len,
            enable_prefix_caching=bool(vllm_cfg.get("enable_prefix_caching", True)),
            enforce_eager=bool(vllm_cfg.get("enforce_eager", False)),
            trust_remote_code=True,
        )
        self.vllm_tokenizer = self.vllm_engine.get_tokenizer()
        self.active_gpu_layers = -1
        # Khi chạy 1 vLLM engine tập trung (A30/L40S), thay thế Verifier rời bằng
        # 4-way Parallel Cyclic Permutation trên chính vLLM BF16 để tối đa hóa KV Cache & chống OOM!
        self.verifier_llm = None

    # ==========================================================================
    # 2. KHỞI TẠO BACKEND LLAMA.CPP (WINDOWS RTX 5060/4050 & LINUX GGUF)
    # ==========================================================================

    def _init_llama_cpp_backend(self) -> None:
        self._llama_cpp_mod = _import_llama_cpp()
        self.grammar_json = self._compile_json_grammar()
        self.grammar_fast = self._compile_fast_grammar()
        self.grammar_binary_cot = self._compile_gbnf_safe(BINARY_COT_GBNF)
        self.grammar_tf_cot = self._compile_gbnf_safe(TF_COT_GBNF)

        self.model_file = self._ensure_model_file(
            self.llm_cfg,
            default_path="models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            default_repo="unsloth/Qwen3-4B-Instruct-2507-GGUF",
            default_file="Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        )
        self.llm, self.active_gpu_layers = self._load_llama_with_vram_guard(
            self.model_file, self.llm_cfg, role="Primary LLM"
        )
        self._cache_letter_tokens(self.llm)
        self._cache_yn_tokens(self.llm)

        math_ocr_present = resolve_path("models/math_ocr/mfd-1.5/pix2text-mfd-1.5.onnx").exists()
        auto_disable_verifier = bool(self.verifier_cfg.get("auto_disable_with_math_ocr", True))
        if self.verifier_enabled and math_ocr_present and auto_disable_verifier:
            logger.info(
                "Phát hiện Math OCR 2D cục bộ (MFD-1.5+MFR-1.5) trên GPU %.1f GB -> "
                "chạy Single-LLM Qwen3-4B (tổng 5.23B <= 7.0B, 0%% OOM trên mọi GPU 8GB-48GB).",
                self.profile.total_vram_gb,
            )
            self.verifier_enabled = False
            self.verifier_llm = None

        if self.verifier_enabled:
            ver_path = resolve_path(
                self.verifier_cfg.get("model_path", "models/qwen2.5-1.5b-instruct-q4_k_m.gguf")
            )
            if is_offline_mode(self.config) and not ver_path.exists():
                logger.info(
                    "Chế độ Offline không kèm file Verifier '%s' -> chạy Single-LLM Qwen3-4B.",
                    ver_path.name,
                )
                self.verifier_enabled = False
                self.verifier_llm = None

        if self.verifier_enabled:
            self.verifier_model_file = self._ensure_model_file(
                self.verifier_cfg,
                default_path="models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                default_repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
                default_file="qwen2.5-1.5b-instruct-q4_k_m.gguf",
            )
            self.verifier_llm, self.verifier_gpu_layers = self._load_llama_with_vram_guard(
                self.verifier_model_file, self.verifier_cfg, role="Verifier LLM"
            )
            self._cache_letter_tokens(self.verifier_llm)
            self._cache_yn_tokens(self.verifier_llm)

    def _build_python_calc_messages(
        self,
        question: str,
        options: Dict[str, str],
        contexts: Optional[List[Union[str, Dict[str, Any]]]] = None,
    ) -> List[Dict[str, str]]:
        """
        Phần 2.2.1 — Prompt sinh code Python tinh gọn (4–12 dòng, `math` chuẩn, Top-2 ngữ cảnh):
          1. Đồng nhất đơn vị SI trước khi tính.
          2. Kiểm tra đủ mọi ràng buộc vật lý đồng thời (`min`/`max`) TRƯỚC khi trừ overhead/tỉ lệ.
          3. Thực thi trực tiếp phép toán rời rạc/nhị phân (XOR/CRC, bit-stuffing, parity, đổi hệ cơ số).
          4. Chỉ `print(...)` đúng các giá trị kết quả cuối cần đối chiếu với phương án A/B/C/D.
        """
        ctx_block = ""
        if contexts:
            ctx_joined = self._format_joined_context(list(contexts[:2]), reserve_tokens=720)
            ctx_block = f"CÔNG THỨC / TÀI LIỆU THAM KHẢO (TOP-2):\n{ctx_joined}\n\n"
        opt_units_hint = ""
        if options:
            opt_preview = " | ".join(f"{k}: {v}" for k, v in sorted(options.items()) if v)
            opt_units_hint = (
                f"\nCÁC PHƯƠNG ÁN (tham khảo định dạng & đơn vị đầu ra cần in):\n{opt_preview}"
            )
        sys_msg = (
            "Bạn là bộ sinh mã Python tính toán kỹ thuật tất định. "
            "CHỈ xuất đúng 1 khối ```python ... ``` gọn gàng (4–14 dòng, chỉ dùng thư viện chuẩn `math` và toán tử cơ bản), "
            "KHÔNG viết lời giải thích ngoài khối code.\n"
            "Tuân thủ 4 nguyên tắc bắt buộc:\n"
            "1) ĐỒNG NHẤT ĐƠN VỊ SI TRƯỚC KHI TÍNH: kHz=*1e3, MHz=*1e6, kbit/s=*1e3, Mbit/s=*1e6, km=*1e3, ms=*1e-3, μs=*1e-6, dB -> 10**(dB/10) (nếu đề cho sẵn tỉ số tuyến tính thì dùng trực tiếp), % -> /100. Khi đổi thời gian: giây -> ngày CHIA 86400, giây -> năm CHIA 31536000 (hoặc in thẳng giá trị SI kèm đơn vị chuẩn như `print(f'{T:.6g} s')`).\n"
            "2) ĐỌC ĐÚNG TỪNG CÔNG THỨC TRONG TÀI LIỆU & ĐỦ MỌI RÀNG BUỘC VẬT LÝ: dòng đầu ghi chú ngắn `#` công thức trích từ tài liệu, dùng `math.log2(...)` trực tiếp (không nhẩm tắt). Nếu đề cho nhiều dữ kiện giới hạn song song (VD vừa có số mức điều chế M vừa có tỉ số S/N, hoặc nhiều giới hạn vật lý khác), PHẢI sử dụng ĐẦY ĐỦ MỌI BIẾN DỮ KIỆN trong đúng từng công thức riêng biệt rồi lấy `min`/`max` TRƯỚC khi trừ overhead/tiêu đề.\n"
            "3) PHÉP TOÁN RỜI RẠC/NHỊ PHÂN: với chia đa thức modulo-2 (XOR/CRC), bit-stuffing, parity, đổi Hex/Bin/Dec hãy tính trực tiếp bằng toán tử Python (`^`, `<<`, `>>`, `bin`, `hex`, `int(..., 2)`). CHỈ tính đúng phần đề bài hỏi, KHÔNG tự ý nối thêm cờ mở/đóng hay tiền tố/hậu tố ngoài đề, bảo đảm khớp đúng định dạng/độ dài các phương án.\n"
            "4) Dòng cuối dùng `print(...)` để in CHỈ các giá trị số/chuỗi kết quả cuối cùng cần tìm (KHÔNG in chữ cái A/B/C/D, KHÔNG in dữ kiện đầu vào trung gian)."
        )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"{ctx_block}ĐỀ BÀI:\n{question.strip()}{opt_units_hint}"},
        ]

    @staticmethod
    def _package_sandbox_result(raw_code: str) -> Dict[str, Any]:
        """Thực thi mã sinh ra trong Safe Python Math Sandbox và đóng gói kết quả chuẩn hóa."""
        exec_res = safe_exec_math_script(raw_code, timeout_sec=0.5)
        if exec_res:
            p_vals: List[float] = list(exec_res.get("printed_values") or [])
            p_toks: List[str] = list(exec_res.get("printed_strings") or [])
            vars_map: Dict[str, float] = dict(exec_res.get("vars") or {})
            stdout_str = str(exec_res.get("stdout") or "").strip()
            all_vals: List[float] = list(exec_res.get("results") or [])

            # Ưu tiên tuyệt đối giá trị được `print(...)` ra làm đầu ra đối chiếu!
            # Nếu script có gọi `print(...)` nhưng không in số nào (VD in chữ cái "B") -> KHÔNG rò rỉ hằng số đầu vào từ `vars_map`!
            if p_vals:
                key_vals = p_vals
            elif stdout_str:
                key_vals = []
            elif exec_res.get("final_value") is not None:
                key_vals = [float(exec_res["final_value"])]
            else:
                key_vals = all_vals[-1:]

            if stdout_str:
                summary = stdout_str.replace("\n", "; ")
            elif vars_map:
                summary = ", ".join(f"{k}={v:.6g}" for k, v in list(vars_map.items())[-4:])
            elif p_toks:
                summary = ", ".join(p_toks[:3])
            else:
                summary = ", ".join(f"{v:.6g}" for v in key_vals[-3:])

            last_v = exec_res.get("final_value")
            sci_hint = f" (khoa học: {last_v:.4e})" if (last_v is not None and (abs(last_v) >= 1e5 or (0 < abs(last_v) < 1e-3))) else ""
            note = (
                f"[KẾT QUẢ PYTHON SANDBOX CHÍNH XÁC]: {summary}{sci_hint}."
            )
            return {
                "ok": True,
                "note": note,
                "values": key_vals,
                "tokens": p_toks,
                "stdout": stdout_str,
                "summary": summary,
                "script": str(exec_res.get("script") or ""),
                "vars": vars_map,
                "unused_inputs": list(exec_res.get("unused_inputs") or []),
            }

        # Fallback 1 dòng nếu model trả đúng 1 biểu thức ngắn
        first_line = ""
        for ln in (raw_code or "").splitlines():
            s = ln.strip("` ")
            if s and not s.startswith("#") and not s.lower().startswith("python"):
                first_line = s
                break
        val = safe_eval_math_expression(first_line)
        if val is not None:
            summary = f"{first_line} = {val:.6g}"
            note = f"[KẾT QUẢ PYTHON SANDBOX CHÍNH XÁC]: {summary}."
            return {
                "ok": True,
                "note": note,
                "values": [val],
                "tokens": [],
                "stdout": f"{val:.6g}",
                "summary": summary,
                "script": first_line,
                "vars": {},
                "unused_inputs": [],
            }
        return {"ok": False, "note": None, "values": [], "tokens": [], "stdout": "", "summary": "", "script": "", "vars": {}, "unused_inputs": []}

    def _run_safe_python_math_eval_llama(
        self,
        question: str,
        options: Dict[str, str],
        contexts: Optional[List[Union[str, Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Phần 2.2 — Sinh & thực thi mã Python toán học tất định trên llama.cpp (`max_tokens=280`, `temperature=0.0`), kèm tự sửa 1 lượt nếu phát hiện biến dữ kiện bị bỏ quên."""
        try:
            messages = self._build_python_calc_messages(question, options, contexts=contexts)
            resp = self.llm.create_chat_completion(
                messages=messages,
                temperature=0.0,
                top_p=1.0,
                max_tokens=280,
            )
            raw_code = (resp["choices"][0]["message"]["content"] or "").strip()
            pkg = self._package_sandbox_result(raw_code)
            # Tự kiểm tra tĩnh AST: nếu có biến dữ kiện đầu vào đã khai báo nhưng CHƯA DÙNG -> nhắc sửa đúng 1 lượt!
            if pkg.get("ok") and pkg.get("unused_inputs"):
                unused_str = ", ".join(pkg["unused_inputs"])
                repair_msgs = messages + [
                    {"role": "assistant", "content": raw_code},
                    {
                        "role": "user",
                        "content": (
                            f"Phát hiện lỗi logic: các biến dữ kiện ({unused_str}) đã khai báo nhưng CHƯA ĐƯỢC SỬ DỤNG "
                            "trong bất kỳ công thức nào! Hãy kiểm tra lại từng công thức trong tài liệu tham khảo phía trên, "
                            "tính đầy đủ từng nhánh ràng buộc vật lý riêng biệt (không gộp nhầm công thức), dùng đủ mọi dữ kiện "
                            "rồi lấy min/max nếu cần và chỉ xuất lại 1 khối ```python ... ``` sạch in kết quả cuối bằng print(...)."
                        ),
                    },
                ]
                resp2 = self.llm.create_chat_completion(
                    messages=repair_msgs,
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=280,
                )
                raw_code2 = (resp2["choices"][0]["message"]["content"] or "").strip()
                pkg2 = self._package_sandbox_result(raw_code2)
                if pkg2.get("ok") and not pkg2.get("unused_inputs"):
                    return pkg2
            return pkg
        except Exception:
            return {"ok": False, "note": None, "values": [], "tokens": [], "stdout": "", "summary": "", "script": "", "vars": {}, "unused_inputs": []}

    def _run_safe_python_math_eval_vllm(
        self,
        question: str,
        options: Dict[str, str],
        contexts: Optional[List[Union[str, Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Phần 2.2 — Sinh & thực thi mã Python toán học tất định trên vLLM BF16 (`max_tokens=280`, `temperature=0.0`), kèm tự sửa 1 lượt nếu phát hiện biến dữ kiện bị bỏ quên."""
        try:
            msgs = self._build_python_calc_messages(question, options, contexts=contexts)
            prompt = self._vllm_format_messages(msgs[0]["content"], msgs[1]["content"])
            sp = self._vllm_make_sampling_params(max_tokens=280)
            ro = self.vllm_engine.generate([prompt], sp, use_tqdm=False)[0]
            raw_code = (ro.outputs[0].text or "").strip()
            pkg = self._package_sandbox_result(raw_code)
            if pkg.get("ok") and pkg.get("unused_inputs"):
                unused_str = ", ".join(pkg["unused_inputs"])
                repair_user = (
                    f"{msgs[1]['content']}\n\nMÃ TRƯỚC ĐÓ BỊ LỖI BỎ QUÊN BIẾN ({unused_str}):\n{raw_code}\n\n"
                    f"Hãy kiểm tra lại đúng từng công thức trong tài liệu tham khảo, sử dụng đầy đủ biến ({unused_str}) "
                    "trong đúng công thức riêng biệt rồi lấy min/max nếu có nhiều giới hạn và chỉ xuất lại 1 khối ```python ... ```."
                )
                prompt2 = self._vllm_format_messages(msgs[0]["content"], repair_user)
                ro2 = self.vllm_engine.generate([prompt2], sp, use_tqdm=False)[0]
                pkg2 = self._package_sandbox_result((ro2.outputs[0].text or "").strip())
                if pkg2.get("ok") and not pkg2.get("unused_inputs"):
                    return pkg2
            return pkg
        except Exception:
            return {"ok": False, "note": None, "values": [], "tokens": [], "stdout": "", "summary": "", "script": "", "vars": {}, "unused_inputs": []}

    def _compile_gbnf_safe(self, gbnf_str: str) -> Optional[Any]:
        try:
            return self._llama_cpp_mod.LlamaGrammar.from_string(gbnf_str)
        except Exception:
            return None

    def _cache_letter_tokens(self, model: Any) -> Dict[str, int]:
        mapping: Dict[str, int] = {}
        for ch in LETTERS:
            tids = model.tokenize(ch.encode("utf-8"), add_bos=False)
            mapping[ch] = int(tids[0])
        self._letter_token_cache[id(model)] = mapping
        return mapping

    def _cache_yn_tokens(self, model: Any) -> Dict[str, int]:
        mapping: Dict[str, int] = {}
        for ch in ("Y", "N"):
            tids = model.tokenize(ch.encode("utf-8"), add_bos=False)
            mapping[ch] = int(tids[0])
        self._yn_token_cache[id(model)] = mapping
        return mapping

    def _ensure_model_file(
        self,
        cfg: Dict[str, Any],
        default_path: str,
        default_repo: str,
        default_file: str,
    ) -> Path:
        model_path = resolve_path(cfg.get("model_path", default_path))
        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path

        offline = is_offline_mode(self.config)
        repo_id = cfg.get("repo_id", default_repo)
        filename = cfg.get("filename", default_file)

        if offline:
            raise FileNotFoundError(
                f"Không tìm thấy file mô hình GGUF tại '{model_path}' trong chế độ Offline.\n"
                f"Hãy chạy `python scripts/download_models.py` trước khi ngắt mạng."
            )

        logger.info("Đang tải tự động '%s/%s' về '%s'...", repo_id, filename, model_path)
        try:
            from huggingface_hub import hf_hub_download

            model_path.parent.mkdir(parents=True, exist_ok=True)
            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(model_path.parent),
            )
            resolved_download = Path(downloaded_path).resolve()
            if resolved_download != model_path and not model_path.exists():
                resolved_download.rename(model_path)
            return model_path
        except Exception as exc:
            raise RuntimeError(
                f"Không thể tải mô hình GGUF '{repo_id}/{filename}'. Chi tiết lỗi: {exc}"
            ) from exc

    def _compile_json_grammar(self) -> Optional[Any]:
        LlamaGrammar = self._llama_cpp_mod.LlamaGrammar
        try:
            return LlamaGrammar.from_string(MCQ_GBNF_GRAMMAR)
        except Exception:
            try:
                return LlamaGrammar.from_json_schema(json.dumps(MCQ_JSON_SCHEMA, ensure_ascii=False))
            except Exception as err:
                logger.warning("Không thể biên dịch LlamaGrammar JSON: %s", err)
                return None

    def _compile_fast_grammar(self) -> Optional[Any]:
        LlamaGrammar = self._llama_cpp_mod.LlamaGrammar
        try:
            return LlamaGrammar.from_string(FAST_SINGLE_LETTER_GBNF)
        except Exception:
            return None

    def _load_llama_with_vram_guard(
        self, model_path: Path, cfg: Dict[str, Any], role: str = "LLM"
    ) -> Tuple[Any, int]:
        Llama = self._llama_cpp_mod.Llama
        device = str(cfg.get("device", "cuda")).lower()
        configured_layers = 0 if device == "cpu" else int(cfg.get("n_gpu_layers", -1))
        n_ctx = int(cfg.get("n_ctx", 3072))
        n_batch = int(cfg.get("n_batch", 512))
        n_threads = int(cfg.get("n_threads", 6))
        flash_attn = bool(cfg.get("flash_attn", True))

        # Trên GPU Datacenter (A30/L40S), tự tăng n_batch lên 1024 để prefill cực nhanh
        if self.profile.tier in {"datacenter_24g", "datacenter_48g"}:
            n_batch = max(n_batch, 1024)

        fallback_candidates: List[int] = []
        for candidate in (configured_layers, 28, 20, 12, 0):
            if candidate not in fallback_candidates and (
                configured_layers == -1 or candidate <= configured_layers
            ):
                fallback_candidates.append(candidate)

        last_error: Optional[Exception] = None
        for layers in fallback_candidates:
            logger.info(
                "Đang nạp %s '%s' (n_gpu_layers=%d, n_ctx=%d, n_batch=%d, logits_all=False, flash_attn=%s)...",
                role,
                model_path.name,
                layers,
                n_ctx,
                n_batch,
                flash_attn,
            )
            try:
                # QUAN TRỌNG: logits_all=False giúp prefill nhanh gấp 8-10x và tiết kiệm ~1.5GB RAM/VRAM!
                instance = Llama(
                    model_path=str(model_path),
                    n_gpu_layers=layers,
                    n_ctx=n_ctx,
                    n_batch=n_batch,
                    n_threads=n_threads,
                    flash_attn=flash_attn,
                    logits_all=False,
                    verbose=False,
                )
                return instance, layers
            except TypeError:
                try:
                    instance = Llama(
                        model_path=str(model_path),
                        n_gpu_layers=layers,
                        n_ctx=n_ctx,
                        n_batch=n_batch,
                        n_threads=n_threads,
                        logits_all=False,
                        verbose=False,
                    )
                    return instance, layers
                except Exception as inner_err:
                    last_error = inner_err
            except Exception as err:
                last_error = err
                logger.warning(
                    "Lỗi khởi tạo %s ở n_gpu_layers=%d (%s) -> thử hạ số lớp GPU...",
                    role,
                    layers,
                    err,
                )

        raise RuntimeError(
            f"Không thể khởi tạo mô hình GGUF '{model_path}'. Lỗi cuối: {last_error}"
        )

    # ==========================================================================
    # 3. XÂY DỰNG PROMPT & CHUẨN HÓA ĐẦU RA
    # ==========================================================================

    def _format_joined_context(
        self,
        contexts: List[Union[str, Dict[str, Any]]],
        reserve_tokens: Optional[int] = None,
    ) -> str:
        reserve = reserve_tokens if reserve_tokens is not None else (self.max_tokens + 650)
        max_context_chars = max((self.n_ctx - reserve) * 2, 1600)
        context_blocks: List[str] = []
        used_chars = 0

        for idx, ctx in enumerate(contexts, start=1):
            ctx_text = (ctx["text"] if isinstance(ctx, dict) else str(ctx)).strip()
            block = f"--- ĐOẠN NGỮ CẢNH {idx} ---\n{ctx_text}"
            if used_chars + len(block) > max_context_chars:
                remain = max_context_chars - used_chars
                if remain > 200:
                    context_blocks.append(block[:remain].rstrip() + "...")
                break
            context_blocks.append(block)
            used_chars += len(block) + 2

        return "\n\n".join(context_blocks) if context_blocks else "(Không có ngữ cảnh bổ sung)"

    def _build_user_prompt(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        fast_mode: bool = False,
    ) -> str:
        joined_context = self._format_joined_context(contexts)

        valid_keys = [k for k in LETTERS if options.get(k)]
        option_lines = [f"{letter}. {options.get(letter, '').strip()}" for letter in valid_keys]
        joined_options = "\n".join(option_lines)

        router_block = ""
        if self.enable_question_router:
            q_type, _ = classify_question_type(question, options)
            router_block = f"{get_router_hint(q_type)}\n\n"
        calc_block = compute_formula_verification_hint(question, options)

        if len(valid_keys) == 2:
            instruction = (
                "Trả lời duy nhất 1 chữ cái A hoặc B:"
                if fast_mode
                else 'Hãy phân tích ngắn gọn bằng tiếng Việt dưới 50 từ và trả về JSON {"reasoning": "...", "answer": "A/B"}:'
            )
        else:
            instruction = (
                "Trả lời duy nhất 1 chữ cái A, B, C hoặc D:"
                if fast_mode
                else 'Hãy phân tích ngắn gọn bằng tiếng Việt dưới 50 từ và trả về JSON {"reasoning": "...", "answer": "A/B/C/D"}:'
            )

        return (
            f"NGỮ CẢNH TÀI LIỆU KỸ THUẬT:\n{joined_context}\n\n"
            f"{router_block}"
            f"{calc_block}"
            f"CÂU HỎI TRẮC NGHIỆM:\n{question.strip()}\n\n"
            f"CÁC PHƯƠNG ÁN LỰA CHỌN:\n{joined_options}\n\n"
            f"{instruction}"
        )

    @staticmethod
    def _build_binary_option_user_prompt(
        joined_context: str,
        question: str,
        letter: str,
        option_text: str,
        cot_mode: bool = False,
        extra_option_context: str = "",
    ) -> str:
        """
        Phần 3.1 & 3.4:
        Đặt `evidence_per_option[letter]` lên vị trí ưu tiên số 1 ngay đầu prompt (khi có)
        kèm ngữ cảnh tham khảo chung và đánh giá trung lập để tránh thiên kiến loại cực đoan.
        """
        tail = (
            f'Đánh giá trung lập phương án {letter} dựa trên bằng chứng trên và trả về JSON {{"reasoning": "...", "verdict": "Y" hoặc "N"}}:'
            if cot_mode
            else f"Phương án {letter} trên có ĐÚNG (phù hợp tài liệu và thỏa mãn câu hỏi) không? Chỉ trả lời Y hoặc N:"
        )
        opt_ctx_block = (
            f"BẰNG CHỨNG ƯU TIÊN CHO PHƯƠNG ÁN {letter}:\n{extra_option_context.strip()}\n\n"
            if extra_option_context.strip()
            else ""
        )
        return (
            f"{opt_ctx_block}"
            f"NGỮ CẢNH THAM KHẢO CHUNG:\n{joined_context}\n\n"
            f"CÂU HỎI (CHỌN NHIỀU ĐÁP ÁN):\n{question.strip()}\n\n"
            f"PHƯƠNG ÁN CẦN KIỂM TRA ({letter}):\n{option_text.strip()}\n\n"
            f"{tail}"
        )

    @staticmethod
    def _build_negation_fact_check_prompt(
        joined_context: str,
        question: str,
        letter: str,
        option_text: str,
        extra_option_context: str = "",
    ) -> str:
        """
        Phần 3.3 (Decomposed Negation):
        Đặt `evidence_per_option[letter]` lên vị trí ưu tiên số 1 và yêu cầu kiểm định độc lập
        bản thân phương án `{letter}` là ĐÚNG sự thật/CÓ THUỘC (`Y`) hay SAI/KHÔNG THUỘC (`N`).
        """
        opt_ctx_block = (
            f"BẰNG CHỨNG ƯU TIÊN CHO PHƯƠNG ÁN {letter}:\n{extra_option_context.strip()}\n\n"
            if extra_option_context.strip()
            else ""
        )
        return (
            f"{opt_ctx_block}"
            f"NGỮ CẢNH THAM KHẢO CHUNG:\n{joined_context}\n\n"
            f"CHỦ ĐỀ CÂU HỎI GỐC (câu hỏi phủ định/loại trừ — hãy bỏ qua từ phủ định khi kiểm định):\n{question.strip()}\n\n"
            f"PHƯƠNG ÁN CẦN KIỂM ĐỊNH ĐỘC LẬP ({letter}):\n{option_text.strip()}\n\n"
            f"Xét riêng nội dung kỹ thuật của phương án {letter} theo tài liệu: "
            "phát biểu/thành phần này là ĐÚNG SỰ THẬT / CÓ THUỘC chủ đề (Y) hay SAI SỰ THẬT / KHÔNG THUỘC (N)? "
            "Chỉ trả lời 1 chữ cái Y hoặc N:"
        )

    @staticmethod
    def _format_per_option_evidence_map(
        valid_letters: Tuple[str, ...],
        option_contexts: Optional[Dict[str, List[Union[str, Dict[str, Any]]]]],
        max_chars_per_chunk: int = 420,
    ) -> Dict[str, str]:
        extra_map: Dict[str, str] = {}
        if not option_contexts:
            return extra_map
        for letter in valid_letters:
            extra_list = option_contexts.get(letter) or []
            if extra_list:
                snippets: List[str] = []
                for ci, ch in enumerate(extra_list[:2], 1):
                    raw_t = ch["text"] if isinstance(ch, dict) else str(ch)
                    snippets.append(f"[Bằng chứng {letter}.{ci}] {raw_t.strip()[:max_chars_per_chunk]}")
                extra_map[letter] = "\n".join(snippets)
        return extra_map

    @staticmethod
    def _format_chatml_prompt(system_prompt: str, user_prompt: str) -> str:
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    @staticmethod
    def _parse_and_validate_response(raw_content: str) -> Dict[str, str]:
        cleaned = raw_content.strip()
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                reasoning = _trim_to_max_words(str(parsed.get("reasoning", "")), max_words=55)
                answer = str(parsed.get("answer", "")).strip().upper()
                if answer in LETTERS:
                    return {"reasoning": reasoning, "answer": answer}
        except json.JSONDecodeError:
            pass

        ans_match = re.search(r'"answer"\s*:\s*"([ABCDabcd])"', cleaned)
        reason_match = re.search(r'"reasoning"\s*:\s*"([^"]*)', cleaned)

        fallback_answer = ans_match.group(1).upper() if ans_match else "A"
        if not ans_match:
            standalone = re.findall(r"\b([ABCD])\b", cleaned)
            if standalone:
                fallback_answer = standalone[-1]

        fallback_reasoning = (
            reason_match.group(1) if reason_match else re.sub(r"\s+", " ", cleaned)
        )
        return {
            "reasoning": _trim_to_max_words(fallback_reasoning, max_words=55),
            "answer": fallback_answer,
        }

    # ==========================================================================
    # 4. SUY LUẬN SIÊU TỐC TRÊN LLAMA.CPP (ĐỌC TRỰC TIẾP LAST-TOKEN LOGITS)
    # ==========================================================================

    def _eval_last_token_logits_llama(
        self,
        model: Any,
        chatml: str,
        token_map: Dict[str, int],
    ) -> Dict[str, float]:
        """Prefill 1 lượt (logits_all=False) và đọc trực tiếp vector logits cho tập token mục tiêu."""
        tokens = model.tokenize(chatml.encode("utf-8"), add_bos=False, special=True)
        max_allowed = max(int(model.n_ctx()) - 8, 256)
        if len(tokens) > max_allowed:
            head = tokens[:128]
            tail = tokens[-(max_allowed - 128) :]
            tokens = head + tail

        model.reset()
        model.eval(tokens)

        n_vocab = int(model.n_vocab())
        try:
            logits_ptr = self._llama_cpp_mod.llama_get_logits_ith(model._ctx.ctx, -1)
            logits_arr = np.ctypeslib.as_array(logits_ptr, shape=(n_vocab,))
            return {k: float(logits_arr[tid]) for k, tid in token_map.items()}
        except Exception:
            last_scores = (
                model.eval_logits[-1]
                if hasattr(model, "eval_logits") and model.eval_logits
                else None
            )
            if last_scores is not None:
                return {k: float(last_scores[tid]) for k, tid in token_map.items()}
            return {k: 0.0 for k in token_map}

    def _score_single_token_logprobs_llama(
        self,
        model: Any,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        system_prompt: str = SYSTEM_PROMPT_FAST,
        valid_letters: Tuple[str, ...] = LETTERS,
    ) -> Tuple[str, Dict[str, float], float]:
        """
        Prefill 1 lượt với `logits_all=False` và đọc trực tiếp vector logits ở token cuối cùng
        (`llama_get_logits_ith(ctx, -1)`). Nhanh gấp 8-10x (~150ms) và cho xác suất chính xác tuyệt đối.
        """
        user_prompt = self._build_user_prompt(
            question=question, options=options, contexts=contexts, fast_mode=True
        )
        chatml = self._format_chatml_prompt(system_prompt, user_prompt)
        letter_tids = self._letter_token_cache.get(id(model)) or self._cache_letter_tokens(model)
        sub_tids = {ch: letter_tids[ch] for ch in valid_letters}
        raw_logits = self._eval_last_token_logits_llama(model, chatml, sub_tids)

        sorted_vals = sorted(raw_logits.values(), reverse=True)
        margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else 10.0
        probs = _softmax_dict(raw_logits, keys=valid_letters)
        best_letter = max(valid_letters, key=lambda k: probs[k])
        return best_letter, probs, round(margin, 3)

    def _score_single_token_with_details_llama(
        self,
        model: Any,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        system_prompt: str = SYSTEM_PROMPT_FAST,
        valid_letters: Tuple[str, ...] = LETTERS,
    ) -> Tuple[str, Dict[str, float], float, Dict[str, Dict[str, float]]]:
        user_prompt = self._build_user_prompt(
            question=question, options=options, contexts=contexts, fast_mode=True
        )
        chatml = self._format_chatml_prompt(system_prompt, user_prompt)
        letter_tids = self._letter_token_cache.get(id(model)) or self._cache_letter_tokens(model)
        sub_tids = {ch: letter_tids[ch] for ch in valid_letters}
        raw_logits = self._eval_last_token_logits_llama(model, chatml, sub_tids)
        sorted_vals = sorted(raw_logits.values(), reverse=True)
        margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else 10.0
        probs = _softmax_dict(raw_logits, keys=valid_letters)
        best_letter = max(valid_letters, key=lambda k: probs[k])
        opt_scores = _option_scores_from_logits(raw_logits, keys=valid_letters)
        return best_letter, probs, round(margin, 3), opt_scores

    def _score_yn_prompt_llama(
        self,
        model: Any,
        system_prompt: str,
        user_prompt: str,
    ) -> Tuple[float, float]:
        chatml = self._format_chatml_prompt(system_prompt, user_prompt)
        yn_tids = self._yn_token_cache.get(id(model)) or self._cache_yn_tokens(model)
        raw_logits = self._eval_last_token_logits_llama(model, chatml, yn_tids)
        margin = float(raw_logits["Y"] - raw_logits["N"])
        prob = _sigmoid(margin)
        return round(margin, 3), round(prob, 4)

    def _score_binary_yes_no_llama(
        self,
        model: Any,
        joined_context: str,
        question: str,
        letter: str,
        option_text: str,
        extra_option_context: str = "",
    ) -> Tuple[float, float]:
        """Chấm điểm nhị phân độc lập m_i = logit('Y') - logit('N') và p_i = sigmoid(m_i)."""
        user_prompt = self._build_binary_option_user_prompt(
            joined_context=joined_context,
            question=question,
            letter=letter,
            option_text=option_text,
            cot_mode=False,
            extra_option_context=extra_option_context,
        )
        return self._score_yn_prompt_llama(model, SYSTEM_PROMPT_BINARY_CHECK, user_prompt)

    def _score_binary_position_debiased(
        self,
        joined_context: str,
        question: str,
        letter: str,
        option_text: str,
        extra_option_context: str = "",
    ) -> Tuple[float, float]:
        """
        Phần 3.4 (Position-Debiased Label-Swap cho vùng tranh chấp của `multi_choice`):
        Chạy 2 lượt hoán đổi nhãn chọn/loại (A=Đúng/B=Sai và A=Sai/B=Đúng) để khử thiên kiến
        nhãn Y/N hoặc vị trí A/B, trả về `(m_debiased, p_yes_debiased)`.
        """
        opt_ctx_block = (
            f"BẰNG CHỨNG ƯU TIÊN CHO PHƯƠNG ÁN {letter}:\n{extra_option_context.strip()}\n\n"
            if extra_option_context.strip()
            else ""
        )
        base_body = (
            f"{opt_ctx_block}"
            f"NGỮ CẢNH THAM KHẢO CHUNG:\n{joined_context}\n\n"
            f"CÂU HỎI (CHỌN NHIỀU ĐÁP ÁN):\n{question.strip()}\n\n"
            f"PHƯƠNG ÁN CẦN ĐÁNH GIÁ ({letter}):\n{option_text.strip()}\n\n"
        )
        u_pass1 = (
            base_body
            + "LỰA CHỌN:\n"
            "A. Đúng — phương án này phù hợp tài liệu và cần được CHỌN.\n"
            "B. Sai — phương án này không phù hợp tài liệu và cần bị LOẠI.\n\n"
            "Chỉ trả lời 1 chữ cái A hoặc B:"
        )
        u_pass2 = (
            base_body
            + "LỰA CHỌN:\n"
            "A. Sai — phương án này không phù hợp tài liệu và cần bị LOẠI.\n"
            "B. Đúng — phương án này phù hợp tài liệu và cần được CHỌN.\n\n"
            "Chỉ trả lời 1 chữ cái A hoặc B:"
        )

        valid_ab = ("A", "B")
        if self.backend == "vllm":
            p1 = self._vllm_format_messages(SYSTEM_PROMPT_BINARY_LABEL_SWAP, u_pass1)
            p2 = self._vllm_format_messages(SYSTEM_PROMPT_BINARY_LABEL_SWAP, u_pass2)
            sp = self._vllm_make_sampling_params(max_tokens=1, choice_list=["A", "B"], logprobs=4)
            outs = self.vllm_engine.generate([p1, p2], sp, use_tqdm=False)
            _, probs1, _ = self._vllm_extract_letter_probs(outs[0], valid_ab)
            _, probs2, _ = self._vllm_extract_letter_probs(outs[1], valid_ab)
        else:
            letter_tids = self._letter_token_cache.get(id(self.llm)) or self._cache_letter_tokens(self.llm)
            sub_tids = {"A": letter_tids["A"], "B": letter_tids["B"]}
            raw1 = self._eval_last_token_logits_llama(
                self.llm, self._format_chatml_prompt(SYSTEM_PROMPT_BINARY_LABEL_SWAP, u_pass1), sub_tids
            )
            raw2 = self._eval_last_token_logits_llama(
                self.llm, self._format_chatml_prompt(SYSTEM_PROMPT_BINARY_LABEL_SWAP, u_pass2), sub_tids
            )
            probs1 = _softmax_dict(raw1, keys=valid_ab)
            probs2 = _softmax_dict(raw2, keys=valid_ab)

        p_yes = 0.5 * (float(probs1["A"]) + float(probs2["B"]))
        p_yes = max(min(p_yes, 0.9999), 0.0001)
        m_deb = math.log(p_yes / (1.0 - p_yes))
        return round(m_deb, 3), round(p_yes, 4)

    def _run_binary_cot(
        self,
        joined_context: str,
        question: str,
        letter: str,
        option_text: str,
        extra_option_context: str = "",
    ) -> Dict[str, str]:
        """Kiểm chứng sâu CoT ngắn cho 1 phương án vùng tranh chấp (-1.5 < m_i < +1.5)."""
        user_prompt = self._build_binary_option_user_prompt(
            joined_context=joined_context,
            question=question,
            letter=letter,
            option_text=option_text,
            cot_mode=True,
            extra_option_context=extra_option_context,
        )
        if self.backend == "vllm":
            prompt_str = self._vllm_format_messages(SYSTEM_PROMPT_BINARY_COT, user_prompt)
            sp = self._vllm_make_sampling_params(
                max_tokens=140, json_schema=BINARY_COT_JSON_SCHEMA
            )
            out = self.vllm_engine.generate([prompt_str], sp, use_tqdm=False)[0]
            raw_text = out.outputs[0].text or ""
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_BINARY_COT},
                {"role": "user", "content": user_prompt},
            ]
            call_kwargs: Dict[str, Any] = {
                "messages": messages,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 140,
            }
            if self.grammar_binary_cot is not None:
                call_kwargs["grammar"] = self.grammar_binary_cot
            else:
                call_kwargs["response_format"] = {
                    "type": "json_object",
                    "schema": BINARY_COT_JSON_SCHEMA,
                }
            resp = self.llm.create_chat_completion(**call_kwargs)
            raw_text = resp["choices"][0]["message"]["content"] or ""

        cleaned = raw_text.strip()
        try:
            parsed = json.loads(cleaned)
            v = str(parsed.get("verdict", "N")).strip().upper()[:1]
            if v in ("Y", "N"):
                return {
                    "verdict": v,
                    "reasoning": _trim_to_max_words(str(parsed.get("reasoning", "")), max_words=35),
                }
        except Exception:
            pass
        m = re.search(r'"verdict"\s*:\s*"([YNyn])"', cleaned)
        verdict = m.group(1).upper() if m else ("Y" if re.search(r"\bY\b", cleaned) else "N")
        return {
            "verdict": verdict,
            "reasoning": _trim_to_max_words(re.sub(r"\s+", " ", cleaned), max_words=35),
        }

    def _run_tf_cot(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
    ) -> Dict[str, str]:
        user_prompt = self._build_user_prompt(
            question=question, options=options, contexts=contexts, fast_mode=False
        )
        if self.backend == "vllm":
            prompt_str = self._vllm_format_messages(SYSTEM_PROMPT_TRUE_FALSE_COT, user_prompt)
            sp = self._vllm_make_sampling_params(max_tokens=160, json_schema=TF_COT_JSON_SCHEMA)
            out = self.vllm_engine.generate([prompt_str], sp, use_tqdm=False)[0]
            raw_text = out.outputs[0].text or ""
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_TRUE_FALSE_COT},
                {"role": "user", "content": user_prompt},
            ]
            call_kwargs: Dict[str, Any] = {
                "messages": messages,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 160,
            }
            if self.grammar_tf_cot is not None:
                call_kwargs["grammar"] = self.grammar_tf_cot
            else:
                call_kwargs["response_format"] = {
                    "type": "json_object",
                    "schema": TF_COT_JSON_SCHEMA,
                }
            resp = self.llm.create_chat_completion(**call_kwargs)
            raw_text = resp["choices"][0]["message"]["content"] or ""

        parsed = self._parse_and_validate_response(raw_text)
        if parsed["answer"] not in ("A", "B"):
            parsed["answer"] = "A"
        return parsed

    def _score_with_cyclic_shuffle_llama(
        self,
        model: Any,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
    ) -> Tuple[str, Dict[str, float]]:
        orig_ans, orig_probs, _ = self._score_single_token_logprobs_llama(
            model, question, options, contexts
        )
        if not self.enable_option_shuffle:
            return orig_ans, orig_probs

        perm_to_orig = CYCLIC_PERMUTATIONS[1]
        shuffled_opts = {new_k: options[orig_k] for new_k, orig_k in perm_to_orig.items()}
        _, shuf_probs_new, _ = self._score_single_token_logprobs_llama(
            model, question, shuffled_opts, contexts
        )
        shuf_probs_orig = {
            orig_k: shuf_probs_new[new_k] for new_k, orig_k in perm_to_orig.items()
        }
        avg_probs = {k: 0.5 * (orig_probs[k] + shuf_probs_orig[k]) for k in LETTERS}
        best = max(LETTERS, key=lambda k: avg_probs[k])
        return best, avg_probs

    def _run_primary_cot_llama(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
    ) -> Dict[str, str]:
        user_prompt = self._build_user_prompt(
            question=question, options=options, contexts=contexts, fast_mode=False
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_ACCURATE},
            {"role": "user", "content": user_prompt},
        ]
        call_kwargs: Dict[str, Any] = {
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.grammar_json is not None:
            call_kwargs["grammar"] = self.grammar_json
        else:
            call_kwargs["response_format"] = {
                "type": "json_object",
                "schema": MCQ_JSON_SCHEMA,
            }

        response = self.llm.create_chat_completion(**call_kwargs)
        raw_text = response["choices"][0]["message"]["content"] or ""
        return self._parse_and_validate_response(raw_text)

    def _run_calc_cot_llama(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        sandbox_note: Optional[str] = None,
    ) -> Dict[str, str]:
        """
        Tầng 4.2 — CoT Toán học Gọn & Chính xác (`max_tokens=256`, `temperature=0.0`):
          - Chỉ nạp Top-2 ngữ cảnh rerank cao nhất (+ kết quả Sandbox Python nếu có) để tối ưu tốc độ prefill (< 2.0s).
          - Yêu cầu kiểm tra mọi ràng buộc vật lý/điều kiện biên (min/max trước khi trừ overhead),
            quy đổi đơn vị SI đồng nhất và kết thúc bằng dòng chuẩn `KET_QUA: <giá trị số> | DAP_AN: <A/B/C/D>`.
        """
        top3_ctx: List[Union[str, Dict[str, Any]]] = list(contexts[:3])
        if sandbox_note:
            top3_ctx = [sandbox_note] + top3_ctx
        joined_context = self._format_joined_context(top3_ctx, reserve_tokens=560)
        calc_block = compute_formula_verification_hint(question, options)
        option_lines = "\n".join(f"{k}. {options.get(k, '').strip()}" for k in LETTERS if options.get(k))
        user_prompt = (
            f"NGỮ CẢNH TÀI LIỆU (TOP-2):\n{joined_context}\n\n"
            f"{calc_block}"
            f"CÂU HỎI TÍNH TOÁN:\n{question.strip()}\n\n"
            f"CÁC PHƯƠNG ÁN:\n{option_lines}\n\n"
            "Hãy trình bày ngắn gọn (3–5 dòng): đổi đồng nhất về đơn vị SI, kiểm tra đủ các giới hạn vật lý đồng thời "
            "(lấy min/max nếu có nhiều giới hạn trước khi trừ tỉ lệ/overhead), tính ra giá trị số rồi KẾT THÚC bằng đúng 1 dòng:\n"
            "KET_QUA: <các giá trị số chính> | DAP_AN: <A/B/C/D>"
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn là kỹ sư tính toán công nghiệp chính xác. Chỉ dựa trên công thức chuẩn và dữ kiện đề bài, "
                    "trình bày súc tích bằng tiếng Việt, không lặp dài dòng, kết thúc bằng dòng `KET_QUA: ... | DAP_AN: <A/B/C/D>`."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        response = self.llm.create_chat_completion(
            messages=messages,
            temperature=0.0,
            top_p=1.0,
            max_tokens=256,
        )
        raw_text = (response["choices"][0]["message"]["content"] or "").strip()

        ket_qua_str = ""
        ans_letter = ""
        m_kq = re.search(r"KET_QUA\s*:\s*([^\n|]+)", raw_text, re.IGNORECASE)
        if m_kq:
            ket_qua_str = m_kq.group(1).strip()
        m_da = re.search(r"DAP_AN\s*:\s*\(?([A-Da-d])\)?", raw_text, re.IGNORECASE)
        if m_da:
            ans_letter = m_da.group(1).upper()
        if not ans_letter:
            fallback = self._parse_and_validate_response(raw_text)
            ans_letter = fallback["answer"]
        clean_reason = re.sub(r"\s+", " ", raw_text).strip()
        return {
            "answer": ans_letter,
            "reasoning": _trim_to_max_words(clean_reason, max_words=75),
            "ket_qua": ket_qua_str,
        }

    # ==========================================================================
    # 5. SUY LUẬN SONG SONG TRÊN vLLM (LINUX DOCKER — A30 / L40 / L40S)
    # ==========================================================================

    def _vllm_make_sampling_params(
        self,
        max_tokens: int,
        choice_only: bool = False,
        choice_list: Optional[List[str]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        logprobs: Optional[int] = None,
    ) -> Any:
        from vllm import SamplingParams  # type: ignore

        kwargs: Dict[str, Any] = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
        }
        if logprobs is not None:
            kwargs["logprobs"] = logprobs

        choices = choice_list if choice_list else (list(LETTERS) if choice_only else None)

        # Tương thích đa phiên bản vLLM (StructuredOutputsParams ở bản mới / GuidedDecodingParams ở bản 0.7-0.11)
        guided_obj = None
        try:
            from vllm.sampling_params import StructuredOutputsParams  # type: ignore

            if choices is not None:
                guided_obj = StructuredOutputsParams(choice=choices)
            elif json_schema is not None:
                guided_obj = StructuredOutputsParams(json=json_schema)
            if guided_obj is not None:
                kwargs["structured_outputs"] = guided_obj
        except Exception:
            try:
                from vllm.sampling_params import GuidedDecodingParams  # type: ignore

                if choices is not None:
                    guided_obj = GuidedDecodingParams(choice=choices)
                elif json_schema is not None:
                    guided_obj = GuidedDecodingParams(json=json_schema)
                if guided_obj is not None:
                    kwargs["guided_decoding"] = guided_obj
            except Exception:
                pass

        return SamplingParams(**kwargs)

    def _vllm_format_messages(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return self.vllm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return self.vllm_tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                return self._format_chatml_prompt(system_prompt, user_prompt)

    @staticmethod
    def _vllm_extract_letter_probs(
        request_output: Any,
        valid_letters: Tuple[str, ...] = LETTERS,
    ) -> Tuple[str, Dict[str, float], float]:
        out0 = request_output.outputs[0]
        letter = (out0.text or valid_letters[0]).strip().upper()[:1]
        if letter not in valid_letters:
            letter = valid_letters[0]

        lps: Dict[str, float] = {}
        if out0.logprobs and len(out0.logprobs) > 0:
            first_step = out0.logprobs[0]
            if isinstance(first_step, dict):
                for lp_obj in first_step.values():
                    tok = str(getattr(lp_obj, "decoded_token", "")).strip().upper()
                    if tok in valid_letters and tok not in lps:
                        lps[tok] = float(getattr(lp_obj, "logprob", -20.0))

        if letter not in lps:
            lps[letter] = 0.0
        min_lp = min(lps.values())
        for k in valid_letters:
            lps.setdefault(k, min_lp - 10.0)

        sorted_vals = sorted(lps.values(), reverse=True)
        margin = float(sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else 10.0
        probs = _softmax_dict(lps, keys=valid_letters)
        best = max(valid_letters, key=lambda k: probs[k])
        return best, probs, round(margin, 3)

    @staticmethod
    def _vllm_extract_yes_no_margin(request_output: Any) -> Tuple[float, float]:
        out0 = request_output.outputs[0]
        verdict = (out0.text or "N").strip().upper()[:1]
        lps: Dict[str, float] = {}
        if out0.logprobs and len(out0.logprobs) > 0:
            first_step = out0.logprobs[0]
            if isinstance(first_step, dict):
                for lp_obj in first_step.values():
                    tok = str(getattr(lp_obj, "decoded_token", "")).strip().upper()
                    if tok in ("Y", "N") and tok not in lps:
                        lps[tok] = float(getattr(lp_obj, "logprob", -20.0))
        if verdict in ("Y", "N") and verdict not in lps:
            lps[verdict] = 0.0
        other = "N" if verdict == "Y" else "Y"
        lps.setdefault(other, lps.get(verdict, 0.0) - 6.0)
        margin = float(lps.get("Y", -6.0) - lps.get("N", -6.0))
        return round(margin, 3), round(_sigmoid(margin), 4)

    def _answer_mcq_batch_vllm(
        self,
        items: List[Tuple[str, Dict[str, str], List[Union[str, Dict[str, Any]]]]],
        mode: str,
    ) -> List[Dict[str, Any]]:
        """
        Xử lý song song cả lô câu hỏi trên vLLM (A30 / L40 / L40S):
          - Bước 1: Chấm 1-token logprobs song song cho toàn bộ lô.
          - Bước 2: Chạy Short-CoT JSON song song cho các câu cần suy luận sâu.
          - Bước 3: Chạy 4-way Cyclic Option Shuffling song song cho các câu phân vân!
        """
        norm_mode = mode.strip().lower()
        n = len(items)

        # Phân loại dạng câu hỏi (Question-Type Router) & khóa cứng nhánh tính toán tất định (Phần 2.1)
        q_types = [
            classify_question_type(q, opts)[0] if self.enable_question_router else "FACTUAL_SPEC"
            for q, opts, _ in items
        ]
        calc_lock_indices = {
            i
            for i, (q, opts, _) in enumerate(items)
            if requires_deterministic_python_calc(q, opts, q_type=q_types[i])
        }

        # Thực thi Safe Python Math Sandbox + Deterministic Numeric Alignment cho mọi câu tính toán
        # (BẤT KỂ chế độ `fast`, `adaptive` hay `accurate`!)
        sandbox_locked_map: Dict[int, Dict[str, Any]] = {}
        sandbox_notes_map: Dict[int, Dict[str, Any]] = {}
        for i in sorted(calc_lock_indices):
            q, opts, ctxs = items[i]
            sb = self._run_safe_python_math_eval_vllm(q, opts, contexts=ctxs)
            sandbox_notes_map[i] = sb
            align_hit = (
                align_answer_with_options_numerically(
                    computed_values=sb["values"],
                    options=opts,
                    computed_text=sb["stdout"],
                    rel_tol=0.015,
                    computed_tokens=sb["tokens"],
                )
                if sb.get("ok")
                else None
            )
            if align_hit is not None:
                win_l, align_note = align_hit
                synced_sb = _sync_option_scores(
                    {k: {"prob": 0.25, "margin": 0.0} for k in LETTERS},
                    final_answer=win_l,
                    keys=LETTERS,
                    mode="single_choice",
                    force_winner_prob=0.99,
                )
                reason_str = _trim_to_max_words(
                    f"Tính toán tất định Python Sandbox: {sb['summary']}. {align_note}",
                    max_words=75,
                )
                sandbox_locked_map[i] = {
                    "reasoning": reason_str,
                    "answer": win_l,
                    "predicted_answer": win_l,
                    "question_mode": "single_choice",
                    "selected_options": [win_l],
                    "option_scores": synced_sb,
                    "low_confidence_warning": False,
                    "question_type": q_types[i],
                    "confidence_margin": synced_sb[win_l]["margin"],
                    "verifier_triggered": False,
                    "numeric_aligned": True,
                    "verification_source": "Python Sandbox • Verified",
                }

        # Bước 1: 1-token logprob probe song song cho các câu chưa bị chốt cứng bởi Python Sandbox
        non_locked = [i for i in range(n) if i not in sandbox_locked_map]
        probes: Dict[int, Tuple[str, Dict[str, float], float]] = {}
        if non_locked:
            probe_prompts = [
                self._vllm_format_messages(
                    SYSTEM_PROMPT_FAST,
                    self._build_user_prompt(items[i][0], items[i][1], items[i][2], fast_mode=True),
                )
                for i in non_locked
            ]
            probe_sp = self._vllm_make_sampling_params(max_tokens=1, choice_only=True, logprobs=8)
            probe_outputs = self.vllm_engine.generate(probe_prompts, probe_sp, use_tqdm=False)
            for i, ro in zip(non_locked, probe_outputs):
                probes[i] = self._vllm_extract_letter_probs(ro)

        if norm_mode == "fast" and not (calc_lock_indices - set(sandbox_locked_map.keys())):
            out_fast: List[Dict[str, Any]] = []
            for i in range(n):
                if i in sandbox_locked_map:
                    out_fast.append(sandbox_locked_map[i])
                else:
                    ans, p_probs, margin = probes[i]
                    opt_scores = _sync_option_scores(
                        {
                            k: {"prob": round(float(p_probs.get(k, 0.0)), 4), "margin": round(margin if k == ans else -margin, 3)}
                            for k in LETTERS
                        },
                        final_answer=ans,
                        keys=LETTERS,
                    )
                    out_fast.append(
                        {
                            "reasoning": "Chế độ suy luận siêu tốc vLLM (1-token trực tiếp từ ngữ cảnh).",
                            "answer": ans,
                            "predicted_answer": ans,
                            "question_mode": "single_choice",
                            "selected_options": [ans],
                            "option_scores": opt_scores,
                            "low_confidence_warning": False,
                            "question_type": q_types[i],
                            "confidence_margin": margin,
                            "verifier_triggered": False,
                            "numeric_aligned": False,
                        }
                    )
            return out_fast

        # Xác định các câu cần chạy CoT (mọi câu tính toán chưa chốt được bằng sandbox đều BẮT BUỘC chạy CoT fallback!)
        cot_indices = []
        for i in non_locked:
            eff_thresh = (
                self.confidence_margin_threshold + 3.0
                if q_types[i] == "NEGATIVE_ELIMINATION"
                else self.confidence_margin_threshold
            )
            if i in calc_lock_indices or norm_mode == "accurate" or probes[i][2] < eff_thresh:
                cot_indices.append(i)

        cot_results: Dict[int, Dict[str, str]] = {}
        if cot_indices:
            cot_prompts = []
            for i in cot_indices:
                ctxs_i = list(items[i][2])
                sb_i = sandbox_notes_map.get(i)
                if sb_i and sb_i.get("note"):
                    ctxs_i = [sb_i["note"]] + ctxs_i[:2]
                cot_prompts.append(
                    self._vllm_format_messages(
                        SYSTEM_PROMPT_ACCURATE,
                        self._build_user_prompt(items[i][0], items[i][1], ctxs_i, fast_mode=False),
                    )
                )
            cot_sp = self._vllm_make_sampling_params(
                max_tokens=self.max_tokens, json_schema=MCQ_JSON_SCHEMA
            )
            cot_outputs = self.vllm_engine.generate(cot_prompts, cot_sp, use_tqdm=False)
            for idx, ro in zip(cot_indices, cot_outputs):
                cot_results[idx] = self._parse_and_validate_response(ro.outputs[0].text or "")

        # Bước 3: 4-way Cyclic Option Shuffling song song cho các câu phân vân / CoT lệch probe
        uncertain_indices = [
            i
            for i in cot_indices
            if i not in calc_lock_indices
            and self.enable_option_shuffle
            and (
                probes[i][2] < self.confidence_margin_threshold
                or cot_results[i]["answer"] != probes[i][0]
            )
        ]

        debiased_map: Dict[int, Tuple[str, Dict[str, float]]] = {}
        if uncertain_indices:
            probe_sp = self._vllm_make_sampling_params(max_tokens=1, choice_only=True, logprobs=8)
            shuf_prompts: List[str] = []
            shuf_meta: List[Tuple[int, Dict[str, str]]] = []
            for idx in uncertain_indices:
                q, opts, ctxs = items[idx]
                for perm in CYCLIC_PERMUTATIONS[1:]:
                    shuf_opts = {nk: opts[ok] for nk, ok in perm.items()}
                    shuf_prompts.append(
                        self._vllm_format_messages(
                            SYSTEM_PROMPT_FAST,
                            self._build_user_prompt(q, shuf_opts, ctxs, fast_mode=True),
                        )
                    )
                    shuf_meta.append((idx, perm))

            shuf_outputs = self.vllm_engine.generate(shuf_prompts, probe_sp, use_tqdm=False)
            accum: Dict[int, Dict[str, float]] = {
                idx: dict(probes[idx][1]) for idx in uncertain_indices
            }
            for (idx, perm), ro in zip(shuf_meta, shuf_outputs):
                _, p_new, _ = self._vllm_extract_letter_probs(ro)
                for nk, ok in perm.items():
                    accum[idx][ok] += p_new[nk]
            for idx in uncertain_indices:
                avg_p = {k: accum[idx][k] / 4.0 for k in LETTERS}
                best_deb = max(LETTERS, key=lambda k: avg_p[k])
                debiased_map[idx] = (best_deb, avg_p)

        final_outputs: List[Dict[str, Any]] = []
        for i in range(n):
            if i in sandbox_locked_map:
                final_outputs.append(sandbox_locked_map[i])
                continue
            probe_ans, probe_probs, margin = probes[i]
            opt_scores = {
                k: {
                    "prob": round(float(probe_probs.get(k, 0.0)), 4),
                    "margin": round(margin if k == probe_ans else -margin, 3),
                }
                for k in LETTERS
            }
            if i not in cot_results:
                opt_scores = _sync_option_scores(opt_scores, final_answer=probe_ans, keys=LETTERS)
                final_outputs.append(
                    {
                        "reasoning": (
                            f"vLLM BF16 (Qwen3-4B) đạt độ tin cậy cao (margin={margin:.2f}), "
                            f"chốt nhanh đáp án {probe_ans}."
                        ),
                        "answer": probe_ans,
                        "predicted_answer": probe_ans,
                        "question_mode": "single_choice",
                        "selected_options": [probe_ans],
                        "option_scores": opt_scores,
                        "low_confidence_warning": False,
                        "question_type": q_types[i],
                        "confidence_margin": margin,
                        "verifier_triggered": False,
                        "numeric_aligned": False,
                    }
                )
                continue

            cot_pred = cot_results[i]
            final_ans = cot_pred["answer"]
            final_reason = cot_pred["reasoning"]
            ver_triggered = i in debiased_map
            ver_ans = None
            numeric_aligned_i = False
            ver_source: Optional[str] = None

            if i in calc_lock_indices:
                sb_i = sandbox_notes_map.get(i) or {}
                align_fb = align_answer_with_options_numerically(
                    computed_values=sb_i.get("values") or [],
                    options=items[i][1],
                    computed_text=final_reason,
                    rel_tol=0.015,
                    computed_tokens=sb_i.get("tokens") or [],
                )
                if align_fb is not None:
                    aligned_l, align_note = align_fb
                    numeric_aligned_i = True
                    ver_source = "Python Sandbox • Verified"
                    if aligned_l != final_ans:
                        final_ans = aligned_l
                        final_reason = _trim_to_max_words(f"[{align_note}] {final_reason}", max_words=75)

            if ver_triggered:
                deb_ans, deb_probs = debiased_map[i]
                ver_ans = deb_ans
                ver_source = "4-way Cyclic Permutation • Verified"
                opt_scores = {
                    k: {"prob": round(float(deb_probs.get(k, 0.0)), 4), "margin": opt_scores[k]["margin"]}
                    for k in LETTERS
                }
                if deb_ans != final_ans and deb_probs.get(deb_ans, 0.0) >= 0.65:
                    final_ans = deb_ans
                    final_reason = _trim_to_max_words(
                        f"[Kiểm chứng 4-way Permutation chọn {deb_ans}] {final_reason}",
                        max_words=55,
                    )

            opt_scores = _sync_option_scores(
                opt_scores,
                final_answer=final_ans,
                keys=LETTERS,
                mode="single_choice",
                min_winner_prob=0.80 if ver_triggered else 0.76,
                force_winner_prob=0.99 if numeric_aligned_i else None,
            )
            final_outputs.append(
                {
                    "reasoning": final_reason,
                    "answer": final_ans,
                    "predicted_answer": final_ans,
                    "question_mode": "single_choice",
                    "selected_options": [final_ans],
                    "option_scores": opt_scores,
                    "low_confidence_warning": False,
                    "question_type": q_types[i],
                    "confidence_margin": opt_scores.get(final_ans, {}).get("margin", margin),
                    "verifier_triggered": ver_triggered,
                    "numeric_aligned": numeric_aligned_i,
                    "verification_source": ver_source,
                    "primary_answer": cot_pred["answer"],
                    "verifier_answer": ver_ans,
                }
            )
        return final_outputs

    # ==========================================================================
    # 5B. SUY LUẬN CHUYÊN DỤNG: MULTI-SELECT, DECOMPOSED NEGATION & TRUE/FALSE
    # ==========================================================================

    def _answer_negation_decomposed(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        mode: str,
        q_type: str,
        option_contexts: Optional[Dict[str, List[Union[str, Dict[str, Any]]]]] = None,
    ) -> Dict[str, Any]:
        """
        Phần 3.3 — Nhánh Phủ định phân rã (`KHÔNG ĐÚNG` / `SAI` / `NGOẠI TRỪ` / `KHÔNG THUỘC`):
          - Đảo thành bài toán kiểm định Đúng/Sai độc lập từng phương án `A/B/C/D`
            kèm `evidence_per_option[i]` ở đầu prompt (`m_i = logit(Đúng) - logit(Sai)`).
          - Chốt phương án có `m_i` NHỎ NHẤT (Sai / Không thuộc rõ ràng nhất) và cập nhật
            mảng xác suất chuẩn hóa theo `softmax(-m_i / T)`.
          - Nếu 2 phương án tranh chấp sát nhau (`m_2nd - m_min < 1.5`) hoặc `mode == accurate`,
            chạy thêm 1 lượt CoT đối chiếu tổng thể để bảo đảm độ chính xác tuyệt đối, đồng thời
            đồng bộ 100% `option_scores`.
        """
        valid_letters = tuple(k for k in LETTERS if options.get(k))
        joined_context = self._format_joined_context(contexts, reserve_tokens=560)
        extra_ctx_by_letter = self._format_per_option_evidence_map(valid_letters, option_contexts)
        norm_mode = (mode or "adaptive").strip().lower()

        fact_margins: Dict[str, float] = {}
        if self.backend == "vllm":
            prompts = [
                self._vllm_format_messages(
                    SYSTEM_PROMPT_NEGATION_FACT_CHECK,
                    self._build_negation_fact_check_prompt(
                        joined_context,
                        question,
                        letter,
                        options[letter],
                        extra_option_context=extra_ctx_by_letter.get(letter, ""),
                    ),
                )
                for letter in valid_letters
            ]
            sp = self._vllm_make_sampling_params(max_tokens=1, choice_list=["Y", "N"], logprobs=6)
            outputs = self.vllm_engine.generate(prompts, sp, use_tqdm=False)
            for letter, ro in zip(valid_letters, outputs):
                m_val, _ = self._vllm_extract_yes_no_margin(ro)
                fact_margins[letter] = m_val
        else:
            for letter in valid_letters:
                u_prompt = self._build_negation_fact_check_prompt(
                    joined_context,
                    question,
                    letter,
                    options[letter],
                    extra_option_context=extra_ctx_by_letter.get(letter, ""),
                )
                m_val, _ = self._score_yn_prompt_llama(
                    self.llm, SYSTEM_PROMPT_NEGATION_FACT_CHECK, u_prompt
                )
                fact_margins[letter] = m_val

        decomp_ans, neg_scores = compute_negation_softmax_scores(
            fact_margins, temperature=2.0, keys=valid_letters
        )
        sorted_m = sorted(fact_margins.values())
        min_m = sorted_m[0] if sorted_m else 0.0
        second_m = sorted_m[1] if len(sorted_m) >= 2 else min_m
        gap = round(float(second_m - min_m), 3)

        final_ans = decomp_ans
        verifier_triggered = False
        ver_source = "Decomposed Negation • Verified"
        margin_summary = ", ".join(f"{k}:{fact_margins[k]:+.1f}" for k in valid_letters)
        final_reason = _trim_to_max_words(
            f"Kiểm định độc lập từng phương án cho câu phủ định ({margin_summary}): "
            f"phương án {decomp_ans} có độ tin cậy Đúng thấp nhất (m={fact_margins[decomp_ans]:+.2f}) nên là phương án sai/ngoại trừ.",
            max_words=60,
        )

        # Nếu phân tách chưa đủ lớn (`gap < 1.5`) hoặc toàn bộ các phương án đều có m_i > +1.5
        # (hoặc mode == accurate) -> chạy thêm 1 lượt CoT đối chiếu chống lỗi hiểu nhầm cực phủ định!
        need_cot_tiebreak = (
            norm_mode == "accurate"
            or gap < 1.5
            or min_m > 1.5
        )
        cot_ans: Optional[str] = None
        if need_cot_tiebreak and norm_mode != "fast":
            verifier_triggered = True
            if self.backend == "vllm":
                p_cot = self._vllm_format_messages(
                    SYSTEM_PROMPT_ACCURATE,
                    self._build_user_prompt(question, options, contexts, fast_mode=False),
                )
                sp_cot = self._vllm_make_sampling_params(
                    max_tokens=self.max_tokens, json_schema=MCQ_JSON_SCHEMA
                )
                ro_cot = self.vllm_engine.generate([p_cot], sp_cot, use_tqdm=False)[0]
                cot_pred = self._parse_and_validate_response(ro_cot.outputs[0].text or "")
            else:
                cot_pred = self._run_primary_cot_llama(
                    question=question, options=options, contexts=contexts
                )
            cot_ans = cot_pred["answer"]
            if cot_ans == decomp_ans:
                final_reason = _trim_to_max_words(
                    f"[Đồng thuận Kiểm định Phủ định + CoT: {decomp_ans} (m={fact_margins[decomp_ans]:+.1f})] {cot_pred['reasoning']}",
                    max_words=60,
                )
            elif min_m < -1.5 and gap >= 2.5:
                final_ans = decomp_ans
                final_reason = _trim_to_max_words(
                    f"Kiểm định Phủ định độc lập phát hiện {decomp_ans} sai rõ rệt (m={fact_margins[decomp_ans]:+.1f}, cách biệt {gap:.1f} so với các ý còn lại).",
                    max_words=60,
                )
            else:
                final_ans = cot_ans
                ver_source = "Decomposed Negation + CoT • Verified"
                final_reason = _trim_to_max_words(cot_pred["reasoning"], max_words=60)

        synced_scores = _sync_option_scores(
            neg_scores,
            final_answer=final_ans,
            keys=valid_letters,
            mode="single_choice",
            min_winner_prob=0.76,
        )
        return {
            "reasoning": final_reason,
            "answer": final_ans,
            "predicted_answer": final_ans,
            "question_mode": "single_choice",
            "selected_options": [final_ans],
            "option_scores": synced_scores,
            "low_confidence_warning": False,
            "question_type": q_type,
            "confidence_margin": synced_scores.get(final_ans, {}).get("margin", gap),
            "verifier_triggered": verifier_triggered,
            "numeric_aligned": False,
            "verification_source": ver_source,
            "primary_answer": decomp_ans,
            "verifier_answer": cot_ans,
            "fact_margins": fact_margins,
        }

    def _answer_multi_choice(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        q_type: str,
        option_contexts: Optional[Dict[str, List[Union[str, Dict[str, Any]]]]] = None,
    ) -> Dict[str, Any]:
        """
        Phần 3.4 — Chấm điểm nhị phân độc lập từng phương án (Chống thiên kiến loại cực đoan):
          - Đặt `evidence_per_option[i]` lên đầu prompt + prompt đánh giá trung lập (tránh ý diễn đạt lại bị sụp m = -20).
          - Trích động `exact_k = extract_exact_k(question)`: nếu có `exact_k`, luôn chốt đúng Top-K cao điểm nhất.
          - Nếu không có `exact_k`: chạy kiểm chứng hoán đổi nhãn (Position-Debiased Label-Swap) cho vùng tranh chấp
            (`|m_i| < 3.5` hoặc khi câu số nhiều mới chọn `< 2` ý), không bao giờ trả kết quả rỗng.
          - Đồng bộ 100% mảng `option_scores` với `selected_options` trước khi trả về.
        """
        valid_letters = tuple(k for k in LETTERS if options.get(k))
        joined_context = self._format_joined_context(contexts, reserve_tokens=620)
        exact_k = extract_exact_k(question)
        extra_ctx_by_letter = self._format_per_option_evidence_map(valid_letters, option_contexts)

        primary_margins: Dict[str, float] = {}
        if self.backend == "vllm":
            prompts = [
                self._vllm_format_messages(
                    SYSTEM_PROMPT_BINARY_CHECK,
                    self._build_binary_option_user_prompt(
                        joined_context,
                        question,
                        letter,
                        options[letter],
                        cot_mode=False,
                        extra_option_context=extra_ctx_by_letter.get(letter, ""),
                    ),
                )
                for letter in valid_letters
            ]
            sp = self._vllm_make_sampling_params(
                max_tokens=1, choice_list=["Y", "N"], logprobs=6
            )
            outputs = self.vllm_engine.generate(prompts, sp, use_tqdm=False)
            for letter, ro in zip(valid_letters, outputs):
                m_val, _ = self._vllm_extract_yes_no_margin(ro)
                primary_margins[letter] = m_val
        else:
            for letter in valid_letters:
                m_val, _ = self._score_binary_yes_no_llama(
                    self.llm,
                    joined_context,
                    question,
                    letter,
                    options[letter],
                    extra_option_context=extra_ctx_by_letter.get(letter, ""),
                )
                primary_margins[letter] = m_val

        initial_pos = [k for k in valid_letters if primary_margins[k] >= 0.0]
        contested_letters: set[str] = {k for k in valid_letters if abs(primary_margins[k]) < 3.5}
        if exact_k is None and len(initial_pos) < 2:
            ranked_unselected = sorted(
                [k for k in valid_letters if k not in initial_pos],
                key=lambda k: primary_margins[k],
                reverse=True,
            )
            for k in ranked_unselected[:2]:
                contested_letters.add(k)

        selected_options: List[str] = []
        option_scores: Dict[str, Dict[str, float]] = {}
        final_margins: Dict[str, float] = {}
        cot_notes: List[str] = []
        verifier_triggered = False
        position_debiased_used = False

        for letter in valid_letters:
            m_4b = primary_margins[letter]
            final_m = m_4b
            ext_ctx = extra_ctx_by_letter.get(letter, "")

            if exact_k is None and letter in contested_letters:
                verifier_triggered = True
                position_debiased_used = True
                m_deb, _ = self._score_binary_position_debiased(
                    joined_context=joined_context,
                    question=question,
                    letter=letter,
                    option_text=options[letter],
                    extra_option_context=ext_ctx,
                )
                if m_4b < -3.5 and m_deb > 0.6:
                    final_m = round(0.25 * m_4b + 0.75 * m_deb, 3)
                else:
                    final_m = round(0.5 * m_4b + 0.5 * m_deb, 3)

                if self.backend != "vllm" and self.verifier_llm is not None and abs(final_m) < 1.5:
                    m_15b, _ = self._score_binary_yes_no_llama(
                        self.verifier_llm,
                        joined_context,
                        question,
                        letter,
                        options[letter],
                        extra_option_context=ext_ctx,
                    )
                    final_m = round(0.75 * final_m + 0.25 * m_15b, 3)

                if abs(final_m) < 0.85:
                    cot = self._run_binary_cot(
                        joined_context, question, letter, options[letter], extra_option_context=ext_ctx
                    )
                    chosen = cot["verdict"] == "Y"
                    if chosen and final_m < 0.0:
                        final_m = round(abs(final_m) + 0.35, 3)
                    elif not chosen and final_m > 0.0:
                        final_m = round(-abs(final_m) - 0.35, 3)
                    if cot.get("reasoning"):
                        cot_notes.append(f"{letter} ({cot['verdict']}): {cot['reasoning']}")
                else:
                    chosen = final_m >= 0.0
            else:
                chosen = final_m >= 0.0

            final_margins[letter] = final_m
            option_scores[letter] = {
                "prob": round(_sigmoid(final_m), 4),
                "margin": round(final_m, 3),
            }
            if chosen:
                selected_options.append(letter)

        low_conf_warning = False
        exact_k_applied = False
        if exact_k is not None and 1 <= exact_k <= len(valid_letters):
            ranked_letters = sorted(valid_letters, key=lambda k: final_margins[k], reverse=True)
            top_k_set = set(ranked_letters[:exact_k])
            selected_options = [k for k in valid_letters if k in top_k_set]
            exact_k_applied = True
        elif not selected_options and valid_letters:
            best_fallback = max(valid_letters, key=lambda k: final_margins[k])
            selected_options = [best_fallback]
            low_conf_warning = True

        option_scores = _sync_option_scores(
            option_scores,
            final_answer=selected_options[0] if selected_options else "",
            keys=valid_letters,
            mode="multi_choice",
            selected_options=selected_options,
        )

        predicted_answer = ", ".join(selected_options)
        min_abs_margin = round(min(abs(v) for v in final_margins.values()), 3) if final_margins else 0.0

        rejected = [k for k in valid_letters if k not in selected_options]
        sel_summary = ", ".join(f"{k} (m={final_margins[k]:+.1f})" for k in selected_options)
        rej_summary = ", ".join(f"{k} (m={final_margins[k]:+.1f})" for k in rejected) if rejected else "không có"
        base_reason = (
            f"Chấm độc lập từng phương án (Binary Y/N"
            + (f", ràng buộc exact_k={exact_k}" if exact_k_applied else "")
            + (", Position-Debiased" if position_debiased_used else "")
            + f"): chọn {sel_summary}; loại {rej_summary}."
        )
        if cot_notes:
            base_reason += " Kiểm chứng sâu: " + " | ".join(cot_notes[:2])
        if low_conf_warning:
            base_reason = "[Cảnh báo độ tin cậy thấp — chọn phương án cao nhất] " + base_reason

        ver_src = (
            f"Binary Y/N • exact_k={exact_k}"
            if exact_k_applied
            else ("Binary Y/N • Position-Debiased" if position_debiased_used else "Binary Y/N")
        )
        return {
            "reasoning": _trim_to_max_words(base_reason, max_words=60),
            "answer": predicted_answer,
            "predicted_answer": predicted_answer,
            "question_mode": "multi_choice",
            "selected_options": selected_options,
            "exact_k": exact_k,
            "option_scores": option_scores,
            "low_confidence_warning": low_conf_warning,
            "question_type": q_type,
            "confidence_margin": min_abs_margin,
            "verifier_triggered": verifier_triggered,
            "numeric_aligned": False,
            "verification_source": ver_src,
        }

    def _answer_true_false(
        self,
        question: str,
        options: Dict[str, str],
        contexts: List[Union[str, Dict[str, Any]]],
        mode: str,
        q_type: str,
    ) -> Dict[str, Any]:
        """
        Phần 2.3.1 — Chấm Đúng/Sai (hiện lẫn ẩn) nhanh (< 1.5s) & khử thiên kiến chọn 'Đúng':
          - Dùng Top-3 ngữ cảnh rerank cao nhất cho tốc độ prefill nhanh (< 1.0s).
          - Chấm 1-token 2-way (`A: Đúng` vs `B: Sai`):
            + Nếu `|margin| >= 3.0`: chốt tức thì trong 1 lượt LLM.
            + Nếu `|margin| < 3.0`: chạy thêm đúng 1 lượt hoán đổi vị trí (`A: Sai, B: Đúng`)
              để triệt tiêu thiên kiến vị trí của LLM 4B (chỉ gọi thêm CoT nếu sau hoán đổi vẫn sát 50/50 hoặc mode=accurate).
        """
        valid_letters = ("A", "B")
        tf_opts = {"A": options.get("A", "Đúng"), "B": options.get("B", "Sai")}
        tf_contexts = list(contexts[:3])
        norm_mode = mode.strip().lower()

        if self.backend == "vllm":
            p_orig = self._vllm_format_messages(
                SYSTEM_PROMPT_TRUE_FALSE,
                self._build_user_prompt(question, tf_opts, tf_contexts, fast_mode=True),
            )
            sp = self._vllm_make_sampling_params(max_tokens=1, choice_list=["A", "B"], logprobs=4)
            ro_orig = self.vllm_engine.generate([p_orig], sp, use_tqdm=False)[0]
            probe_ans, orig_probs, margin = self._vllm_extract_letter_probs(ro_orig, valid_letters)
            opt_scores = {
                k: {
                    "prob": round(float(orig_probs[k]), 4),
                    "margin": round(margin if k == probe_ans else -margin, 3),
                }
                for k in valid_letters
            }
        else:
            probe_ans, orig_probs, margin, opt_scores = self._score_single_token_with_details_llama(
                self.llm,
                question,
                tf_opts,
                tf_contexts,
                system_prompt=SYSTEM_PROMPT_TRUE_FALSE,
                valid_letters=valid_letters,
            )

        final_ans = probe_ans
        final_probs = dict(orig_probs)
        verifier_triggered = False
        ver_source: Optional[str] = None
        final_reason = (
            f"Kiểm định Đúng/Sai 2 chiều đạt độ tin cậy cao (margin={margin:.2f}), "
            f"chốt {probe_ans} ({tf_opts[probe_ans]})."
        )

        # Nếu |margin| < 3.0 (hoặc mode=accurate) -> chạy đúng 1 lượt hoán đổi vị trí A/B khử thiên kiến
        if abs(margin) < self.true_false_swap_margin or norm_mode == "accurate":
            verifier_triggered = True
            ver_source = "Position-Swap • Debiased"
            swapped_opts = {"A": tf_opts["B"], "B": tf_opts["A"]}
            if self.backend == "vllm":
                p_swap = self._vllm_format_messages(
                    SYSTEM_PROMPT_TRUE_FALSE,
                    self._build_user_prompt(question, swapped_opts, tf_contexts, fast_mode=True),
                )
                sp = self._vllm_make_sampling_params(max_tokens=1, choice_list=["A", "B"], logprobs=4)
                ro_swap = self.vllm_engine.generate([p_swap], sp, use_tqdm=False)[0]
                _, swap_probs_new, _ = self._vllm_extract_letter_probs(ro_swap, valid_letters)
            else:
                _, swap_probs_new, _ = self._score_single_token_logprobs_llama(
                    self.llm,
                    question,
                    swapped_opts,
                    tf_contexts,
                    system_prompt=SYSTEM_PROMPT_TRUE_FALSE,
                    valid_letters=valid_letters,
                )

            swap_probs_orig = {"A": swap_probs_new["B"], "B": swap_probs_new["A"]}
            avg_primary = {k: 0.5 * (orig_probs[k] + swap_probs_orig[k]) for k in valid_letters}

            if self.backend != "vllm" and self.verifier_llm is not None:
                _, v_orig, _ = self._score_single_token_logprobs_llama(
                    self.verifier_llm,
                    question,
                    tf_opts,
                    tf_contexts,
                    system_prompt=SYSTEM_PROMPT_TRUE_FALSE,
                    valid_letters=valid_letters,
                )
                _, v_swap_new, _ = self._score_single_token_logprobs_llama(
                    self.verifier_llm,
                    question,
                    swapped_opts,
                    tf_contexts,
                    system_prompt=SYSTEM_PROMPT_TRUE_FALSE,
                    valid_letters=valid_letters,
                )
                v_avg = {"A": 0.5 * (v_orig["A"] + v_swap_new["B"]), "B": 0.5 * (v_orig["B"] + v_swap_new["A"])}
                final_probs = {
                    k: self.primary_weight * avg_primary[k] + self.verifier_weight * v_avg[k]
                    for k in valid_letters
                }
            else:
                final_probs = avg_primary

            deb_ans = max(valid_letters, key=lambda k: final_probs[k])
            deb_conf = float(final_probs[deb_ans])

            # Nếu sau hoán đổi vị trí đã nghiêng rõ (>= 0.62) ở chế độ fast/adaptive -> chốt nhanh (< 1.5s)!
            if norm_mode != "accurate" and deb_conf >= 0.62:
                final_ans = deb_ans
                final_reason = (
                    f"Kiểm định hoán đổi vị trí A/B (khử thiên kiến Đúng/Sai) đạt {deb_conf * 100:.1f}%, "
                    f"chốt {deb_ans} ({tf_opts[deb_ans]})."
                )
            else:
                cot_res = self._run_tf_cot(question, tf_opts, tf_contexts)
                final_ans = cot_res["answer"]
                final_reason = cot_res["reasoning"]
                if deb_ans != final_ans and deb_conf >= 0.72:
                    final_ans = deb_ans
                    final_reason = _trim_to_max_words(
                        f"[Khử thiên kiến hoán đổi A/B chọn {deb_ans}] {final_reason}",
                        max_words=55,
                    )

            p_a = max(min(final_probs["A"], 0.9999), 0.0001)
            eff_m = round(math.log(p_a / (1.0 - p_a)), 3)
            opt_scores = {
                "A": {"prob": round(float(final_probs["A"]), 4), "margin": eff_m},
                "B": {"prob": round(float(final_probs["B"]), 4), "margin": round(-eff_m, 3)},
            }
            margin = round(abs(eff_m), 3)

        # Đồng bộ 100% mảng xác suất Đúng/Sai với đáp án chốt cuối
        opt_scores = _sync_option_scores(
            opt_scores,
            final_answer=final_ans,
            keys=valid_letters,
            mode="true_false",
            min_winner_prob=0.78,
        )
        return {
            "reasoning": final_reason,
            "answer": final_ans,
            "predicted_answer": final_ans,
            "question_mode": "true_false",
            "selected_options": [final_ans],
            "option_scores": opt_scores,
            "low_confidence_warning": False,
            "question_type": q_type,
            "confidence_margin": opt_scores.get(final_ans, {}).get("margin", margin),
            "verifier_triggered": verifier_triggered,
            "numeric_aligned": False,
            "verification_source": ver_source,
        }

    # ==========================================================================
    # 6. GIAO DIỆN CÔNG KHAI: ĐƠN LẺ (`answer_mcq`) & HÀNG LOẠT (`answer_mcq_batch`)
    # ==========================================================================

    def answer_mcq(
        self,
        question: str,
        options: Union[Dict[str, str], List[str]],
        contexts: List[Union[str, Dict[str, Any]]],
        mode: str = "accurate",
        question_mode: str = "auto",
        option_contexts: Optional[Dict[str, List[Union[str, Dict[str, Any]]]]] = None,
    ) -> Dict[str, Any]:
        norm_opts = normalize_mcq_options(options)
        # Tầng 1: Chuẩn hóa toán học & Unicode tổng quát cho 100% đầu vào trước suy luận
        question, norm_opts_clean = normalize_mcq_payload(question, norm_opts)
        norm_opts = norm_opts_clean or norm_opts

        resolved_q_mode = (
            detect_question_mode(question, norm_opts)
            if (not question_mode or question_mode == "auto")
            else question_mode.strip().lower()
        )
        # Bảo vệ: nếu chỉ có 2 phương án A/B thì luôn chạy nhánh true_false
        if len(norm_opts) == 2:
            resolved_q_mode = "true_false"

        q_type = (
            classify_question_type(question, norm_opts)[0]
            if self.enable_question_router
            else "FACTUAL_SPEC"
        )

        if resolved_q_mode == "multi_choice":
            return self._answer_multi_choice(
                question, norm_opts, contexts, q_type=q_type, option_contexts=option_contexts
            )
        if resolved_q_mode == "true_false":
            return self._answer_true_false(question, norm_opts, contexts, mode=mode, q_type=q_type)

        norm_mode = mode.strip().lower()
        need_python_calc = requires_deterministic_python_calc(question, norm_opts, q_type=q_type)

        # Phần 3.3: Nhánh Phủ định phân rã (`NEGATIVE_ELIMINATION`) — chạy đồng nhất trên cả vLLM lẫn llama.cpp!
        if q_type == "NEGATIVE_ELIMINATION" and not need_python_calc:
            return self._answer_negation_decomposed(
                question=question,
                options=norm_opts,
                contexts=contexts,
                mode=mode,
                q_type=q_type,
                option_contexts=option_contexts,
            )

        # Nếu có `option_contexts` cho câu So sánh / phương án dài, bổ sung tối đa 2 đoạn bằng chứng độc lập điểm cao nhất
        if option_contexts and not need_python_calc:
            seen_cids = {
                str(c.get("chunk_id", ""))
                for c in contexts
                if isinstance(c, dict) and c.get("chunk_id") is not None
            }
            extra_pool: List[Dict[str, Any]] = []
            for lst in option_contexts.values():
                for ch in lst[:1]:
                    if isinstance(ch, dict):
                        cid = str(ch.get("chunk_id", ""))
                        if cid and cid not in seen_cids:
                            seen_cids.add(cid)
                            extra_pool.append(ch)
            if extra_pool:
                extra_pool.sort(key=lambda x: float(x.get("rerank_score", 0.0)), reverse=True)
                contexts = list(contexts) + extra_pool[:2]

        if self.backend == "vllm":
            return self._answer_mcq_batch_vllm([(question, norm_opts, contexts)], mode=mode)[0]

        # Phần 2.1 & 2.2: KHÓA CỨNG NHÁNH TÍNH TOÁN TẤT ĐỊNH (`CALCULATION_FORMULA`) —
        # Bất kể chế độ `fast`, `adaptive` hay `accurate`, VÔ HIỆU HÓA nhánh 1-token và margin short-circuit,
        # chạy thẳng Safe Python Math Sandbox + Deterministic Numeric Alignment!
        if need_python_calc:
            sb = self._run_safe_python_math_eval_llama(question, norm_opts, contexts=contexts)
            align_hit = (
                align_answer_with_options_numerically(
                    computed_values=sb["values"],
                    options=norm_opts,
                    computed_text=sb["stdout"],
                    rel_tol=0.015,
                    computed_tokens=sb["tokens"],
                )
                if sb.get("ok")
                else None
            )
            if align_hit is not None:
                aligned_letter, align_note = align_hit
                synced_scores = _sync_option_scores(
                    {k: {"prob": 0.25, "margin": 0.0} for k in LETTERS},
                    final_answer=aligned_letter,
                    keys=LETTERS,
                    mode="single_choice",
                    force_winner_prob=0.99,
                )
                reason_clean = _trim_to_max_words(
                    f"Tính toán tất định Python Sandbox: {sb['summary']}. {align_note}",
                    max_words=75,
                )
                return {
                    "reasoning": reason_clean,
                    "answer": aligned_letter,
                    "predicted_answer": aligned_letter,
                    "question_mode": "single_choice",
                    "selected_options": [aligned_letter],
                    "option_scores": synced_scores,
                    "low_confidence_warning": False,
                    "question_type": q_type,
                    "confidence_margin": synced_scores[aligned_letter]["margin"],
                    "verifier_triggered": False,
                    "numeric_aligned": True,
                    "verification_source": "Python Sandbox • Verified",
                    "primary_answer": aligned_letter,
                    "verifier_answer": None,
                }

            # Fallback an toàn 1 lần sang CoT toán học ngắn gọn (Top-2 ngữ cảnh; KHÔNG dán nhãn [CHÍNH XÁC]
            # nếu đầu ra Sandbox không khớp bất kỳ phương án A/B/C/D nào để tránh đánh lạc hướng CoT!)
            cot_pred = self._run_calc_cot_llama(
                question=question,
                options=norm_opts,
                contexts=contexts,
                sandbox_note=None,
            )
            final_answer = cot_pred["answer"]
            final_reasoning = cot_pred["reasoning"]
            numeric_aligned = False
            ver_source: Optional[str] = None
            align_fb = align_answer_with_options_numerically(
                computed_values=sb.get("values") or [],
                options=norm_opts,
                computed_text=cot_pred.get("ket_qua", ""),
                rel_tol=0.015,
                computed_tokens=sb.get("tokens") or [],
            )
            if align_fb is not None:
                aligned_letter, align_note = align_fb
                numeric_aligned = True
                ver_source = "Python Sandbox • Verified"
                if aligned_letter != final_answer:
                    logger.info(
                        "Deterministic Numeric Alignment (fallback CoT) điều chỉnh: %s -> %s (%s)",
                        final_answer,
                        aligned_letter,
                        align_note,
                    )
                    final_answer = aligned_letter
                    final_reasoning = _trim_to_max_words(f"[{align_note}] {final_reasoning}", max_words=75)

            _, _, margin_fb, base_scores = self._score_single_token_with_details_llama(
                self.llm, question, norm_opts, contexts
            )
            synced_scores = _sync_option_scores(
                base_scores,
                final_answer=final_answer,
                keys=LETTERS,
                mode="single_choice",
                min_winner_prob=0.82,
                force_winner_prob=0.99 if numeric_aligned else None,
            )
            return {
                "reasoning": final_reasoning,
                "answer": final_answer,
                "predicted_answer": final_answer,
                "question_mode": "single_choice",
                "selected_options": [final_answer],
                "option_scores": synced_scores,
                "low_confidence_warning": False,
                "question_type": q_type,
                "confidence_margin": synced_scores.get(final_answer, {}).get("margin", margin_fb),
                "verifier_triggered": False,
                "numeric_aligned": numeric_aligned,
                "verification_source": ver_source,
                "primary_answer": cot_pred["answer"],
                "verifier_answer": None,
            }

        # 1. Chế độ siêu tốc (chỉ cho câu lý thuyết/tra cứu — câu tính toán đã bị khóa cứng ở trên!): 1-token last-logits (~150ms!)
        if norm_mode == "fast":
            letter, _, margin, opt_scores = self._score_single_token_with_details_llama(
                self.llm, question, norm_opts, contexts
            )
            opt_scores = _sync_option_scores(opt_scores, final_answer=letter, keys=LETTERS)
            return {
                "reasoning": "Chế độ suy luận siêu tốc (1-token trực tiếp từ ngữ cảnh).",
                "answer": letter,
                "predicted_answer": letter,
                "question_mode": "single_choice",
                "selected_options": [letter],
                "option_scores": opt_scores,
                "low_confidence_warning": False,
                "question_type": q_type,
                "confidence_margin": margin,
                "verifier_triggered": False,
                "numeric_aligned": False,
                "verification_source": None,
            }

        # 2. Thăm dò độ tin cậy bằng 1-token last-logits (~150ms!)
        probe_ans, _, margin, opt_scores = self._score_single_token_with_details_llama(
            self.llm, question, norm_opts, contexts
        )

        # Chế độ adaptive: câu lý thuyết rõ ràng chốt ngay để tối ưu tốc độ;
        # Riêng câu hỏi PHỦ ĐỊNH/LOẠI TRỪ nâng ngưỡng an toàn (+3.0) chống lỗi đảo cực logic!
        effective_threshold = (
            self.confidence_margin_threshold + 3.0
            if q_type == "NEGATIVE_ELIMINATION"
            else self.confidence_margin_threshold
        )
        if norm_mode == "adaptive" and margin >= effective_threshold:
            opt_scores = _sync_option_scores(opt_scores, final_answer=probe_ans, keys=LETTERS)
            return {
                "reasoning": (
                    f"LLM Chính (Qwen3-4B) đạt độ tin cậy cao (margin={margin:.2f}), "
                    f"chốt nhanh đáp án {probe_ans}."
                ),
                "answer": probe_ans,
                "predicted_answer": probe_ans,
                "question_mode": "single_choice",
                "selected_options": [probe_ans],
                "option_scores": opt_scores,
                "low_confidence_warning": False,
                "question_type": q_type,
                "confidence_margin": margin,
                "verifier_triggered": False,
                "numeric_aligned": False,
                "verification_source": None,
            }

        # 3. Suy luận Short-CoT JSON chuẩn trên LLM Chính
        numeric_aligned = False
        cot_pred = self._run_primary_cot_llama(
            question=question, options=norm_opts, contexts=contexts
        )
        final_answer = cot_pred["answer"]
        final_reasoning = cot_pred["reasoning"]

        verifier_triggered = False
        verifier_answer: Optional[str] = None
        ver_source_sc: Optional[str] = None

        # 4. Cross-Check theo luật đồng thuận cao:
        #    - Dual-LLM: Cyclic Permutation trên cả Primary + Verifier 1.5B.
        #    - Single-LLM (5.23B): khi CoT mâu thuẫn với Probe, chạy Cyclic Permutation tự kiểm chứng trên Primary (~150ms).
        need_dual_check = (
            self.verifier_llm is not None
            and (margin < self.confidence_margin_threshold or cot_pred["answer"] != probe_ans)
        )
        need_single_cyclic_check = (
            self.verifier_llm is None
            and cot_pred["answer"] != probe_ans
        )
        if need_dual_check and self.verifier_llm is not None:
            verifier_triggered = True
            ver_source_sc = "Dual-LLM Cross-Check • Verified"
            primary_debiased_ans, primary_debiased = self._score_with_cyclic_shuffle_llama(
                self.llm, question, norm_opts, contexts
            )
            verifier_answer, verifier_probs = self._score_with_cyclic_shuffle_llama(
                self.verifier_llm, question, norm_opts, contexts
            )
            for k in LETTERS:
                blended_p = (
                    self.primary_weight * primary_debiased.get(k, 0.0)
                    + self.verifier_weight * verifier_probs.get(k, 0.0)
                )
                opt_scores[k]["prob"] = round(float(blended_p), 4)

            unanimous_override = (
                primary_debiased_ans == verifier_answer
                and verifier_answer != final_answer
                and primary_debiased.get(verifier_answer, 0.0) >= 0.60
                and verifier_probs.get(verifier_answer, 0.0) >= 0.55
            )
            if unanimous_override:
                logger.info(
                    "Dual-LLM Cross-Check đồng thuận điều chỉnh: PrimaryCoT=%s -> %s "
                    "(p_prim=%.2f, p_ver=%.2f, margin=%.2f)",
                    final_answer,
                    verifier_answer,
                    primary_debiased.get(verifier_answer, 0.0),
                    verifier_probs.get(verifier_answer, 0.0),
                    margin,
                )
                final_answer = verifier_answer
                final_reasoning = _trim_to_max_words(
                    f"[Kiểm chứng chéo Dual-LLM đồng thuận chọn {verifier_answer}] {final_reasoning}",
                    max_words=55,
                )
        elif need_single_cyclic_check:
            verifier_triggered = True
            ver_source_sc = "Cyclic Permutation • Verified"
            primary_debiased_ans, primary_debiased = self._score_with_cyclic_shuffle_llama(
                self.llm, question, norm_opts, contexts
            )
            for k in LETTERS:
                opt_scores[k]["prob"] = round(float(primary_debiased.get(k, 0.0)), 4)
            if (
                primary_debiased_ans != final_answer
                and primary_debiased.get(primary_debiased_ans, 0.0) >= 0.75
            ):
                logger.info(
                    "Single-LLM Cyclic Permutation tự kiểm chứng điều chỉnh: CoT=%s -> %s (p_cyclic=%.2f, probe=%s, margin=%.2f)",
                    final_answer,
                    primary_debiased_ans,
                    primary_debiased.get(primary_debiased_ans, 0.0),
                    probe_ans,
                    margin,
                )
                final_answer = primary_debiased_ans
                final_reasoning = _trim_to_max_words(
                    f"[Tự kiểm chứng hoán vị vòng đồng thuận chọn {primary_debiased_ans} (p={primary_debiased[primary_debiased_ans]:.2f})] {final_reasoning}",
                    max_words=60,
                )

        # Tầng 4.4 / Phần 3.2: Đồng bộ tuyệt đối mảng xác suất `option_scores` với `final_answer` chốt cuối!
        opt_scores = _sync_option_scores(
            opt_scores,
            final_answer=final_answer,
            keys=LETTERS,
            mode="single_choice",
            min_winner_prob=0.78,
        )
        effective_margin = opt_scores.get(final_answer, {}).get("margin", margin)

        return {
            "reasoning": final_reasoning,
            "answer": final_answer,
            "predicted_answer": final_answer,
            "question_mode": "single_choice",
            "selected_options": [final_answer],
            "option_scores": opt_scores,
            "low_confidence_warning": False,
            "question_type": q_type,
            "confidence_margin": effective_margin,
            "verifier_triggered": verifier_triggered,
            "numeric_aligned": numeric_aligned,
            "verification_source": ver_source_sc,
            "primary_answer": cot_pred["answer"],
            "verifier_answer": verifier_answer,
        }

    def answer_mcq_batch(
        self,
        items: List[Tuple[str, Union[Dict[str, str], List[str]], List[Union[str, Dict[str, Any]]]]],
        mode: str = "adaptive",
        question_modes: Optional[List[str]] = None,
        option_contexts_list: Optional[List[Optional[Dict[str, List[Union[str, Dict[str, Any]]]]]]] = None,
    ) -> List[Dict[str, Any]]:
        """Chấm hàng loạt: chạy song song trên vLLM (A30/L40S) hoặc tuần tự siêu nhanh trên llama.cpp."""
        normalized_items = [
            (q, normalize_mcq_options(opts), ctxs) for q, opts, ctxs in items
        ]
        resolved_modes: List[str] = []
        resolved_types: List[str] = []
        for idx, (q, opts, _) in enumerate(normalized_items):
            req_m = question_modes[idx] if (question_modes and idx < len(question_modes)) else "auto"
            rm = detect_question_mode(q, opts) if (not req_m or req_m == "auto") else req_m.strip().lower()
            if len(opts) == 2:
                rm = "true_false"
            resolved_modes.append(rm)
            resolved_types.append(
                classify_question_type(q, opts)[0] if self.enable_question_router else "FACTUAL_SPEC"
            )

        if self.backend == "vllm":
            out_map: Dict[int, Dict[str, Any]] = {}
            single_indices = [
                i
                for i, (m, qt) in enumerate(zip(resolved_modes, resolved_types))
                if m == "single_choice" and qt != "NEGATIVE_ELIMINATION"
            ]
            if single_indices:
                single_batch = [normalized_items[i] for i in single_indices]
                single_preds = self._answer_mcq_batch_vllm(single_batch, mode=mode)
                for i, pred in zip(single_indices, single_preds):
                    out_map[i] = pred
            for i, (m, qt) in enumerate(zip(resolved_modes, resolved_types)):
                if i not in out_map:
                    q, opts, ctxs = normalized_items[i]
                    opt_ctxs_i = (
                        option_contexts_list[i]
                        if (option_contexts_list and i < len(option_contexts_list))
                        else None
                    )
                    out_map[i] = self.answer_mcq(
                        q, opts, ctxs, mode=mode, question_mode=m, option_contexts=opt_ctxs_i
                    )
            return [out_map[i] for i in range(len(normalized_items))]

        return [
            self.answer_mcq(
                q,
                opts,
                ctxs,
                mode=mode,
                question_mode=rm,
                option_contexts=(
                    option_contexts_list[i]
                    if (option_contexts_list and i < len(option_contexts_list))
                    else None
                ),
            )
            for i, ((q, opts, ctxs), rm) in enumerate(zip(normalized_items, resolved_modes))
        ]

    def answer_freeform(
        self,
        question: str,
        contexts: List[Union[str, Dict[str, Any]]],
        max_tokens: int = 640,
    ) -> Dict[str, Any]:
        """
        Chế độ Trợ lý Kỹ thuật Doanh nghiệp (Enterprise On-Premise Chat):
        Trả lời tự do bằng tiếng Việt dựa hoàn toàn trên kho tài liệu nội bộ kèm cơ chế chống bịa đặt.
        Hỗ trợ đồng thời cả backend `vllm` (A30/L40S) và `llama_cpp` (Windows).
        """
        max_context_chars = max((self.n_ctx - max_tokens - 550) * 2, 1800)
        blocks: List[str] = []
        used = 0
        top_score = 0.0
        for idx, ctx in enumerate(contexts, start=1):
            if isinstance(ctx, dict):
                top_score = max(top_score, float(ctx.get("rerank_score", 0.0)))
                txt = str(ctx.get("text", "")).strip()
            else:
                txt = str(ctx).strip()
            block = f"--- NGỮ CẢNH {idx} ---\n{txt}"
            if used + len(block) > max_context_chars:
                remain = max_context_chars - used
                if remain > 220:
                    blocks.append(block[:remain].rstrip() + "...")
                break
            blocks.append(block)
            used += len(block) + 2

        joined_ctx = "\n\n".join(blocks) if blocks else "(Không tìm thấy đoạn tài liệu phù hợp)"
        grounded = bool(blocks) and (top_score >= 0.12 if contexts and isinstance(contexts[0], dict) else True)
        user_prompt = (
            f"TÀI LIỆU KỸ THUẬT NỘI BỘ:\n{joined_ctx}\n\n"
            f"CÂU HỎI CỦA KỸ SƯ:\n{question.strip()}\n\n"
            "Hãy trả lời chính xác, có cấu trúc (gạch đầu dòng nếu cần) dựa trên tài liệu trên và nêu rõ nguồn trích dẫn:"
        )

        if self.backend == "vllm":
            from vllm import SamplingParams  # type: ignore

            prompt_str = self._vllm_format_messages(SYSTEM_PROMPT_ENTERPRISE, user_prompt)
            sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
            out = self.vllm_engine.generate([prompt_str], sp, use_tqdm=False)[0]
            answer_text = (out.outputs[0].text or "").strip()
        else:
            resp = self.llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_ENTERPRISE},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
            )
            answer_text = str(resp["choices"][0]["message"]["content"]).strip()

        if not answer_text:
            answer_text = "Hiện chưa tìm thấy đủ căn cứ trong kho tài liệu nội bộ để trả lời câu hỏi này."
            grounded = False

        return {
            "answer_text": answer_text,
            "grounded": grounded,
            "retrieval_confidence": round(top_score, 4),
            "llm_backend": self.backend,
        }

    def close(self) -> None:
        if self.vllm_engine is not None:
            del self.vllm_engine
            self.vllm_engine = None
        for attr in ("verifier_llm", "llm"):
            inst = getattr(self, attr, None)
            if inst is not None:
                close_fn = getattr(inst, "close", None)
                if callable(close_fn):
                    close_fn()
                setattr(self, attr, None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
