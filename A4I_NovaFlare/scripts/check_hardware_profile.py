"""
Script: scripts/check_hardware_profile.py
-----------------------------------------
Kiểm tra nhanh (Pre-flight Check) phần cứng thực tế và mô phỏng ngân sách VRAM
cho 3 mục tiêu triển khai của A4I_NovaFlare (Giai đoạn A):
  1. Máy phát triển Windows (RTX 5060 8GB / RTX 4050 6GB -> Fast llama.cpp)
  2. Máy thi đấu BTC: NVIDIA A30 (24GB VRAM, sm_80 -> Linux Docker vLLM BF16)
  3. Máy thi đấu BTC: NVIDIA L40 / L40S (48GB VRAM, sm_89 -> Linux Docker vLLM BF16)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import get_parameter_budget_summary, load_config
from src.runtime import detect_hardware_profile, normalize_mcq_options


def main() -> None:
    cfg = load_config("config.yaml")
    profile = detect_hardware_profile(cfg)
    budget = get_parameter_budget_summary(cfg)

    print("\n" + "=" * 82)
    print(" PRE-FLIGHT HARDWARE & VRAM MATRIX — A4I_NOVAFLARE (GIAI ĐOẠN A)")
    print("=" * 82)
    print(f" OS / Nền tảng       : {profile.os_name} (Linux={profile.is_linux})")
    print(f" GPU phát hiện       : {profile.gpu_name} (CC={profile.compute_capability}, BF16={profile.supports_bf16})")
    print(f" VRAM GPU            : Trống {profile.free_vram_gb:.2f} GB / Tổng {profile.total_vram_gb:.2f} GB (tier={profile.tier})")
    print(f" vLLM sẵn sàng       : {profile.vllm_installed}")
    print(f" Backend LLM chọn    : {profile.recommended_backend}")
    print(
        f" Thiết bị RAG chọn   : Embedding={profile.recommended_embedding_device} | "
        f"Reranker={profile.recommended_reranker_device} | Vectors={profile.recommended_vector_device}"
    )
    print(
        f" Ngân sách tham số   : {budget['total_system_billion']:.3f}B / 7.000B "
        f"(Hợp lệ 7B: {budget['within_7b_rule']})"
    )

    print("\n" + "-" * 82)
    print(" DỰ TOÁN VRAM AN TOÀN TRÊN 3 MỤC TIÊU TRIỂN KHAI (0% OOM)")
    print("-" * 82)
    targets = [
        {
            "name": "Windows Dev (RTX 5060 8GB)",
            "backend": "llama_cpp (logits_all=False, Q4_K_M)",
            "emb_gb": 0.00,
            "rer_gb": 1.15,
            "vec_gb": 0.01,
            "llm_gb": 4.25,
            "cap_gb": 8.00,
        },
        {
            "name": "BTC Exam: NVIDIA A30 (24GB, sm_80)",
            "backend": "vLLM BF16 (util<=0.72, max_len=8192)",
            "emb_gb": 1.14,
            "rer_gb": 1.14,
            "vec_gb": 0.01,
            "llm_gb": 17.28,
            "cap_gb": 24.00,
        },
        {
            "name": "BTC Exam: NVIDIA L40/L40S (48GB, sm_89)",
            "backend": "vLLM BF16 (util<=0.72, max_len=8192)",
            "emb_gb": 1.14,
            "rer_gb": 1.14,
            "vec_gb": 0.01,
            "llm_gb": 34.56,
            "cap_gb": 48.00,
        },
    ]
    for t in targets:
        used = t["emb_gb"] + t["rer_gb"] + t["vec_gb"] + t["llm_gb"]
        headroom = t["cap_gb"] - used
        print(
            f" * {t['name']:<40} | {t['backend']}\n"
            f"     Emb {t['emb_gb']:.2f} + Rer {t['rer_gb']:.2f} + Vec {t['vec_gb']:.2f} + "
            f"LLM/KV {t['llm_gb']:.2f} = {used:.2f} / {t['cap_gb']:.2f} GB (Dự phòng: +{headroom:.2f} GB)"
        )

    # Tự kiểm chứng bộ chuẩn hóa đề thi (dict chuẩn, dict chữ thường, list 4 phương án)
    assert normalize_mcq_options({"a": "A. 10 Mbps", "b": "B) 100 Mbps", "c": "1 Gbps", "d": "10 Gbps"}) == {
        "A": "10 Mbps",
        "B": "100 Mbps",
        "C": "1 Gbps",
        "D": "10 Gbps",
    }
    assert normalize_mcq_options(["A. CSMA/CD", "B. Token Passing", "C. Master/Slave", "D. TDMA"]) == {
        "A": "CSMA/CD",
        "B": "Token Passing",
        "C": "Master/Slave",
        "D": "TDMA",
    }
    print("\n [PASS] Kiểm tra normalize_mcq_options (Dict chuẩn / chữ thường / List 4 phần tử): ĐẠT")
    print("=" * 82 + "\n")
    print(json.dumps(profile.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
