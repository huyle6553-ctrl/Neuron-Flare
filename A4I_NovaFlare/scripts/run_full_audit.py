"""
Script: scripts/run_full_audit.py
---------------------------------
Lệnh kiểm toán tổng thể 1-chạm (Master Pre-Submission Audit) xác nhận toàn bộ dự án
A4I_NovaFlare (Giai đoạn A + B + C + D) đạt chuẩn 100% Offline trước khi nộp bài / vào phòng thi:
  1. Kiểm tra cú pháp Python toàn bộ `src/`, `scripts/`, `training/`, `tests/`.
  2. Kiểm tra nhận diện phần cứng & ma trận dự toán VRAM A30/L40S (`check_hardware_profile.py`).
  3. Kiểm toán tuân thủ thể lệ (`verify_compliance.py`: 6.720B <= 7.0B, 0 Cloud API, 0 GGUF dư thừa).
  4. Gate 1 (Dữ liệu & 0-token Profiling).
  5. Gate 2 (Hybrid Retrieval GPU vectors.pt + Rerank Recall@TopK = 100%).
  6. Stage B Innovations Unit Tests (Contextual Index, Decomposition, Neighbor ±1, Question Router).
  7. Stage C QLoRA Dataset Dry-Run Validation (0% leakage, nhãn cân bằng A/B/C/D).
  8. Gate 4 FastAPI Full Endpoints (6/6 + Tab Ghost-Text + List Options).
Xuất chứng chỉ kiểm toán JSON tại `vector_store/final_audit_certificate.json`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent


def _run_step(name: str, cmd: List[str], env: Dict[str, str]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    passed = proc.returncode == 0
    badge = "PASS" if passed else "FAIL"
    print(f"  [{badge}] {name:<44} ({elapsed:5.2f}s)", flush=True)
    if not passed:
        tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        print(f"         ERROR: {tail}", flush=True)
    return {
        "step": name,
        "passed": passed,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
    }


def main() -> None:
    py = sys.executable
    env = dict(os.environ)
    env["OFFLINE_MODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"

    py_files = [
        str(p.relative_to(ROOT))
        for folder in ("src", "scripts", "training", "tests")
        for p in sorted((ROOT / folder).glob("*.py"))
    ]

    steps = [
        ("1. Python Syntax (py_compile all modules)", [py, "-m", "py_compile", *py_files]),
        ("2. Hardware Profile & A30/L40S VRAM Matrix", [py, "scripts/check_hardware_profile.py"]),
        ("3. Rule Compliance (<=7B, 0 Cloud, Clean)", [py, "scripts/verify_compliance.py"]),
        ("4. Gate 1 — Data & 0-Token Profiling", [py, "tests/test_stage1_data.py"]),
        ("5. Gate 2 — GPU Retrieval & Rerank Recall", [py, "tests/test_stage2_retrieval.py"]),
        ("6. Stage B — 4 RAG Innovations Unit Suite", [py, "tests/test_stageB_innovations.py"]),
        ("7. Stage C — QLoRA Dry-Run & Leak Check", [py, "training/train_qlora.py", "--dry-run"]),
        ("8. Gate 4 — FastAPI + Tab + List Options", [py, "tests/test_stage4_api.py"]),
        ("9. Multimodal PA1 — Image + Text (4 Real Imgs)", [py, "tests/test_multimodal_pa1.py"]),
    ]

    print("\n" + "=" * 78)
    print(" KIỂM TOÁN TỔNG THỂ 1-CHẠM (MASTER PRE-SUBMISSION AUDIT — 100% OFFLINE)")
    print("=" * 78)

    t_all = time.perf_counter()
    results = [_run_step(name, cmd, env) for name, cmd in steps]
    total_sec = round(time.perf_counter() - t_all, 2)
    all_ok = all(r["passed"] for r in results)

    cert = {
        "project": "A4I_NovaFlare",
        "offline_mode": True,
        "all_passed": all_ok,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_checks": len(results),
        "total_elapsed_sec": total_sec,
        "checks": results,
    }
    cert_path = ROOT / "vector_store" / "final_audit_certificate.json"
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_text(json.dumps(cert, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print(
        f" KẾT QUẢ CHUNG: {'PASS 100%' if all_ok else 'CÓ LỖI'} "
        f"({cert['passed_count']}/{cert['total_checks']} bước đạt | Tổng thời gian: {total_sec:.2f}s)"
    )
    print(f" Chứng chỉ kiểm toán lưu tại: {cert_path}")
    print("=" * 78 + "\n")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
