"""
Kiểm thử toàn diện Giai đoạn C (QLoRA Dataset + Dry-Run) & Giai đoạn D (Universal Exam Runner):
  1. Tạo bộ dữ liệu QLoRA 4-way Cyclic Permutation (`training/prepare_dataset.py`) -> 0% leakage, cân bằng 25% A/B/C/D.
  2. Chạy `training/train_qlora.py --dry-run` xác nhận toàn vẹn ChatML & ngân sách 6.720B < 7.0B.
  3. Kiểm thử `scripts/run_exam_submission.py` ở chế độ 100% Offline qua 3 kịch bản phòng thi:
       - Đề định dạng CSV (4 cột A/B/C/D tách rời)
       - Đề định dạng JSONL (options dạng List + 1 dòng lỗi cố ý kiểm chứng Zero-Crash)
       - Cơ chế `--resume` khôi phục từ checkpoint nguyên tử.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_exam_submission import run_exam_submission
from src import resolve_path
from training.prepare_dataset import build_finetune_splits
from training.train_qlora import run_qlora_training


def main() -> None:
    # ------------------------------------------------------------------
    # 1. KIỂM DUYỆT GIAI ĐOẠN C: TẠO DỮ LIỆU QLORA + DRY-RUN VALIDATION
    # ------------------------------------------------------------------
    prep_audit = build_finetune_splits(val_ratio=0.2, augment_train_cyclic=True, seed=42)
    assert prep_audit["leakage_count"] == 0, "Phát hiện rò rỉ dữ liệu Train/Val!"
    assert prep_audit["train_samples_after_cyclic_aug"] == prep_audit["train_unique_questions"] * 4
    # Với 4-way Cyclic Permutation, 4 nhãn A/B/C/D trên tập Train phải cân bằng TUYỆT ĐỐI!
    dist_vals = list(prep_audit["train_label_distribution"].values())
    assert len(set(dist_vals)) == 1, f"Phân bố nhãn Train sau 4-way Cyclic phải bằng nhau: {prep_audit['train_label_distribution']}"
    print(
        f"  [1/4] Stage C prepare_dataset: PASS ({prep_audit['train_samples_after_cyclic_aug']} train, "
        f"{prep_audit['val_samples']} val, 0% leakage, label balance={prep_audit['train_label_distribution']})"
    )

    dry_audit = run_qlora_training(dry_run=True)
    assert dry_audit["valid"] is True and dry_audit["leakage_overlap"] == 0
    assert dry_audit["merged_param_budget_billion"] <= 7.0
    print(
        f"  [2/4] Stage C train_qlora --dry-run: PASS (max_est_tokens={dry_audit['estimated_max_tokens']}, "
        f"merged_budget={dry_audit['merged_param_budget_billion']}B <= 7.0B)"
    )

    # ------------------------------------------------------------------
    # 2. KIỂM DUYỆT GIAI ĐOẠN D: UNIVERSAL EXAM RUNNER (CSV + JSONL + RESUME)
    # ------------------------------------------------------------------
    adv_qs = json.loads(
        resolve_path("data/questions/stageB_adversarial_stress_test.json").read_text(encoding="utf-8")
    )
    tmp_root = resolve_path("vector_store/_test_exam_runner")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    try:
        # Kịch bản A: File CSV 4 cột A, B, C, D tách rời (4 câu đầu)
        csv_in = tmp_root / "exam_btc_format.csv"
        with csv_in.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["qid", "cau_hoi", "A", "B", "C", "D", "dap_an"])
            writer.writeheader()
            for q in adv_qs[:4]:
                writer.writerow(
                    {
                        "qid": q["id"],
                        "cau_hoi": q["question"],
                        "A": q["options"]["A"],
                        "B": q["options"]["B"],
                        "C": q["options"]["C"],
                        "D": q["options"]["D"],
                        "dap_an": q["answer"],
                    }
                )

        out_csv_dir = tmp_root / "out_csv"
        csv_res = run_exam_submission(csv_in, out_dir=out_csv_dir, mode="adaptive")
        assert csv_res["total_questions"] == 4
        assert csv_res["invalid_answers"] == 0
        assert csv_res["accuracy_percent"] == 100.0
        csv_lines = (out_csv_dir / "submission.csv").read_text(encoding="utf-8").strip().splitlines()
        assert csv_lines[0] == "id,answer" and len(csv_lines) == 5
        print(
            f"  [3/4] Stage D Exam Runner (CSV 4-col): PASS (4/4 = {csv_res['accuracy_percent']}%, "
            f"0 invalid, wall={csv_res['wall_time_sec']}s)"
        )

        # Kịch bản B: File JSONL (options dạng List + 1 dòng lỗi cố ý kiểm chứng Zero-Crash) + Resume
        jsonl_in = tmp_root / "exam_btc_mixed.jsonl"
        rows = []
        for q in adv_qs[4:7]:
            rows.append(
                {
                    "id": q["id"],
                    "question": q["question"],
                    "options": [f"{k}. {q['options'][k]}" for k in ("A", "B", "C", "D")],
                    "answer": q["answer"],
                }
            )
        # Cố tình chèn 1 dòng thiếu phương án để xác minh hệ thống KHÔNG crash toàn bộ đề
        rows.append({"id": "malformed_99", "question": "Câu lỗi định dạng cố ý", "options": ["Chỉ có 1 phương án"]})
        jsonl_in.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

        out_jsonl_dir = tmp_root / "out_jsonl"
        jl_res = run_exam_submission(jsonl_in, out_dir=out_jsonl_dir, mode="adaptive")
        assert jl_res["total_questions"] == 4
        assert jl_res["invalid_answers"] == 0
        assert jl_res["fallback_error_rows"] == 1
        assert jl_res["accuracy_percent"] == 100.0  # 3/3 câu hợp lệ đều đúng 100%!

        # Kiểm thử --resume tức thì (0 câu cần chạy lại)
        resume_res = run_exam_submission(jsonl_in, out_dir=out_jsonl_dir, mode="adaptive", resume=True)
        assert resume_res["total_questions"] == 4 and resume_res["wall_time_sec"] < 1.0
        print(
            f"  [4/4] Stage D Exam Runner (JSONL + Malformed Zero-Crash + --resume): PASS "
            f"(valid 3/3=100%, fallback=1, resume={resume_res['wall_time_sec']}s)"
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("[PASS] Toàn bộ kiểm duyệt Giai đoạn C (QLoRA) & Giai đoạn D (Exam Runner) ĐẠT 100%!")


if __name__ == "__main__":
    main()
