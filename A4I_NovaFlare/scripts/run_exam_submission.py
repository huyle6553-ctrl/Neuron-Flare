"""
Script: scripts/run_exam_submission.py
--------------------------------------
Bộ chạy chấm đề & xuất bài nộp đa định dạng 100% Offline cho ngày thi AI4Industry Challenge 2026:
  - Tự động đọc mọi định dạng bộ đề BTC: `.json`, `.jsonl`, `.csv`, `.tsv`, `.xlsx`
    (hỗ trợ cả `options` dạng Dict/List/JSON-string lẫn 4 cột tách rời `A, B, C, D`).
  - Tự động sử dụng `vLLM BF16` parallel batching (`batch_size=16`) trên Linux A30/L40S
    hoặc `Fast llama.cpp` trên Windows/Laptop GPU.
  - Miễn nhiễm sự cố (Zero-Crash Guarantee): lỗi từng dòng không làm dừng bộ đề, ghi checkpoint
    nguyên tử sau mỗi batch (`--resume` để tiếp tục ngay nếu mất điện/khởi động lại).
  - Xuất đồng thời 3 tệp sạch trong `--out-dir`:
      1. `submission.csv`       (`id,answer` — chuẩn nộp bài tự động, bảo đảm 100% A/B/C/D)
      2. `submission.json`      (`[{"id": ..., "answer": ..., "reasoning": ...}]`)
      3. `submission_audit.json` (thống kê phân bố A/B/C/D, độ trễ, Peak VRAM, backend, độ chính xác nếu có nhãn)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_config, resolve_path, setup_logger
from src.evaluate import ensure_vector_store_ready, get_gpu_vram_info
from src.llm_engine import QwenLLMEngine
from src.multimodal_input import (
    get_image_extractor,
    merge_image_context_into_contexts,
    parse_input_bytes,
)
from src.rag_innovations import classify_question_type, detect_question_mode
from src.retriever import HybridRetriever, should_use_per_option_evidence
from src.runtime import LETTERS, normalize_mcq_options

logger = setup_logger("ExamRunner")

_ID_KEYS = ("id", "qid", "question_id", "stt", "index", "idx")
_Q_KEYS = ("question", "cau_hoi", "text", "prompt", "content", "noi_dung")
_OPT_KEYS = ("options", "choices", "phuong_an", "answers")
_GOLD_KEYS = ("answer", "gold_answer", "label", "dap_an", "ground_truth")
_IMG_KEYS = ("image", "image_path", "img", "hinh_anh", "image_file")
_LETTER_COL_CANDIDATES = {
    "A": ("A", "a", "option_a", "choice_a", "opt_a", "pa_a"),
    "B": ("B", "b", "option_b", "choice_b", "opt_b", "pa_b"),
    "C": ("C", "c", "option_c", "choice_c", "opt_c", "pa_c"),
    "D": ("D", "d", "option_d", "choice_d", "opt_d", "pa_d"),
}


def _get_ci(row: Dict[str, Any], candidates: Tuple[str, ...]) -> Any:
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for cand in candidates:
        val = lower_map.get(cand.lower())
        if val is not None and str(val).strip() != "":
            return val
    return None


def _normalize_gold_answer(raw_gold: Any) -> Optional[str]:
    if raw_gold is None:
        return None
    parts = [p.strip().upper()[:1] for p in str(raw_gold).replace(";", ",").split(",") if p.strip()]
    valid = sorted({p for p in parts if p in LETTERS})
    return ", ".join(valid) if valid else None


def _is_valid_answer_str(ans: str) -> bool:
    parts = [p.strip().upper() for p in str(ans or "").split(",") if p.strip()]
    return bool(parts) and all(p in LETTERS for p in parts)


def _parse_row_to_exam_item(row: Dict[str, Any], fallback_idx: int) -> Dict[str, Any]:
    raw_id = _get_ci(row, _ID_KEYS)
    qid = raw_id if raw_id is not None else fallback_idx
    question = _get_ci(row, _Q_KEYS)
    question_str = str(question).strip() if question is not None else ""

    raw_opts = _get_ci(row, _OPT_KEYS)
    options_payload: Any = None
    if raw_opts is not None:
        if isinstance(raw_opts, str):
            s = raw_opts.strip()
            if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
                try:
                    options_payload = json.loads(s)
                except json.JSONDecodeError:
                    options_payload = None
        else:
            options_payload = raw_opts

    if options_payload is None:
        sep_opts: Dict[str, str] = {}
        for letter, col_names in _LETTER_COL_CANDIDATES.items():
            val = _get_ci(row, col_names)
            if val is not None:
                sep_opts[letter] = str(val).strip()
        if sep_opts:
            options_payload = sep_opts

    gold = _normalize_gold_answer(_get_ci(row, _GOLD_KEYS))
    raw_img = _get_ci(row, _IMG_KEYS)
    img_str = str(raw_img).strip() if raw_img is not None else None
    q_mode = _get_ci(row, ("question_mode", "detected_mode", "type"))

    return {
        "id": qid,
        "question": question_str,
        "raw_options": options_payload,
        "gold_answer": gold,
        "question_mode": str(q_mode).strip().lower() if q_mode else "auto",
        "image_path": img_str,
    }


def load_exam_file(input_path: Path) -> List[Dict[str, Any]]:
    """Đọc đề thi từ DOCX, PDF, TXT, MD, JSON, JSONL, CSV, TSV hoặc XLSX về định dạng chuẩn thống nhất."""
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file đề thi: {input_path}")

    ext = input_path.suffix.lower()
    if ext in {".docx", ".pdf", ".txt", ".md"}:
        parsed = parse_input_bytes(input_path.read_bytes(), filename=input_path.name)
        items = parsed.get("items") or []
        if not items:
            raise ValueError(f"Không tách được câu hỏi nào từ tệp '{input_path.name}'.")
        return [
            {
                "id": it.get("id", idx),
                "question": it.get("question", ""),
                "raw_options": it.get("options", {}),
                "gold_answer": None,
                "question_mode": it.get("detected_mode", "auto"),
                "image_path": None,
            }
            for idx, it in enumerate(items, start=1)
        ]

    raw_rows: List[Dict[str, Any]] = []

    if ext == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, list):
            raw_rows = [r for r in payload if isinstance(r, dict)]
        elif isinstance(payload, dict):
            for key in ("questions", "data", "items", "records"):
                if isinstance(payload.get(key), list):
                    raw_rows = [r for r in payload[key] if isinstance(r, dict)]
                    break
            if not raw_rows:
                raise ValueError("File JSON phải là mảng câu hỏi hoặc đối tượng có trường 'questions'/'data'.")
        else:
            raise ValueError(f"Cấu trúc JSON không hợp lệ trong '{input_path}'.")
    elif ext == ".jsonl":
        for line in input_path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    raw_rows.append(obj)
    elif ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        with input_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=delim)
            raw_rows = [dict(r) for r in reader]
    elif ext == ".xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(str(input_path), read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(next(rows_iter))]
        for vals in rows_iter:
            if any(v is not None and str(v).strip() != "" for v in vals):
                raw_rows.append({h: v for h, v in zip(headers, vals)})
        wb.close()
    else:
        raise ValueError(f"Định dạng đề thi chưa hỗ trợ: '{ext}' (hỗ trợ .json, .jsonl, .csv, .tsv, .xlsx).")

    if not raw_rows:
        raise ValueError(f"File đề thi '{input_path}' không chứa câu hỏi nào.")

    return [_parse_row_to_exam_item(row, idx) for idx, row in enumerate(raw_rows, start=1)]


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(target)


def run_exam_submission(
    input_file: str | Path,
    out_dir: str | Path = "submissions",
    config_path: str | Path = "config.yaml",
    mode: str = "adaptive",
    batch_size: int = 0,
    resume: bool = False,
) -> Dict[str, Any]:
    config = load_config(config_path)
    ensure_vector_store_ready(config, config_path)

    in_path = resolve_path(input_file) if not Path(input_file).is_absolute() else Path(input_file)
    out_root = resolve_path(out_dir) if not Path(out_dir).is_absolute() else Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    exam_items = load_exam_file(in_path)
    ckpt_path = out_root / "exam_checkpoint.json"

    completed_by_id: Dict[str, Dict[str, Any]] = {}
    if resume and ckpt_path.exists():
        try:
            ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
            for rec in ckpt.get("results", []):
                completed_by_id[str(rec["id"])] = rec
            logger.info("Đã khôi phục %d câu từ checkpoint '%s'.", len(completed_by_id), ckpt_path)
        except Exception as err:
            logger.warning("Không đọc được checkpoint cũ (%s) -> chạy lại từ đầu.", err)

    pending = [it for it in exam_items if str(it["id"]) not in completed_by_id]

    retriever: Optional[HybridRetriever] = None
    llm_engine: Optional[QwenLLMEngine] = None
    if pending:
        retriever = HybridRetriever(config_path)
        llm_engine = QwenLLMEngine(config_path)

    try:
        vllm_bs = int(config.get("models", {}).get("llm", {}).get("vllm", {}).get("batch_size", 16))
        active_backend = llm_engine.backend if llm_engine is not None else "resumed_from_checkpoint"
        if batch_size > 0:
            eff_bs = batch_size if active_backend == "vllm" else 1
        else:
            eff_bs = vllm_bs if active_backend == "vllm" else 1

        peak_vram = get_gpu_vram_info()["total_used_vram_mb"]
        t_start = time.perf_counter()

        logger.info(
            "Bắt đầu chấm đề '%s': tổng=%d câu (cần chạy=%d, resume=%d) | backend=%s | batch=%d | mode=%s",
            in_path.name,
            len(exam_items),
            len(pending),
            len(completed_by_id),
            active_backend,
            eff_bs,
            mode,
        )

        for start_i in range(0, len(pending), eff_bs):
            chunk = pending[start_i : start_i + eff_bs]
            valid_entries: List[
                Tuple[
                    Dict[str, Any],
                    Dict[str, str],
                    List[Dict[str, Any]],
                    str,
                    Optional[Dict[str, List[Dict[str, Any]]]],
                ]
            ] = []
            errors: Dict[str, str] = {}

            for it in chunk:
                sid = str(it["id"])
                try:
                    img_ctx = ""
                    img_name = None
                    if it.get("image_path"):
                        cand_img = Path(it["image_path"])
                        if not cand_img.is_absolute():
                            rel_to_exam = in_path.parent / cand_img
                            cand_img = rel_to_exam if rel_to_exam.exists() else resolve_path(cand_img)
                        if cand_img.exists():
                            img_res = get_image_extractor().extract_from_path(cand_img)
                            img_ctx = img_res.get("extracted_text", "")
                            img_name = cand_img.name
                            if (not it["question"] or len(it["question"]) < 3) and img_res.get("detected_mcq"):
                                it["question"] = img_res["parsed_question"]
                                if not it["raw_options"]:
                                    it["raw_options"] = img_res["parsed_options"]
                        else:
                            logger.warning("Câu id=%s: không tìm thấy file ảnh '%s' -> chạy chỉ bằng văn bản.", sid, cand_img)

                    if not it["question"] or len(it["question"]) < 3:
                        raise ValueError("Nội dung câu hỏi rỗng hoặc quá ngắn.")
                    norm_opts = normalize_mcq_options(it["raw_options"])
                    raw_qm = it.get("question_mode") or "auto"
                    q_mode = detect_question_mode(it["question"], norm_opts) if raw_qm == "auto" else raw_qm
                    if len(norm_opts) == 2:
                        q_mode = "true_false"
                    q_type_i = classify_question_type(it["question"], norm_opts)[0]
                    ret_q = f"{it['question']}\n{img_ctx[:600]}" if img_ctx else it["question"]
                    rag_ctxs = retriever.retrieve(
                        query=ret_q,
                        options=norm_opts,
                        question_mode=q_mode,
                        mode=mode,
                        q_type=q_type_i,
                    )
                    per_opt_ctxs = (
                        retriever.retrieve_per_option_evidence(
                            query=it["question"],
                            options=norm_opts,
                            base_contexts=rag_ctxs,
                            extra_top_k=2,
                        )
                        if should_use_per_option_evidence(
                            it["question"], norm_opts, question_mode=q_mode, q_type=q_type_i
                        )
                        else None
                    )
                    ctxs = merge_image_context_into_contexts(rag_ctxs, img_ctx, img_name)
                    valid_entries.append((it, norm_opts, ctxs, q_mode, per_opt_ctxs))
                except Exception as exc:
                    logger.warning("Câu id=%s không hợp lệ (%s) -> dự phòng an toàn đáp án A.", sid, exc)
                    errors[sid] = str(exc)

            preds_map: Dict[str, Dict[str, Any]] = {}
            if valid_entries:
                try:
                    if len(valid_entries) > 1 and llm_engine.backend == "vllm":
                        payload = [(it["question"], opts, ctxs) for it, opts, ctxs, _, _ in valid_entries]
                        q_modes = [qm for _, _, _, qm, _ in valid_entries]
                        opt_ctxs_list = [po for _, _, _, _, po in valid_entries]
                        batch_preds = llm_engine.answer_mcq_batch(
                            payload,
                            mode=mode,
                            question_modes=q_modes,
                            option_contexts_list=opt_ctxs_list,
                        )
                        for (it, _, _, _, _), pr in zip(valid_entries, batch_preds):
                            preds_map[str(it["id"])] = pr
                    else:
                        for it, opts, ctxs, qm, po in valid_entries:
                            preds_map[str(it["id"])] = llm_engine.answer_mcq(
                                question=it["question"],
                                options=opts,
                                contexts=ctxs,
                                mode=mode,
                                question_mode=qm,
                                option_contexts=po,
                            )
                except Exception as batch_err:
                    logger.error("Lỗi batch LLM (%s) -> chuyển sang chạy đơn lẻ từng câu.", batch_err)
                    for it, opts, ctxs, qm, po in valid_entries:
                        sid = str(it["id"])
                        try:
                            preds_map[sid] = llm_engine.answer_mcq(
                                question=it["question"],
                                options=opts,
                                contexts=ctxs,
                                mode=mode,
                                question_mode=qm,
                                option_contexts=po,
                            )
                        except Exception as item_err:
                            errors[sid] = str(item_err)

            peak_vram = max(peak_vram, get_gpu_vram_info()["total_used_vram_mb"])

            for it in chunk:
                sid = str(it["id"])
                if sid in preds_map:
                    pr = preds_map[sid]
                    ans = str(pr.get("predicted_answer") or pr.get("answer", "A")).strip().upper()
                    if not _is_valid_answer_str(ans):
                        ans = "A"
                    rec: Dict[str, Any] = {
                        "id": it["id"],
                        "answer": ans,
                        "predicted_answer": ans,
                        "question_mode": pr.get("question_mode", "single_choice"),
                        "selected_options": pr.get("selected_options", [ans]),
                        "option_scores": pr.get("option_scores", {}),
                        "reasoning": str(pr.get("reasoning", "")),
                        "question_type": pr.get("question_type"),
                        "confidence_margin": pr.get("confidence_margin"),
                    }
                else:
                    rec = {
                        "id": it["id"],
                        "answer": "A",
                        "predicted_answer": "A",
                        "question_mode": "single_choice",
                        "selected_options": ["A"],
                        "option_scores": {},
                        "reasoning": f"Dự phòng an toàn do lỗi đầu vào/suy luận: {errors.get(sid, 'unknown')}",
                        "error": errors.get(sid, "unknown"),
                    }
                if it["gold_answer"]:
                    rec["gold_answer"] = it["gold_answer"]
                    rec["is_correct"] = _normalize_gold_answer(rec["answer"]) == it["gold_answer"]
                completed_by_id[sid] = rec

            # Lưu checkpoint nguyên tử theo đúng thứ tự đề thi gốc
            ordered_now = [completed_by_id[str(it["id"])] for it in exam_items if str(it["id"]) in completed_by_id]
            _atomic_write_text(
                ckpt_path,
                json.dumps(
                    {"completed": len(ordered_now), "total": len(exam_items), "results": ordered_now},
                    ensure_ascii=False,
                    indent=2,
                ),
            )

        wall_sec = round(time.perf_counter() - t_start, 3)
        final_ordered = [completed_by_id[str(it["id"])] for it in exam_items]

        # 1. Xuất submission.csv (chuẩn Kaggle/Hackathon: id,answer — tự trích dẫn khi có nhiều đáp án "A, B, C")
        import io as _io

        csv_buf = _io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(["id", "answer"])
        for rec in final_ordered:
            writer.writerow([str(rec["id"]), rec["answer"]])
        sub_csv = out_root / "submission.csv"
        _atomic_write_text(sub_csv, csv_buf.getvalue())

        # 2. Xuất submission.json (gồm id, answer, predicted_answer, question_mode, selected_options, option_scores, reasoning)
        sub_json = out_root / "submission.json"
        clean_json_rows = [
            {
                "id": r["id"],
                "answer": r["answer"],
                "predicted_answer": r.get("predicted_answer", r["answer"]),
                "question_mode": r.get("question_mode", "single_choice"),
                "selected_options": r.get("selected_options", [r["answer"]]),
                "option_scores": r.get("option_scores", {}),
                "reasoning": r.get("reasoning", ""),
            }
            for r in final_ordered
        ]
        _atomic_write_text(sub_json, json.dumps(clean_json_rows, ensure_ascii=False, indent=2))

        # 3. Xuất submission_audit.json (kiểm định tự động 100% trước khi nộp!)
        dist = Counter()
        for r in final_ordered:
            for ch in (r.get("selected_options") or [r["answer"]]):
                if ch in LETTERS:
                    dist[ch] += 1
        invalid_count = sum(1 for r in final_ordered if not _is_valid_answer_str(r["answer"]))
        error_count = sum(1 for r in final_ordered if "error" in r)
        graded = [r for r in final_ordered if "is_correct" in r]
        acc_pct = (
            round(sum(1 for r in graded if r["is_correct"]) / len(graded) * 100.0, 2)
            if graded
            else None
        )

        audit = {
            "input_file": str(in_path),
            "submission_csv": str(sub_csv),
            "submission_json": str(sub_json),
            "llm_backend": active_backend,
            "mode": mode,
            "batch_size": eff_bs,
            "total_questions": len(final_ordered),
            "valid_answers": len(final_ordered) - invalid_count,
            "invalid_answers": invalid_count,
            "fallback_error_rows": error_count,
            "answer_distribution": {k: dist.get(k, 0) for k in LETTERS},
            "graded_questions": len(graded),
            "accuracy_percent": acc_pct,
            "wall_time_sec": wall_sec,
            "avg_sec_per_question": round(wall_sec / max(len(pending), 1), 3) if pending else 0.0,
            "vram_peak_mb": peak_vram,
            "hardware_profile": llm_engine.profile.to_dict() if llm_engine is not None else None,
        }
        audit_path = out_root / "submission_audit.json"
        _atomic_write_text(audit_path, json.dumps(audit, ensure_ascii=False, indent=2))

        logger.info(
            "HOÀN TẤT NỘP BÀI: %d/%d đáp án hợp lệ (lỗi dự phòng=%d) | Phân bố=%s | Wall=%.2fs | PeakVRAM=%.0f MB -> '%s'",
            audit["valid_answers"],
            audit["total_questions"],
            error_count,
            audit["answer_distribution"],
            wall_sec,
            peak_vram,
            out_root,
        )
        return audit
    finally:
        if llm_engine is not None:
            llm_engine.close()
        if retriever is not None:
            retriever.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy chấm đề & xuất bài nộp đa định dạng 100% Offline.")
    parser.add_argument("--input", "-i", required=True, help="Đường dẫn file đề thi (.json, .jsonl, .csv, .tsv, .xlsx).")
    parser.add_argument("--out-dir", "-o", default="submissions", help="Thư mục xuất submission.csv/json/audit.json.")
    parser.add_argument("--config", default="config.yaml", help="File cấu hình YAML.")
    parser.add_argument("--mode", default="adaptive", choices=["adaptive", "accurate", "fast"])
    parser.add_argument("--batch-size", type=int, default=0, help="Kích thước batch vLLM (0 = tự động).")
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ checkpoint nếu bị gián đoạn.")
    cli = parser.parse_args()

    res = run_exam_submission(
        input_file=cli.input,
        out_dir=cli.out_dir,
        config_path=cli.config,
        mode=cli.mode,
        batch_size=cli.batch_size,
        resume=cli.resume,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
