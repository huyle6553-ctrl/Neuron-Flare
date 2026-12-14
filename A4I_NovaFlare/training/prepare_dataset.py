"""
Script: training/prepare_dataset.py
-----------------------------------
Chuẩn bị bộ dữ liệu huấn luyện QLoRA (ChatML JSONL) cho `Qwen/Qwen3-4B-Instruct-2507`
đồng bộ 100% với prompt suy luận Giai đoạn B (`Question-Type Router` + `HybridRetriever`):
  1. Gom và khử trùng lặp câu hỏi từ một hoặc nhiều file JSON trong `data/questions/`.
  2. Tách nhóm Train/Val **TRƯỚC** khi tăng cường dữ liệu (0% rò rỉ dữ liệu giữa Train & Val).
  3. Tăng cường dữ liệu bằng **4-way Cyclic Option Permutation** CHỈ trên tập Train giúp mô hình
     học triệt để kỹ năng đối chiếu ngữ cảnh và miễn nhiễm với lệch vị trí (Position Bias).
  4. Xuất `data/finetune/train.jsonl`, `data/finetune/val.jsonl` và báo cáo kiểm định
     `data/finetune/dataset_audit.json`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import resolve_path, setup_logger, strip_accents
from src.llm_engine import CYCLIC_PERMUTATIONS, SYSTEM_PROMPT_ACCURATE
from src.rag_innovations import classify_question_type, get_router_hint
from src.retriever import HybridRetriever
from src.runtime import LETTERS, normalize_mcq_options

logger = setup_logger("PrepareQLoRADataset")


def _build_exact_user_prompt(
    question: str,
    options: Dict[str, str],
    contexts: List[Dict[str, Any]],
) -> str:
    ctx_block = "\n\n".join(
        f"--- ĐOẠN NGỮ CẢNH {i} ---\n{c['text']}" for i, c in enumerate(contexts, start=1)
    )
    q_type, _ = classify_question_type(question, options)
    router_hint = get_router_hint(q_type)
    opts_block = "\n".join(f"{k}. {options[k]}" for k in LETTERS)
    return (
        f"NGỮ CẢNH TÀI LIỆU KỸ THUẬT:\n{ctx_block}\n\n"
        f"{router_hint}\n\n"
        f"CÂU HỎI TRẮC NGHIỆM:\n{question.strip()}\n\n"
        f"CÁC PHƯƠNG ÁN LỰA CHỌN:\n{opts_block}\n\n"
        'Hãy phân tích ngắn gọn bằng tiếng Việt dưới 50 từ và trả về JSON {"reasoning": "...", "answer": "A/B/C/D"}:'
    )


def _permute_item(
    options: Dict[str, str],
    gold_ans: str,
    perm: Dict[str, str],
) -> Tuple[Dict[str, str], str]:
    new_opts = {new_k: options[orig_k] for new_k, orig_k in perm.items()}
    new_gold = next(new_k for new_k, orig_k in perm.items() if orig_k == gold_ans)
    return new_opts, new_gold


def build_finetune_splits(
    source_paths: Optional[Sequence[str]] = None,
    val_ratio: float = 0.2,
    augment_train_cyclic: bool = True,
    seed: int = 42,
    output_dir: str = "data/finetune",
) -> Dict[str, Any]:
    if source_paths:
        files = [resolve_path(p) for p in source_paths]
    else:
        q_dir = resolve_path("data/questions")
        files = sorted(q_dir.glob("*.json"))

    raw_items: List[Dict[str, Any]] = []
    seen_q_norm = set()
    for fpath in files:
        if not fpath.exists():
            logger.warning("Bỏ qua file không tồn tại: %s", fpath)
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict) or "question" not in item or "options" not in item or "answer" not in item:
                continue
            q_norm = strip_accents(str(item["question"]).strip())
            if q_norm in seen_q_norm:
                continue
            seen_q_norm.add(q_norm)
            try:
                norm_opts = normalize_mcq_options(item["options"])
            except ValueError:
                continue
            gold = str(item["answer"]).strip().upper()[:1]
            if gold not in LETTERS:
                continue
            raw_items.append(
                {
                    "id": item.get("id", f"{fpath.stem}_{len(raw_items)+1}"),
                    "source_file": fpath.name,
                    "question": str(item["question"]).strip(),
                    "options": norm_opts,
                    "answer": gold,
                    "explanation": str(item.get("explanation", "")).strip(),
                }
            )

    if len(raw_items) < 2:
        raise ValueError("Cần ít nhất 2 câu hỏi hợp lệ có nhãn để tách Train/Val.")

    # Tách nhóm Train/Val TRƯỚC khi tăng cường dữ liệu -> bảo đảm 0% rò rỉ dữ liệu (leak-free!)
    rng = random.Random(seed)
    rng.shuffle(raw_items)
    val_count = max(1, int(round(len(raw_items) * val_ratio)))
    val_raw = raw_items[:val_count]
    train_raw = raw_items[val_count:]

    val_q_norms = {strip_accents(x["question"]) for x in val_raw}
    train_q_norms = {strip_accents(x["question"]) for x in train_raw}
    assert len(val_q_norms.intersection(train_q_norms)) == 0, "Phát hiện rò rỉ dữ liệu Train/Val!"

    retriever = HybridRetriever("config.yaml")
    train_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    train_label_dist: Counter[str] = Counter()
    val_label_dist: Counter[str] = Counter()

    try:
        # Truy xuất ngữ cảnh thật bằng đúng Stage B HybridRetriever
        def make_record(item: Dict[str, Any], opts: Dict[str, str], gold: str, ctxs: List[Dict[str, Any]], perm_idx: int) -> Dict[str, Any]:
            user_msg = _build_exact_user_prompt(item["question"], opts, ctxs)
            expl = item["explanation"]
            if not expl:
                expl = (
                    f"Đối chiếu trực tiếp thông số kỹ thuật và ngữ cảnh tài liệu truy xuất được, "
                    f"phương án {gold} ({opts[gold][:80]}) là chính xác nhất."
                )
            elif perm_idx > 0:
                expl = f"Đối chiếu ngữ cảnh kỹ thuật trong giáo trình, phương án {gold} là chính xác nhất."
            assistant_msg = json.dumps({"reasoning": expl, "answer": gold}, ensure_ascii=False)
            return {
                "meta": {
                    "id": item["id"],
                    "source_file": item["source_file"],
                    "perm_idx": perm_idx,
                    "answer": gold,
                },
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_ACCURATE},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
            }

        for item in train_raw:
            ctxs = retriever.retrieve(query=item["question"], options=item["options"])
            perms = CYCLIC_PERMUTATIONS if augment_train_cyclic else [CYCLIC_PERMUTATIONS[0]]
            for p_idx, perm in enumerate(perms):
                p_opts, p_gold = _permute_item(item["options"], item["answer"], perm)
                train_records.append(make_record(item, p_opts, p_gold, ctxs, p_idx))
                train_label_dist[p_gold] += 1

        for item in val_raw:
            ctxs = retriever.retrieve(query=item["question"], options=item["options"])
            val_records.append(make_record(item, item["options"], item["answer"], ctxs, 0))
            val_label_dist[item["answer"]] += 1
    finally:
        retriever.close()

    rng.shuffle(train_records)
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_records) + "\n",
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_records) + "\n",
        encoding="utf-8",
    )

    audit = {
        "unique_source_questions": len(raw_items),
        "train_unique_questions": len(train_raw),
        "val_unique_questions": len(val_raw),
        "train_samples_after_cyclic_aug": len(train_records),
        "val_samples": len(val_records),
        "leakage_count": 0,
        "train_label_distribution": dict(sorted(train_label_dist.items())),
        "val_label_distribution": dict(sorted(val_label_dist.items())),
        "target_base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "files_used": [f.name for f in files if f.exists()],
    }
    (out_dir / "dataset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(
        "Hoàn tất tạo tập QLoRA: %d mẫu Train (từ %d câu gốc, 4-way cyclic=%s) | %d mẫu Val (0%% leakage) -> '%s'",
        len(train_records),
        len(train_raw),
        augment_train_cyclic,
        len(val_records),
        out_dir,
    )
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tạo bộ dữ liệu QLoRA ChatML chống Overfitting cho Qwen3-4B.")
    parser.add_argument("--inputs", nargs="*", default=None, help="Danh sách file JSON đầu vào (mặc định quét data/questions/*.json).")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Tỷ lệ tập Validation độc lập (mặc định 0.2).")
    parser.add_argument("--no-cyclic-aug", action="store_true", help="Tắt tăng cường 4-way Cyclic Permutation trên Train.")
    parser.add_argument("--output-dir", type=str, default="data/finetune", help="Thư mục đầu ra.")
    cli = parser.parse_args()

    res = build_finetune_splits(
        source_paths=cli.inputs,
        val_ratio=cli.val_ratio,
        augment_train_cyclic=not cli.no_cyclic_aug,
        output_dir=cli.output_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
