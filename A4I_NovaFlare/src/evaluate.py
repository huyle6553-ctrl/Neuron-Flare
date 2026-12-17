"""
Module src/evaluate.py
----------------------
Chạy kiểm thử và chấm điểm toàn trình (End-to-End Pipeline) trên bộ câu hỏi
data/questions/sample_questions.json:
  1. Tự động kiểm tra (và khởi tạo nếu thiếu) chỉ mục FAISS + BM25 trong vector_store/.
  2. Chạy Hybrid Search (GPU vectors.pt + BM25 + Weighted RRF) + Cross-Encoder Rerank (GPU BF16) + Neighbor ±1.
  3. Chạy suy luận AutoHardwareRuntime (vLLM BF16 A30/L40S hoặc Fast llama.cpp Dual-LLM <= 7B) với ép khuôn JSON.
  4. Đo lường và báo cáo chi tiết:
       - Độ chính xác (Accuracy %)
       - Thời gian suy luận trung bình mỗi câu (giây)
       - Mức VRAM GPU thực tế đang sử dụng (đo cả PyTorch + llama.cpp C++ CUDA qua NVML).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src import load_config, resolve_path, setup_logger
from src.ingest import run_ingestion
from src.llm_engine import QwenLLMEngine
from src.rag_innovations import classify_question_type, detect_question_mode
from src.retriever import HybridRetriever, should_use_per_option_evidence
from src.runtime import normalize_mcq_options

logger = setup_logger("Evaluate")


# ==============================================================================
# HÀM ĐO LƯỜNG MỨC SỬ DỤNG VRAM THỰC TẾ TRÊN GPU (BAO GỒM CẢ LLAMA.CPP & PYTORCH)
# ==============================================================================

def get_gpu_vram_info() -> Dict[str, Any]:
    """
    Thu thập thông số VRAM thực tế của GPU.
    Lưu ý quan trọng: `torch.cuda.memory_allocated()` chỉ đo được phần VRAM của PyTorch (~0.5GB Reranker)
    mà KHÔNG nhìn thấy ~4.1-4.7GB VRAM do `llama-cpp-python` cấp phát trực tiếp ở tầng C++/CUDA.
    Do đó hàm này ưu tiên dùng NVML (`pynvml`) hoặc `nvidia-smi` để đo chính xác 100%.
    """
    stats: Dict[str, Any] = {
        "gpu_available": False,
        "gpu_name": "CPU (Không phát hiện GPU NVIDIA)",
        "process_vram_mb": None,
        "total_used_vram_mb": 0.0,
        "total_capacity_vram_mb": 0.0,
        "pytorch_allocated_mb": 0.0,
    }

    if torch.cuda.is_available():
        stats["gpu_available"] = True
        stats["gpu_name"] = torch.cuda.get_device_name(0)
        stats["pytorch_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024**2), 1)

    # 1. Ưu tiên đọc qua thư viện chuẩn NVIDIA Management Library (nvidia-ml-py / pynvml)
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode("utf-8", errors="ignore")

        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        stats["gpu_available"] = True
        stats["gpu_name"] = gpu_name
        stats["total_used_vram_mb"] = round(mem_info.used / (1024**2), 1)
        stats["total_capacity_vram_mb"] = round(mem_info.total / (1024**2), 1)

        # Đo riêng VRAM mà tiến trình Python hiện tại đang nắm giữ (nếu WDDM/TCC hỗ trợ báo cáo)
        current_pid = os.getpid()
        proc_mem_bytes = 0
        found_pid = False
        for getter_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            getter = getattr(pynvml, getter_name, None)
            if callable(getter):
                try:
                    for proc in getter(handle):
                        if proc.pid == current_pid and getattr(proc, "usedGpuMemory", None):
                            proc_mem_bytes = max(proc_mem_bytes, int(proc.usedGpuMemory))
                            found_pid = True
                except Exception:
                    pass
        if found_pid and proc_mem_bytes > 0:
            stats["process_vram_mb"] = round(proc_mem_bytes / (1024**2), 1)

        pynvml.nvmlShutdown()
        return stats
    except Exception:
        pass

    # 2. Dự phòng qua torch.cuda.mem_get_info() (đo được tổng bộ nhớ GPU đang bận trên card)
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            stats["total_used_vram_mb"] = round((total_bytes - free_bytes) / (1024**2), 1)
            stats["total_capacity_vram_mb"] = round(total_bytes / (1024**2), 1)
            return stats
        except Exception:
            pass

    # 3. Dự phòng cuối qua lệnh nvidia-smi (hữu ích khi PyTorch cài bản CPU nhưng llama.cpp chạy CUDA)
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        first_line = completed.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            stats["gpu_available"] = True
            stats["gpu_name"] = parts[0]
            stats["total_used_vram_mb"] = round(float(parts[1]), 1)
            stats["total_capacity_vram_mb"] = round(float(parts[2]), 1)
    except Exception:
        pass

    return stats


def format_vram_line(vram_stats: Dict[str, Any]) -> str:
    """Định dạng chuỗi hiển thị thông tin VRAM trực quan dễ đọc."""
    if not vram_stats.get("gpu_available"):
        return "Chạy chế độ CPU (0 MB GPU VRAM)"

    used_mb = vram_stats["total_used_vram_mb"]
    total_mb = vram_stats["total_capacity_vram_mb"]
    used_gb = used_mb / 1024.0
    total_gb = total_mb / 1024.0 if total_mb > 0 else 0.0
    pct = (used_mb / total_mb * 100.0) if total_mb > 0 else 0.0

    extra = []
    if vram_stats.get("process_vram_mb") is not None:
        extra.append(f"Tiến trình Python: {vram_stats['process_vram_mb']:.0f} MB")
    if vram_stats.get("pytorch_allocated_mb", 0) > 0:
        extra.append(f"PyTorch Reranker: {vram_stats['pytorch_allocated_mb']:.0f} MB")

    suffix = f" ({' | '.join(extra)})" if extra else ""
    return f"{used_mb:.0f} / {total_mb:.0f} MB ({used_gb:.2f} / {total_gb:.2f} GB - {pct:.1f}%){suffix}"


# ==============================================================================
# QUY TRÌNH ĐÁNH GIÁ TOÀN TRÌNH (END-TO-END EVALUATION)
# ==============================================================================

def ensure_vector_store_ready(config: Dict[str, Any], config_path: str | Path) -> None:
    """Tự động chạy bước Ingest nếu thư mục vector_store/ chưa có chỉ mục."""
    vector_dir = resolve_path(config["paths"]["vector_store_dir"])
    required = [vector_dir / "faiss.index", vector_dir / "bm25.pkl", vector_dir / "chunks.json"]
    if not all(p.exists() for p in required):
        logger.info("Chưa phát hiện chỉ mục trong '%s' -> tự động kích hoạt Ingest...", vector_dir)
        run_ingestion(config_path)


def load_questions(questions_path: Path) -> List[Dict[str, Any]]:
    """Đọc và kiểm tra cấu trúc danh sách câu hỏi trắc nghiệm từ file JSON."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file câu hỏi tại: {questions_path}")

    with questions_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not data:
        raise ValueError(f"File câu hỏi '{questions_path}' phải là một mảng JSON không rỗng.")

    for idx, item in enumerate(data, start=1):
        if "question" not in item or "options" not in item or "answer" not in item:
            raise ValueError(
                f"Câu hỏi thứ {idx} thiếu một trong các trường bắt buộc ('question', 'options', 'answer')."
            )
    return data


def run_evaluation(
    config_path: str | Path = "config.yaml",
    questions_override: Optional[str] = None,
    save_report_path: Optional[str] = None,
    mode: str = "accurate",
    batch_size: int = 0,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline RAG + LLM trên tập câu hỏi và in báo cáo kết quả."""
    config = load_config(config_path)
    ensure_vector_store_ready(config, config_path)

    questions_path = resolve_path(questions_override or config["paths"]["questions_file"])
    questions = load_questions(questions_path)

    vram_before = get_gpu_vram_info()
    logger.info("GPU phát hiện: %s", vram_before["gpu_name"])
    logger.info("VRAM nền trước khi nạp mô hình: %s", format_vram_line(vram_before))

    retriever: Optional[HybridRetriever] = None
    llm_engine: Optional[QwenLLMEngine] = None

    try:
        retriever = HybridRetriever(config_path)
        llm_engine = QwenLLMEngine(config_path)

        vram_loaded = get_gpu_vram_info()
        peak_vram_mb = vram_loaded["total_used_vram_mb"]

        vllm_cfg_bs = int(config.get("models", {}).get("llm", {}).get("vllm", {}).get("batch_size", 16))
        if batch_size > 0:
            effective_bs = batch_size if llm_engine.backend == "vllm" else 1
        else:
            effective_bs = vllm_cfg_bs if llm_engine.backend == "vllm" else 1

        print("\n" + "=" * 82)
        print(" BẮT ĐẦU ĐÁNH GIÁ PIPELINE RAG + LLM OFFLINE (AI4INDUSTRY CHALLENGE 2026)")
        print("=" * 82)
        print(f" Tập câu hỏi : {questions_path} ({len(questions)} câu) | Mode: {mode}")
        print(
            f" Thiết bị GPU: {vram_loaded['gpu_name']} "
            f"(tier={llm_engine.profile.tier}, backend={llm_engine.backend}, batch={effective_bs})"
        )
        print(f" VRAM sau nạp: {format_vram_line(vram_loaded)}")
        print("=" * 82)

        correct_count = 0
        total_latencies: List[float] = []
        retrieval_latencies: List[float] = []
        llm_latencies: List[float] = []
        detailed_records: List[Dict[str, Any]] = []

        t_wall_start = time.perf_counter()

        for start_i in range(0, len(questions), effective_bs):
            chunk_q = questions[start_i : start_i + effective_bs]
            chunk_ret_times: List[float] = []
            chunk_contexts: List[List[Dict[str, Any]]] = []
            chunk_opt_contexts: List[Optional[Dict[str, List[Dict[str, Any]]]]] = []
            chunk_norm_opts: List[Dict[str, str]] = []

            for item in chunk_q:
                norm_opts = normalize_mcq_options(item["options"])
                chunk_norm_opts.append(norm_opts)
                t_ret0 = time.perf_counter()
                q_mode_i = detect_question_mode(item["question"], norm_opts)
                q_type_i = classify_question_type(item["question"], norm_opts)[0]
                ctxs = retriever.retrieve(
                    query=item["question"],
                    options=norm_opts,
                    question_mode=q_mode_i,
                    mode=mode,
                    q_type=q_type_i,
                )
                per_opt_i = (
                    retriever.retrieve_per_option_evidence(
                        query=item["question"],
                        options=norm_opts,
                        base_contexts=ctxs,
                        extra_top_k=2,
                    )
                    if should_use_per_option_evidence(
                        item["question"], norm_opts, question_mode=q_mode_i, q_type=q_type_i
                    )
                    else None
                )
                chunk_ret_times.append(time.perf_counter() - t_ret0)
                chunk_contexts.append(ctxs)
                chunk_opt_contexts.append(per_opt_i)

            t_llm0 = time.perf_counter()
            if effective_bs > 1 and llm_engine.backend == "vllm":
                payload = [
                    (it["question"], opts, ctxs)
                    for it, opts, ctxs in zip(chunk_q, chunk_norm_opts, chunk_contexts)
                ]
                chunk_preds = llm_engine.answer_mcq_batch(
                    payload, mode=mode, option_contexts_list=chunk_opt_contexts
                )
                chunk_llm_total = time.perf_counter() - t_llm0
                chunk_llm_times = [chunk_llm_total / len(chunk_q)] * len(chunk_q)
            else:
                chunk_preds = []
                chunk_llm_times = []
                for it, opts, ctxs, per_opt_i in zip(
                    chunk_q, chunk_norm_opts, chunk_contexts, chunk_opt_contexts
                ):
                    t_one = time.perf_counter()
                    chunk_preds.append(
                        llm_engine.answer_mcq(
                            question=it["question"],
                            options=opts,
                            contexts=ctxs,
                            mode=mode,
                            option_contexts=per_opt_i,
                        )
                    )
                    chunk_llm_times.append(time.perf_counter() - t_one)

            vram_now = get_gpu_vram_info()
            peak_vram_mb = max(peak_vram_mb, vram_now["total_used_vram_mb"])

            for offset, (item, top_contexts, prediction, ret_time, llm_time) in enumerate(
                zip(chunk_q, chunk_contexts, chunk_preds, chunk_ret_times, chunk_llm_times)
            ):
                idx = start_i + offset + 1
                qid = item.get("id", idx)
                question = item["question"]
                gold_answer = str(item["answer"]).strip().upper()
                q_elapsed = ret_time + llm_time

                pred_answer = prediction["answer"]
                reasoning = prediction["reasoning"]
                is_correct = pred_answer == gold_answer
                if is_correct:
                    correct_count += 1

                total_latencies.append(q_elapsed)
                retrieval_latencies.append(ret_time)
                llm_latencies.append(llm_time)

                status_badge = "ĐÚNG" if is_correct else "SAI"
                print(
                    f"\n[Câu {qid}] Kết quả: {status_badge} | Dự đoán: {pred_answer} | Đáp án chuẩn: {gold_answer} "
                    f"| Thời gian: {q_elapsed:.2f}s (Truy xuất: {ret_time:.2f}s, LLM: {llm_time:.2f}s)"
                )
                print(f"  -> Giải thích: {reasoning}")

                detailed_records.append(
                    {
                        "id": qid,
                        "question": question,
                        "gold_answer": gold_answer,
                        "predicted_answer": pred_answer,
                        "is_correct": is_correct,
                        "reasoning": reasoning,
                        "confidence_margin": prediction.get("confidence_margin"),
                        "verifier_triggered": prediction.get("verifier_triggered", False),
                        "latency_total_sec": round(q_elapsed, 3),
                        "latency_retrieval_sec": round(ret_time, 3),
                        "latency_llm_sec": round(llm_time, 3),
                        "retrieved_chunk_ids": [c["chunk_id"] for c in top_contexts],
                    }
                )

        wall_total_sec = time.perf_counter() - t_wall_start
        num_q = len(questions)
        accuracy_pct = (correct_count / num_q) * 100.0
        avg_total_sec = sum(total_latencies) / num_q
        avg_ret_sec = sum(retrieval_latencies) / num_q
        avg_llm_sec = sum(llm_latencies) / num_q

        final_vram = get_gpu_vram_info()
        peak_vram_mb = max(peak_vram_mb, final_vram["total_used_vram_mb"])

        print("\n" + "=" * 82)
        print(" TỔNG KẾT KẾT QUẢ ĐÁNH GIÁ (EVALUATION SUMMARY)")
        print("=" * 82)
        print(f" 0. Nền tảng thực thi                      : backend={llm_engine.backend} | batch={effective_bs} | mode={mode}")
        print(f" 1. Độ chính xác (Accuracy %)              : {accuracy_pct:.2f}% ({correct_count}/{num_q} câu đúng)")
        print(
            f" 2. Thời gian suy luận TB mỗi câu (giây)   : {avg_total_sec:.2f} giây/câu "
            f"(Retriever: {avg_ret_sec:.2f}s | LLM: {avg_llm_sec:.2f}s | Wall: {wall_total_sec:.2f}s)"
        )
        print(f" 3. Mức VRAM GPU đang sử dụng              : {format_vram_line(final_vram)}")
        if final_vram.get("gpu_available"):
            print(
                f"    Mức VRAM đỉnh (Peak VRAM ghi nhận)     : {peak_vram_mb:.0f} / "
                f"{final_vram['total_capacity_vram_mb']:.0f} MB ({peak_vram_mb / 1024.0:.2f} GB)"
            )
        print("=" * 82 + "\n")

        summary_report = {
            "llm_backend": llm_engine.backend,
            "mode": mode,
            "batch_size": effective_bs,
            "hardware_profile": llm_engine.profile.to_dict(),
            "accuracy_percent": round(accuracy_pct, 2),
            "correct": correct_count,
            "total": num_q,
            "wall_time_sec": round(wall_total_sec, 3),
            "avg_inference_time_sec": round(avg_total_sec, 3),
            "avg_retrieval_time_sec": round(avg_ret_sec, 3),
            "avg_llm_time_sec": round(avg_llm_sec, 3),
            "vram_current": final_vram,
            "vram_peak_mb": peak_vram_mb,
            "details": detailed_records,
        }

        if save_report_path:
            out_file = resolve_path(save_report_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(summary_report, f, ensure_ascii=False, indent=2)
            logger.info("Đã lưu báo cáo đánh giá chi tiết tại: %s", out_file)

        return summary_report

    finally:
        if llm_engine is not None:
            llm_engine.close()
        if retriever is not None:
            retriever.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chấm điểm hệ thống RAG + LLM trên tập câu hỏi trắc nghiệm kỹ thuật."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Đường dẫn tới file cấu hình YAML (mặc định: config.yaml).",
    )
    parser.add_argument(
        "--questions",
        type=str,
        default=None,
        help="Đường dẫn file JSON câu hỏi tùy chọn (mặc định lấy từ config.yaml).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Đường dẫn lưu file JSON kết quả chấm điểm chi tiết (tùy chọn).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="accurate",
        choices=["accurate", "adaptive", "fast"],
        help="Chế độ suy luận Dual-LLM: accurate, adaptive hoặc fast (mặc định: accurate).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Kích thước batch song song khi chạy vLLM (mặc định 0 = tự động theo config).",
    )
    args = parser.parse_args()

    try:
        run_evaluation(
            config_path=args.config,
            questions_override=args.questions,
            save_report_path=args.output,
            mode=args.mode,
            batch_size=args.batch_size,
        )
    except Exception as exc:
        logger.error("Quá trình đánh giá gặp lỗi: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
