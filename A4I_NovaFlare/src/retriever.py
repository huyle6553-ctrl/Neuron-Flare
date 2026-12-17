"""
Module src/retriever.py
-----------------------
Thực hiện truy xuất lai (Hybrid Search) kết hợp kết quả từ:
  - FAISS Dense Vector Search (BAAI/bge-m3 chạy trên CPU)
  - BM25 Keyword Search (rank_bm25)
thông qua thuật toán Reciprocal Rank Fusion (RRF) để chọn ra Top 10 đoạn tiềm năng nhất.
Tiếp đó sử dụng mô hình Cross-Encoder BAAI/bge-reranker-base (chạy trên GPU fp16 ~0.5GB VRAM)
để chấm điểm lại (Rerank) và trả về Top 3 đoạn ngữ cảnh chính xác nhất cho LLM.
"""

from __future__ import annotations

import gc
import hashlib
import json
import pickle
import sys
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import (
    is_offline_mode,
    load_config,
    resolve_path,
    setup_logger,
    tokenize_technical_text,
)
from src.ingest import load_embedding_model
from src.math_normalizer import normalize_mcq_payload
from src.rag_innovations import (
    KeywordChunkTracer,
    classify_question_type,
    decompose_query,
    detect_question_mode,
    expand_chunks_with_neighbors,
    requires_deterministic_python_calc,
)
from src.runtime import detect_hardware_profile, resolve_device, resolve_torch_dtype

logger = setup_logger("Retriever")


def should_use_per_option_evidence(
    query: str,
    options: Optional[Dict[str, str]],
    question_mode: str = "auto",
    q_type: Optional[str] = None,
) -> bool:
    """
    Phần 3.1 (Per-Option Evidence Packing):
    Kích hoạt truy xuất Top-2 ngữ cảnh riêng cho từng cặp `(question + opt_i)` khi:
      - Câu Nhiều đáp án (`multi_choice`), HOẶC
      - Câu Phủ định (`NEGATIVE_ELIMINATION`), HOẶC
      - Câu So sánh / Bảng (`COMPARISON_PROTOCOL`), HOẶC
      - Phương án dài (`avg_len > 55` ký tự) và không phải câu thuần tính toán.
    """
    if not options or len(options) < 3:
        return False
    resolved_mode = (
        detect_question_mode(query, options)
        if (not question_mode or question_mode == "auto")
        else question_mode.strip().lower()
    )
    if resolved_mode == "true_false":
        return False
    if resolved_mode == "multi_choice":
        return True
    resolved_type = q_type or classify_question_type(query, options)[0]
    if resolved_type in ("NEGATIVE_ELIMINATION", "COMPARISON_PROTOCOL"):
        return True
    if resolved_type == "CALCULATION_FORMULA":
        return False
    vals = [str(v or "").strip() for v in options.values() if str(v or "").strip()]
    if not vals:
        return False
    avg_len = sum(len(v) for v in vals) / len(vals)
    return avg_len > 55.0


class HybridRetriever:
    """
    Bộ truy xuất hai giai đoạn tối ưu bộ nhớ VRAM:
      - Giai đoạn 1: FAISS (CPU) + BM25 (CPU) hợp nhất bằng Reciprocal Rank Fusion (RRF) -> Top K1.
      - Giai đoạn 2: BAAI/bge-reranker-base (GPU fp16) xếp hạng lại -> Top K2.
    """

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config = load_config(config_path)
        self.profile = detect_hardware_profile(self.config)
        self.vector_dir = resolve_path(self.config["paths"]["vector_store_dir"])

        ret_cfg = self.config["retrieval"]
        self.top_k_retrieval: int = int(ret_cfg.get("top_k_retrieval", 12))
        self.top_k_rerank: int = int(ret_cfg.get("top_k_rerank", 4))
        self.rrf_k: int = int(ret_cfg.get("rrf_k", 60))
        self.faiss_weight: float = float(ret_cfg.get("faiss_weight", 1.0))
        self.bm25_weight: float = float(ret_cfg.get("bm25_weight", 1.1))
        self.rerank_use_options: bool = bool(ret_cfg.get("rerank_use_options", False))
        # Cải tiến Giai đoạn B (Query Decomposition + Neighbor Expansion ±1)
        self.enable_query_decomposition: bool = bool(ret_cfg.get("enable_query_decomposition", True))
        self.max_subqueries: int = int(ret_cfg.get("max_subqueries", 3))
        self.subquery_rrf_weight: float = float(ret_cfg.get("subquery_rrf_weight", 0.55))
        self.enable_neighbor_expansion: bool = bool(ret_cfg.get("enable_neighbor_expansion", True))
        self.neighbor_expand_top_k: int = int(ret_cfg.get("neighbor_expand_top_k", 2))
        self.neighbor_max_chars: int = int(ret_cfg.get("neighbor_max_chars", 420))
        self.multi_choice_top_k_retrieval: int = int(ret_cfg.get("multi_choice_top_k_retrieval", 18))
        self.multi_choice_top_k_rerank: int = int(ret_cfg.get("multi_choice_top_k_rerank", 6))

        # Hạng mục 4: Keyword-to-Chunk Retrieval Tracer (0 tham số, không cache đáp án)
        learn_cfg = self.config.get("learning", {})
        self.learning_read_only: bool = bool(learn_cfg.get("read_only", False))
        self.min_margin_to_learn: float = float(learn_cfg.get("min_margin_to_learn", 4.0))
        self.min_rerank_to_learn: float = float(learn_cfg.get("min_rerank_to_learn", 0.90))
        self.keyword_boost_weight: float = float(learn_cfg.get("keyword_boost_weight", 0.35))
        self.keyword_tracer = KeywordChunkTracer(
            file_path=learn_cfg.get("keywords_file", "data/learned_keywords.json"),
            enabled=bool(learn_cfg.get("enabled", True)),
            read_only=self.learning_read_only,
            max_entries=int(learn_cfg.get("max_entries", 500)),
        )
        self._chunk_id_to_idx: Dict[int, int] = {}
        # LRU Cache SHA-256 cho vector truy vấn (tăng tốc khi sửa nhẹ / giải lại)
        self._emb_cache_lock = threading.Lock()
        self._emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._emb_cache_max: int = 256
        self.rerank_dtype: torch.dtype = torch.float32

        self.vectors_gpu: Optional[torch.Tensor] = None
        self.vector_device: str = resolve_device(
            ret_cfg.get("vector_device", "auto"), self.profile, role="vector"
        )

        self._load_indexes()
        self.embedding_model = load_embedding_model(self.config)
        self._load_reranker_model()

    def _load_indexes(self) -> None:
        """Đọc chỉ mục FAISS, BM25 và danh sách chunks từ đĩa."""
        faiss_path = self.vector_dir / "faiss.index"
        bm25_path = self.vector_dir / "bm25.pkl"
        chunks_path = self.vector_dir / "chunks.json"

        missing = [str(p) for p in (faiss_path, bm25_path, chunks_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Chưa tìm thấy đầy đủ dữ liệu chỉ mục trong vector_store/ "
                f"(thiếu: {', '.join(missing)}). Hãy chạy `python src/ingest.py` trước!"
            )

        self.faiss_index = faiss.read_index(str(faiss_path))

        with bm25_path.open("rb") as f:
            bm25_payload = pickle.load(f)
        self.bm25_index = bm25_payload["bm25"]

        with chunks_path.open("r", encoding="utf-8") as f:
            self.chunks: List[Dict[str, Any]] = json.load(f)
        self._chunk_id_to_idx = {
            int(ch.get("chunk_id", idx)): idx for idx, ch in enumerate(self.chunks)
        }

        if self.faiss_index.ntotal != len(self.chunks):
            raise ValueError(
                f"Số lượng vector trong FAISS ({self.faiss_index.ntotal}) không khớp với "
                f"số lượng chunks ({len(self.chunks)}). Vui lòng chạy lại `python src/ingest.py`."
            )

        # Nạp ma trận vector lên VRAM GPU (chỉ ~2-10 MB) để tăng tốc tìm kiếm cosine < 2ms
        if self.vector_device.startswith("cuda") and torch.cuda.is_available():
            try:
                vec_pt_path = self.vector_dir / "vectors.pt"
                vec_dtype = resolve_torch_dtype("cuda", self.profile, prefer_half=True)
                if vec_pt_path.exists():
                    mat = torch.load(str(vec_pt_path), map_location="cpu", weights_only=True)
                else:
                    raw_np = self.faiss_index.reconstruct_n(0, self.faiss_index.ntotal)
                    mat = torch.from_numpy(raw_np)
                    try:
                        torch.save(mat.to(torch.float16), vec_pt_path)
                    except Exception:
                        pass
                if mat.shape[0] == len(self.chunks):
                    self.vectors_gpu = mat.to(device="cuda", dtype=vec_dtype)
                    logger.info(
                        "Đã nạp ma trận vectors.pt (%dx%d, %s) lên GPU (%.2f MB VRAM) -> cosine search < 2ms.",
                        self.vectors_gpu.shape[0],
                        self.vectors_gpu.shape[1],
                        vec_dtype,
                        (self.vectors_gpu.numel() * self.vectors_gpu.element_size()) / (1024**2),
                    )
            except Exception as gpu_vec_err:
                logger.warning("Không thể nạp vectors.pt lên GPU (%s) -> dùng FAISS CPU.", gpu_vec_err)
                self.vectors_gpu = None

        logger.info("Đã nạp Vector Store gồm %d đoạn văn bản.", len(self.chunks))

    def _load_reranker_model(self) -> None:
        """
        Tải mô hình BAAI/bge-reranker-base lên GPU ở chế độ bán chính xác (fp16 ~0.5GB VRAM).
        Tự động chuyển về CPU (fp32) nếu máy không có CUDA hoặc gặp lỗi tràn bộ nhớ GPU.
        """
        rerank_cfg = self.config["models"]["reranker"]
        requested_device = resolve_device(
            rerank_cfg.get("device", "auto"), self.profile, role="reranker"
        )
        use_fp16 = bool(rerank_cfg.get("use_fp16", True))
        self.rerank_batch_size: int = int(rerank_cfg.get("batch_size", 10))
        # Trên A30/L40S (VRAM >= 18GB), tự động mở rộng max_length lên đến 2048 nếu cấu hình cho phép
        cfg_max_len = int(rerank_cfg.get("max_length", 1024))
        if self.profile.tier in {"datacenter_24g", "datacenter_48g"}:
            self.rerank_max_length: int = max(cfg_max_len, int(rerank_cfg.get("datacenter_max_length", 2048)))
        else:
            self.rerank_max_length = cfg_max_len

        local_dir = resolve_path(rerank_cfg.get("local_dir", "models/bge-reranker-v2-m3"))
        cache_dir = resolve_path(self.config["paths"].get("models_cache_dir", "models/hf_cache"))
        offline = is_offline_mode(self.config)

        if local_dir.exists() and any(local_dir.iterdir()):
            model_source = str(local_dir)
            local_only = True
        else:
            model_source = rerank_cfg["model_name"]
            local_only = offline

        self.rerank_device = torch.device(requested_device)
        dtype = resolve_torch_dtype(requested_device, self.profile, prefer_half=use_fp16)
        self.rerank_dtype = dtype

        logger.info(
            "Đang tải mô hình Reranker '%s' (device=%s, dtype=%s)...",
            model_source,
            self.rerank_device,
            dtype,
        )

        try:
            self.rerank_tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                cache_dir=str(cache_dir),
                local_files_only=local_only,
            )
            try:
                self.rerank_model = AutoModelForSequenceClassification.from_pretrained(
                    model_source,
                    dtype=dtype,
                    cache_dir=str(cache_dir),
                    local_files_only=local_only,
                )
            except TypeError:
                self.rerank_model = AutoModelForSequenceClassification.from_pretrained(
                    model_source,
                    torch_dtype=dtype,
                    cache_dir=str(cache_dir),
                    local_files_only=local_only,
                )
            try:
                self.rerank_model.to(self.rerank_device)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as gpu_err:
                logger.warning(
                    "Không đủ VRAM khi đẩy Reranker lên GPU (%s). Tự động hạ xuống CPU!", gpu_err
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self.rerank_device = torch.device("cpu")
                self.rerank_model = self.rerank_model.float().to(self.rerank_device)

            self.rerank_model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Không thể tải mô hình Reranker '{model_source}'. "
                f"Nếu chạy Offline, hãy lưu sẵn mô hình tại '{local_dir}'. Lỗi: {exc}"
            ) from exc

    def _encode_queries_cached(self, queries: List[str]) -> np.ndarray:
        """Mã hóa batch truy vấn bằng `bge-m3` có LRU Cache theo SHA-256 (gom 1 lần gọi duy nhất cho miss)."""
        normalize = bool(self.config["models"]["embedding"].get("normalize_embeddings", True))
        results: List[Optional[np.ndarray]] = [None] * len(queries)
        miss_indices: List[int] = []
        miss_texts: List[str] = []
        miss_keys: List[str] = []

        with self._emb_cache_lock:
            for idx, q in enumerate(queries):
                key = hashlib.sha256(q.encode("utf-8", errors="ignore")).hexdigest()
                vec = self._emb_cache.get(key)
                if vec is not None:
                    self._emb_cache.move_to_end(key)
                    results[idx] = vec
                else:
                    miss_indices.append(idx)
                    miss_texts.append(q)
                    miss_keys.append(key)

        if miss_texts:
            encoded = self.embedding_model.encode(
                miss_texts,
                batch_size=8,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            ).astype("float32")
            if encoded.ndim == 1:
                encoded = encoded[None, :]
            if not normalize:
                faiss.normalize_L2(encoded)
            with self._emb_cache_lock:
                for idx, key, vec in zip(miss_indices, miss_keys, encoded):
                    results[idx] = vec
                    self._emb_cache[key] = vec
                    self._emb_cache.move_to_end(key)
                while len(self._emb_cache) > self._emb_cache_max:
                    self._emb_cache.popitem(last=False)

        return np.stack([r for r in results if r is not None], axis=0).astype("float32")

    def _dense_search_batch(self, queries: List[str], pool_size: int) -> List[List[int]]:
        """Tìm kiếm ngữ nghĩa hàng loạt trên GPU vectors.pt (< 2ms) hoặc FAISS CPU dự phòng."""
        if not queries:
            return []
        q_vecs = self._encode_queries_cached(queries)

        k = min(pool_size, len(self.chunks))
        if self.vectors_gpu is not None:
            with torch.inference_mode():
                q_t = torch.from_numpy(q_vecs).to(
                    device=self.vectors_gpu.device, dtype=self.vectors_gpu.dtype
                )
                sims = torch.matmul(q_t, self.vectors_gpu.T)
                top_idx = torch.topk(sims, k=k, dim=1).indices.cpu().tolist()
            return [[int(idx) for idx in row] for row in top_idx]

        _, indices = self.faiss_index.search(q_vecs, k)
        return [[int(idx) for idx in row if idx >= 0] for row in indices]

    def _dense_search(self, query: str, pool_size: int) -> List[int]:
        """Tìm kiếm ngữ nghĩa cho 1 câu truy vấn đơn."""
        return self._dense_search_batch([query], pool_size=pool_size)[0]

    def _sparse_search(self, query: str, pool_size: int) -> List[int]:
        """Tìm kiếm từ khóa chính xác (mã lỗi Hex, IP, VLAN, cổng TCP) bằng BM25."""
        query_tokens = tokenize_technical_text(query)
        if not query_tokens:
            return []

        scores = self.bm25_index.get_scores(query_tokens)
        k = min(pool_size, len(self.chunks))
        # Chỉ giữ những đoạn có điểm khớp từ khóa > 0, sắp xếp giảm dần
        ranked_indices = np.argsort(scores)[::-1]
        return [int(idx) for idx in ranked_indices[:k] if scores[idx] > 0.0]

    def _reciprocal_rank_fusion(
        self,
        dense_ranked_ids: List[int],
        sparse_ranked_ids: List[int],
        top_k: int,
        extra_dense_lists: Optional[List[List[int]]] = None,
        extra_sparse_lists: Optional[List[List[int]]] = None,
        boosted_chunk_weights: Optional[Dict[int, float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Kết hợp xếp hạng từ Dense (vectors.pt/FAISS) và Sparse (BM25) của truy vấn chính,
        các truy vấn phân rã (Query Decomposition) và điểm ưu tiên nhẹ từ vết từ khóa
        (Keyword-to-Chunk Trace) trước bước Cross-Encoder Rerank.
        """
        rrf_scores: Dict[int, float] = {}
        dense_ranks: Dict[int, int] = {}
        sparse_ranks: Dict[int, int] = {}

        for rank, doc_id in enumerate(dense_ranked_ids, start=1):
            dense_ranks[doc_id] = rank
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                self.faiss_weight / (self.rrf_k + rank)
            )

        for rank, doc_id in enumerate(sparse_ranked_ids, start=1):
            sparse_ranks[doc_id] = rank
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                self.bm25_weight / (self.rrf_k + rank)
            )

        sub_w = self.subquery_rrf_weight
        for sub_dense in (extra_dense_lists or []):
            for rank, doc_id in enumerate(sub_dense, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                    (self.faiss_weight * sub_w) / (self.rrf_k + rank)
                )

        for sub_sparse in (extra_sparse_lists or []):
            for rank, doc_id in enumerate(sub_sparse, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (
                    (self.bm25_weight * sub_w) / (self.rrf_k + rank)
                )

        # Cộng nhẹ điểm ứng viên cho các chunk_id khớp vết từ khóa đã học (trước Rerank, không cache đáp án)
        if boosted_chunk_weights and self.keyword_boost_weight > 0.0:
            for cid, strength in boosted_chunk_weights.items():
                doc_idx = self._chunk_id_to_idx.get(int(cid))
                if doc_idx is not None:
                    rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (
                        (self.keyword_boost_weight * float(strength)) / (self.rrf_k + 1)
                    )

        sorted_doc_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)[
            :top_k
        ]

        candidates: List[Dict[str, Any]] = []
        for doc_id in sorted_doc_ids:
            chunk_copy = dict(self.chunks[doc_id])
            chunk_copy["rrf_score"] = round(float(rrf_scores[doc_id]), 6)
            chunk_copy["faiss_rank"] = dense_ranks.get(doc_id)
            chunk_copy["bm25_rank"] = sparse_ranks.get(doc_id)
            candidates.append(chunk_copy)

        return candidates

    def _rerank_candidates(
        self, query: str, candidates: List[Dict[str, Any]], top_k: int
    ) -> List[Dict[str, Any]]:
        """Dùng BAAI/bge-reranker-base chấm điểm cặp (câu hỏi, đoạn văn) và lấy Top K đoạn tốt nhất."""
        if not candidates:
            return []

        pairs = [(query, cand["text"]) for cand in candidates]
        all_scores: List[float] = []

        use_cuda_amp = self.rerank_device.type == "cuda" and self.rerank_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        with torch.inference_mode():
            for start in range(0, len(pairs), self.rerank_batch_size):
                batch_pairs = pairs[start : start + self.rerank_batch_size]
                encoded = self.rerank_tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.rerank_max_length,
                    return_tensors="pt",
                ).to(self.rerank_device)

                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=self.rerank_dtype):
                        logits = self.rerank_model(**encoded, return_dict=True).logits.view(-1).float()
                else:
                    logits = self.rerank_model(**encoded, return_dict=True).logits.view(-1).float()
                probs = torch.sigmoid(logits).cpu().numpy().tolist()
                all_scores.extend(probs)
                del encoded, logits

        # Giải phóng ngay bộ đệm CUDA trung gian của PyTorch để không chèn ép llama.cpp
        if self.rerank_device.type == "cuda":
            torch.cuda.empty_cache()

        for cand, score in zip(candidates, all_scores):
            cand["rerank_score"] = round(float(score), 6)

        reranked = sorted(candidates, key=lambda item: item["rerank_score"], reverse=True)
        return reranked[:top_k]

    def retrieve(
        self,
        query: str,
        options: Optional[Dict[str, str]] = None,
        top_k_retrieval: Optional[int] = None,
        top_k_rerank: Optional[int] = None,
        question_mode: str = "auto",
        mode: str = "adaptive",
        q_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Truy xuất các đoạn ngữ cảnh phù hợp nhất cho câu hỏi trắc nghiệm.
        Hỗ trợ thích ứng cả 3 dạng câu hỏi (`single_choice`, `multi_choice`, `true_false`) & kiểm soát
        ngân sách ứng viên Reranker (`6` cho thuần tính toán, `12` cho Fast/Adaptive, tối đa `16` cho Accurate/Multi).
        """
        if not query or not query.strip():
            raise ValueError("Câu hỏi truy vấn không được để trống.")

        # Tầng 1: Chuẩn hóa toán học & Unicode tổng quát TRƯỚC khi chạy Dense/BM25/Rerank
        query, options = normalize_mcq_payload(query, options)

        resolved_q_mode = (
            detect_question_mode(query, options)
            if (not question_mode or question_mode == "auto")
            else question_mode
        )
        is_multi = resolved_q_mode == "multi_choice"
        norm_mode = (mode or "adaptive").strip().lower()
        resolved_q_type = q_type or classify_question_type(query, options)[0]
        is_pure_calc = (
            resolved_q_type == "CALCULATION_FORMULA"
            and not is_multi
            and bool(options)
            and requires_deterministic_python_calc(query, options, q_type=resolved_q_type)
        )

        k_ret = top_k_retrieval or (
            max(self.top_k_retrieval, self.multi_choice_top_k_retrieval)
            if is_multi
            else self.top_k_retrieval
        )
        k_rerank = top_k_rerank or (
            max(self.top_k_rerank, self.multi_choice_top_k_rerank)
            if is_multi
            else self.top_k_rerank
        )
        pool_size = max(k_ret * 2, 24 if is_multi else 20)

        # Mở rộng truy vấn cho tìm kiếm ban đầu bằng các từ khóa trong đáp án A/B/C/D
        if options:
            opts_text = " ".join(f"{k}: {v}" for k, v in sorted(options.items()))
            expanded_query = f"{query}\n{opts_text}"
        else:
            expanded_query = query

        # Bước 1a (Giai đoạn B + Hạng mục 3): Phân rã truy vấn (Option-Aware cho multi_choice)
        subqueries = (
            decompose_query(
                query,
                options=options,
                max_subqueries=max(self.max_subqueries, 4) if is_multi else self.max_subqueries,
                question_mode=resolved_q_mode,
            )
            if self.enable_query_decomposition
            else []
        )

        emb_on_cuda = str(getattr(self.embedding_model, "device", "cpu")).startswith("cuda")
        if emb_on_cuda:
            # Trên GPU A30/L40S: chạy 1 batch Dense cho câu hỏi mở rộng + tất cả subqueries (< 15ms)
            all_dense = self._dense_search_batch([expanded_query] + subqueries, pool_size=pool_size)
            dense_ids = all_dense[0]
            extra_dense = all_dense[1:]
        else:
            # Trên Laptop 8GB (bge-m3 chạy CPU): chỉ chạy ĐÚNG 1 vector Dense cho câu hỏi chính
            # (cắt giảm 75-85% độ trễ CPU encode) và dùng BM25 siêu tốc (< 3ms) cho 4 phương án & subqueries!
            dense_ids = self._dense_search_batch([query], pool_size=pool_size)[0]
            extra_dense = []

        sparse_ids = self._sparse_search(expanded_query, pool_size=pool_size)
        extra_sparse = [self._sparse_search(sq, pool_size=max(k_ret, 12)) for sq in subqueries]

        # Hạng mục 4: Tra cứu vết Từ khóa -> Chunk ID thắng (chỉ cộng nhẹ trước Rerank)
        boosted_chunks = self.keyword_tracer.lookup_boosted_chunks(query, options=options)

        # Phần 3.1: Giới hạn ứng viên đưa vào Reranker (`6` thuần tính toán, `12` Fast/Adaptive, tối đa `16` Accurate/Multi)
        if is_pure_calc and norm_mode != "accurate":
            max_cand_cap = 6
        elif is_multi or norm_mode == "accurate":
            max_cand_cap = 16
        else:
            max_cand_cap = 12
        effective_k_ret = min(k_ret, max_cand_cap)
        top_candidates = self._reciprocal_rank_fusion(
            dense_ranked_ids=dense_ids,
            sparse_ranked_ids=sparse_ids,
            top_k=effective_k_ret,
            extra_dense_lists=extra_dense,
            extra_sparse_lists=extra_sparse,
            boosted_chunk_weights=boosted_chunks,
        )

        # Với multi_choice, kết hợp từ khóa phương án vào truy vấn Rerank để giữ đủ bằng chứng mọi phương án
        rerank_query = expanded_query if (self.rerank_use_options or is_multi) else query
        final_chunks = self._rerank_candidates(
            query=rerank_query,
            candidates=top_candidates,
            top_k=k_rerank,
        )

        # Bước 2b (Giai đoạn B): Neighbor Chunk Expansion (±1 cùng tài liệu & cùng mục)
        if self.enable_neighbor_expansion and final_chunks:
            final_chunks = expand_chunks_with_neighbors(
                reranked_chunks=final_chunks,
                all_chunks=self.chunks,
                max_expand_top=self.neighbor_expand_top_k,
                max_neighbor_chars=self.neighbor_max_chars,
            )

        return final_chunks

    def retrieve_per_option_evidence(
        self,
        query: str,
        options: Dict[str, str],
        base_contexts: Optional[List[Dict[str, Any]]] = None,
        extra_top_k: int = 2,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Phần 3.1 (Per-Option Evidence Packing cho Nhiều đáp án / Phủ định / So sánh / Phương án dài):
        Truy xuất nhanh Top-2 đoạn sách chứng minh riêng cho từng cặp `(question + opt_i)`
        bằng BM25 (< 1ms/phương án) kết hợp `base_contexts` + 1 lượt Rerank duy nhất (Dynamic Padding)
        để đặt bằng chứng sát nhất lên vị trí ưu tiên số 1 khi chấm phương án đó.
        """
        if not options:
            return {}
        query, norm_opts = normalize_mcq_payload(query, options)
        base_by_id = {
            str(c.get("chunk_id", "")): dict(c)
            for c in (base_contexts or [])
            if c.get("chunk_id") is not None
        }

        # Bước 1: BM25 cực nhanh (< 1ms/phương án) chọn tối đa 3 ứng viên đặc trưng nhất (gồm cả base lẫn ngoài base)
        per_opt_cands: Dict[str, List[Dict[str, Any]]] = {}
        all_pairs: List[tuple[str, str]] = []
        pair_meta: List[tuple[str, Dict[str, Any]]] = []

        for letter in ("A", "B", "C", "D"):
            opt_txt = (norm_opts or {}).get(letter, "").strip()
            if not opt_txt:
                continue
            q_opt = f"{query} {opt_txt}"
            bm25_ids = self._sparse_search(q_opt, pool_size=8)
            chosen_cands: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()
            for idx in bm25_ids:
                if not (0 <= idx < len(self.chunks)):
                    continue
                ch = self.chunks[idx]
                cid = str(ch.get("chunk_id", ""))
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                # Ưu tiên bản chunk đã mở rộng neighbor từ base_contexts nếu trùng ID
                chosen_cands.append(dict(base_by_id.get(cid, ch)))
                if len(chosen_cands) >= 3:
                    break
            # Nếu BM25 quá ít ứng viên, bổ sung top-1 từ base_contexts
            if len(chosen_cands) < 2 and base_contexts:
                for bc in base_contexts[:2]:
                    cid = str(bc.get("chunk_id", ""))
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        chosen_cands.append(dict(bc))
                        if len(chosen_cands) >= 3:
                            break
            per_opt_cands[letter] = chosen_cands
            for cand in chosen_cands:
                all_pairs.append((q_opt, cand["text"]))
                pair_meta.append((letter, cand))

        if not all_pairs:
            return {}

        # Bước 2: Chấm điểm Reranker 1 batch duy nhất với dynamic padding + inference_mode
        scores: List[float] = []
        use_cuda_amp = self.rerank_device.type == "cuda" and self.rerank_dtype in (
            torch.bfloat16,
            torch.float16,
        )
        with torch.inference_mode():
            for start in range(0, len(all_pairs), self.rerank_batch_size):
                batch_pairs = all_pairs[start : start + self.rerank_batch_size]
                encoded = self.rerank_tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.rerank_max_length,
                    return_tensors="pt",
                ).to(self.rerank_device)
                if use_cuda_amp:
                    with torch.amp.autocast("cuda", dtype=self.rerank_dtype):
                        logits = self.rerank_model(**encoded, return_dict=True).logits.view(-1).float()
                else:
                    logits = self.rerank_model(**encoded, return_dict=True).logits.view(-1).float()
                scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                del encoded, logits
        if self.rerank_device.type == "cuda":
            torch.cuda.empty_cache()

        scored_by_opt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in per_opt_cands}
        raw_by_opt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in per_opt_cands}
        for (letter, cand), sc in zip(pair_meta, scores):
            cand["rerank_score"] = round(float(sc), 6)
            raw_by_opt[letter].append(cand)
            if sc >= 0.20:
                scored_by_opt[letter].append(cand)

        out: Dict[str, List[Dict[str, Any]]] = {}
        for letter in per_opt_cands:
            lst = scored_by_opt[letter]
            lst.sort(key=lambda x: x["rerank_score"], reverse=True)
            if lst:
                out[letter] = lst[:extra_top_k]
            elif raw_by_opt[letter]:
                best_raw = max(raw_by_opt[letter], key=lambda x: x["rerank_score"])
                if best_raw["rerank_score"] >= 0.12:
                    out[letter] = [best_raw]
        return out

    def record_keyword_trace(
        self,
        question: str,
        contexts: List[Dict[str, Any]],
        options: Optional[Dict[str, str]] = None,
        confidence_margin: Optional[float] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Ghi vết (từ khóa kỹ thuật -> top winning chunk_ids) khi câu trả lời đạt độ tin cậy cao
        (margin >= 4.0 hoặc rerank top-1 >= 0.90) hoặc khi người dùng bấm xác nhận thủ công.
        Tuyệt đối KHÔNG cache cứng đáp án!
        """
        rag_only = [c for c in contexts if isinstance(c, dict) and int(c.get("chunk_id", -1)) >= 0]
        if not rag_only:
            return {"saved": False, "reason": "no_rag_chunks", "keywords": []}

        top_rerank = float(rag_only[0].get("rerank_score", 0.0))
        high_conf = (
            force
            or (confidence_margin is not None and float(confidence_margin) >= self.min_margin_to_learn)
            or (top_rerank >= self.min_rerank_to_learn)
        )
        if not high_conf:
            return {"saved": False, "reason": "below_confidence_threshold", "keywords": []}

        winning_ids = [int(c["chunk_id"]) for c in rag_only[:3]]
        return self.keyword_tracer.record_trace(
            question=question,
            chunk_ids=winning_ids,
            options=options,
        )

    def close(self) -> None:
        """Giải phóng tài nguyên VRAM của mô hình Reranker và ma trận vector khi kết thúc."""
        if hasattr(self, "rerank_model"):
            del self.rerank_model
        if hasattr(self, "vectors_gpu") and self.vectors_gpu is not None:
            del self.vectors_gpu
            self.vectors_gpu = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    # Chạy kiểm thử độc lập module Retriever
    try:
        retriever = HybridRetriever("config.yaml")
        sample_q = "Lỗi ngoại lệ 0x0B trên Modbus TCP-sang-RTU Gateway xử lý như thế nào?"
        results = retriever.retrieve(sample_q)
        print(f"\nKết quả truy xuất cho câu hỏi: '{sample_q}'\n" + "=" * 70)
        for rank_idx, item in enumerate(results, start=1):
            print(
                f"[Top {rank_idx}] rerank={item['rerank_score']:.4f} | "
                f"rrf={item['rrf_score']:.4f} | chunk_id={item['chunk_id']}"
            )
            print(item["text"])
            print("-" * 70)
    except Exception as err:
        logger.error("Không thể chạy thử Retriever: %s", err)
        sys.exit(1)
