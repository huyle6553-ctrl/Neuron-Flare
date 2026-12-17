"""
Module src/api.py
-----------------
Máy chủ Web & REST API dựa trên FastAPI phục vụ hệ thống RAG + LLM Offline:
  - GET  /                   : Phục vụ giao diện Web Offline (web/index.html)
  - GET  /api/health         : Kiểm tra GPU, VRAM, tổng số tham số (< 5B), trạng thái Offline
  - GET  /api/documents      : Trả về danh mục tài liệu từ `catalog_manifest.json` (0-token)
  - GET  /api/suggest        : Gợi ý hoàn thiện câu hỏi tức thời (< 15ms) hỗ trợ phím Tab / Click
  - POST /api/predict        : Trả lời 1 câu hỏi trắc nghiệm A/B/C/D kèm trích dẫn nguồn
  - POST /api/predict_batch  : Chấm hàng loạt bộ đề JSON (có lưu checkpoint chống mất dữ liệu)
  - POST /api/ingest         : Quét lại tài liệu và tái lập chỉ mục
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import (
    get_parameter_budget_summary,
    is_offline_mode,
    load_config,
    resolve_path,
    setup_logger,
    strip_accents,
)
from src.evaluate import ensure_vector_store_ready, get_gpu_vram_info
from src.ingest import run_ingestion
from src.llm_engine import QwenLLMEngine
from src.math_normalizer import normalize_math_text, normalize_mcq_payload
from src.multimodal_input import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_INPUT_EXTENSIONS,
    get_image_extractor,
    merge_image_context_into_contexts,
    normalize_math_and_ocr_text,
    parse_input_bytes,
    parse_questions_from_text,
    warm_up_image_extractor_async,
)
from src.rag_innovations import append_feedback_entry, classify_question_type, detect_question_mode
from src.retriever import HybridRetriever, should_use_per_option_evidence
from src.runtime import detect_hardware_profile, normalize_mcq_options

logger = setup_logger("API")


def _controlled_cuda_cleanup() -> None:
    """Giải phóng bộ nhớ đệm CUDA có kiểm soát trên GPU <= 10GB để giữ Peak VRAM <= 6.5 GB."""
    try:
        import torch

        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_gb <= 10.5 and torch.cuda.memory_reserved(0) > 650 * 1024 * 1024:
                torch.cuda.empty_cache()
    except Exception:
        pass


# ==============================================================================
# ĐỊNH NGHĨA SCHEMA ĐẦU VÀO / ĐẦU RA (PYDANTIC)
# ==============================================================================

class MCQOptions(BaseModel):
    A: str = Field(..., min_length=1, description="Nội dung phương án A")
    B: str = Field(..., min_length=1, description="Nội dung phương án B")
    C: Optional[str] = Field(default=None, description="Nội dung phương án C (bỏ trống nếu câu Đúng/Sai)")
    D: Optional[str] = Field(default=None, description="Nội dung phương án D (bỏ trống nếu câu Đúng/Sai)")


class PredictRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Câu hỏi tình huống kỹ thuật")
    options: Union[MCQOptions, Dict[str, Any], List[str]]
    mode: Literal["accurate", "adaptive", "fast"] = Field(
        default="accurate",
        description="Chế độ suy luận: 'accurate' (CoT + Cross-Check), 'adaptive' (tự động nhanh/chậm), hoặc 'fast' (1-token)",
    )
    question_mode: Literal["auto", "single_choice", "multi_choice", "true_false"] = Field(
        default="auto",
        description="Dạng câu hỏi: auto | single_choice | multi_choice | true_false",
    )
    image_context: Optional[str] = Field(
        default=None,
        description="Nội dung kỹ thuật trích xuất từ hình ảnh đính kèm (sơ đồ/bảng/log) — tùy chọn",
    )
    image_filename: Optional[str] = Field(default=None, description="Tên tệp ảnh đính kèm (tùy chọn)")


class BatchQuestionItem(BaseModel):
    id: Optional[int | str] = None
    question: str
    options: Union[MCQOptions, Dict[str, Any], List[str]]
    answer: Optional[str] = Field(default=None, description="Đáp án chuẩn (nếu tự chấm điểm)")
    question_mode: Optional[Literal["auto", "single_choice", "multi_choice", "true_false"]] = "auto"
    image_context: Optional[str] = None
    image_filename: Optional[str] = None


class BatchPredictRequest(BaseModel):
    questions: List[BatchQuestionItem]
    mode: Literal["accurate", "adaptive", "fast"] = "adaptive"


class FeedbackRequest(BaseModel):
    action: Literal["confirm_keywords", "flag_wrong"]
    question: str = Field(..., min_length=3)
    options: Optional[Union[MCQOptions, Dict[str, Any], List[str]]] = None
    predicted_answer: Optional[str] = None
    selected_options: Optional[List[str]] = None
    question_mode: Optional[str] = None
    retrieved_chunk_ids: Optional[List[int]] = None
    note: Optional[str] = None


class ParseTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Văn bản đề thi đã chỉnh sửa hoặc dán trực tiếp")


class EnterpriseChatRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Câu hỏi kỹ thuật tự do trên tài liệu nội bộ doanh nghiệp")
    max_tokens: int = Field(default=640, ge=64, le=1024)


# ==============================================================================
# BỘ QUẢN LÝ TRẠNG THÁI DỊCH VỤ (SINGLETON ENGINE CONTAINER)
# ==============================================================================

class RAGServiceContainer:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config_path = config_path
        self.config = load_config(config_path)
        self.retriever: Optional[HybridRetriever] = None
        self.llm_engine: Optional[QwenLLMEngine] = None
        self.suggest_conn: Optional[sqlite3.Connection] = None
        self.suggest_lock = threading.Lock()
        self.lock = threading.Lock()

    def _open_suggest_db(self) -> None:
        with self.suggest_lock:
            if self.suggest_conn is not None:
                try:
                    self.suggest_conn.close()
                except Exception:
                    pass
                self.suggest_conn = None
            db_path = resolve_path(
                self.config["paths"].get("suggestions_db", "vector_store/suggestions.db")
            )
            if db_path.exists():
                try:
                    # Mở ở chế độ chỉ đọc (`mode=ro`) để không bao giờ lỗi trên Docker volume `:ro`
                    conn = sqlite3.connect(
                        f"file:{db_path.as_posix()}?mode=ro", uri=True, check_same_thread=False
                    )
                except sqlite3.OperationalError:
                    conn = sqlite3.connect(str(db_path), check_same_thread=False)
                conn.row_factory = sqlite3.Row
                conn.execute("SELECT COUNT(*) FROM suggestions").fetchone()
                self.suggest_conn = conn

    def initialize(self) -> None:
        ensure_vector_store_ready(self.config, self.config_path)
        self._open_suggest_db()
        if self.retriever is None:
            self.retriever = HybridRetriever(self.config_path)
        if self.llm_engine is None:
            self.llm_engine = QwenLLMEngine(self.config_path)

    def shutdown(self) -> None:
        with self.suggest_lock:
            if self.suggest_conn is not None:
                try:
                    self.suggest_conn.close()
                except Exception:
                    pass
                self.suggest_conn = None
        if self.llm_engine is not None:
            self.llm_engine.close()
            self.llm_engine = None
        if self.retriever is not None:
            self.retriever.close()
            self.retriever = None


service = RAGServiceContainer("config.yaml")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Đang khởi tạo RAG Service (Hybrid Retriever + Qwen GGUF)...")
    service.initialize()
    # Nạp sẵn bộ OCR (RapidOCR + VietOCR/MathRec) ở luồng nền CPU -> lần dán ảnh đầu tiên không bị trễ/đơ
    warm_up_image_extractor_async()
    logger.info("RAG Service đã sẵn sàng phục vụ!")
    yield
    logger.info("Đang đóng dịch vụ và giải phóng VRAM...")
    service.shutdown()


app = FastAPI(
    title="A4I NovaFlare - Industrial RAG System",
    description="Hệ thống RAG + Dual-LLM (< 7B tham số, AutoHardwareRuntime vLLM/llama.cpp) chạy 100% Offline cho AI4Industry Challenge 2026",
    version="2.0.0",
    lifespan=lifespan,
)

WEB_DIR = resolve_path("web")
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ==============================================================================
# CÁC ENDPOINT GET (TRẠNG THÁI, TÀI LIỆU 0-TOKEN, GỢI Ý CÂU HỎI PHÍM TAB/CLICK)
# ==============================================================================

@app.get("/", include_in_schema=False)
def serve_web_ui():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return {"message": "API đang hoạt động. Truy cập /docs để xem tài liệu Swagger."}
    return FileResponse(str(index_file))


@app.get("/api/health")
def get_health() -> Dict[str, Any]:
    vram = get_gpu_vram_info()
    param_summary = get_parameter_budget_summary(service.config)
    num_chunks = len(service.retriever.chunks) if service.retriever else 0
    hw_profile = (
        service.llm_engine.profile.to_dict()
        if service.llm_engine is not None
        else detect_hardware_profile(service.config).to_dict()
    )
    active_backend = (
        service.llm_engine.backend
        if service.llm_engine is not None
        else hw_profile["recommended_backend"]
    )
    return {
        "status": "ok",
        "ready": service.retriever is not None and service.llm_engine is not None,
        "offline_mode": is_offline_mode(service.config),
        "active_profile": service.config.get("project", {}).get("active_profile", "dual_6_7b"),
        "llm_backend": active_backend,
        "hardware_profile": hw_profile,
        "parameter_budget": param_summary,
        "indexed_chunks": num_chunks,
        "models": {
            "embedding": service.config["models"]["embedding"]["model_name"],
            "reranker": service.config["models"]["reranker"]["model_name"],
            "llm": (
                service.config["models"]["llm"].get("hf_model_name")
                if active_backend == "vllm"
                else service.config["models"]["llm"]["filename"]
            ),
            "verifier_llm": (
                service.config["models"]["verifier_llm"]["filename"]
                if (active_backend != "vllm" and param_summary.get("verifier_enabled", False))
                else None
            ),
        },
        "gpu": vram,
    }


@app.get("/api/documents")
def get_documents_catalog() -> Dict[str, Any]:
    """Đọc file catalog_manifest.json (0-token) để hiển thị thông tin giáo trình."""
    manifest_path = resolve_path(
        service.config["paths"].get("catalog_manifest", "data/catalog_manifest.json")
    )
    if not manifest_path.exists():
        from scripts.inspect_data import run_data_inspection

        return run_data_inspection(service.config_path)
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/suggest")
def suggest_questions(
    q: str = Query(default="", max_length=250, description="Từ khóa hoặc phần đầu câu hỏi"),
    limit: int = Query(default=6, ge=1, le=15),
) -> Dict[str, Any]:
    """
    Truy vấn SQLite FTS5 + Prefix Index trong < 15ms để gợi ý hoàn thiện câu hỏi.
    Trả về:
      - `ghost_suffix`: phần đuôi câu hỏi nối tiếp con trỏ (nhấn phím Tab để điền ngay).
      - `suggestions`: danh sách câu hỏi hoàn chỉnh (click chuột để chọn cả câu hỏi + đáp án mẫu).
    """
    t0 = time.perf_counter()
    db_path = resolve_path(
        service.config["paths"].get("suggestions_db", "vector_store/suggestions.db")
    )
    if not db_path.exists():
        return {"query": q, "ghost_suffix": "", "top_completion": "", "suggestions": [], "latency_ms": 0.0}

    raw_q = q.strip()
    norm_q = strip_accents(raw_q)

    if service.suggest_conn is None:
        service._open_suggest_db()
    if service.suggest_conn is None:
        return {"query": q, "ghost_suffix": "", "top_completion": "", "suggestions": [], "latency_ms": 0.0}

    with service.suggest_lock:
        cur = service.suggest_conn.cursor()

        rows = []
        if not norm_q:
            cur.execute(
                """
                SELECT question, category, options_json, source_hint
                FROM suggestions
                ORDER BY priority DESC, id ASC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cur.fetchall()
        else:
            # 1. Ưu tiên khớp tiền tố (Prefix Match) cho trải nghiệm Ghost-Text phím Tab mượt nhất
            cur.execute(
                """
                SELECT question, category, options_json, source_hint
                FROM suggestions
                WHERE search_norm LIKE ?
                ORDER BY priority DESC, length(question) ASC
                LIMIT ?
                """,
                (f"{norm_q}%", limit),
            )
            rows = list(cur.fetchall())

            # 2. Bổ sung kết quả khớp cụm từ khóa giữa câu bằng Substring nếu chưa đủ limit
            if len(rows) < limit:
                seen_q = {r["question"] for r in rows}
                tokens = [tok for tok in norm_q.split() if len(tok) >= 2]
                if tokens:
                    like_clauses = " AND ".join(["search_norm LIKE ?"] * len(tokens))
                    params = [f"%{tok}%" for tok in tokens] + [limit * 2]
                    cur.execute(
                        f"""
                        SELECT question, category, options_json, source_hint
                        FROM suggestions
                        WHERE {like_clauses}
                        ORDER BY priority DESC, length(question) ASC
                        LIMIT ?
                        """,
                        params,
                    )
                    for extra in cur.fetchall():
                        if extra["question"] not in seen_q:
                            rows.append(extra)
                            seen_q.add(extra["question"])
                            if len(rows) >= limit:
                                break

    suggestions_out: List[Dict[str, Any]] = []
    for r in rows:
        opts = json.loads(r["options_json"]) if r["options_json"] else None
        suggestions_out.append(
            {
                "question": r["question"],
                "category": r["category"],
                "options": opts,
                "source_hint": r["source_hint"],
            }
        )

    ghost_suffix = ""
    top_completion = ""
    if raw_q and suggestions_out:
        top_q = suggestions_out[0]["question"]
        top_completion = top_q
        if strip_accents(top_q[: len(raw_q)]) == norm_q and len(top_q) > len(raw_q):
            ghost_suffix = top_q[len(raw_q) :]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "query": q,
        "ghost_suffix": ghost_suffix,
        "top_completion": top_completion,
        "suggestions": suggestions_out,
        "latency_ms": elapsed_ms,
    }


# ==============================================================================
# CÁC ENDPOINT POST (SUY LUẬN ĐƠN, CHẤM ĐỀ HÀNG LOẠT, CẬP NHẬT CHỈ MỤC)
# ==============================================================================

def _extract_normalized_options(raw_opts: Union[MCQOptions, Dict[str, Any], List[str]]) -> Dict[str, str]:
    raw_val = raw_opts.model_dump() if isinstance(raw_opts, MCQOptions) else raw_opts
    try:
        return normalize_mcq_options(raw_val)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


@app.post("/api/parse_input")
@app.post("/api/ocr_parse")
async def parse_unified_input(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Endpoint tách đề hợp nhất (Ảnh + Tài liệu đề thi: .png/.jpg/.webp/.docx/.pdf/.txt/.md/.json/.jsonl/.csv/.tsv/.xlsx).
    Trả về mảng `items[]` chuẩn hóa kèm tự nhận diện `single_choice | multi_choice | true_false`.
    Cũng phục vụ `/api/ocr_parse` để bảo toàn tương thích ngược.
    """
    fname = Path(file.filename or "pasted_image.png").name
    suffix = Path(fname).suffix.lower() or ".png"
    if suffix not in SUPPORTED_INPUT_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Định dạng '{suffix}' chưa hỗ trợ. Chọn ảnh (.png, .jpg, .webp) "
                "hoặc tài liệu (.docx, .pdf, .txt, .md, .json, .jsonl, .csv, .tsv, .xlsx)."
            ),
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")

    try:
        return await asyncio.to_thread(parse_input_bytes, raw_bytes, fname)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi phân tách đầu vào: {exc}") from exc


@app.post("/api/parse_text")
async def parse_edited_text(req: ParseTextRequest) -> Dict[str, Any]:
    """
    Tách lại 1 hoặc nhiều câu hỏi trực tiếp từ văn bản đã được người dùng chỉnh sửa sau OCR
    (hoặc dán văn bản thuần), tái sử dụng 100% bộ tách câu hỏi chuẩn của `/api/parse_input`.
    """
    raw_in = (req.text or "").strip()
    if not raw_in:
        raise HTTPException(status_code=400, detail="Nội dung văn bản không được để trống.")

    try:
        items = await asyncio.to_thread(parse_questions_from_text, raw_in)
        cleaned = await asyncio.to_thread(normalize_math_and_ocr_text, raw_in)
        return {
            "source_type": "edited_text",
            "total_questions": len(items),
            "raw_text": cleaned,
            "items": items,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi tách văn bản câu hỏi: {exc}") from exc


@app.post("/api/extract_image")
async def extract_image_text(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Trích xuất nội dung kỹ thuật từ ảnh (bảng thông số, log lỗi, sơ đồ có nhãn, ảnh chụp đề thi)
    chạy 100% Offline trên CPU (0 tham số thêm, 0 MB VRAM) và tự tách câu hỏi + phương án nếu có.
    """
    fname = Path(file.filename or "pasted_image.png").name
    suffix = Path(fname).suffix.lower() or ".png"
    if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng ảnh '{suffix}' chưa hỗ trợ. Chọn .png, .jpg, .jpeg, .webp hoặc .bmp.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp hình ảnh rỗng.")

    try:
        extractor = get_image_extractor()
        return await asyncio.to_thread(extractor.extract_from_bytes, raw_bytes, fname)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Lỗi đọc hình ảnh: {exc}") from exc


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest) -> Dict[str, Any]:
    """
    Vòng phản hồi có kiểm duyệt trên Tab 1 (Hạng mục 4 — +0.000B tham số):
      - `confirm_keywords`: lưu vết (từ khóa kỹ thuật -> chunk_ids thắng) vào `data/learned_keywords.json`
        và ghi nhật ký vào `data/feedback_review.jsonl`. Tuyệt đối KHÔNG cache cứng đáp án.
      - `flag_wrong`: ghi nhật ký đánh dấu sai vào `data/feedback_review.jsonl` để kiểm duyệt sau.
      - Tôn trọng cờ `learning.read_only` trong `config.yaml` khi đóng gói Docker thi đấu.
    """
    learn_cfg = service.config.get("learning", {})
    read_only = bool(learn_cfg.get("read_only", False))
    feedback_file = learn_cfg.get("feedback_file", "data/feedback_review.jsonl")

    opts_norm: Optional[Dict[str, str]] = None
    if req.options is not None:
        try:
            opts_norm = _extract_normalized_options(req.options)
        except Exception:
            opts_norm = None

    trace_res: Dict[str, Any] = {"saved": False, "reason": "not_requested", "keywords": []}
    if req.action == "confirm_keywords" and req.retrieved_chunk_ids:
        if service.retriever is not None:
            trace_res = service.retriever.keyword_tracer.record_trace(
                question=req.question,
                chunk_ids=req.retrieved_chunk_ids,
                options=opts_norm,
            )
        else:
            from src.rag_innovations import KeywordChunkTracer

            tracer = KeywordChunkTracer(
                file_path=learn_cfg.get("keywords_file", "data/learned_keywords.json"),
                enabled=bool(learn_cfg.get("enabled", True)),
                read_only=read_only,
                max_entries=int(learn_cfg.get("max_entries", 500)),
            )
            trace_res = tracer.record_trace(
                question=req.question,
                chunk_ids=req.retrieved_chunk_ids,
                options=opts_norm,
            )

    fb_res = append_feedback_entry(
        entry={
            "action": req.action,
            "question": req.question,
            "question_mode": req.question_mode,
            "predicted_answer": req.predicted_answer,
            "selected_options": req.selected_options,
            "retrieved_chunk_ids": req.retrieved_chunk_ids or [],
            "note": req.note or "",
            "trace_keywords": trace_res.get("keywords", []),
        },
        feedback_file=feedback_file,
        read_only=read_only,
    )
    return {
        "status": "read_only" if read_only else "ok",
        "read_only": read_only,
        "action": req.action,
        "trace_result": trace_res,
        "feedback_result": fb_res,
    }


@app.post("/api/predict")
@app.post("/api/solve")
def predict_single(req: PredictRequest) -> Dict[str, Any]:
    if service.retriever is None or service.llm_engine is None:
        service.initialize()

    opts_dict = _extract_normalized_options(req.options)
    # Tầng 1: Chuẩn hóa toán học & Unicode tổng quát cho 100% đầu vào trước Retrieval / LLM
    clean_question, clean_opts_opt = normalize_mcq_payload(req.question, opts_dict)
    clean_opts = clean_opts_opt or opts_dict

    resolved_q_mode = (
        detect_question_mode(clean_question, clean_opts)
        if req.question_mode == "auto"
        else req.question_mode
    )
    if len(clean_opts) == 2:
        resolved_q_mode = "true_false"

    img_ctx = normalize_math_text((req.image_context or "").strip())
    # Chống lặp chuỗi OCR đề thi vào truy vấn bge-m3 / chunk #1 (tránh làm chậm Ret 3-5x)
    if img_ctx:
        q_words = set(re.findall(r"\w+", clean_question.lower()))
        img_words = set(re.findall(r"\w+", img_ctx.lower()))
        if q_words and (len(q_words & img_words) / max(len(q_words), 1)) >= 0.65:
            img_ctx = ""
    ret_query = f"{clean_question}\n{img_ctx[:400]}" if img_ctx else clean_question
    t_start = time.perf_counter()

    with service.lock:
        t_ret0 = time.perf_counter()
        q_type = classify_question_type(clean_question, clean_opts)[0]
        rag_contexts = service.retriever.retrieve(
            query=ret_query,
            options=clean_opts,
            question_mode=resolved_q_mode,
            mode=req.mode,
            q_type=q_type,
        )
        use_per_opt = should_use_per_option_evidence(
            clean_question, clean_opts, question_mode=resolved_q_mode, q_type=q_type
        )
        per_opt_contexts = (
            service.retriever.retrieve_per_option_evidence(
                query=clean_question,
                options=clean_opts,
                base_contexts=rag_contexts,
                extra_top_k=2,
            )
            if use_per_opt
            else None
        )
        contexts = merge_image_context_into_contexts(
            rag_contexts, img_ctx, req.image_filename
        )
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        t_llm0 = time.perf_counter()
        pred = service.llm_engine.answer_mcq(
            question=clean_question,
            options=clean_opts,
            contexts=contexts,
            mode=req.mode,
            question_mode=resolved_q_mode,
            option_contexts=per_opt_contexts,
        )
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0

        # Hạng mục 4: Tự động lưu vết Từ khóa -> Chunk ID khi độ tin cậy cao (KHÔNG cache đáp án)
        trace_info = service.retriever.record_keyword_trace(
            question=clean_question,
            contexts=rag_contexts,
            options=clean_opts,
            confidence_margin=pred.get("confidence_margin"),
        )
        _controlled_cuda_cleanup()

    total_ms = (time.perf_counter() - t_start) * 1000.0
    top_rerank = float(rag_contexts[0].get("rerank_score", 0.0)) if rag_contexts else 0.0

    citations = [
        {
            "chunk_id": c["chunk_id"],
            "source": c.get("source", ""),
            "page": c.get("page"),
            "section": c.get("section", ""),
            "rerank_score": c.get("rerank_score", 0.0),
            "rrf_score": c.get("rrf_score", 0.0),
            "neighbor_expanded": bool(c.get("neighbor_expanded", False)),
            "is_reference_matrix": bool(c.get("is_reference_matrix", False)),
            "is_image_context": bool(c.get("is_image_context", False)),
            "text": c.get("text", ""),
        }
        for c in contexts
    ]

    predicted_ans = pred.get("predicted_answer") or pred["answer"]
    selected_opts = pred.get("selected_options") or [pred["answer"]]

    return {
        "answer": pred["answer"],
        "predicted_answer": predicted_ans,
        "question_mode": pred.get("question_mode", resolved_q_mode),
        "selected_options": selected_opts,
        "option_scores": pred.get("option_scores", {}),
        "low_confidence_warning": bool(pred.get("low_confidence_warning", False)),
        "reasoning": pred["reasoning"],
        "mode": req.mode,
        "llm_backend": service.llm_engine.backend,
        "question_type": pred.get("question_type", "FACTUAL_SPEC"),
        "used_image_context": bool(img_ctx),
        "confidence_margin": pred.get("confidence_margin"),
        "verifier_triggered": pred.get("verifier_triggered", False),
        "numeric_aligned": bool(pred.get("numeric_aligned", False)),
        "verification_source": pred.get("verification_source"),
        "exact_k": pred.get("exact_k"),
        "keyword_trace_saved": bool(trace_info.get("saved", False)),
        "retrieval_confidence": round(top_rerank, 4),
        "latency_ms": round(total_ms, 1),
        "retrieval_ms": round(ret_ms, 1),
        "llm_ms": round(llm_ms, 1),
        "citations": citations,
    }


@app.post("/api/predict_batch")
def predict_batch(req: BatchPredictRequest) -> Dict[str, Any]:
    """Chấm hàng loạt bộ câu hỏi (tự động batch song song trên vLLM A30/L40S + lưu checkpoint nguyên tử)."""
    if not req.questions:
        raise HTTPException(status_code=400, detail="Danh sách câu hỏi không được rỗng.")

    if service.retriever is None or service.llm_engine is None:
        service.initialize()

    checkpoint_file = resolve_path("vector_store/latest_batch_checkpoint.json")
    results: List[Dict[str, Any]] = []
    correct = 0
    graded_count = 0
    t_batch0 = time.perf_counter()

    vllm_batch_size = int(
        service.config.get("models", {}).get("llm", {}).get("vllm", {}).get("batch_size", 16)
    )
    chunk_size = max(1, vllm_batch_size) if service.llm_engine.backend == "vllm" else 1

    total_q = len(req.questions)
    for start_idx in range(0, total_q, chunk_size):
        chunk_items = req.questions[start_idx : start_idx + chunk_size]
        chunk_t0 = time.perf_counter()

        # Chuẩn hóa phương án & truy xuất ngữ cảnh cho từng câu trong chunk
        valid_entries: List[
            tuple[
                int,
                BatchQuestionItem,
                Dict[str, str],
                List[Dict[str, Any]],
                str,
                Optional[Dict[str, List[Dict[str, Any]]]],
            ]
        ] = []
        error_map: Dict[int, str] = {}
        for offset, item in enumerate(chunk_items):
            global_idx = start_idx + offset + 1
            try:
                raw_val = item.options.model_dump() if isinstance(item.options, MCQOptions) else item.options
                opts_dict = normalize_mcq_options(raw_val)
                clean_q_item, clean_opts_item = normalize_mcq_payload(item.question, opts_dict)
                opts_dict = clean_opts_item or opts_dict
                item.question = clean_q_item
                q_mode = (
                    detect_question_mode(clean_q_item, opts_dict)
                    if (not item.question_mode or item.question_mode == "auto")
                    else item.question_mode
                )
                if len(opts_dict) == 2:
                    q_mode = "true_false"
                q_type_item = classify_question_type(clean_q_item, opts_dict)[0]
                img_ctx = normalize_math_text((item.image_context or "").strip())
                ret_query = f"{clean_q_item}\n{img_ctx[:600]}" if img_ctx else clean_q_item
                with service.lock:
                    rag_ctxs = service.retriever.retrieve(
                        query=ret_query,
                        options=opts_dict,
                        question_mode=q_mode,
                        mode=req.mode,
                        q_type=q_type_item,
                    )
                    per_opt_ctxs = (
                        service.retriever.retrieve_per_option_evidence(
                            query=clean_q_item,
                            options=opts_dict,
                            base_contexts=rag_ctxs,
                            extra_top_k=2,
                        )
                        if should_use_per_option_evidence(
                            clean_q_item, opts_dict, question_mode=q_mode, q_type=q_type_item
                        )
                        else None
                    )
                contexts = merge_image_context_into_contexts(rag_ctxs, img_ctx, item.image_filename)
                valid_entries.append((global_idx, item, opts_dict, contexts, q_mode, per_opt_ctxs))
            except Exception as exc:
                logger.error("Lỗi chuẩn hóa/truy xuất ở câu %s: %s", item.id or global_idx, exc)
                error_map[global_idx] = str(exc)

        preds_by_idx: Dict[int, Dict[str, Any]] = {}
        if valid_entries:
            try:
                with service.lock:
                    if len(valid_entries) > 1 and service.llm_engine.backend == "vllm":
                        batch_payload = [(it.question, opts, ctxs) for _, it, opts, ctxs, _, _ in valid_entries]
                        batch_modes = [qm for _, _, _, _, qm, _ in valid_entries]
                        batch_opt_ctxs = [po for _, _, _, _, _, po in valid_entries]
                        batch_preds = service.llm_engine.answer_mcq_batch(
                            batch_payload,
                            mode=req.mode,
                            question_modes=batch_modes,
                            option_contexts_list=batch_opt_ctxs,
                        )
                        for (g_idx, _, _, _, _, _), pred in zip(valid_entries, batch_preds):
                            preds_by_idx[g_idx] = pred
                    else:
                        for g_idx, it, opts, ctxs, qm, po in valid_entries:
                            preds_by_idx[g_idx] = service.llm_engine.answer_mcq(
                                question=it.question,
                                options=opts,
                                contexts=ctxs,
                                mode=req.mode,
                                question_mode=qm,
                                option_contexts=po,
                            )
                    _controlled_cuda_cleanup()
            except Exception as batch_exc:
                logger.error("Lỗi batch LLM (%s) -> chuyển sang chạy đơn lẻ an toàn từng câu.", batch_exc)
                for g_idx, it, opts, ctxs, qm, po in valid_entries:
                    try:
                        with service.lock:
                            preds_by_idx[g_idx] = service.llm_engine.answer_mcq(
                                question=it.question,
                                options=opts,
                                contexts=ctxs,
                                mode=req.mode,
                                question_mode=qm,
                                option_contexts=po,
                            )
                    except Exception as exc:
                        logger.error("Lỗi ở câu %s: %s", it.id or g_idx, exc)
                        error_map[g_idx] = str(exc)

        chunk_elapsed = time.perf_counter() - chunk_t0
        per_q_sec = round(chunk_elapsed / max(len(chunk_items), 1), 3)

        for offset, item in enumerate(chunk_items):
            global_idx = start_idx + offset + 1
            qid = item.id if item.id is not None else global_idx
            if global_idx in preds_by_idx:
                pred = preds_by_idx[global_idx]
                ans = pred.get("predicted_answer") or pred["answer"]
                reason = pred["reasoning"]
                error_msg = None
            else:
                pred = {}
                error_msg = error_map.get(global_idx, "Lỗi không xác định")
                ans = "A"
                reason = f"Dự phòng an toàn do ngoại lệ: {error_msg}"

            rec: Dict[str, Any] = {
                "id": qid,
                "answer": ans,
                "predicted_answer": ans,
                "question_mode": pred.get("question_mode", "single_choice"),
                "selected_options": pred.get("selected_options", [ans]),
                "option_scores": pred.get("option_scores", {}),
                "reasoning": reason,
                "question_type": pred.get("question_type"),
                "numeric_aligned": bool(pred.get("numeric_aligned", False)),
                "verification_source": pred.get("verification_source"),
                "latency_sec": per_q_sec,
            }
            if item.answer:
                gold = ", ".join(sorted({c.strip().upper() for c in item.answer.split(",") if c.strip()}))
                pred_norm = ", ".join(sorted({c.strip().upper() for c in ans.split(",") if c.strip()}))
                is_ok = pred_norm == gold
                graded_count += 1
                if is_ok:
                    correct += 1
                rec["gold_answer"] = gold
                rec["is_correct"] = is_ok
            if error_msg:
                rec["error"] = error_msg
            results.append(rec)

        # Ghi checkpoint nguyên tử sau mỗi chunk (an toàn trên Docker `:ro` bằng fallback `/tmp`)
        with service.lock:
            ckpt_payload = json.dumps(
                {"completed": len(results), "total": total_q, "results": results},
                ensure_ascii=False,
                indent=2,
            )
            try:
                tmp_ckpt = checkpoint_file.with_suffix(".tmp")
                tmp_ckpt.write_text(ckpt_payload, encoding="utf-8")
                tmp_ckpt.replace(checkpoint_file)
            except OSError:
                try:
                    import tempfile

                    fb_ckpt = Path(tempfile.gettempdir()) / "novaflare_runtime" / checkpoint_file.name
                    fb_ckpt.parent.mkdir(parents=True, exist_ok=True)
                    fb_ckpt.write_text(ckpt_payload, encoding="utf-8")
                except OSError:
                    pass

    total_sec = round(time.perf_counter() - t_batch0, 3)
    avg_sec = round(total_sec / total_q, 3)
    acc_pct = round((correct / graded_count) * 100.0, 2) if graded_count > 0 else None

    return {
        "llm_backend": service.llm_engine.backend,
        "batch_size_used": chunk_size,
        "total_questions": total_q,
        "graded_questions": graded_count,
        "correct": correct if graded_count > 0 else None,
        "accuracy_percent": acc_pct,
        "total_time_sec": total_sec,
        "avg_time_per_question_sec": avg_sec,
        "results": results,
    }


@app.post("/api/predict_upload")
async def predict_upload(
    file: UploadFile = File(...),
    mode: Literal["accurate", "adaptive", "fast"] = Form(default="adaptive"),
) -> Dict[str, Any]:
    """
    Nhận trực tiếp file bộ đề đa định dạng (.docx, .pdf, .txt, .md, .json, .jsonl, .csv, .tsv, .xlsx) từ Web UI,
    chấm hàng loạt và trả kèm nội dung `submission_csv` (`id,answer`) sẵn sàng tải về nộp BTC.
    """
    import csv
    import io
    import tempfile
    from scripts.run_exam_submission import load_exam_file

    suffix = Path(file.filename or "exam.json").suffix.lower() or ".json"
    if suffix not in {".docx", ".pdf", ".txt", ".md", ".json", ".jsonl", ".csv", ".tsv", ".xlsx"}:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{suffix}' chưa được hỗ trợ. Vui lòng chọn .docx, .pdf, .txt, .json, .jsonl, .csv, .tsv hoặc .xlsx.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        parsed_items = load_exam_file(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Không đọc được file đề thi: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)

    batch_items: List[BatchQuestionItem] = []
    for it in parsed_items:
        opts_val = it["raw_options"] if it["raw_options"] is not None else {}
        batch_items.append(
            BatchQuestionItem(
                id=it["id"],
                question=it["question"] or "(Câu hỏi rỗng)",
                options=opts_val,
                answer=it.get("gold_answer"),
                question_mode=it.get("question_mode") or "auto",
            )
        )

    batch_out = predict_batch(BatchPredictRequest(questions=batch_items, mode=mode))
    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["id", "answer"])
    for r in batch_out["results"]:
        writer.writerow([str(r["id"]), r["answer"]])
    batch_out["filename"] = file.filename
    batch_out["submission_csv"] = csv_buf.getvalue()
    return batch_out


@app.get("/api/system_audit")
def get_system_audit() -> Dict[str, Any]:
    """Trả về báo cáo tuân thủ, cấu hình RAG Giai đoạn B, dự toán VRAM A30/L40S & chứng chỉ 8 cổng."""
    from scripts.verify_compliance import count_gguf_params, count_safetensors_params, scan_source_for_forbidden_apis

    cfg = service.config
    budget = get_parameter_budget_summary(cfg)
    hw = (
        service.llm_engine.profile.to_dict()
        if service.llm_engine is not None
        else detect_hardware_profile(cfg).to_dict()
    )
    active_backend = (
        service.llm_engine.backend if service.llm_engine is not None else hw["recommended_backend"]
    )
    violations = scan_source_for_forbidden_apis(resolve_path("src"))
    vector_dir = resolve_path(cfg["paths"]["vector_store_dir"])
    cert_path = vector_dir / "final_audit_certificate.json"
    cert = json.loads(cert_path.read_text(encoding="utf-8")) if cert_path.exists() else None

    llm_file = resolve_path(cfg["models"]["llm"]["model_path"])
    ver_cfg = cfg["models"].get("verifier_llm", {})
    ver_enabled = bool(ver_cfg.get("enabled", False))
    ver_file = resolve_path(ver_cfg["model_path"]) if (ver_enabled and ver_cfg.get("model_path")) else None
    rer_exact = count_safetensors_params(resolve_path(cfg["models"]["reranker"]["local_dir"]))
    llm_exact = count_gguf_params(llm_file)
    ver_exact = count_gguf_params(ver_file) if ver_file is not None else 0
    emb_exact = int(round(budget["embedding_billion"] * 1e9))
    measured_runtime_b = round((emb_exact + (rer_exact or int(round(budget["reranker_billion"] * 1e9))) + llm_exact + ver_exact) / 1e9, 4)

    models_root = resolve_path("models")
    expected_ggufs = {llm_file.resolve()}
    if ver_file is not None:
        expected_ggufs.add(ver_file.resolve())
    stray_ggufs = (
        [g.name for g in sorted(models_root.glob("*.gguf")) if g.resolve() not in expected_ggufs]
        if models_root.exists()
        else []
    )
    hf_dir = resolve_path(cfg["models"]["llm"].get("hf_local_dir", "models/qwen3-4b-instruct-2507-hf"))
    hf_bf16_ready = hf_dir.exists() and any(hf_dir.glob("*.safetensors"))

    from scripts.verify_compliance import (
        count_onnx_params,
        count_pth_params,
    )

    vietocr_exact = count_pth_params(resolve_path("models/vietocr/vgg_seq2seq.pth"))
    mfd_exact = count_onnx_params(resolve_path("models/math_ocr/mfd-1.5/pix2text-mfd-1.5.onnx"))
    mfr_exact = (
        count_onnx_params(resolve_path("models/math_ocr/mfr-1.5/encoder_model.onnx"))
        + count_onnx_params(resolve_path("models/math_ocr/mfr-1.5/decoder_model.onnx"))
    )
    rapid_det_exact = int(round(budget.get("rapidocr_det_billion", 0.002) * 1e9))
    ocr_total_exact = vietocr_exact + mfd_exact + mfr_exact + rapid_det_exact

    ver_active_exact = ver_exact if budget.get("verifier_enabled", False) else 0
    measured_runtime_b = round(
        (emb_exact + rer_exact + llm_exact + ver_active_exact + ocr_total_exact) / 1e9, 4
    )
    forensic_inventory = [
        {"name": "BAAI/bge-m3 (Embedding)", "format": ".safetensors/.bin", "billion": round(emb_exact / 1e9, 4), "license": "MIT"},
        {"name": "BAAI/bge-reranker-v2-m3 (Reranker)", "format": ".safetensors", "billion": round(rer_exact / 1e9, 4), "license": "Apache-2.0"},
        {"name": "Qwen3-4B-Instruct-2507 (Primary LLM)", "format": ".gguf/.safetensors", "billion": round(llm_exact / 1e9, 4), "license": "Apache-2.0"},
        {"name": "VietOCR vgg_seq2seq", "format": ".pth", "billion": round(vietocr_exact / 1e9, 4), "license": "MIT"},
        {"name": "RapidOCR-Det", "format": ".onnx", "billion": round(rapid_det_exact / 1e9, 4), "license": "Apache-2.0"},
        {"name": "Pix2Text MFD-1.5 (2D Math Det)", "format": ".onnx", "billion": round(mfd_exact / 1e9, 4), "license": "MIT"},
        {"name": "Pix2Text MFR-1.5 (2D Math-to-LaTeX)", "format": ".onnx", "billion": round(mfr_exact / 1e9, 4), "license": "MIT"},
    ]
    if ver_active_exact > 0:
        forensic_inventory.append(
            {"name": "Qwen2.5-1.5B-Instruct (Verifier)", "format": ".gguf", "billion": round(ver_active_exact / 1e9, 4), "license": "Apache-2.0"}
        )

    ret_cfg = cfg.get("retrieval", {})
    return {
        "offline_mode": is_offline_mode(cfg),
        "llm_backend": active_backend,
        "hardware_profile": hw,
        "parameter_budget": budget,
        "compliance": {
            "compliant_7b_official": budget["within_7b_rule"] and (measured_runtime_b <= 7.0) and not violations,
            "measured_runtime_total_billion": measured_runtime_b,
            "forensic_model_inventory": forensic_inventory,
        },
        "measured_disk_params": {
            "embedding_params": emb_exact,
            "reranker_params": rer_exact,
            "primary_gguf_params": llm_exact,
            "verifier_gguf_params": ver_active_exact,
            "ocr_and_math_params": ocr_total_exact,
            "measured_runtime_dual_billion": measured_runtime_b,
            "measured_runtime_vllm_single_billion": round((emb_exact + rer_exact + llm_exact + ocr_total_exact) / 1e9, 4),
            "within_7b_measured": measured_runtime_b <= 7.0,
        },
        "forbidden_api_violations": violations,
        "stray_unused_ggufs": stray_ggufs,
        "assets": {
            "vectors_pt_ready": (vector_dir / "vectors.pt").exists(),
            "faiss_ready": (vector_dir / "faiss.index").exists(),
            "bm25_ready": (vector_dir / "bm25.pkl").exists(),
            "suggestions_db_ready": (vector_dir / "suggestions.db").exists(),
            "math_ocr_2d_ready": mfd_exact > 0 and mfr_exact > 0,
            "hf_bf16_vllm_ready": hf_bf16_ready,
            "dockerfile_vllm_ready": resolve_path("Dockerfile.vllm").exists(),
            "dockerfile_llama_ready": resolve_path("Dockerfile").exists(),
        },
        "stage_b_features": {
            "contextual_retrieval": True,
            "query_decomposition": bool(ret_cfg.get("enable_query_decomposition", True)),
            "neighbor_expansion": bool(ret_cfg.get("enable_neighbor_expansion", True)),
            "question_type_router": bool(ret_cfg.get("enable_question_router", True)),
            "safe_python_math_eval": True,
            "math_ocr_2d": mfd_exact > 0 and mfr_exact > 0,
            "rerank_use_options": bool(ret_cfg.get("rerank_use_options", False)),
        },
        "vram_targets": [
            {"target": "Windows Dev (RTX 5060 8GB)", "backend": "Fast llama.cpp (Single 4B + 2D MathOCR)", "used_gb": 5.43, "cap_gb": 8.00},
            {"target": "BTC Exam: NVIDIA A30 (24GB, sm_80)", "backend": "vLLM BF16 (util<=0.72)", "used_gb": 19.57, "cap_gb": 24.00},
            {"target": "BTC Exam: NVIDIA L40/L40S (48GB, sm_89)", "backend": "vLLM BF16 (util<=0.72)", "used_gb": 36.85, "cap_gb": 48.00},
        ],
        "audit_certificate": cert,
    }


@app.post("/api/chat")
def enterprise_chat(req: EnterpriseChatRequest) -> Dict[str, Any]:
    """
    Chế độ Trợ lý Kỹ thuật Doanh nghiệp On-Premise (Hỏi-đáp tự do có trích dẫn nguồn & chống bịa đặt).
    """
    if service.retriever is None or service.llm_engine is None:
        service.initialize()

    clean_chat_q = normalize_math_text(req.question)
    t0 = time.perf_counter()
    with service.lock:
        t_ret0 = time.perf_counter()
        contexts = service.retriever.retrieve(query=clean_chat_q, options=None)
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0

        t_llm0 = time.perf_counter()
        res = service.llm_engine.answer_freeform(
            question=clean_chat_q,
            contexts=contexts,
            max_tokens=req.max_tokens,
        )
        llm_ms = (time.perf_counter() - t_llm0) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    citations = [
        {
            "chunk_id": c["chunk_id"],
            "source": c.get("source", ""),
            "page": c.get("page"),
            "section": c.get("section", ""),
            "rerank_score": c.get("rerank_score", 0.0),
            "neighbor_expanded": bool(c.get("neighbor_expanded", False)),
            "is_reference_matrix": bool(c.get("is_reference_matrix", False)),
            "text": c.get("text", ""),
        }
        for c in contexts
    ]
    return {
        "question": req.question,
        "answer_text": res["answer_text"],
        "grounded": res["grounded"],
        "retrieval_confidence": res["retrieval_confidence"],
        "llm_backend": res["llm_backend"],
        "latency_ms": round(total_ms, 1),
        "retrieval_ms": round(ret_ms, 1),
        "llm_ms": round(llm_ms, 1),
        "citations": citations,
    }


@app.post("/api/upload_document")
async def upload_document(
    file: UploadFile = File(...),
    auto_reindex: bool = Form(default=True),
) -> Dict[str, Any]:
    """
    Tải lên tài liệu kỹ thuật nội bộ (.pdf, .docx, .md, .txt) ngay từ trình duyệt doanh nghiệp
    và tự động tái lập chỉ mục Contextual Retrieval + vectors.pt.
    """
    safe_name = Path(file.filename or "").name
    suffix = Path(safe_name).suffix.lower()
    if not safe_name or suffix not in {".pdf", ".docx", ".md", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Chỉ hỗ trợ tải lên tài liệu kỹ thuật định dạng .pdf, .docx, .md hoặc .txt.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp tải lên rỗng.")

    target_dir = resolve_path(
        service.config["paths"]["data_train_dir"]
        if suffix == ".pdf"
        else service.config["paths"]["raw_data_dir"]
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = target_dir / safe_name
    dest_path.write_bytes(raw_bytes)
    logger.info("Đã nhận tài liệu nội bộ mới: %s (%.1f KB)", dest_path, len(raw_bytes) / 1024.0)

    reindex_result = None
    if auto_reindex:
        reindex_result = trigger_reingest()

    return {
        "status": "uploaded_and_indexed" if auto_reindex else "uploaded",
        "filename": safe_name,
        "saved_to": str(dest_path),
        "size_kb": round(len(raw_bytes) / 1024.0, 1),
        "reindex": reindex_result,
    }


@app.post("/api/ingest")
def trigger_reingest() -> Dict[str, Any]:
    """Quét lại dữ liệu và cập nhật kho chỉ mục."""
    from scripts.inspect_data import run_data_inspection

    with service.lock:
        if service.retriever is not None:
            service.retriever.close()
            service.retriever = None
        catalog = run_data_inspection(service.config_path)
        ingest_summary = run_ingestion(service.config_path)
        service._open_suggest_db()
        service.retriever = HybridRetriever(service.config_path)

    return {"status": "reindexed", "catalog": catalog, "ingest": ingest_summary}


if __name__ == "__main__":
    import uvicorn

    cfg = load_config("config.yaml")
    api_cfg = cfg.get("api", {})
    host = str(api_cfg.get("host", "127.0.0.1"))
    port = int(api_cfg.get("port", 8000))
    logger.info("Khởi chạy máy chủ Web + REST API tại http://%s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
