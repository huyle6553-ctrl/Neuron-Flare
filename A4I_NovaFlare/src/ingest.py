"""
Module src/ingest.py
--------------------
Đọc tài liệu kỹ thuật đã qua tiền xử lý (`data/processed/`) và tài liệu bổ sung (`data/raw/`),
chia đoạn (chunking) bảo toàn cấu trúc tiêu đề phân cấp, số trang và bảng biểu Markdown.
Đồng thời khởi tạo 3 kho chỉ mục lưu tại `vector_store/`:
  1. `faiss.index`   : Vector Index (BAAI/bge-m3 chạy trên CPU -> 0 MB VRAM).
  2. `bm25.pkl`      : Keyword Index (BM25Okapi tối ưu cho thuật ngữ mạng/PLC/công nghiệp).
  3. `suggestions.db`: Cơ sở dữ liệu SQLite FTS5 + Prefix hỗ trợ gợi ý hoàn thiện câu hỏi (<15ms)
                       bằng phím Tab hoặc Click chuột trên giao diện Web.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import (
    is_offline_mode,
    load_config,
    resolve_path,
    setup_logger,
    strip_accents,
    tokenize_technical_text,
)
from src.rag_innovations import (
    build_contextual_search_text,
    extract_technical_entities,
    is_noise_section,
)
from src.runtime import detect_hardware_profile, resolve_device, resolve_torch_dtype

logger = setup_logger("Ingest")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PAGE_HEADING_RE = re.compile(r"^Trang\s+(\d+)\b", re.IGNORECASE)


# ==============================================================================
# 1. ĐỌC TÀI LIỆU ĐA ĐỊNH DẠNG (GIỮ NGUYÊN TIÊU ĐỀ & BẢNG BIỂU)
# ==============================================================================

def _read_text_or_markdown(file_path: Path) -> str:
    encodings = ("utf-8", "utf-8-sig", "cp1258", "latin-1")
    for enc in encodings:
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Không thể giải mã bảng mã ký tự của file: {file_path}")


def _read_pdf_preserve_structure(file_path: Path) -> str:
    from src.preprocessing import convert_pdf_to_structured_markdown

    md_text, _ = convert_pdf_to_structured_markdown(file_path)
    return md_text


def _docx_table_to_markdown(table: Any) -> str:
    rows_data: List[List[str]] = []
    for row in table.rows:
        cells = [re.sub(r"\s+", " ", cell.text.strip()).replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows_data.append(cells)

    if not rows_data:
        return ""

    col_count = max(len(r) for r in rows_data)
    normalized_rows = [r + [""] * (col_count - len(r)) for r in rows_data]

    header = "| " + " | ".join(normalized_rows[0]) + " |"
    separator = "| " + " | ".join([":---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized_rows[1:]]
    return "\n".join([header, separator, *body])


def _read_docx_preserve_structure(file_path: Path) -> str:
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(file_path))
    blocks: List[str] = []

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "").lower()
            if style_name.startswith("heading"):
                digits = "".join(ch for ch in style_name if ch.isdigit())
                level = min(max(int(digits), 1), 6) if digits else 2
                blocks.append(f"{'#' * level} {text}")
            else:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, document)
            md_tbl = _docx_table_to_markdown(tbl)
            if md_tbl:
                blocks.append(md_tbl)

    return "\n\n".join(blocks)


def load_document(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    if ext in {".md", ".txt"}:
        return _read_text_or_markdown(file_path)
    if ext == ".pdf":
        return _read_pdf_preserve_structure(file_path)
    if ext == ".docx":
        return _read_docx_preserve_structure(file_path)
    raise ValueError(f"Định dạng file chưa được hỗ trợ: {file_path}")


# ==============================================================================
# 2. CHIA ĐOẠN (CHUNKING) BẢO TOÀN BẢNG BIỂU, TIÊU ĐỀ & SỐ TRANG
# ==============================================================================

def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _parse_structured_blocks(raw_text: str) -> List[Tuple[str, str, Optional[int], str]]:
    """
    Phân tích tài liệu thành danh sách các khối cấu trúc:
      (loại_khối, đường_dẫn_tiêu_đề, số_trang, nội_dung)
    """
    lines = raw_text.splitlines()
    heading_stack: Dict[int, str] = {}
    current_page: Optional[int] = None
    blocks: List[Tuple[str, str, Optional[int], str]] = []

    i = 0
    n = len(lines)

    def current_heading_path() -> str:
        if not heading_stack:
            return "Tổng quan"
        ordered = [heading_stack[lvl] for lvl in sorted(heading_stack.keys())]
        return " > ".join(ordered)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            page_match = _PAGE_HEADING_RE.match(title)
            if page_match:
                current_page = int(page_match.group(1))
            else:
                for deeper in [k for k in heading_stack if k >= level]:
                    del heading_stack[deeper]
                heading_stack[level] = title
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(lines[i])
                if lines[i].strip().startswith("```"):
                    i += 1
                    break
                i += 1
            blocks.append(("code", current_heading_path(), current_page, "\n".join(code_lines).strip()))
            continue

        if _is_table_line(stripped):
            table_lines = []
            while i < n and _is_table_line(lines[i]):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append(("table", current_heading_path(), current_page, "\n".join(table_lines)))
            continue

        prose_lines = []
        while i < n:
            cur = lines[i]
            cur_stripped = cur.strip()
            if (
                not cur_stripped
                or _HEADING_RE.match(cur_stripped)
                or cur_stripped.startswith("```")
                or _is_table_line(cur_stripped)
            ):
                break
            prose_lines.append(cur_stripped)
            i += 1
        if prose_lines:
            blocks.append(("prose", current_heading_path(), current_page, " ".join(prose_lines)))

    return blocks


def _split_large_table(table_md: str, max_chars: int) -> List[str]:
    if len(table_md) <= int(max_chars * 1.35):
        return [table_md]

    rows = table_md.splitlines()
    if len(rows) <= 3:
        return [table_md]

    header_prefix = "\n".join(rows[:2])
    data_rows = rows[2:]

    sub_tables: List[str] = []
    current_rows: List[str] = []
    current_len = len(header_prefix)

    for row in data_rows:
        if current_rows and (current_len + len(row) + 1 > max_chars):
            sub_tables.append(header_prefix + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header_prefix) + len(row) + 1
        else:
            current_rows.append(row)
            current_len += len(row) + 1

    if current_rows:
        sub_tables.append(header_prefix + "\n" + "\n".join(current_rows))

    return sub_tables


def _split_prose_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    if len(text) <= chunk_size:
        return [text]

    sentences = re.split(r"(?<=[.!?।;])\s+", text)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        if len(sent) > chunk_size:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            step = max(chunk_size - chunk_overlap, 100)
            for start in range(0, len(sent), step):
                chunks.append(sent[start : start + chunk_size])
            continue

        if current and (current_len + len(sent) + 1 > chunk_size):
            chunks.append(" ".join(current))
            overlap_sents: List[str] = []
            overlap_len = 0
            for prev_sent in reversed(current):
                if overlap_len + len(prev_sent) + 1 <= chunk_overlap:
                    overlap_sents.insert(0, prev_sent)
                    overlap_len += len(prev_sent) + 1
                else:
                    break
            current = overlap_sents + [sent]
            current_len = sum(len(s) for s in current) + max(len(current) - 1, 0)
        else:
            current.append(sent)
            current_len += len(sent) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_document(
    raw_text: str,
    source_name: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Dict[str, Any]]:
    """Chia nhỏ tài liệu kèm nhãn nguồn, mục phân cấp và số trang chính xác."""
    structured_blocks = _parse_structured_blocks(raw_text)
    final_chunks: List[Dict[str, Any]] = []

    buffer_texts: List[str] = []
    buffer_section: Optional[str] = None
    buffer_page: Optional[int] = None
    buffer_len = 0

    def make_header(section: str, page: Optional[int]) -> str:
        page_str = f" | Trang {page}" if page is not None else ""
        return f"[Tài liệu: {source_name}{page_str} | Mục: {section}]"

    def flush_buffer() -> None:
        nonlocal buffer_texts, buffer_section, buffer_page, buffer_len
        if not buffer_texts or buffer_section is None:
            return
        merged_body = "\n\n".join(buffer_texts).strip()
        if merged_body:
            if is_noise_section(buffer_section):
                buffer_texts = []
                buffer_section = None
                buffer_page = None
                buffer_len = 0
                return
            header_tag = make_header(buffer_section, buffer_page)
            full_text = f"{header_tag}\n{merged_body}"
            entities = extract_technical_entities(f"{buffer_section}\n{merged_body}")
            final_chunks.append(
                {
                    "source": source_name,
                    "page": buffer_page,
                    "section": buffer_section,
                    "block_type": "prose",
                    "entities": entities,
                    "is_reference_matrix": "comparison_matrix" in source_name.lower(),
                    "text": full_text,
                    "search_text": build_contextual_search_text(
                        full_text, buffer_section, source_name, buffer_page, entities
                    ),
                }
            )
        buffer_texts = []
        buffer_section = None
        buffer_page = None
        buffer_len = 0

    for block_type, section_path, page_num, content in structured_blocks:
        if buffer_section is not None and section_path != buffer_section:
            flush_buffer()

        if is_noise_section(section_path):
            continue

        if block_type == "table":
            flush_buffer()
            for tbl_part in _split_large_table(content, chunk_size):
                header_tag = make_header(section_path, page_num)
                full_text = f"{header_tag}\n{tbl_part}"
                entities = extract_technical_entities(f"{section_path}\n{tbl_part}")
                final_chunks.append(
                    {
                        "source": source_name,
                        "page": page_num,
                        "section": section_path,
                        "block_type": "table",
                        "entities": entities,
                        "is_reference_matrix": "comparison_matrix" in source_name.lower(),
                        "text": full_text,
                        "search_text": build_contextual_search_text(
                            full_text, section_path, source_name, page_num, entities
                        ),
                    }
                )
        elif block_type == "code":
            flush_buffer()
            header_tag = make_header(section_path, page_num)
            max_code_chars = max(int(chunk_size * 1.5), 1000)
            if len(content) <= max_code_chars:
                code_parts = [content]
            else:
                step = max(max_code_chars - chunk_overlap, 200)
                code_parts = [
                    content[start : start + max_code_chars]
                    for start in range(0, len(content), step)
                ]
            for part in code_parts:
                full_text = f"{header_tag}\n{part}"
                entities = extract_technical_entities(f"{section_path}\n{part}")
                final_chunks.append(
                    {
                        "source": source_name,
                        "page": page_num,
                        "section": section_path,
                        "block_type": "code",
                        "entities": entities,
                        "is_reference_matrix": "comparison_matrix" in source_name.lower(),
                        "text": full_text,
                        "search_text": build_contextual_search_text(
                            full_text, section_path, source_name, page_num, entities
                        ),
                    }
                )
        else:
            sub_pieces = _split_prose_with_overlap(content, chunk_size, chunk_overlap)
            for piece in sub_pieces:
                if buffer_section is None:
                    buffer_section = section_path
                    buffer_page = page_num
                if buffer_texts and (buffer_len + len(piece) + 2 > chunk_size):
                    flush_buffer()
                    buffer_section = section_path
                    buffer_page = page_num
                buffer_texts.append(piece)
                buffer_len += len(piece) + 2

    flush_buffer()

    for idx, item in enumerate(final_chunks):
        item["doc_chunk_index"] = idx

    return final_chunks


# ==============================================================================
# 3. CƠ SỞ DỮ LIỆU GỢI Ý CÂU HỎI TỨC THỜI (SQLITE FTS5 - PHÍM TAB / CLICK)
# ==============================================================================

def build_suggestions_database(
    chunks: List[Dict[str, Any]],
    questions_dir: Path,
    db_path: Path,
) -> int:
    """
    Tạo cơ sở dữ liệu SQLite FTS5 chứa:
      - Các câu hỏi mẫu (không lưu đáp án để đảm bảo minh bạch khi demo).
      - Các câu hỏi gợi ý hoàn chỉnh được tổng hợp tự động từ tiêu đề mục & chủ đề kỹ thuật
        trong tài liệu đã lập chỉ mục, giúp người dùng chỉ cần gõ vài chữ rồi nhấn Tab / Click.
    """
    if db_path.exists():
        db_path.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE suggestions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT UNIQUE NOT NULL,
            search_norm TEXT NOT NULL,
            category TEXT NOT NULL,
            options_json TEXT,
            source_hint TEXT,
            priority INTEGER DEFAULT 1
        )
        """
    )
    cur.execute("CREATE INDEX idx_suggestions_norm ON suggestions(search_norm)")
    cur.execute(
        "CREATE VIRTUAL TABLE suggestions_fts USING fts5(question, search_norm, category)"
    )

    seen_norm: Set[str] = set()
    rows_to_insert: List[Tuple[str, str, str, Optional[str], str, int]] = []

    def add_entry(
        q_text: str,
        category: str,
        options: Optional[Dict[str, str]],
        source_hint: str,
        priority: int,
    ) -> None:
        cleaned_q = re.sub(r"\s+", " ", q_text).strip()
        if len(cleaned_q) < 12:
            return
        norm = strip_accents(cleaned_q)
        if norm in seen_norm:
            return
        seen_norm.add(norm)
        opts_str = json.dumps(options, ensure_ascii=False) if options else None
        rows_to_insert.append((cleaned_q, norm, category, opts_str, source_hint, priority))

    # 1. Nạp câu hỏi mẫu từ thư mục data/questions/ (hỗ trợ điền nhanh cả 4 phương án A/B/C/D khi click)
    if questions_dir.exists():
        for qfile in sorted(questions_dir.glob("*.json")):
            try:
                qdata = json.loads(qfile.read_text(encoding="utf-8"))
                if isinstance(qdata, list):
                    for item in qdata:
                        if isinstance(item, dict) and "question" in item:
                            add_entry(
                                q_text=item["question"],
                                category="Câu hỏi mẫu",
                                options=item.get("options"),
                                source_hint=qfile.name,
                                priority=10,
                            )
            except Exception:
                pass

    # 2. Sinh câu hỏi kỹ thuật hoàn chỉnh từ hệ thống tiêu đề chương/mục trong tài liệu
    seen_topics: Set[str] = set()
    for ch in chunks:
        sec = str(ch.get("section", "")).strip()
        parts = [p.strip() for p in sec.split(">") if p.strip()]
        if not parts:
            continue
        leaf = re.sub(r"^[\d.]+\s*", "", parts[-1]).strip()
        leaf_norm = strip_accents(leaf)
        if (
            len(leaf) < 6
            or len(leaf) > 95
            or leaf_norm in {"tong quan", "tai lieu"}
            or leaf_norm.startswith("tai lieu:")
            or leaf_norm in seen_topics
        ):
            continue
        seen_topics.add(leaf_norm)
        src_hint = f"{ch['source']}" + (f" (Trang {ch['page']})" if ch.get("page") else "")

        add_entry(
            q_text=f"Trong hệ thống công nghiệp, quy trình cấu hình và kiểm tra {leaf} được thực hiện như thế nào?",
            category="Tra cứu kỹ thuật",
            options=None,
            source_hint=src_hint,
            priority=5,
        )
        add_entry(
            q_text=f"Nguyên nhân phổ biến và biện pháp xử lý sự cố liên quan đến {leaf} là gì?",
            category="Chẩn đoán lỗi",
            options=None,
            source_hint=src_hint,
            priority=4,
        )
        if len(seen_topics) >= 250:
            break

    cur.executemany(
        """
        INSERT INTO suggestions (question, search_norm, category, options_json, source_hint, priority)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    cur.execute(
        """
        INSERT INTO suggestions_fts (rowid, question, search_norm, category)
        SELECT id, question, search_norm, category FROM suggestions
        """
    )
    conn.commit()
    conn.close()
    return len(rows_to_insert)


# ==============================================================================
# 4. NẠP MÔ HÌNH EMBEDDING & CHẠY QUY TRÌNH INGEST TOÀN TRÌNH
# ==============================================================================

def load_embedding_model(config: Dict[str, Any], for_ingest: bool = False) -> SentenceTransformer:
    import torch

    emb_cfg = config["models"]["embedding"]
    profile = detect_hardware_profile(config)
    if for_ingest and profile.cuda_available and profile.free_vram_gb >= 3.0:
        # Lúc lập chỉ mục độc lập còn >= 3GB VRAM trống -> tận dụng GPU BF16 mã hóa nhanh gấp ~15x!
        device = "cuda"
    else:
        device = resolve_device(emb_cfg.get("device", "auto"), profile, role="embedding")
    dtype = resolve_torch_dtype(device, profile, prefer_half=True)
    local_dir = resolve_path(emb_cfg.get("local_dir", "models/bge-m3"))
    cache_dir = resolve_path(config["paths"].get("models_cache_dir", "models/hf_cache"))
    offline = is_offline_mode(config)

    if local_dir.exists() and any(local_dir.iterdir()):
        model_source = str(local_dir)
        local_only = True
        logger.info(
            "Đang tải mô hình Embedding từ thư mục cục bộ: %s (device=%s, dtype=%s)",
            model_source,
            device,
            dtype,
        )
    else:
        model_source = emb_cfg["model_name"]
        local_only = offline
        logger.info("Đang tải mô hình Embedding '%s' (device=%s, dtype=%s)...", model_source, device, dtype)

    try:
        # Nạp trọng số về CPU trước (< 1s với pytorch_model.bin), rồi mới chuyển sang GPU + BF16
        # để tránh lỗi treo/chậm unpickle của transformers khi nạp trực tiếp .bin kèm torch_dtype lên CUDA.
        model = SentenceTransformer(
            model_source,
            device="cpu",
            cache_folder=str(cache_dir),
            local_files_only=local_only,
        )
        if str(device).startswith("cuda"):
            model = model.to(device=device, dtype=dtype)
        max_len = emb_cfg.get("max_length")
        if max_len:
            model.max_seq_length = int(max_len)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Không thể tải mô hình Embedding '{model_source}'. "
            f"Nếu đang chạy Offline, hãy tải trước mô hình vào '{local_dir}'. Chi tiết lỗi: {exc}"
        ) from exc


def collect_source_documents(config: Dict[str, Any]) -> List[Tuple[Path, str]]:
    """
    Thu thập danh sách tài liệu từ `data/processed/` (ưu tiên) và `data/raw/`,
    bỏ qua các file `README.md` và tránh trùng lặp tên tài liệu.
    """
    processed_dir = resolve_path(config["paths"].get("processed_data_dir", "data/processed"))
    raw_dir = resolve_path(config["paths"]["raw_data_dir"])

    collected: List[Tuple[Path, str]] = []
    seen_stems: Set[str] = set()

    for base_dir in (processed_dir, raw_dir):
        if not base_dir.exists():
            continue
        for fpath in sorted(base_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if fpath.name.lower() == "readme.md":
                continue
            stem_key = fpath.stem.lower()
            if stem_key in seen_stems:
                continue
            seen_stems.add(stem_key)
            display_name = str(fpath.relative_to(base_dir)).replace("\\", "/")
            collected.append((fpath, display_name))

    return collected


def run_ingestion(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    start_time = time.perf_counter()
    config = load_config(config_path)

    # Nếu có PDF trong data_train/ mà chưa được chuyển sang data/processed/, tự động chạy tiền xử lý
    from src.preprocessing import run_preprocessing

    run_preprocessing(str(config_path), force=False)

    doc_entries = collect_source_documents(config)
    if not doc_entries:
        raise FileNotFoundError(
            "Không tìm thấy tài liệu nào trong data/processed/ hoặc data/raw/."
        )

    vector_dir = resolve_path(config["paths"]["vector_store_dir"])
    vector_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = int(config["chunking"].get("chunk_size", 800))
    chunk_overlap = int(config["chunking"].get("chunk_overlap", 150))

    logger.info("Bắt đầu chia đoạn cho %d tài liệu...", len(doc_entries))
    all_chunks: List[Dict[str, Any]] = []

    for doc_path, display_name in doc_entries:
        try:
            raw_text = load_document(doc_path)
            if not raw_text.strip():
                logger.warning("Bỏ qua file rỗng: %s", display_name)
                continue
            doc_chunks = chunk_document(
                raw_text=raw_text,
                source_name=display_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            all_chunks.extend(doc_chunks)
            logger.info("  + '%s' -> %d đoạn văn bản.", display_name, len(doc_chunks))
        except Exception as exc:
            logger.error("Lỗi khi xử lý '%s': %s", display_name, exc)

    if not all_chunks:
        raise RuntimeError("Không tạo được bất kỳ đoạn văn bản (chunk) nào từ dữ liệu đầu vào.")

    for global_id, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = global_id

    # Gắn liên kết đoạn liền trước / liền sau (cùng tài liệu & cùng mục) phục vụ Neighbor Expansion (±1)
    for i, chunk in enumerate(all_chunks):
        prev_id = (
            all_chunks[i - 1]["chunk_id"]
            if i > 0
            and all_chunks[i - 1]["source"] == chunk["source"]
            and all_chunks[i - 1]["section"] == chunk["section"]
            else None
        )
        next_id = (
            all_chunks[i + 1]["chunk_id"]
            if i + 1 < len(all_chunks)
            and all_chunks[i + 1]["source"] == chunk["source"]
            and all_chunks[i + 1]["section"] == chunk["section"]
            else None
        )
        chunk["prev_chunk_id"] = prev_id
        chunk["next_chunk_id"] = next_id

    search_texts = [c.get("search_text", c["text"]) for c in all_chunks]

    # 1. Tạo Vector Index bằng FAISS + vectors.pt (tận dụng GPU BF16 khi Ingest độc lập)
    emb_model = load_embedding_model(config, for_ingest=True)
    emb_cfg = config["models"]["embedding"]
    batch_size = int(emb_cfg.get("batch_size", 16))
    normalize = bool(emb_cfg.get("normalize_embeddings", True))

    logger.info("Đang mã hóa %d đoạn Contextual Retrieval bằng '%s'...", len(search_texts), emb_cfg["model_name"])
    embeddings = emb_model.encode(
        search_texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    ).astype("float32")

    if not normalize:
        faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(vector_dir / "faiss.index"))

    # Lưu song song ma trận vector gọn nhẹ dạng PyTorch Tensor (`vectors.pt`, ~2-10 MB)
    # để phục vụ nhân ma trận cosine trực tiếp trên VRAM GPU (< 2ms) trên A30/L40S & RTX 5060
    try:
        import torch

        torch.save(torch.from_numpy(embeddings).to(torch.float16), vector_dir / "vectors.pt")
    except Exception as pt_err:
        logger.warning("Không thể lưu vectors.pt (%s) -> dùng FAISS CPU dự phòng.", pt_err)

    # 2. Tạo Keyword Index bằng BM25Okapi trên Contextual Search Text
    logger.info("Đang khởi tạo chỉ mục từ khóa BM25...")
    tokenized_corpus = [tokenize_technical_text(t) for t in search_texts]
    bm25_index = BM25Okapi(tokenized_corpus)
    with (vector_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(
            {"bm25": bm25_index, "tokenized_corpus": tokenized_corpus},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 3. Lưu metadata chunks (bỏ trường search_text dư thừa khi lưu JSON để tiết kiệm bộ nhớ RAM/đĩa)
    chunks_to_save = [{k: v for k, v in c.items() if k != "search_text"} for c in all_chunks]
    with (vector_dir / "chunks.json").open("w", encoding="utf-8") as f:
        json.dump(chunks_to_save, f, ensure_ascii=False, indent=2)

    # 4. Tạo cơ sở dữ liệu gợi ý câu hỏi SQLite FTS5 (phục vụ phím Tab / Click trên Web UI)
    suggestions_db_path = resolve_path(
        config["paths"].get("suggestions_db", "vector_store/suggestions.db")
    )
    questions_dir = resolve_path(config["paths"]["questions_file"]).parent
    num_suggestions = build_suggestions_database(
        chunks=all_chunks,
        questions_dir=questions_dir,
        db_path=suggestions_db_path,
    )

    elapsed = time.perf_counter() - start_time
    summary = {
        "num_documents": len(doc_entries),
        "num_chunks": len(all_chunks),
        "num_suggestions": num_suggestions,
        "embedding_dim": int(dim),
        "vector_store_dir": str(vector_dir),
        "elapsed_seconds": round(elapsed, 2),
    }
    logger.info(
        "Hoàn tất Ingest trong %.2fs! Đã lưu %d chunks (dim=%d) và %d mẫu gợi ý vào '%s'.",
        elapsed,
        len(all_chunks),
        dim,
        num_suggestions,
        vector_dir,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo chỉ mục FAISS + BM25 + SQLite Suggestions.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    try:
        run_ingestion(args.config)
    except Exception as exc:
        logger.error("Quá trình Ingest thất bại: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
