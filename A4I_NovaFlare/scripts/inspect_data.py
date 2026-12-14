"""
Script: scripts/inspect_data.py
-------------------------------
Khảo sát siêu dữ liệu (Zero-Token Profiling) toàn bộ tài liệu trong `data_train/` và `data/raw/`.
TUÂN THỦ NGHIÊM NGẶT:
  - Không gửi bất kỳ nội dung tài liệu nào lên API hay ngữ cảnh LLM (tốn 0 token, 0 quota).
  - Tự động thống kê: dung lượng, số trang, mục lục (TOC), tiêu đề lớn, số trang chữ gốc vs
    số trang Scan (ảnh quét), số lượng bảng biểu, và phát hiện dấu hiệu câu hỏi trắc nghiệm.
  - Xuất báo cáo tóm tắt ra `data/catalog_manifest.json`.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_config, resolve_path, setup_logger

logger = setup_logger("InspectData")

_MCQ_PATTERN = re.compile(r"(?:^|\n)\s*(?:Câu\s+\d+|Question\s+\d+)[\s:.)]", re.IGNORECASE)


def inspect_pdf(file_path: Path, min_chars_native: int = 40) -> Dict[str, Any]:
    """Phân tích cấu trúc một file PDF mà không xuất toàn bộ nội dung văn bản thô."""
    import pymupdf as fitz  # PyMuPDF

    size_mb = round(file_path.stat().st_size / (1024 * 1024), 2)
    doc_info: Dict[str, Any] = {
        "file_name": file_path.name,
        "relative_path": str(file_path.relative_to(resolve_path("."))).replace("\\", "/"),
        "format": "pdf",
        "size_mb": size_mb,
        "total_pages": 0,
        "native_text_pages": 0,
        "scanned_or_image_pages": 0,
        "empty_pages": 0,
        "scanned_page_numbers": [],
        "total_characters": 0,
        "estimated_tables": 0,
        "detected_mcq_markers": 0,
        "pdf_metadata": {},
        "toc_entries": [],
        "detected_headings_sample": [],
        "recommended_pipeline": "native_structured_pdf",
    }

    with fitz.open(file_path) as doc:
        doc_info["total_pages"] = len(doc)
        meta = doc.metadata or {}
        doc_info["pdf_metadata"] = {
            k: v.strip()
            for k, v in meta.items()
            if isinstance(v, str) and v.strip() and k in {"title", "author", "subject", "creator"}
        }

        toc = doc.get_toc() or []
        doc_info["toc_entries"] = [
            {"level": int(lvl), "title": str(title).strip(), "page": int(pg)}
            for lvl, title, pg in toc[:60]
            if str(title).strip()
        ]

        headings_found: List[str] = []

        for page_idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            stripped = text.strip()
            char_len = len(stripped)
            doc_info["total_characters"] += char_len

            images = page.get_images(full=False)
            if char_len >= min_chars_native:
                doc_info["native_text_pages"] += 1
            elif images:
                doc_info["scanned_or_image_pages"] += 1
                if len(doc_info["scanned_page_numbers"]) < 50:
                    doc_info["scanned_page_numbers"].append(page_idx)
            else:
                doc_info["empty_pages"] += 1

            # Đếm dấu hiệu câu hỏi trắc nghiệm nếu có
            doc_info["detected_mcq_markers"] += len(_MCQ_PATTERN.findall(text))

            # Ước lượng bảng biểu trên tối đa 80 trang đầu hoặc cách đều để chạy cực nhanh (<2s)
            if len(doc) <= 80 or page_idx % max(len(doc) // 40, 1) == 0:
                if hasattr(page, "find_tables"):
                    try:
                        tbls = page.find_tables()
                        doc_info["estimated_tables"] += len(tbls.tables)
                    except Exception:
                        pass

            # Nếu file không có TOC nhúng sẵn, lấy mẫu các dòng cỡ chữ lớn làm tiêu đề chương/mục
            if not toc and len(headings_found) < 35 and char_len >= min_chars_native:
                try:
                    blocks_dict = page.get_text("dict").get("blocks", [])
                    for b in blocks_dict:
                        for line in b.get("lines", []):
                            spans = line.get("spans", [])
                            if not spans:
                                continue
                            max_size = max(float(s.get("size", 0)) for s in spans)
                            line_txt = "".join(s.get("text", "") for s in spans).strip()
                            if (
                                max_size >= 13.5
                                and 4 <= len(line_txt) <= 120
                                and line_txt not in headings_found
                            ):
                                headings_found.append(f"[Trang {page_idx}] {line_txt}")
                                if len(headings_found) >= 35:
                                    break
                except Exception:
                    pass

        doc_info["detected_headings_sample"] = headings_found

    if doc_info["scanned_or_image_pages"] > 0:
        if doc_info["native_text_pages"] == 0:
            doc_info["recommended_pipeline"] = "full_ocr_required"
        else:
            doc_info["recommended_pipeline"] = "hybrid_native_plus_ocr"

    return doc_info


def inspect_simple_doc(file_path: Path) -> Dict[str, Any]:
    """Khảo sát nhanh các định dạng .md, .txt, .docx."""
    ext = file_path.suffix.lower().lstrip(".")
    size_mb = round(file_path.stat().st_size / (1024 * 1024), 4)
    char_count = 0
    headings: List[str] = []

    if ext in {"md", "txt"}:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        char_count = len(content)
        for line in content.splitlines():
            if line.strip().startswith("#"):
                headings.append(line.strip())
                if len(headings) >= 20:
                    break
    elif ext == "docx":
        import docx

        d = docx.Document(str(file_path))
        paras = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        char_count = sum(len(p) for p in paras)
        headings = [
            p.text.strip()
            for p in d.paragraphs
            if p.style and p.style.name.lower().startswith("heading") and p.text.strip()
        ][:20]

    return {
        "file_name": file_path.name,
        "relative_path": str(file_path.relative_to(resolve_path("."))).replace("\\", "/"),
        "format": ext,
        "size_mb": size_mb,
        "total_pages": 1,
        "native_text_pages": 1,
        "scanned_or_image_pages": 0,
        "total_characters": char_count,
        "detected_headings_sample": headings,
        "recommended_pipeline": f"native_{ext}",
    }


def run_data_inspection(config_path: str = "config.yaml") -> Dict[str, Any]:
    config = load_config(config_path)
    min_chars = int(config.get("preprocessing", {}).get("min_chars_for_native_pdf", 40))

    scan_dirs = [
        resolve_path(config["paths"].get("data_train_dir", "data_train")),
        resolve_path(config["paths"].get("raw_data_dir", "data/raw")),
    ]

    documents_report: List[Dict[str, Any]] = []
    supported = {".pdf", ".docx", ".md", ".txt"}

    for folder in scan_dirs:
        if not folder.exists():
            continue
        for fpath in sorted(folder.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in supported:
                continue
            if fpath.name.lower() == "readme.md":
                continue
            logger.info("Đang khảo sát siêu dữ liệu (0-token): %s ...", fpath.name)
            if fpath.suffix.lower() == ".pdf":
                documents_report.append(inspect_pdf(fpath, min_chars_native=min_chars))
            else:
                documents_report.append(inspect_simple_doc(fpath))

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "zero_token_profiling": True,
        "total_documents": len(documents_report),
        "total_pages": sum(d.get("total_pages", 0) for d in documents_report),
        "total_scanned_pages": sum(d.get("scanned_or_image_pages", 0) for d in documents_report),
        "documents": documents_report,
    }

    manifest_path = resolve_path(
        config["paths"].get("catalog_manifest", "data/catalog_manifest.json")
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.info(
        "Đã lưu báo cáo danh mục dữ liệu tại '%s' (%d tài liệu, tổng %d trang, %d trang scan).",
        manifest_path,
        manifest["total_documents"],
        manifest["total_pages"],
        manifest["total_scanned_pages"],
    )
    return manifest


if __name__ == "__main__":
    report = run_data_inspection()
    print("\n=== TÓM TẮT KHẢO SÁT DỮ LIỆU (0 TOKEN) ===")
    for doc in report["documents"]:
        print(
            f"- {doc['relative_path']} | {doc['size_mb']} MB | "
            f"{doc['total_pages']} trang (Text: {doc['native_text_pages']}, Scan: {doc['scanned_or_image_pages']}) | "
            f"Ký tự: {doc['total_characters']:,} | Chế độ gợi ý: {doc['recommended_pipeline']}"
        )
        if doc.get("toc_entries"):
            print("  Mục lục tiêu biểu:", [t["title"] for t in doc["toc_entries"][:8]])
        elif doc.get("detected_headings_sample"):
            print("  Tiêu đề phát hiện:", doc["detected_headings_sample"][:8])
