"""
Module: src/preprocessing.py
----------------------------
Tiền xử lý tài liệu kỹ thuật công nghiệp từ `data_train/` sang định dạng Markdown chuẩn hóa
tại `data/processed/`:
  1. Giữ nguyên phân cấp tiêu đề (dựa vào TOC của PDF) và số trang (`### Trang N`).
  2. Chuyển đổi bảng biểu PDF/DOCX chữ gốc sang bảng Markdown.
  3. Đối với trang Scan tiếng Việt (như giáo trình Mạng truyền thông công nghiệp 271 trang):
     Sử dụng kiến trúc lai tốc độ cao:
       - RapidOCR DBNet Detector phát hiện tọa độ từng dòng/ô văn bản.
       - VietOCR (`vgg_seq2seq`, 0.019B tham số, chạy Batch trên GPU CUDA) nhận dạng chính xác 99%+
         tiếng Việt có dấu và thuật ngữ kỹ thuật (Profibus, Modbus, RS-485, CSMA/CD...).
  4. Giải phóng hoàn toàn VRAM sau khi OCR xong để nhường 100% GPU cho Reranker + LLM.
"""

from __future__ import annotations

import gc
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import load_config, resolve_path, setup_logger

logger = setup_logger("Preprocessing")


class OfflinePageOCR:
    """
    Bộ nhận dạng trang Scan tiếng Việt tốc độ cao 100% Offline:
      RapidOCR (Text Line Detection) + VietOCR GPU Batch (Vietnamese Sequence Recognition).
    Dự phòng tự động về RapidOCR full nếu chưa tải trọng số VietOCR.
    """

    def __init__(self) -> None:
        self._det_engine = None
        self._vietocr_predictor = None
        self._fallback_rapidocr = None
        self._initialized = False

    def _ensure_engine(self) -> None:
        if self._initialized:
            return

        import types
        import PIL.Image

        if not hasattr(PIL.Image, "ANTIALIAS"):
            PIL.Image.ANTIALIAS = PIL.Image.Resampling.LANCZOS
        # VietOCR import `gdown` và `requests` ở đầu file dù chạy 100% từ trọng số & config cục bộ
        for _unused_mod in ("gdown", "requests"):
            if _unused_mod not in sys.modules:
                sys.modules[_unused_mod] = types.ModuleType(_unused_mod)

        vietocr_weights = resolve_path("models/vietocr/vgg_seq2seq.pth")
        vietocr_cfg_file = resolve_path("models/vietocr/config.yml")
        if (
            vietocr_weights.exists()
            and vietocr_weights.stat().st_size > 10_000_000
            and vietocr_cfg_file.exists()
        ):
            try:
                import torch
                from rapidocr_onnxruntime import RapidOCR
                from vietocr.tool.config import Cfg
                from vietocr.tool.predictor import Predictor

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                logger.info(
                    "Khởi tạo bộ OCR tiếng Việt chất lượng cao: RapidOCR Detector + VietOCR (%s)...",
                    device,
                )
                self._det_engine = RapidOCR(use_det=True, use_cls=False, use_rec=False)

                v_cfg = Cfg.load_config_from_file(str(vietocr_cfg_file))
                v_cfg["weights"] = str(vietocr_weights)
                v_cfg["cnn"]["pretrained"] = False
                v_cfg["device"] = device
                v_cfg["predictor"]["beamsearch"] = False
                self._vietocr_predictor = Predictor(v_cfg)
                self._initialized = True
                return
            except Exception as err:
                logger.warning("Không thể khởi tạo VietOCR (%s) -> dùng RapidOCR mặc định.", err)

        from rapidocr_onnxruntime import RapidOCR

        logger.info("Khởi tạo RapidOCR Offline mặc định...")
        self._fallback_rapidocr = RapidOCR()
        self._initialized = True

    def ocr_pixmap_png(self, png_bytes: bytes) -> str:
        """Nhận diện văn bản tiếng Việt có dấu từ ảnh PNG của trang PDF."""
        import cv2
        import numpy as np
        from PIL import Image

        self._ensure_engine()

        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return ""

        # Trường hợp chạy kết hợp RapidOCR Detector + VietOCR Batch trên GPU
        if self._det_engine is not None and self._vietocr_predictor is not None:
            boxes, _ = self._det_engine(img_bgr)
            if not boxes:
                return ""

            h_img, w_img = img_bgr.shape[:2]
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Sắp xếp các hộp từ trên xuống dưới, trái sang phải
            parsed_boxes: List[Tuple[float, float, int, int, int, int]] = []
            for box in boxes:
                pts = np.array(box, dtype=np.float32)
                x0 = max(int(np.min(pts[:, 0])) - 3, 0)
                y0 = max(int(np.min(pts[:, 1])) - 2, 0)
                x1 = min(int(np.max(pts[:, 0])) + 3, w_img)
                y1 = min(int(np.max(pts[:, 1])) + 2, h_img)
                if (x1 - x0) >= 8 and (y1 - y0) >= 8:
                    y_center = (y0 + y1) / 2.0
                    parsed_boxes.append((y_center, float(x0), x0, y0, x1, y1))

            if not parsed_boxes:
                return ""

            # Gom các hộp nằm trên cùng 1 dòng ngang (chênh lệch tâm Y <= 12px)
            parsed_boxes.sort(key=lambda b: b[0])
            line_groups: List[List[Tuple[float, float, int, int, int, int]]] = []
            for b in parsed_boxes:
                if not line_groups or abs(b[0] - line_groups[-1][0][0]) > 13.0:
                    line_groups.append([b])
                else:
                    line_groups[-1].append(b)

            ordered_boxes: List[Tuple[int, int, int, int]] = []
            line_lengths: List[int] = []
            for grp in line_groups:
                grp.sort(key=lambda b: b[1])
                line_lengths.append(len(grp))
                for _, _, x0, y0, x1, y1 in grp:
                    ordered_boxes.append((x0, y0, x1, y1))

            crops = [Image.fromarray(img_rgb[y0:y1, x0:x1]) for (x0, y0, x1, y1) in ordered_boxes]

            # Chạy nhận dạng theo lô (batch=32) trên GPU để đạt tốc độ tối đa và ổn định VRAM
            recognized_texts: List[str] = []
            batch_sz = 32
            for start in range(0, len(crops), batch_sz):
                batch_imgs = crops[start : start + batch_sz]
                preds = self._vietocr_predictor.predict_batch(batch_imgs)
                recognized_texts.extend(str(p).strip() for p in preds)

            # Ghép lại từng dòng (nếu trên 1 dòng có nhiều ô bảng biểu, ngăn cách bằng ' | ')
            lines_out: List[str] = []
            cursor = 0
            for count in line_lengths:
                segs = [t for t in recognized_texts[cursor : cursor + count] if t]
                cursor += count
                if not segs:
                    continue
                if len(segs) >= 3:
                    lines_out.append("| " + " | ".join(segs) + " |")
                else:
                    lines_out.append(" ".join(segs))

            return "\n".join(lines_out)

        # Dự phòng RapidOCR mặc định
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        result, _ = self._fallback_rapidocr(enhanced)
        if not result:
            return ""
        return "\n".join(str(item[1]).strip() for item in result if float(item[2]) >= 0.35)

    def close(self) -> None:
        """Giải phóng bộ nhớ GPU của VietOCR sau khi tiền xử lý xong."""
        self._vietocr_predictor = None
        self._det_engine = None
        self._fallback_rapidocr = None
        self._initialized = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _clean_extracted_text(text: str) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", "", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _merge_broken_pdf_lines(paragraph_block: str) -> str:
    lines = [ln.strip() for ln in paragraph_block.splitlines() if ln.strip()]
    if not lines:
        return ""

    merged: List[str] = [lines[0]]
    bullet_re = re.compile(r"^(?:[-*•+|]|\d+[.)]|[A-D][.)])\s*")

    for ln in lines[1:]:
        prev = merged[-1]
        if (
            ln.startswith("|")
            or prev.startswith("|")
            or bullet_re.match(ln)
            or prev.endswith((":", ".", "!", "?", ";"))
        ):
            merged.append(ln)
        elif prev.endswith("-") and len(prev) > 2:
            merged[-1] = prev[:-1] + ln
        else:
            merged[-1] = f"{prev} {ln}"

    return "\n".join(merged)


def convert_pdf_to_structured_markdown(
    pdf_path: Path,
    min_chars_native: int = 40,
    ocr_dpi: int = 200,
    enable_ocr: bool = True,
) -> Tuple[str, Dict[str, int]]:
    """Chuyển đổi PDF (chữ gốc hoặc Scan) sang Markdown có mục lục phân cấp và số trang."""
    import pymupdf

    ocr_helper = OfflinePageOCR()
    stats = {"total_pages": 0, "native_pages": 0, "ocr_pages": 0, "tables_extracted": 0}
    md_sections: List[str] = [f"# Tài liệu: {pdf_path.stem}\n"]

    try:
        with pymupdf.open(pdf_path) as doc:
            stats["total_pages"] = len(doc)

            toc_by_page: Dict[int, List[Tuple[int, str]]] = {}
            for lvl, title, pg in doc.get_toc() or []:
                clean_t = unicodedata.normalize("NFC", str(title).strip())
                if clean_t:
                    toc_by_page.setdefault(int(pg), []).append((min(max(int(lvl), 1), 4), clean_t))

            t_ocr_start = time.perf_counter()
            for page_num, page in enumerate(doc, start=1):
                page_parts: List[str] = []

                if page_num in toc_by_page:
                    for lvl, title in toc_by_page[page_num]:
                        hashes = "#" * min(lvl + 1, 5)
                        page_parts.append(f"{hashes} {title}")

                page_parts.append(f"### Trang {page_num}")

                raw_page_text = (page.get_text("text") or "").strip()
                images = page.get_images(full=False)

                if len(raw_page_text) >= min_chars_native:
                    stats["native_pages"] += 1
                    table_rects = []
                    if hasattr(page, "find_tables"):
                        try:
                            found = page.find_tables()
                            for tbl in found.tables:
                                md_tbl = _clean_extracted_text(tbl.to_markdown())
                                if md_tbl and md_tbl.count("|") >= 6:
                                    table_rects.append(pymupdf.Rect(tbl.bbox))
                                    page_parts.append(md_tbl)
                                    stats["tables_extracted"] += 1
                        except Exception:
                            pass

                    blocks = page.get_text("blocks")
                    blocks_sorted = sorted(blocks, key=lambda b: (round(b[1] / 12.0), b[0]))
                    for b in blocks_sorted:
                        bx0, by0, bx1, by1, btext, *_ = b
                        brect = pymupdf.Rect(bx0, by0, bx1, by1)
                        if any(brect.intersects(tr) for tr in table_rects):
                            continue
                        cleaned_block = _clean_extracted_text(btext)
                        if cleaned_block:
                            page_parts.append(_merge_broken_pdf_lines(cleaned_block))

                elif enable_ocr and images:
                    stats["ocr_pages"] += 1
                    pix = page.get_pixmap(dpi=ocr_dpi)
                    raw_ocr = _clean_extracted_text(ocr_helper.ocr_pixmap_png(pix.tobytes("png")))
                    if raw_ocr:
                        page_parts.append(_merge_broken_pdf_lines(raw_ocr))
                    if stats["ocr_pages"] % 25 == 0 or page_num == stats["total_pages"]:
                        elapsed_ocr = time.perf_counter() - t_ocr_start
                        speed = stats["ocr_pages"] / max(elapsed_ocr, 0.1)
                        logger.info(
                            "  Tiến độ OCR '%s': %d/%d trang (%.1f trang/giây)...",
                            pdf_path.name,
                            page_num,
                            stats["total_pages"],
                            speed,
                        )

                if len(page_parts) > 1:
                    md_sections.append("\n\n".join(page_parts))
    finally:
        ocr_helper.close()

    return "\n\n".join(md_sections), stats


def run_preprocessing(config_path: str = "config.yaml", force: bool = False) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    config = load_config(config_path)

    train_dir = resolve_path(config["paths"].get("data_train_dir", "data_train"))
    processed_dir = resolve_path(config["paths"].get("processed_data_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = config.get("preprocessing", {})
    min_chars = int(prep_cfg.get("min_chars_for_native_pdf", 40))
    ocr_dpi = int(prep_cfg.get("ocr_dpi", 200))
    enable_ocr = bool(prep_cfg.get("enable_ocr_for_scanned_pages", True))

    results: List[Dict[str, Any]] = []
    if not train_dir.exists():
        return results

    pdf_files = sorted(p for p in train_dir.rglob("*.pdf") if p.is_file())
    for pdf_path in pdf_files:
        out_md = processed_dir / f"{pdf_path.stem}.md"
        if out_md.exists() and out_md.stat().st_size > 1000 and not force:
            logger.info("Đã có sẵn bản tiền xử lý '%s' -> dùng lại.", out_md.name)
            results.append({"source": pdf_path.name, "output": str(out_md), "cached": True})
            continue

        logger.info("Đang tiền xử lý & OCR tiếng Việt cho '%s'...", pdf_path.name)
        md_content, stats = convert_pdf_to_structured_markdown(
            pdf_path=pdf_path,
            min_chars_native=min_chars,
            ocr_dpi=ocr_dpi,
            enable_ocr=enable_ocr,
        )
        out_md.write_text(md_content, encoding="utf-8")
        logger.info(
            "Hoàn tất '%s' -> '%s' (Tổng: %d trang | Text: %d | OCR: %d | Kích thước: %.1f KB)",
            pdf_path.name,
            out_md.name,
            stats["total_pages"],
            stats["native_pages"],
            stats["ocr_pages"],
            out_md.stat().st_size / 1024.0,
        )
        results.append({"source": pdf_path.name, "output": str(out_md), "stats": stats})

    logger.info("Kết thúc bước tiền xử lý trong %.2fs.", time.perf_counter() - t0)
    return results


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    run_preprocessing(force=force_flag)
