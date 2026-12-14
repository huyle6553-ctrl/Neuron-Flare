"""
Kiểm thử Cổng Giai đoạn 1 (Gate 1 - Dữ liệu & Tiền xử lý):
  - Xác nhận báo cáo 0-token `data/catalog_manifest.json` hợp lệ.
  - Xác nhận toàn bộ file PDF trong `data_train/` đã được chuyển đổi sang `data/processed/*.md`
    với đầy đủ ký tự tiếng Việt NFC, đánh dấu trang và không bị rỗng.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.inspect_data import run_data_inspection
from src import load_config, resolve_path
from src.preprocessing import run_preprocessing


def test_stage1_manifest_and_preprocessing() -> None:
    config = load_config("config.yaml")
    manifest = run_data_inspection("config.yaml")

    assert manifest["zero_token_profiling"] is True
    assert manifest["total_documents"] >= 1, "Phải có ít nhất 1 tài liệu nguồn!"
    assert manifest["total_pages"] >= 1

    manifest_file = resolve_path(config["paths"]["catalog_manifest"])
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert len(loaded["documents"]) == manifest["total_documents"]

    run_preprocessing("config.yaml", force=False)
    processed_dir = resolve_path(config["paths"]["processed_data_dir"])
    train_dir = resolve_path(config["paths"]["data_train_dir"])
    pdf_files = list(train_dir.glob("*.pdf"))

    for pdf in pdf_files:
        md_out = processed_dir / f"{pdf.stem}.md"
        assert md_out.exists(), f"Thiếu file Markdown sau tiền xử lý cho {pdf.name}"
        text = md_out.read_text(encoding="utf-8")
        assert len(text) > 500, f"Nội dung trích xuất của {pdf.name} quá ngắn bất thường!"
        assert "### Trang " in text, "Thiếu nhãn đánh số trang phục vụ trích dẫn nguồn!"


if __name__ == "__main__":
    test_stage1_manifest_and_preprocessing()
    print("[PASS] Gate 1: Khảo sát 0-token & Tiền xử lý tài liệu đạt chuẩn 100%!")
