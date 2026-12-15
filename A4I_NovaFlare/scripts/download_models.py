"""
Script tiện ích: scripts/download_models.py
-------------------------------------------
Tải đầy đủ các mô hình Offline theo cấu hình `config.yaml` (Profile Dual-LLM 6.720B < 7.0B):
  1. Embedding : BAAI/bge-m3                        -> models/bge-m3/
  2. Reranker  : BAAI/bge-reranker-v2-m3            -> models/bge-reranker-v2-m3/
  3. LLM Chính : Qwen3-4B-Instruct-2507-Q4_K_M.gguf -> models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
  4. Verifier  : qwen2.5-1.5b-instruct-q4_k_m.gguf  -> models/qwen2.5-1.5b-instruct-q4_k_m.gguf
  5. (Tùy chọn `--include-hf-bf16` cho Linux Docker A30/L40S vLLM):
     Qwen/Qwen3-4B-Instruct-2507 (BF16 safetensors) -> models/qwen3-4b-instruct-2507-hf/

Tích hợp bộ tải phân mảnh HTTP Range (16MB/mảnh + timeout 30s + tự động thử lại)
giúp chống đứt/treo kết nối mạng với các file lớn (> 1GB) và resume chính xác từng mảnh.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import List

os.environ["HF_HUB_DISABLE_XET"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import list_repo_files, snapshot_download

from src import load_config, resolve_path, setup_logger

logger = setup_logger("ModelDownloader")

CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB mỗi lượt HTTP Range (không bao giờ bị treo TCP dài)


def _has_weights(folder: Path) -> bool:
    if not folder.exists():
        return False
    return any(
        p.stat().st_size > 100_000_000
        for p in folder.glob("*")
        if p.suffix in {".safetensors", ".bin"}
    )


def resilient_range_download(url: str, dest_path: Path) -> None:
    """Tải file lớn từ HuggingFace theo từng mảnh 16MB qua HTTP Range kèm auto-retry."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    # Lấy kích thước tổng của file qua yêu cầu Range 0-0
    head_req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(head_req, timeout=30) as resp:
        content_range = resp.headers.get("Content-Range", "")
        if "/" in content_range:
            total_size = int(content_range.split("/")[-1])
        else:
            total_size = int(resp.headers.get("Content-Length", "0"))

    if dest_path.exists() and total_size > 0 and dest_path.stat().st_size == total_size:
        logger.info("Đã có sẵn đầy đủ '%s' (%.1f MB).", dest_path.name, total_size / 1e6)
        return

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if downloaded > total_size > 0:
        downloaded = 0
        part_path.unlink(missing_ok=True)

    logger.info(
        "Bắt đầu tải phân mảnh '%s': %.1f / %.1f MB...",
        dest_path.name,
        downloaded / 1e6,
        total_size / 1e6,
    )
    t0 = time.perf_counter()
    last_log_mb = downloaded / 1e6

    with part_path.open("ab" if downloaded > 0 else "wb") as out_f:
        while downloaded < total_size:
            end_byte = min(downloaded + CHUNK_BYTES - 1, total_size - 1)
            for attempt in range(1, 8):
                try:
                    req = urllib.request.Request(
                        url,
                        headers={
                            "User-Agent": "Mozilla/5.0",
                            "Range": f"bytes={downloaded}-{end_byte}",
                        },
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = resp.read()
                    if not data:
                        raise IOError("Nhận 0 byte từ máy chủ")
                    out_f.write(data)
                    out_f.flush()
                    downloaded += len(data)
                    break
                except Exception as err:
                    logger.warning(
                        "  Mảnh %d-%d thử lại lần %d/7 (%s)...",
                        downloaded // 1_000_000,
                        end_byte // 1_000_000,
                        attempt,
                        err,
                    )
                    time.sleep(min(attempt * 2, 10))
            else:
                raise RuntimeError(f"Tải thất bại mảnh tại vị trí {downloaded} của {url}")

            cur_mb = downloaded / 1e6
            if cur_mb - last_log_mb >= 128 or downloaded == total_size:
                elapsed = max(time.perf_counter() - t0, 0.1)
                pct = downloaded / total_size * 100.0
                logger.info(
                    "  [%s] %.1f / %.1f MB (%.1f%%) - %.2f MB/s",
                    dest_path.name,
                    cur_mb,
                    total_size / 1e6,
                    pct,
                    cur_mb / elapsed,
                )
                last_log_mb = cur_mb

    if dest_path.exists():
        dest_path.unlink()
    part_path.rename(dest_path)
    logger.info("[OK] Đã hoàn tất tải '%s' (%.1f MB)!", dest_path.name, total_size / 1e6)


def download_small_repo_configs(repo_id: str, target_dir: Path) -> None:
    """Chỉ tải các file cấu hình & tokenizer nhỏ (< 50MB) của repo bằng snapshot_download."""
    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        ignore_patterns=[
            "*.safetensors*",
            "*.bin*",
            "*.pt*",
            "*.onnx*",
            "*.msgpack",
            "*.h5",
            "*.ot",
            "imgs/*",
        ],
    )
    shutil.rmtree(target_dir / ".cache", ignore_errors=True)


def download_ocr_and_math_models() -> None:
    """Tải bộ trọng số OCR Tiếng Việt (VietOCR) và OCR Toán học 2D (MFD-1.5 + MFR-1.5, MIT)."""
    import yaml

    # A. VietOCR (vgg_seq2seq.pth + config.yml)
    viet_dir = resolve_path("models/vietocr")
    viet_dir.mkdir(parents=True, exist_ok=True)
    viet_pth = viet_dir / "vgg_seq2seq.pth"
    viet_cfg = viet_dir / "config.yml"
    if not viet_cfg.exists():
        logger.info("Đang tải cấu hình VietOCR (base.yml + vgg-seq2seq.yml)...")
        base_raw = urllib.request.urlopen(
            "https://vocr.vn/data/vietocr/config/base.yml", timeout=30
        ).read().decode("utf-8")
        seq_raw = urllib.request.urlopen(
            "https://vocr.vn/data/vietocr/config/vgg-seq2seq.yml", timeout=30
        ).read().decode("utf-8")
        cfg_data = yaml.safe_load(base_raw) or {}
        seq_data = yaml.safe_load(seq_raw) or {}
        for k, v in seq_data.items():
            if isinstance(v, dict) and isinstance(cfg_data.get(k), dict):
                cfg_data[k].update(v)
            else:
                cfg_data[k] = v
        viet_cfg.write_text(yaml.safe_dump(cfg_data, allow_unicode=True), encoding="utf-8")
    if not viet_pth.exists() or viet_pth.stat().st_size < 10_000_000:
        resilient_range_download("https://vocr.vn/data/vietocr/vgg_seq2seq.pth", viet_pth)

    # B. Pix2Text 2D Math OCR (MFD-1.5 + MFR-1.5 ONNX, MIT)
    for repo_id, sub_dir in [
        ("breezedeus/pix2text-mfd-1.5", "models/math_ocr/mfd-1.5"),
        ("breezedeus/pix2text-mfr-1.5", "models/math_ocr/mfr-1.5"),
    ]:
        dest = resolve_path(sub_dir)
        dest.mkdir(parents=True, exist_ok=True)
        if not any(dest.glob("*.onnx")):
            logger.info("Đang tải bộ trọng số ONNX '%s' -> '%s'...", repo_id, dest)
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(dest),
                allow_patterns=["*.onnx", "*.json", "*.txt", "*.yaml", "*.yml", "LICENSE*", "README*"],
            )
            shutil.rmtree(dest / ".cache", ignore_errors=True)
        else:
            logger.info("Đã có sẵn trọng số ONNX tại '%s'.", dest)


def download_all_models(
    config_path: str = "config.yaml",
    include_hf_bf16: bool = False,
    docker_single: bool = False,
) -> None:
    config = load_config(config_path)
    models_cfg = config["models"]
    verifier_cfg = models_cfg.get("verifier_llm", {})
    has_verifier = bool(verifier_cfg.get("enabled", False)) and (not docker_single)
    total_steps = 4 + int(has_verifier) + int(include_hf_bf16)

    # 1. Embedding BAAI/bge-m3
    emb_cfg = models_cfg["embedding"]
    emb_dir = resolve_path(emb_cfg["local_dir"])
    shutil.rmtree(emb_dir / ".cache", ignore_errors=True)
    if _has_weights(emb_dir):
        logger.info("[1/%d] Đã có sẵn trọng số Embedding tại '%s'.", total_steps, emb_dir)
    else:
        logger.info("[1/%d] Đang tải cấu hình & trọng số '%s'...", total_steps, emb_cfg["model_name"])
        download_small_repo_configs(emb_cfg["model_name"], emb_dir)
        files = list_repo_files(emb_cfg["model_name"])
        weight_name = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        url = f"https://huggingface.co/{emb_cfg['model_name']}/resolve/main/{weight_name}"
        resilient_range_download(url, emb_dir / weight_name)

    # 2. Reranker BAAI/bge-reranker-v2-m3
    rerank_cfg = models_cfg["reranker"]
    rerank_dir = resolve_path(rerank_cfg["local_dir"])
    shutil.rmtree(rerank_dir / ".cache", ignore_errors=True)
    if _has_weights(rerank_dir):
        logger.info("[2/%d] Đã có sẵn trọng số Reranker tại '%s'.", total_steps, rerank_dir)
    else:
        logger.info("[2/%d] Đang tải cấu hình & trọng số '%s'...", total_steps, rerank_cfg["model_name"])
        download_small_repo_configs(rerank_cfg["model_name"], rerank_dir)
        files = list_repo_files(rerank_cfg["model_name"])
        weight_name = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        url = f"https://huggingface.co/{rerank_cfg['model_name']}/resolve/main/{weight_name}"
        resilient_range_download(url, rerank_dir / weight_name)

    # 3. LLM Chính (Qwen3-4B-Instruct-2507 Q4_K_M)
    llm_cfg = models_cfg["llm"]
    llm_file = resolve_path(llm_cfg["model_path"])
    shutil.rmtree(llm_file.parent / ".cache", ignore_errors=True)
    llm_url = f"https://huggingface.co/{llm_cfg['repo_id']}/resolve/main/{llm_cfg['filename']}"
    logger.info("[3/%d] Kiểm tra / tải LLM Chính GGUF '%s'...", total_steps, llm_file.name)
    resilient_range_download(llm_url, llm_file)

    # 4. OCR Tiếng Việt (VietOCR) + OCR Toán học 2D (MFD-1.5 & MFR-1.5 ONNX, MIT)
    logger.info("[4/%d] Kiểm tra / tải VietOCR + 2D MathOCR (MFD-1.5 + MFR-1.5)...", total_steps)
    download_ocr_and_math_models()

    # 5. LLM Kiểm chứng (Qwen2.5-1.5B-Instruct Q4_K_M) nếu bật Dual-LLM (tự bỏ qua ở chế độ --docker-single 5.23B)
    step_idx = 5
    if has_verifier:
        ver_file = resolve_path(verifier_cfg["model_path"])
        shutil.rmtree(ver_file.parent / ".cache", ignore_errors=True)
        ver_url = f"https://huggingface.co/{verifier_cfg['repo_id']}/resolve/main/{verifier_cfg['filename']}"
        logger.info("[%d/%d] Kiểm tra / tải LLM Kiểm chứng GGUF '%s'...", step_idx, total_steps, ver_file.name)
        resilient_range_download(ver_url, ver_file)
        step_idx += 1

    # 5. Trọng số HF BF16 đầy đủ cho vLLM trên Linux Docker A30/L40S (tùy chọn)
    if include_hf_bf16:
        hf_repo = llm_cfg.get("hf_model_name", "Qwen/Qwen3-4B-Instruct-2507")
        hf_dir = resolve_path(llm_cfg.get("hf_local_dir", "models/qwen3-4b-instruct-2507-hf"))
        shutil.rmtree(hf_dir / ".cache", ignore_errors=True)
        if _has_weights(hf_dir):
            logger.info("[%d/%d] Đã có sẵn trọng số HF BF16 vLLM tại '%s'.", step_idx, total_steps, hf_dir)
        else:
            logger.info("[%d/%d] Đang tải trọng số HF BF16 '%s' cho vLLM A30/L40S...", step_idx, total_steps, hf_repo)
            download_small_repo_configs(hf_repo, hf_dir)
            repo_files = list_repo_files(hf_repo)
            weight_files = sorted(f for f in repo_files if f.endswith(".safetensors"))
            if not weight_files:
                weight_files = sorted(f for f in repo_files if f.endswith(".bin"))
            for wf in weight_files:
                url = f"https://huggingface.co/{hf_repo}/resolve/main/{wf}"
                resilient_range_download(url, hf_dir / wf)

    logger.info(
        "Hoàn tất! Toàn bộ %d hạng mục mô hình (Profile Dual-LLM 6.72B < 7.0B) đã sẵn sàng 100%% Offline trong 'models/'!",
        total_steps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tải đầy đủ mô hình Offline cho A4I_NovaFlare.")
    parser.add_argument("--config", type=str, default="config.yaml", help="File cấu hình YAML.")
    parser.add_argument(
        "--include-hf-bf16",
        action="store_true",
        help="Tải thêm trọng số HF BF16 đầy đủ của Qwen3-4B để chạy vLLM trên Linux A30/L40S.",
    )
    parser.add_argument(
        "--docker-single",
        action="store_true",
        help="Chỉ tải đúng 7 model chạy thực tế trong Docker (5.23B <= 7.0B, bỏ qua Qwen2.5-1.5B thừa).",
    )
    cli_args = parser.parse_args()
    download_all_models(
        config_path=cli_args.config,
        include_hf_bf16=cli_args.include_hf_bf16,
        docker_single=cli_args.docker_single,
    )
