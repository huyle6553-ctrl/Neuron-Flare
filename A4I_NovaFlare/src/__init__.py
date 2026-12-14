"""
Gói mã nguồn chính cho hệ thống RAG + LLM Offline (AI4Industry Challenge 2026).
Đảm bảo toàn bộ bộ nhớ đệm (HuggingFace, PyTorch, TMP) đều nằm gọn bên trong thư mục dự án
trên ổ D:, tuyệt đối không chiếm dung lượng ổ C:.
"""

from __future__ import annotations

import logging
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import yaml

# Thư mục gốc của dự án (d:\A4I_NovaFlare hoặc /app trong Docker)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Khóa cứng mọi thư mục cache/temp vào bên trong thư mục dự án (không ghi ra ổ C:)
_LOCAL_CACHE = PROJECT_ROOT / ".cache"
_LOCAL_TMP = _LOCAL_CACHE / "tmp"
_LOCAL_HF = PROJECT_ROOT / "models" / "hf_cache"
for _d in (_LOCAL_TMP, _LOCAL_HF):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(_LOCAL_HF))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_LOCAL_HF))
os.environ.setdefault("TORCH_HOME", str(_LOCAL_CACHE / "torch"))
os.environ.setdefault("TEMP", str(_LOCAL_TMP))
os.environ.setdefault("TMP", str(_LOCAL_TMP))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Khởi tạo logger định dạng thống nhất cho toàn dự án."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Chuyển đổi đường dẫn tương đối (tính từ thư mục gốc dự án) sang đường dẫn tuyệt đối."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def is_offline_mode(config: Dict[str, Any]) -> bool:
    """Kiểm tra hệ thống có đang được ép chạy ở chế độ 100% Offline hay không."""
    env_offline = os.environ.get("OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes"}
    hf_offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    cfg_offline = bool(config.get("runtime", {}).get("offline_mode", False))
    return env_offline or hf_offline or cfg_offline


def apply_runtime_env(config: Dict[str, Any]) -> bool:
    """Áp dụng các biến môi trường cần thiết cho chế độ Offline."""
    offline = is_offline_mode(config)
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    return offline


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Đọc và kiểm tra tính hợp lệ của file cấu hình YAML."""
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {resolved}")

    with resolved.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Nội dung file cấu hình không hợp lệ: {resolved}")

    apply_runtime_env(config)
    return config


def get_parameter_budget_summary(config: Dict[str, Any]) -> Dict[str, Any]:
    """Tính tổng số tham số của toàn bộ các mô hình trong hệ thống để đối chiếu giới hạn <= 7.0B."""
    models_cfg = config.get("models", {})
    pre_cfg = config.get("preprocessing", {})
    ocr_b = float(pre_cfg.get("ocr_params_billion", 0.019))
    rapid_det_b = float(pre_cfg.get("rapidocr_det_params_billion", 0.002))
    math_ocr_dir = resolve_path(pre_cfg.get("math_ocr_local_dir", "models/math_ocr"))
    math_ocr_present = (math_ocr_dir / "mfd-1.5" / "pix2text-mfd-1.5.onnx").exists()
    mfd_b = float(pre_cfg.get("math_ocr_mfd_params_billion", 0.019)) if math_ocr_present else 0.0
    mfr_b = float(pre_cfg.get("math_ocr_mfr_params_billion", 0.029)) if math_ocr_present else 0.0
    total_ocr_b = round(ocr_b + rapid_det_b + mfd_b + mfr_b, 4)

    emb_b = float(models_cfg.get("embedding", {}).get("params_billion", 0.568))
    rerank_b = float(models_cfg.get("reranker", {}).get("params_billion", 0.568))
    llm_b = float(models_cfg.get("llm", {}).get("params_billion", 4.022))

    verifier_cfg = models_cfg.get("verifier_llm", {})
    verifier_enabled = bool(verifier_cfg.get("enabled", False))
    auto_disable_v = bool(verifier_cfg.get("auto_disable_with_math_ocr", True))
    if verifier_enabled and math_ocr_present and auto_disable_v:
        verifier_enabled = False
    verifier_b = float(verifier_cfg.get("params_billion", 0.0)) if verifier_enabled else 0.0

    total_b = round(total_ocr_b + emb_b + rerank_b + llm_b + verifier_b, 3)
    budget_b = float(config.get("project", {}).get("max_param_budget_billion", 7.0))
    return {
        "ocr_billion": total_ocr_b,
        "vietocr_billion": ocr_b,
        "rapidocr_det_billion": rapid_det_b,
        "math_ocr_2d_present": math_ocr_present,
        "mfd_billion": mfd_b,
        "mfr_billion": mfr_b,
        "embedding_billion": emb_b,
        "reranker_billion": rerank_b,
        "llm_billion": llm_b,
        "verifier_llm_billion": verifier_b,
        "verifier_enabled": verifier_enabled,
        "total_system_billion": total_b,
        "budget_limit_billion": budget_b,
        "within_safe_budget": total_b <= budget_b,
        "within_7b_rule": total_b <= 7.0,
    }


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt phục vụ tìm kiếm gợi ý câu hỏi nhanh (gõ không dấu vẫn khớp)."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


_TOKEN_PATTERN = re.compile(r"[0-9a-zA-ZÀ-ỹ]+(?:[./_-][0-9a-zA-ZÀ-ỹ]+)*", re.UNICODE)


def tokenize_technical_text(text: str) -> List[str]:
    """
    Tách từ phục vụ chỉ mục từ khóa BM25 cho văn bản kỹ thuật tiếng Việt + tiếng Anh.
    Giữ nguyên địa chỉ IP/CIDR (192.168.10.0/24), mã Hex (0x0B), chuẩn (802.1Q, RS-485)
    đồng thời sinh thêm token thành phần con để tăng độ phủ khi truy vấn.
    """
    if not text:
        return []

    lowered = unicodedata.normalize("NFC", text).lower()
    raw_tokens = _TOKEN_PATTERN.findall(lowered)
    expanded_tokens: List[str] = []

    for tok in raw_tokens:
        expanded_tokens.append(tok)
        if any(sep in tok for sep in ("/", "-", "_")):
            sub_parts = [p for p in re.split(r"[/_-]", tok) if len(p) > 1]
            if len(sub_parts) > 1:
                expanded_tokens.extend(sub_parts)

    return expanded_tokens
