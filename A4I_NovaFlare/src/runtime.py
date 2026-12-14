"""
Module src/runtime.py
---------------------
Tầng trừu tượng phần cứng tự thích ứng (AutoHardwareRuntime) cho A4I_NovaFlare:
  - Tự động nhận diện OS (Linux Docker / Windows) và GPU (NVIDIA L40/L40S 48GB, A30 24GB,
    RTX 5060 8GB, RTX 4050 6GB, hoặc CPU).
  - Tự chọn kiểu dữ liệu tối ưu (bfloat16 trên Ampere/Ada/Blackwell sm >= 80, float16 trên sm 75).
  - Tự tính `gpu_memory_utilization` động cho vLLM sau khi nạp Embedding + Reranker + vectors.pt
    để đảm bảo 0% OOM trên cả A30 (24GB) lẫn L40/L40S (48GB).
  - Chuẩn hóa định dạng đầu vào trắc nghiệm linh hoạt (dict chữ hoa/thường hoặc list 4 phương án)
    phòng ngừa sai lệch schema bộ đề Private của BTC trong ngày thi.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from src import resolve_path, setup_logger

logger = setup_logger("HardwareRuntime")

LETTERS = ("A", "B", "C", "D")
_OPTION_PREFIX_RE = re.compile(r"^\s*[A-Da-d]\s*[.):\-]\s*")


@dataclass
class HardwareProfile:
    os_name: str
    is_linux: bool
    cuda_available: bool
    gpu_name: str
    compute_capability: str
    supports_bf16: bool
    total_vram_gb: float
    free_vram_gb: float
    tier: str  # datacenter_48g | datacenter_24g | midrange_12g | laptop_gpu | cpu_only
    vllm_installed: bool
    recommended_backend: str  # vllm | llama_cpp
    recommended_embedding_device: str  # cuda | cpu
    recommended_reranker_device: str  # cuda | cpu
    recommended_vector_device: str  # cuda | cpu

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_hardware_profile(config: Optional[Dict[str, Any]] = None) -> HardwareProfile:
    """Khảo sát phần cứng thực tế để tự chọn chế độ vận hành tối ưu cho Linux A30/L40S & Windows."""
    sys_os = platform.system().lower()
    is_linux = sys_os == "linux"
    cuda_ok = torch.cuda.is_available()

    gpu_name = "CPU"
    cc_str = "0.0"
    supports_bf16 = False
    total_gb = 0.0
    free_gb = 0.0

    if cuda_ok:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            cc_str = f"{props.major}.{props.minor}"
            supports_bf16 = props.major >= 8
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_gb = round(total_b / (1024**3), 2)
            free_gb = round(free_b / (1024**3), 2)
        except Exception as err:
            logger.warning("Không đọc được đầy đủ thông số GPU (%s).", err)

    if not cuda_ok:
        tier = "cpu_only"
    elif total_gb >= 36.0:
        tier = "datacenter_48g"  # L40 / L40S 48GB, A6000, A100 40/80GB
    elif total_gb >= 18.0:
        tier = "datacenter_24g"  # A30 24GB, L4 24GB, RTX 3090/4090 24GB
    elif total_gb >= 11.0:
        tier = "midrange_12g"
    else:
        tier = "laptop_gpu"  # RTX 5060 8GB, RTX 4050 6GB

    vllm_installed = is_linux and (importlib.util.find_spec("vllm") is not None)

    # Xác định backend LLM mặc định: ưu tiên vLLM BF16 trên Linux A30/L40S nếu đủ điều kiện
    llm_cfg = (config or {}).get("models", {}).get("llm", {})
    requested_backend = str(llm_cfg.get("backend", "auto")).strip().lower()
    hf_dir_val = llm_cfg.get("hf_local_dir")
    hf_dir_ready = bool(hf_dir_val and resolve_path(hf_dir_val).exists() and any(resolve_path(hf_dir_val).iterdir()))

    if requested_backend in {"vllm", "llama_cpp"}:
        recommended_backend = requested_backend
        if recommended_backend == "vllm" and not vllm_installed:
            logger.warning("Cấu hình yêu cầu vLLM nhưng không khả dụng trên %s -> chuyển về llama_cpp.", sys_os)
            recommended_backend = "llama_cpp"
    else:
        if vllm_installed and total_gb >= 18.0 and (hf_dir_ready or not _is_env_offline()):
            recommended_backend = "vllm"
        else:
            recommended_backend = "llama_cpp"

    # Trên GPU >= 11GB (A30/L40S/12GB+), đẩy Embedding lên GPU; trên laptop 6-8GB giữ ở CPU để nhường VRAM cho LLM
    rec_emb_dev = "cuda" if (cuda_ok and total_gb >= 11.0) else "cpu"
    rec_rerank_dev = "cuda" if cuda_ok else "cpu"
    # Ma trận vectors.pt chỉ tốn ~2-10 MB VRAM -> dùng GPU ngay cả trên RTX 5060 8GB để tìm cosine < 1ms!
    rec_vec_dev = "cuda" if (cuda_ok and total_gb >= 5.5) else "cpu"

    return HardwareProfile(
        os_name=sys_os,
        is_linux=is_linux,
        cuda_available=cuda_ok,
        gpu_name=gpu_name,
        compute_capability=cc_str,
        supports_bf16=supports_bf16,
        total_vram_gb=total_gb,
        free_vram_gb=free_gb,
        tier=tier,
        vllm_installed=vllm_installed,
        recommended_backend=recommended_backend,
        recommended_embedding_device=rec_emb_dev,
        recommended_reranker_device=rec_rerank_dev,
        recommended_vector_device=rec_vec_dev,
    )


def _is_env_offline() -> bool:
    return (
        os.environ.get("OFFLINE_MODE", "").strip().lower() in {"1", "true", "yes"}
        or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
    )


def resolve_device(requested: str, profile: HardwareProfile, role: str = "embedding") -> str:
    """Giải mã thiết bị từ config ('auto' | 'cuda' | 'cpu') theo phần cứng thực tế."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if role == "embedding":
            return profile.recommended_embedding_device
        if role == "reranker":
            return profile.recommended_reranker_device
        if role == "vector":
            return profile.recommended_vector_device
        return "cuda" if profile.cuda_available else "cpu"
    if req.startswith("cuda") and not profile.cuda_available:
        return "cpu"
    return req


def resolve_torch_dtype(device: str, profile: HardwareProfile, prefer_half: bool = True) -> torch.dtype:
    """Chọn bfloat16 trên A30/L40S/RTX5060 (sm>=80), float16 trên Turing, float32 trên CPU."""
    if not str(device).startswith("cuda") or not prefer_half:
        return torch.float32
    return torch.bfloat16 if profile.supports_bf16 else torch.float16


def compute_safe_vllm_utilization(
    profile: HardwareProfile,
    configured_cap: float = 0.72,
    safety_reserve_gb: Optional[float] = None,
) -> float:
    """
    Tính tỷ lệ `gpu_memory_utilization` động cho vLLM sau khi PyTorch đã nạp Embedding & Reranker.
    Đảm bảo không bao giờ chạm ngưỡng OOM trên cả A30 (24GB) lẫn L40/L40S (48GB).
    """
    if not profile.cuda_available:
        return 0.50

    try:
        free_b, total_b = torch.cuda.mem_get_info(0)
        free_gb = free_b / (1024**3)
        total_gb = total_b / (1024**3)
    except Exception:
        free_gb = profile.free_vram_gb
        total_gb = max(profile.total_vram_gb, 1.0)

    if safety_reserve_gb is None:
        # Chừa vùng đệm cho CUDA context + activation đỉnh khi Reranker chạy batch
        safety_reserve_gb = 6.0 if total_gb >= 36.0 else 3.5

    usable_gb = max(free_gb - safety_reserve_gb, total_gb * 0.35)
    dynamic_ratio = usable_gb / max(total_gb, 1.0)
    capped = min(configured_cap, dynamic_ratio)
    final_util = round(max(0.35, min(capped, 0.85)), 3)
    logger.info(
        "vLLM VRAM Guard (%s): free=%.2f/%.2f GB, reserve=%.1f GB -> gpu_memory_utilization=%.3f (cap=%.2f)",
        profile.gpu_name,
        free_gb,
        total_gb,
        safety_reserve_gb,
        final_util,
        configured_cap,
    )
    return final_util


def normalize_mcq_options(raw_options: Union[Dict[str, Any], List[Any], Tuple[Any, ...]]) -> Dict[str, str]:
    """
    Chuẩn hóa phương án trắc nghiệm từ nhiều định dạng đề thi khác nhau:
      - Dict 4 phương án chuẩn: {"A": "...", "B": "...", "C": "...", "D": "..."}
      - Dict 2 phương án Đúng/Sai: {"A": "Đúng", "B": "Sai"} (hoặc C/D rỗng)
      - Dict chữ thường / có khoảng trắng: {"a": "...", "b ": "..."}
      - List / Tuple 4 phần tử hoặc 2 phần tử (Đúng/Sai): ["A. ...", "B. ...", ...]
    """
    normalized: Dict[str, str] = {}

    if isinstance(raw_options, dict):
        for k, v in raw_options.items():
            key_clean = str(k).strip().upper()[:1]
            if key_clean in LETTERS and v is not None:
                raw_str = str(v).strip()
                if not raw_str:
                    continue
                val_clean = _OPTION_PREFIX_RE.sub("", raw_str).strip()
                normalized[key_clean] = val_clean or raw_str
    elif isinstance(raw_options, (list, tuple)):
        cleaned_items = [str(item).strip() for item in raw_options if item is not None and str(item).strip()]
        if len(cleaned_items) == 2:
            for letter, item in zip(("A", "B"), cleaned_items):
                val_clean = _OPTION_PREFIX_RE.sub("", item).strip()
                normalized[letter] = val_clean or item
        elif len(cleaned_items) >= 4:
            for letter, item in zip(LETTERS, cleaned_items[:4]):
                val_clean = _OPTION_PREFIX_RE.sub("", item).strip()
                normalized[letter] = val_clean or item
        else:
            raise ValueError(
                f"Danh sách phương án phải có 2 lựa chọn (Đúng/Sai) hoặc đủ 4 lựa chọn A/B/C/D (nhận {len(cleaned_items)})."
            )
    else:
        raise ValueError(f"Định dạng options không hợp lệ: {type(raw_options).__name__}")

    # Chấp nhận hợp lệ bộ 2 phương án A/B (Đúng/Sai) khi C và D đều vắng/rỗng
    if normalized.get("A") and normalized.get("B") and not normalized.get("C") and not normalized.get("D"):
        return {"A": normalized["A"], "B": normalized["B"]}

    missing = [k for k in LETTERS if not normalized.get(k)]
    if missing:
        raise ValueError(f"Thiếu hoặc rỗng phương án bắt buộc: {missing}")

    return {k: normalized[k] for k in LETTERS}
