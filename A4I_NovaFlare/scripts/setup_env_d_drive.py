"""
Script: scripts/setup_env_d_drive.py
------------------------------------
Thiết lập môi trường Python 3.12 hỗ trợ đầy đủ CUDA 12.4 cho cả PyTorch và llama-cpp-python.
RÀNG BUỘC CỨNG: Toàn bộ file cài đặt, cache, trình thông dịch Python 3.12 và thư mục tạm (TEMP/TMP)
đều nằm gọn 100% bên trong `d:\\A4I_NovaFlare`, TUYỆT ĐỐI KHÔNG ghi sang ổ C:.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT_ROOT / ".cache"
TMP_DIR = CACHE_ROOT / "tmp"
PIP_CACHE = CACHE_ROOT / "pip"
UV_CACHE = CACHE_ROOT / "uv"
PY312_STORE = CACHE_ROOT / "python312"
GPU_VENV = PROJECT_ROOT / ".venv_gpu"

for folder in (TMP_DIR, PIP_CACHE, UV_CACHE, PY312_STORE):
    folder.mkdir(parents=True, exist_ok=True)

# Khóa cứng mọi biến môi trường đường dẫn tạm & cache vào trong thư mục dự án trên ổ D:
ENV = os.environ.copy()
ENV.update(
    {
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "TMPDIR": str(TMP_DIR),
        "PIP_CACHE_DIR": str(PIP_CACHE),
        "UV_CACHE_DIR": str(UV_CACHE),
        "UV_PYTHON_INSTALL_DIR": str(PY312_STORE),
        "HF_HOME": str(PROJECT_ROOT / "models" / "hf_cache"),
        "PYTHONUTF8": "1",
    }
)


def run_step(cmd: list[str], desc: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"\n>>> [SETUP] {desc}")
    print("    CMD:", " ".join(cmd))
    return subprocess.run(cmd, env=ENV, cwd=str(PROJECT_ROOT), check=check)


def main() -> None:
    bootstrap_pip = PROJECT_ROOT / ".venv" / "Scripts" / "pip.exe"
    uv_exe = PROJECT_ROOT / ".venv" / "Scripts" / "uv.exe"

    # 1. Cài công cụ uv gọn nhẹ ngay trong d:\A4I_NovaFlare\.venv
    if not uv_exe.exists():
        run_step(
            [str(bootstrap_pip), "install", "--no-cache-dir", "uv"],
            "Cài đặt uv bên trong d:\\A4I_NovaFlare\\.venv",
        )

    # 2. Dùng uv tải Python 3.12 lưu vào d:\A4I_NovaFlare\.cache\python312 và tạo .venv_gpu
    venv_py = GPU_VENV / "Scripts" / "python.exe"
    venv_pip = GPU_VENV / "Scripts" / "pip.exe"
    if not venv_py.exists():
        run_step(
            [str(uv_exe), "venv", "--seed", "--python", "3.12", str(GPU_VENV)],
            "Khởi tạo môi trường Python 3.12 (.venv_gpu) trên ổ D:",
        )

    # 3. Cài đặt PyTorch hỗ trợ CUDA 12.4
    run_step(
        [
            str(uv_exe),
            "pip",
            "install",
            "--python",
            str(venv_py),
            "torch",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ],
        "Cài đặt PyTorch CUDA 12.4 vào .venv_gpu",
    )

    # 4. Cài đặt llama-cpp-python bản prebuilt CUDA 12.4 chuẩn AVX2 cho Windows (Python 3.12)
    cuda_wheels_installed = False
    try:
        from scripts.fix_llama_avx2_cuda import find_jamepeng_avx2_cu124_wheel

        avx2_url = find_jamepeng_avx2_cu124_wheel()
        if avx2_url:
            res_avx2 = run_step(
                [str(venv_pip), "install", "--no-cache-dir", avx2_url],
                "Cài đặt wheel CUDA AVX2 (tương thích Intel Gen 12/13/14 + AMD)",
                check=False,
            )
            if res_avx2.returncode == 0:
                cuda_wheels_installed = True
    except Exception:
        pass

    if not cuda_wheels_installed:
        for cu_tag in ("cu124", "cu123", "cu122", "cu121"):
            res = run_step(
                [
                    str(venv_pip),
                    "install",
                    "llama-cpp-python==0.3.4",
                    "--extra-index-url",
                    f"https://abetlen.github.io/llama-cpp-python/whl/{cu_tag}",
                    "--only-binary=:all:",
                    "--no-cache-dir",
                ],
                f"Thử cài đặt wheel CUDA ({cu_tag}) cho llama-cpp-python",
                check=False,
            )
            if res.returncode == 0:
                cuda_wheels_installed = True
                print(f"    [OK] Đã cài thành công llama-cpp-python ({cu_tag})!")
                break

    if not cuda_wheels_installed:
        print("    [WARN] Không tìm thấy wheel CUDA trên index abetlen, cài bản binary tiêu chuẩn...")
        run_step(
            [str(venv_pip), "install", "llama-cpp-python", "--only-binary=:all:", "--no-cache-dir"],
            "Cài đặt llama-cpp-python binary fallback",
        )

    # 5. Cài toàn bộ các thư viện RAG, OCR, FastAPI, Testing
    packages = [
        "PyYAML>=6.0.1",
        "tqdm>=4.66.0",
        "numpy>=1.26.0,<2.1.0",
        "PyMuPDF>=1.24.0",
        "pypdf>=4.2.0",
        "python-docx>=1.1.2",
        "rapidocr-onnxruntime>=1.3.20",
        "opencv-python-headless>=4.9.0",
        "faiss-cpu>=1.8.0",
        "rank-bm25>=0.2.2",
        "transformers>=4.44.0",
        "sentence-transformers>=3.1.0",
        "huggingface-hub>=0.25.0",
        "safetensors>=0.4.4",
        "nvidia-ml-py>=12.535.133",
        "fastapi>=0.115.0",
        "uvicorn>=0.30.0",
        "python-multipart>=0.0.9",
        "httpx>=0.27.0",
        "pytest>=8.2.0",
    ]
    run_step(
        [str(uv_exe), "pip", "install", "--python", str(venv_py), *packages],
        "Cài đặt toàn bộ thư viện RAG, OCR, FastAPI & Kiểm thử",
    )

    # 6. Dọn sạch bộ nhớ đệm tải về để tiết kiệm dung lượng đĩa D:
    for cache_sub in (TMP_DIR, PIP_CACHE, UV_CACHE):
        shutil.rmtree(cache_sub, ignore_errors=True)
        cache_sub.mkdir(parents=True, exist_ok=True)

    # 7. Kiểm tra xác nhận GPU CUDA cho cả PyTorch và llama-cpp-python
    verify_code = (
        "import torch, llama_cpp, faiss; "
        "print('PyTorch version:', torch.__version__, '| CUDA available:', torch.cuda.is_available()); "
        "print('GPU Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); "
        "print('llama.cpp GPU Offload:', llama_cpp.llama_supports_gpu_offload())"
    )
    run_step([str(venv_py), "-c", verify_code], "Kiểm chứng nhận diện GPU CUDA (Gate 0)")
    print("\n=== HOÀN TẤT CÀI ĐẶT MÔI TRƯỜNG TRÊN D:\\A4I_NovaFlare\\.venv_gpu ===")


if __name__ == "__main__":
    main()
