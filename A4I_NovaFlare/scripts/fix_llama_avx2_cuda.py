"""
Script: scripts/fix_llama_avx2_cuda.py
--------------------------------------
Thay thế wheel `llama-cpp-python` biên dịch nhầm AVX-512 bằng bản wheel CUDA 12.4 chuẩn AVX2
tương thích 100% với CPU Intel Gen 12/13/14 (P-core/E-core) + GPU NVIDIA RTX 4050 trên ổ D:.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"
PIP_CACHE = PROJECT_ROOT / ".cache" / "pip"
VENV_PY = PROJECT_ROOT / ".venv_gpu" / "Scripts" / "python.exe"
VENV_PIP = PROJECT_ROOT / ".venv_gpu" / "Scripts" / "pip.exe"
MODEL_PATH = PROJECT_ROOT / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"

ENV = os.environ.copy()
ENV.update(
    {
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "PIP_CACHE_DIR": str(PIP_CACHE),
        "PYTHONUTF8": "1",
    }
)


def test_llama_init() -> bool:
    code = (
        "import torch; from llama_cpp import Llama; "
        f"m = Llama(model_path=r'{MODEL_PATH}', n_gpu_layers=-1, n_ctx=512, verbose=False); "
        "r = m.create_chat_completion(messages=[{'role':'user','content':'1+1=?'}], max_tokens=5); "
        "print('TEST_OK:', r['choices'][0]['message']['content']); m.close()"
    )
    res = subprocess.run([str(VENV_PY), "-c", code], env=ENV)
    return res.returncode == 0


def find_jamepeng_avx2_cu124_wheel() -> str | None:
    """Tìm wheel Windows cp312 CUDA 12.4 chuẩn AVX2 trên kho phát hành JamePeng/llama-cpp-python."""
    api_url = "https://api.github.com/repos/JamePeng/llama-cpp-python/releases?per_page=25"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        for rel in releases:
            for asset in rel.get("assets", []):
                name = asset.get("name", "").lower()
                if (
                    "cp312" in name
                    and "win_amd64" in name
                    and ("cu124" in name or "cu122" in name or "cu121" in name)
                    and "avx512" not in name
                ):
                    return asset["browser_download_url"]
    except Exception as err:
        print("Không truy vấn được GitHub API JamePeng:", err)
    return None


def main() -> None:
    # 1. Ưu tiên kiểm tra wheel CUDA + AVX2 chuyên biệt từ JamePeng Releases
    wheel_url = find_jamepeng_avx2_cu124_wheel()
    candidates: list[list[str]] = []
    if wheel_url:
        print("Tìm thấy wheel AVX2 CUDA chuyên biệt:", wheel_url)
        candidates.append(
            [str(VENV_PIP), "install", "--force-reinstall", "--no-deps", "--no-cache-dir", wheel_url]
        )

    # 2. Dự phòng các bản ổn định trên index abetlen được biên dịch chuẩn AVX2 (trước bản 0.3.37)
    for ver in ("0.3.4", "0.3.2", "0.2.90"):
        candidates.append(
            [
                str(VENV_PIP),
                "install",
                f"llama-cpp-python=={ver}",
                "--extra-index-url",
                "https://abetlen.github.io/llama-cpp-python/whl/cu124",
                "--only-binary=:all:",
                "--force-reinstall",
                "--no-deps",
                "--no-cache-dir",
            ]
        )

    for cmd in candidates:
        print("\n>>> Đang thử cài đặt:", " ".join(cmd))
        res = subprocess.run(cmd, env=ENV)
        if res.returncode == 0 and test_llama_init():
            print("\n=== KHỞI TẠO & SUY LUẬN GPU THÀNH CÔNG 100% VỚI BẢN AVX2 + CUDA! ===")
            shutil.rmtree(TMP_DIR, ignore_errors=True)
            TMP_DIR.mkdir(parents=True, exist_ok=True)
            return

    raise RuntimeError("Không tìm được bản wheel AVX2 tương thích!")


if __name__ == "__main__":
    main()
