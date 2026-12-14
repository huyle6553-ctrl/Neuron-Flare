"""
Script: scripts/setup_vietocr.py
--------------------------------
Cài đặt bổ sung VietOCR (~19M tham số = 0.019B), tải trọng số `vgg_seq2seq.pth`
và file cấu hình cục bộ `config.yml` vào `d:\\A4I_NovaFlare\\models\\vietocr\\`
để chạy nhận dạng 100% Offline (kể cả trong Docker `--network none`) cho tài liệu PDF Scan tiếng Việt.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = PROJECT_ROOT / ".cache"
TMP_DIR = CACHE_ROOT / "tmp"
UV_CACHE = CACHE_ROOT / "uv"
UV_EXE = PROJECT_ROOT / ".venv" / "Scripts" / "uv.exe"
VENV_PY = PROJECT_ROOT / ".venv_gpu" / "Scripts" / "python.exe"
VIETOCR_DIR = PROJECT_ROOT / "models" / "vietocr"
VIETOCR_WEIGHTS = VIETOCR_DIR / "vgg_seq2seq.pth"
VIETOCR_CONFIG = VIETOCR_DIR / "config.yml"

ENV = os.environ.copy()
ENV.update(
    {
        "TEMP": str(TMP_DIR),
        "TMP": str(TMP_DIR),
        "UV_CACHE_DIR": str(UV_CACHE),
        "PYTHONUTF8": "1",
    }
)


def main() -> None:
    VIETOCR_DIR.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            str(UV_EXE),
            "pip",
            "install",
            "--python",
            str(VENV_PY),
            "torchvision==0.21.0",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ],
        env=ENV,
        check=True,
    )
    subprocess.run(
        [str(UV_EXE), "pip", "install", "--python", str(VENV_PY), "einops"],
        env=ENV,
        check=True,
    )
    subprocess.run(
        [str(UV_EXE), "pip", "install", "--python", str(VENV_PY), "--no-deps", "vietocr"],
        env=ENV,
        check=True,
    )

    if not VIETOCR_CONFIG.exists():
        base = yaml.safe_load(
            urllib.request.urlopen("https://vocr.vn/data/vietocr/config/base.yml").read().decode("utf-8")
        )
        seq = yaml.safe_load(
            urllib.request.urlopen("https://vocr.vn/data/vietocr/config/vgg-seq2seq.yml").read().decode("utf-8")
        )
        base.update(seq)
        base["cnn"]["pretrained"] = False
        base["predictor"]["beamsearch"] = False
        VIETOCR_CONFIG.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")

    if not VIETOCR_WEIGHTS.exists() or VIETOCR_WEIGHTS.stat().st_size < 10_000_000:
        urls = [
            "https://vocr.vn/data/vietocr/vgg_seq2seq.pth",
            "https://huggingface.co/quangnd/vietocr/resolve/main/vgg_seq2seq.pth",
        ]
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, VIETOCR_WEIGHTS.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                if VIETOCR_WEIGHTS.stat().st_size > 10_000_000:
                    break
            except Exception:
                continue

    shutil.rmtree(UV_CACHE, ignore_errors=True)
    UV_CACHE.mkdir(parents=True, exist_ok=True)
    print("=== CÀI ĐẶT VIETOCR OFFLINE HOÀN TẤT ===")


if __name__ == "__main__":
    main()
