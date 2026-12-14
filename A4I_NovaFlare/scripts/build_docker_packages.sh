#!/usr/bin/env bash
# ==============================================================================
# Script 1-Click Đóng Gói & Kiểm Chứng Docker 100% Offline (Linux A30 / L40S)
# Cách dùng:
#   ./scripts/build_docker_packages.sh vllm      # Build bản vLLM BF16 (5.16B cho A30/L40S)
#   ./scripts/build_docker_packages.sh llama     # Build bản Dual-LLM GGUF (6.72B mọi GPU >= 8GB)
#   ./scripts/build_docker_packages.sh vllm save # Build + xuất file .tar.gz mang vào phòng thi
# ==============================================================================
set -euo pipefail

TARGET="${1:-vllm}"
EXPORT_TAR="${2:-}"

if ! command -v docker >/dev/null 2>&1; then
  echo "[LỖI] Không tìm thấy Docker CLI trên máy này. Hãy cài Docker Engine + nvidia-container-toolkit trước."
  exit 1
fi

echo "=== [1/3] Kiểm toán tuân thủ tham số <= 7.0B & 0 Cloud API ==="
python3 scripts/verify_compliance.py

if [[ "$TARGET" == "vllm" ]]; then
  if [[ ! -d "models/qwen3-4b-instruct-2507-hf" ]] || [[ -z "$(ls -A models/qwen3-4b-instruct-2507-hf/*.safetensors 2>/dev/null || true)" ]]; then
    echo "[THÔNG BÁO] Chưa có trọng số HF BF16 -> Tự động tải Qwen/Qwen3-4B-Instruct-2507..."
    python3 scripts/download_models.py --include-hf-bf16
  fi
  IMAGE="ai4industry-novaflare:vllm"
  DOCKERFILE="Dockerfile.vllm"
  SHM_ARGS="--shm-size=8g"
else
  IMAGE="ai4industry-novaflare:2026"
  DOCKERFILE="Dockerfile"
  SHM_ARGS=""
fi

echo "=== [2/3] Build Docker Image '$IMAGE' từ '$DOCKERFILE' ==="
docker build -f "$DOCKERFILE" -t "$IMAGE" .

echo "=== [3/3] Kiểm thử khóa mạng tuyệt đối (--network none) bên trong Container ==="
docker run --rm --gpus all $SHM_ARGS --network none "$IMAGE" python scripts/check_hardware_profile.py
docker run --rm --gpus all $SHM_ARGS --network none "$IMAGE" python scripts/verify_compliance.py

if [[ "$EXPORT_TAR" == "save" ]]; then
  TAR_NAME="ai4industry-novaflare-${TARGET}.tar.gz"
  echo "=== Xuất file offline '$TAR_NAME' ==="
  docker save "$IMAGE" | gzip > "$TAR_NAME"
  echo "[OK] Đã xuất: $TAR_NAME ($(du -h "$TAR_NAME" | cut -f1))"
fi

echo "[HOÀN TẤT] Container '$IMAGE' đã sẵn sàng chạy thi đấu & triển khai doanh nghiệp 100% Offline!"
