# ==============================================================================
# DOCKERFILE — BẢN ĐA NĂNG GGUF + 2D MATHOCR (~5.23B <= 7.0B) 100% OFFLINE
# Tương thích mọi GPU NVIDIA từ 8GB -> 48GB (Windows Docker Desktop & Linux Server)
# Chỉ COPY đúng các mô hình chạy thực tế (tuyệt đối không lẫn trọng số thừa!)
# Để build bản vLLM BF16 tốc độ cao cho A30/L40S (~5.23B), xem `Dockerfile.vllm`
# Cuộc thi: AI4Industry Challenge 2026 — Đội NovaFlare
# ==============================================================================

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=5

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    build-essential \
    cmake \
    ninja-build \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip setuptools wheel
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

COPY requirements.txt /tmp/requirements.txt
RUN pip install --prefer-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 || \
    (LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LIBRARY_PATH \
     CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75;80;86;89 -DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs" \
     FORCE_CMAKE=1 \
     MAX_JOBS=4 \
     pip install llama-cpp-python --no-binary llama-cpp-python)

RUN grep -Ev "^(llama-cpp-python|torch)" /tmp/requirements.txt > /tmp/requirements_docker.txt \
    && pip install -r /tmp/requirements_docker.txt \
    && pip install --no-deps vietocr


FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64" \
    OFFLINE_MODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    NOVAFLARE_READONLY=1 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

COPY config.yaml /app/config.yaml
COPY src/ /app/src/
COPY web/ /app/web/
COPY scripts/ /app/scripts/
COPY tests/ /app/tests/
COPY training/ /app/training/
COPY data/ /app/data/
COPY vector_store/ /app/vector_store/

# Chỉ COPY chính xác các mô hình chạy thực tế + OCR 2D Toán học (~5.23B <= 7.0B, 0 file thừa!)
COPY models/bge-m3/ /app/models/bge-m3/
COPY models/bge-reranker-v2-m3/ /app/models/bge-reranker-v2-m3/
COPY models/vietocr/ /app/models/vietocr/
COPY models/math_ocr/ /app/models/math_ocr/
COPY models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf /app/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf

RUN mkdir -p /app/data_train /app/submissions /app/models/hf_cache \
    && python -m compileall -q -f /app/src /app/scripts

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5)" || exit 1

# Mặc định mở Giao diện Web 5 Tab + REST API 100% Offline tại cổng 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
