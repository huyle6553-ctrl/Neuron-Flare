<#
.SYNOPSIS
  Script 1-Click Đóng Gói & Kiểm Chứng Docker 100% Offline trên Windows Docker Desktop (WSL2 + GPU).
.EXAMPLE
  .\scripts\build_docker_packages.ps1 -Target llama
  .\scripts\build_docker_packages.ps1 -Target vllm -ExportTar
#>
param(
    [ValidateSet("llama", "vllm")]
    [string]$Target = "llama",
    [switch]$ExportTar
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Error "Chưa cài đặt Docker Desktop trên máy Windows này. Hãy cài Docker Desktop (WSL2 + NVIDIA GPU) hoặc chạy scripts/build_docker_packages.sh trên máy Linux A30/L40S."
    exit 1
}

$py = ".\.venv_gpu\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "=== [1/3] Kiểm toán tuân thủ <= 7.0B & 0 Cloud API ===" -ForegroundColor Cyan
& $py scripts\verify_compliance.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Target -eq "vllm") {
    $hfDir = "models\qwen3-4b-instruct-2507-hf"
    if (-not (Test-Path "$hfDir\*.safetensors")) {
        Write-Host "[THÔNG BÁO] Chưa có trọng số HF BF16 -> Đang tải Qwen/Qwen3-4B-Instruct-2507..." -ForegroundColor Yellow
        & $py scripts\download_models.py --include-hf-bf16
    }
    $image = "ai4industry-novaflare:vllm"
    $dockerfile = "Dockerfile.vllm"
} else {
    $image = "ai4industry-novaflare:2026"
    $dockerfile = "Dockerfile"
}

Write-Host "=== [2/3] Build Docker Image '$image' từ '$dockerfile' ===" -ForegroundColor Cyan
docker build -f $dockerfile -t $image .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "=== [3/3] Kiểm thử khóa mạng (--network none) bên trong Container ===" -ForegroundColor Cyan
docker run --rm --gpus all --network none $image python scripts/check_hardware_profile.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($ExportTar) {
    $tarName = "ai4industry-novaflare-$Target.tar"
    Write-Host "=== Xuất file offline '$tarName' ===" -ForegroundColor Cyan
    docker save -o $tarName $image
    Write-Host "[OK] Đã xuất: $tarName" -ForegroundColor Green
}

Write-Host "[HOÀN TẤT] Container '$image' đã sẵn sàng chạy 100% Offline!" -ForegroundColor Green
