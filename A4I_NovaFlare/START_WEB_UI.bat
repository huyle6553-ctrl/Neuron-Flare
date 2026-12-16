@echo off
chcp 65001 >nul
title A4I NovaFlare — Industrial RAG + 2D MathOCR (5.23B - 100%% Offline)
cd /d "d:\HACKATION\A4I_NovaFlare"

set OFFLINE_MODE=1
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1

echo ========================================================================
echo  KHOI CHAY HE THONG A4I NOVAFLARE (5.23B + 2D MathOCR - 100%% OFFLINE)
echo  Giao dien Web: http://127.0.0.1:8000
echo  (Cho khoang 10-15 giay de nap mo hinh vao GPU, sau do trinh duyet se mo)
echo ========================================================================
echo.

start "" cmd /c "timeout /t 12 /nobreak >nul && start http://127.0.0.1:8000"
".\.venv_gpu\Scripts\python.exe" src\api.py
pause
