@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
if exist "%~dp0models\hf_cache" set "HF_HUB_CACHE=%~dp0models\hf_cache"

if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" "%~dp0launcher.py"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0launcher.py"
) else (
    echo [LOI] Khong tim thay Python nhung hoac .venv!
)
pause
