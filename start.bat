@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
if exist "%~dp0models\hf_cache" set "HF_HUB_CACHE=%~dp0models\hf_cache"
set "VIENEU_LAUNCHED_BY_BAT=1"
set "VIENEU_SUPERVISED=1"
set "VIENEU_IS_RESTART=0"

:run
if exist "%~dp0start.bat.pending" (
    move /y "%~dp0start.bat.pending" "%~dp0start.bat" >nul 2>&1
)

if exist "%~dp0python\python.exe" (
    "%~dp0python\python.exe" "%~dp0launcher.py"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0launcher.py"
) else (
    echo [LOI] Khong tim thay Python nhung hoac .venv!
    pause
    exit /b 1
)

if "%ERRORLEVEL%"=="42" (
    echo.
    echo [VieNeu-TTS] Da cap nhat xong — dang tu dong khoi dong lai phan mem...
    set "VIENEU_IS_RESTART=1"
    timeout /t 2 /nobreak >nul
    goto :run
)

pause
