@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if exist "%~dp0start.bat.pending" (
    move /y "%~dp0start.bat.pending" "%~dp0start.bat" >nul 2>&1
)

if /i "%~1"=="--console" (
    call "%~dp0start-console.bat"
    exit /b %ERRORLEVEL%
)

if exist "%~dp0VieNeu-TTS Pro.vbs" (
    start "" wscript.exe "%~dp0VieNeu-TTS Pro.vbs"
    exit /b 0
)

call "%~dp0start-console.bat"
