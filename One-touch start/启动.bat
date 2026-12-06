@echo off
REM Launch the OOTDiffusion virtual try-on system (one-click start)
REM Delegates to start.ps1, which starts the backend and loads the browser extension
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
