@echo off
REM One-click stop for OOTDiffusion (calls stop.ps1). Keep this file ASCII-only.
chcp 65001 >nul
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop.ps1"
