@echo off
chcp 936 >nul
setlocal
title 微信小程序后端 8100

rem 切到脚本所在目录，保证双击后路径与预期一致
cd /d "%~dp0"

set "PY=%~dp0..\OOTDiffusion\venv\Scripts\python.exe"
set "APP=%~dp0server\mini_api.py"
rem 真机预览需要局域网访问时，取消下一行注释（会暴露到局域网，且无鉴权）
rem set "MINI_API_HOST=0.0.0.0"
set "DEVTOOLS=D:/微信小程序开发/微信web开发者工具/微信开发者工具.exe"

echo ==========================================================
echo   微信小程序后端（适配层）
echo   地址： http://127.0.0.1:8100
echo   文档： http://127.0.0.1:8100/docs
echo   首次推理需加载模型 2-4 分钟，之后单次 30-60 秒
echo   关闭本窗口即停止服务
echo ==========================================================
echo.

if not exist "%PY%" (
  echo [错误] 找不到虚拟环境解释器：
  echo        %PY%
  echo   请确认 OOTDiffusion\venv 存在。
  echo.
  pause
  exit /b 1
)

netstat -ano | findstr ":8100" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [提示] 8100 端口已被占用，后端可能已在运行。
  echo        如需重启，请先关闭已有的后端窗口。
  echo.
  pause
  exit /b 0
)

if exist "%DEVTOOLS%" (
  echo 正在打开微信开发者工具...
  start "" "%DEVTOOLS%"
  echo 提示：在项目列表里双击 virtual-tryon-miniprogram 进入项目。
  echo.
)

echo 正在启动后端，就绪后可访问 http://127.0.0.1:8100/docs 自检
echo.

"%PY%" "%APP%"

echo.
echo 服务已退出，退出码 %errorlevel%
pause
