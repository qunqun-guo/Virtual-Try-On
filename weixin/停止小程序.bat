@echo off
chcp 936 >nul
setlocal enabledelayedexpansion
title 停止小程序

echo ==========================================================
echo   停止微信小程序服务
echo   后端：Python 推理服务（8100 端口）
echo   前端：微信开发者工具
echo ==========================================================
echo.

rem ==================== 1. 停止后端 ====================
set "KILLED=0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8100" ^| findstr "LISTENING"') do (
  if not defined SEEN_%%p (
    set "SEEN_%%p=1"
    set "PNAME="
    for /f "tokens=1,2 delims=," %%a in ('tasklist /fo csv /nh /fi "PID eq %%p" 2^>nul') do set "PNAME=%%~a"
    if /i "!PNAME!"=="python.exe" (
      taskkill /f /pid %%p >nul 2>&1
      echo   [后端] 已结束 python.exe  PID %%p
      set "KILLED=1"
    ) else (
      echo   [后端] 8100 被 !PNAME! 占用（PID %%p），不是 Python 服务，已跳过
    )
  )
)
if "!KILLED!"=="0" echo   [后端] 8100 端口空闲，无需停止

rem ==================== 2. 停止前端 ====================
echo.
set "DEVFOUND=0"
for /f "tokens=1,2 delims=," %%a in ('tasklist /fo csv /nh ^| findstr /i /c:"微信开发者工具.exe"') do (
  taskkill /f /pid %%~b >nul 2>&1
  set "DEVFOUND=1"
)
if "!DEVFOUND!"=="1" (
  echo   [前端] 已关闭微信开发者工具
) else (
  echo   [前端] 微信开发者工具未在运行
)

rem 清理文件监听辅助进程（主程序退出后可能残留）
for /f "tokens=1,2 delims=," %%a in ('tasklist /fo csv /nh ^| findstr /i /c:"wxfilewatcher"') do (
  taskkill /f /pid %%~b >nul 2>&1
)

rem ==================== 3. 结果校验 ====================
rem 用 ping 实现约 2 秒等待，避免依赖 PATH 里的 timeout 同名命令
ping -n 3 127.0.0.1 >nul 2>&1

echo.
echo ----------------------------------------------------------
netstat -ano | findstr ":8100" | findstr "LISTENING" >nul
if errorlevel 1 (
  echo   [完成] 8100 端口已释放
) else (
  echo   [警告] 8100 仍被占用，可能有其他程序在监听，请稍后重试
)

netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if not errorlevel 1 echo   [提示] 插件后端仍在运行（8000），它不属于小程序，未处理

echo.
echo 按任意键关闭本窗口...
pause >nul
