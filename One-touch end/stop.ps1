# 虚拟试穿一键停止：停止后端 api_server / Gradio / 专用浏览器，释放 GPU 显存与端口
# 由 停止.bat 调用；路径均基于脚本位置相对定位，与 One-touch start\start.ps1 对齐
# 停止策略：优先读 One-touch start\backend.pid，再按端口 8000/7860 兜底；
#           浏览器只杀命令行含 .browser-profile 的专用实例，绝不碰你日常使用的浏览器。

# 控制台中文输出：强制 UTF-8，与 停止.bat 中的 chcp 65001 匹配
try {
  [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
  $OutputEncoding = New-Object System.Text.UTF8Encoding($false)
} catch {}

$ErrorActionPreference = "Stop"

$scriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path          # ...\One-touch end
$root       = Split-Path -Parent $scriptDir                             # d:\毕业论文项目
$startDir   = Join-Path $root "One-touch start"
$pidFile    = Join-Path $startDir "backend.pid"                        # 启动脚本写入的后端 PID
$profileDir = Join-Path $startDir ".browser-profile"                   # 专用浏览器配置目录（用于匹配实例）
$targetPorts = @(8000, 7860)                                            # api_server + Gradio

function Step($m){ Write-Host "==> $m" -ForegroundColor Cyan }
function Ok($m)  { Write-Host "    [OK] $m" -ForegroundColor Green }
function Warn($m){ Write-Host "    [!]  $m" -ForegroundColor Yellow }
function Fail($m){ Write-Host "    [X]  $m" -ForegroundColor Red; Read-Host "按回车退出"; exit 1 }

Write-Host ""
Write-Host "================================================" -ForegroundColor Magenta
Write-Host "     虚拟试穿 OOTDiffusion · 一键停止" -ForegroundColor Magenta
Write-Host "================================================" -ForegroundColor Magenta
Write-Host ""

# 取监听指定端口的进程 PID（Get-NetTCPConnection 为主，netstat 兜底）
function Get-PortOwnerPids([int]$port) {
  $result = @()
  try {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction Stop
    foreach ($c in $conns) { if ($c.OwningProcess) { $result += [int]$c.OwningProcess } }
  } catch {
    $pattern = "^\s*TCP\s+\S+:${port}\s+\S+\s+LISTENING\s+(\d+)\s*$"
    foreach ($line in (netstat -ano)) {
      if ($line -match $pattern) { $result += [int]$matches[1] }
    }
  }
  return $result | Select-Object -Unique
}

# 取进程命令行（进程已退出则返回空）
function Get-CmdLine($procId) {
  try { return (Get-CimInstance Win32_Process -Filter "ProcessId=$procId" -ErrorAction Stop).CommandLine }
  catch { return $null }
}

# 终止单个进程（带验证），失败不中断整体流程
function Stop-One($procId, $label) {
  if (-not $procId) { return $false }
  try {
    Stop-Process -Id $procId -Force -ErrorAction Stop
    Start-Sleep -Milliseconds 500
    if (Get-Process -Id $procId -ErrorAction SilentlyContinue) {
      Warn "$label (PID=$procId) 仍未终止，可能需要管理员权限"
      return $false
    }
    Ok "已停止 $label (PID=$procId)"
    return $true
  } catch {
    Warn "$label (PID=$procId) 不存在或已退出"
    return $false
  }
}

$stoppedAny = $false

# ---- 1. 停止后端 api_server：优先 backend.pid ----
Step "停止后端推理服务 (api_server / 端口 8000)..."
if (Test-Path $pidFile) {
  $bp = ((Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) -as [string]).Trim()
  if ($bp -match '^\d+$') {
    $cl = Get-CmdLine $bp
    if ($cl -and $cl -like "*api_server.py*") {
      if (Stop-One $bp "后端 api_server") { $stoppedAny = $true }
    }
  }
}

# ---- 2. 按端口兜底停止 api_server(8000) 与 Gradio(7860) ----
foreach ($port in $targetPorts) {
  foreach ($p in Get-PortOwnerPids $port) {
    $cl = Get-CmdLine $p
    # 只杀本项目的进程（命令行含对应脚本名），避免误伤占用同端口的其它程序
    $isOurs = $false
    if ($port -eq 8000 -and $cl -and $cl -like "*api_server.py*") { $isOurs = $true }
    if ($port -eq 7860 -and $cl -and $cl -like "*gradio_ootd.py*") { $isOurs = $true }
    if ($isOurs) {
      if (Stop-One $p ("项目服务(端口 $port)")) { $stoppedAny = $true }
    } elseif ($cl) {
      Warn "端口 $port 被非本项目进程占用 (PID=$p)，跳过：$($cl.Substring(0,[Math]::Min(80,$cl.Length)))"
    }
  }
}

# ---- 3. 停止专用浏览器（仅匹配 .browser-profile，不碰日常浏览器）----
Step "停止专用浏览器（仅 .browser-profile 实例）..."
$browserProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
  $_.CommandLine -and $_.CommandLine -like "*browser-profile*"
}
if ($browserProcs) {
  foreach ($b in $browserProcs) {
    if (Stop-One $b.ProcessId ("浏览器 " + $b.Name)) { $stoppedAny = $true }
  }
} else {
  Warn "未发现运行中的专用浏览器实例。"
}

# ---- 4. 验证端口释放 ----
Step "验证端口释放..."
Start-Sleep -Seconds 1
$portStillBusy = $false
foreach ($port in $targetPorts) {
  $owners = Get-PortOwnerPids $port
  if ($owners) {
    Warn "端口 $port 仍被占用 (PID=$($owners -join ','))"
    $portStillBusy = $true
  } else {
    Ok "端口 $port 已释放"
  }
}

# ---- 5. 清理 stale PID 文件 + 报告 GPU 显存 ----
if (-not $portStillBusy -and (Test-Path $pidFile)) {
  Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
  Ok "已清理陈旧的 PID 文件: $pidFile"
}
try {
  $gpu = & nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader 2>$null
  if ($gpu) { Ok "GPU 显存现状(已用/空闲): $gpu" }
} catch {}

Write-Host ""
if (-not $stoppedAny) {
  Warn "未发现需要停止的 虚拟试穿 进程（可能已经停止过了）。"
} else {
  Ok "一键停止完成。GPU 显存与端口已释放。"
}
Write-Host "重新启动请双击: One-touch start\启动.bat" -ForegroundColor Cyan
Write-Host ""
Read-Host "按回车关闭此窗口"
