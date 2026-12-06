# 虚拟试穿一键启动：后端 api_server.py + 浏览器自动加载插件
# 由 启动.bat 调用；路径均基于脚本位置相对定位，项目整体移动也不易失效

# 修复控制台中文重复/乱码：强制 UTF-8 输出，与 .bat 中的 chcp 65001 匹配
try {
  [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
  $OutputEncoding = New-Object System.Text.UTF8Encoding($false)
} catch {}

$ErrorActionPreference = "Stop"

$scriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Path
$root       = Split-Path -Parent $scriptDir                       # d:\毕业论文项目
$python     = Join-Path $root "OOTDiffusion\venv\Scripts\python.exe"
$apiServer  = Join-Path $root "Browser extension\api_server.py"
$extDir     = Join-Path $root "Browser extension"
$profileDir = Join-Path $scriptDir ".browser-profile"             # 插件专用浏览器配置（独立，不影响日常浏览器）
$backendUrl = "http://127.0.0.1:8000"
$logOut     = Join-Path $scriptDir "backend.log"                  # 后端标准输出日志
$logErr     = Join-Path $scriptDir "backend.err.log"              # 后端错误日志（崩溃排查看这里）
$pidFile    = Join-Path $scriptDir "backend.pid"                  # 后端 PID（便于停止/排查）

# 国内镜像：首次运行 rembg 需从 HuggingFace 下载 u2net.onnx，默认走镜像避免国内直连失败。
# 仅当用户未在外部设置 HF_ENDPOINT 时才填入，绝不覆盖外部配置（海外用户可预先设为官方/留空）。
if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT = "https://hf-mirror.com" }

function Step($m){ Write-Host "==> $m" -ForegroundColor Cyan }
function Ok($m)  { Write-Host "    [OK] $m" -ForegroundColor Green }
function Warn($m){ Write-Host "    [!]  $m" -ForegroundColor Yellow }
function Fail($m){ Write-Host "    [X]  $m" -ForegroundColor Red; Read-Host "按回车退出"; exit 1 }

# 开启专用浏览器配置的「开发人员模式」：新版 Chrome/Edge 通过 --load-extension 加载未打包扩展
# 也要求开启，否则扩展被禁用并提示“若要使用此扩展，请打开开发人员模式”。写入失败不阻塞启动。
function Enable-DevMode($prefPath) {
  if (-not (Test-Path $prefPath)) { return $false }   # profile 尚未首次生成，跳过
  try {
    Copy-Item $prefPath "$prefPath.bak" -Force         # 备份，写入异常可恢复
    $j = Get-Content $prefPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $j.extensions)    { $j | Add-Member -NotePropertyName extensions -NotePropertyValue ([pscustomobject]@{}) -Force }
    if (-not $j.extensions.ui) { $j.extensions | Add-Member -NotePropertyName ui -NotePropertyValue ([pscustomobject]@{}) -Force }
    $j.extensions.ui | Add-Member -NotePropertyName developer_mode -NotePropertyValue $true -Force
    $json = $j | ConvertTo-Json -Depth 100 -Compress
    [System.IO.File]::WriteAllText($prefPath, $json, (New-Object System.Text.UTF8Encoding($false)))
    $null = Get-Content $prefPath -Raw -Encoding UTF8 | ConvertFrom-Json   # 写回后仍需可解析
    return $true
  } catch {
    try { if (Test-Path "$prefPath.bak") { Copy-Item "$prefPath.bak" $prefPath -Force } } catch {}
    return $false
  }
}

Write-Host ""
Write-Host "================================================" -ForegroundColor Magenta
Write-Host "     虚拟试穿 OOTDiffusion · 一键启动" -ForegroundColor Magenta
Write-Host "================================================" -ForegroundColor Magenta
Write-Host ""

if (-not (Test-Path $python))    { Fail "找不到 Python 环境: $python" }
if (-not (Test-Path $apiServer)) { Fail "找不到后端脚本: $apiServer" }
if (-not (Test-Path $extDir))    { Fail "找不到插件目录: $extDir" }

# ---- 1. 检测后端是否已在运行，避免重复启动 ----
$backendRunning = $false
try {
  $r = Invoke-WebRequest -Uri "$backendUrl/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
  if ($r.StatusCode -eq 200) { $backendRunning = $true }
} catch {}

$proc = $null
if ($backendRunning) {
  Warn "后端已在运行（端口 8000），跳过启动。"
} else {
  Step "启动后端推理服务 (api_server.py)..."
  # 日志重定向到文件（启动失败/崩溃可回溯）；-PassThru 拿到进程对象用于 PID 管理与早失败检测
  $proc = Start-Process -FilePath $python -ArgumentList "`"$apiServer`"" -WorkingDirectory $root `
    -RedirectStandardOutput $logOut -RedirectStandardError $logErr `
    -PassThru -WindowStyle Hidden
  $proc.Id | Out-File -FilePath $pidFile -Encoding ascii
  Ok "后端进程已启动 PID=$($proc.Id)，日志输出到: $logOut"
  Start-Sleep -Milliseconds 500
}

# ---- 2. 轮询等待后端就绪（早失败：进程若已退出则立即报错并展示日志尾部）----
Step "等待后端就绪..."
$ready = $backendRunning
for ($i = 0; $i -lt 90; $i++) {
  if ($ready) { break }
  if ($proc -and $proc.HasExited) {
    $tail = Get-Content $logErr -Tail 25 -ErrorAction SilentlyContinue
    if (-not $tail) { $tail = Get-Content $logOut -Tail 25 -ErrorAction SilentlyContinue }
    Fail "后端启动失败（进程已退出，PID=$($proc.Id)，退出码=$($proc.ExitCode)）。日志尾部:`n$($tail -join "`n")"
  }
  try {
    $r = Invoke-WebRequest -Uri "$backendUrl/health" -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
    if ($r.StatusCode -eq 200) { $ready = $true; break }
  } catch {}
  Start-Sleep -Milliseconds 800
}
if ($ready) { Ok "后端已就绪  $backendUrl/health" }
else { Warn "后端尚未就绪（可能仍在加载模型），仍继续启动浏览器。可查看日志: $logOut" }

# ---- 3. 查找浏览器：先扫注册表 App Paths（能发现搜狗/联想等定制浏览器），再兜底常见路径 ----
Step "查找浏览器..."
$browser = $null
# 按优先级列出的浏览器 exe 名（均为 Chromium 内核，支持加载扩展）
$browserNames = @("chrome.exe","msedge.exe","SLBrowser.exe","brave.exe","360chrome.exe","QQBrowser.exe","SogouExplorer.exe")
foreach ($name in $browserNames) {
  foreach ($hive in @("HKLM","HKCU")) {
    $key = "$hive`:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\$name"
    $val = (Get-ItemProperty $key -ErrorAction SilentlyContinue).'(default)'
    if ($val -and (Test-Path $val)) { $browser = $val; break }
  }
  if ($browser) { break }
}
# 兜底：硬编码常见安装路径（不依赖可能异常的环境变量）
if (-not $browser) {
  $fallbacks = @(
    "C:\Program Files\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe",
    "C:\Program Files (x86)\Lenovo\SLBrowser\SLBrowser.exe",
    "$env:LOCALAPPDATA\Lenovo\SLBrowser\SLBrowser.exe",
    "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "C:\Program Files\Microsoft\Edge\Application\msedge.exe"
  )
  foreach ($f in $fallbacks) { if (Test-Path $f) { $browser = $f; break } }
}
if (-not $browser) { Fail "未找到可用浏览器。请安装 Chrome / Edge / 搜狗 / Brave / 360 / QQ 任一 Chromium 内核浏览器后再运行。" }
Ok "使用浏览器: $browser"

if (-not (Test-Path $profileDir)) { New-Item -ItemType Directory -Path $profileDir -Force | Out-Null }

# ---- 3.5 开启浏览器「开发人员模式」（未打包扩展必需，写在浏览器启动前以免 profile 被锁）----
$prefFile = Join-Path $profileDir "Default\Preferences"
if (Enable-DevMode $prefFile) {
  Ok "已开启浏览器开发人员模式，扩展将自动加载启用"
} else {
  Warn "未能自动开启开发人员模式：若扩展被禁用，请在 edge://extensions（或 chrome://extensions）左下角手动打开「开发人员模式」开关。"
}

# ---- 4. 启动浏览器并自动加载插件 ----
Step "启动浏览器并加载插件..."
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $browser
$psi.Arguments = '--load-extension="' + $extDir + '" --user-data-dir="' + $profileDir + '" "' + "$backendUrl/docs" + '"'
$psi.UseShellExecute = $false
[System.Diagnostics.Process]::Start($psi) | Out-Null
Ok "浏览器已启动，插件已自动加载（独立配置，不影响你日常使用的浏览器）"

Write-Host ""
Write-Host "使用方法：" -ForegroundColor Magenta
Write-Host "  1. 浏览器中点工具栏的 🎽 图标（看不到就点拼图图标固定）"
Write-Host "  2. 上传 模特图 + 服装图 -> 生成试穿效果"
Write-Host "  3. 或在网页右键图片 -> 用此图作为服装试穿"
Write-Host ""
Write-Host "提示：首次生成需加载模型约 30-60 秒，请耐心等待。" -ForegroundColor Yellow
Write-Host ""
Read-Host "按回车关闭此窗口（后端会继续在后台运行）"
