# Bản demo công khai qua Cloudflare Quick Tunnel (p11). Người dùng tự chạy — script mở máy này ra Internet qua một địa chỉ
# https://<ngẫu-nhiên>.trycloudflare.com, ai có link đều vào được, tắt bằng Ctrl+C (tắt cả Streamlit lẫn đường hầm).
#   powershell -ExecutionPolicy Bypass -File scripts\windows\public_demo.ps1                   # demo + đường hầm
#   powershell -ExecutionPolicy Bypass -File scripts\windows\public_demo.ps1 -NoTunnel         # chỉ chạy bản demo an toàn trên máy
# Cần cloudflared (không cần tài khoản Cloudflare): `winget install --id Cloudflare.cloudflared`, hoặc tải
# https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe rồi truyền -Cloudflared <đường dẫn>.
#
# An toàn cho người lạ (giả định A84):
#  - Chạy trên BẢN SAO DB trong %TEMP% → nút "Chạy khuyến nghị"/"Phê duyệt" của khách không ghi vào DB thật.
#  - JEV_BUDGET_USD=0 → Jev không thể gọi (settings jev.mode vẫn OFF).
#  - ASSISTANT_BUDGET_USD = -AssistantBudget (mặc định 0,3 USD, tính riêng trên bản sao) → trợ lý tự chuyển sang câu trả lời mẫu khi hết;
#    -NoAssistantKey để không dùng khoá OpenRouter (chỉ câu trả lời mẫu, 0 USD).
#  - Khoá chỉ nằm trong biến môi trường của tiến trình Streamlit, không hiện trên trang/log.
param(
    [int]$Port = 8600,
    [double]$AssistantBudget = 0.3,
    [string]$Python = "$env:USERPROFILE\.venvs\dss_vn30\Scripts\python.exe",
    [string]$Cloudflared = "",
    [switch]$NoTunnel,
    [switch]$NoAssistantKey
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
if (-not (Test-Path $Python)) { throw "không thấy python: $Python (dùng -Python <đường dẫn>)" }

# 1. Bản sao DB (xoá WAL cũ của bản sao trước: WAL lệch bản sao mới làm DuckDB báo lỗi checkpoint)
$db = Join-Path $env:TEMP "dss_public_demo.duckdb"
Remove-Item "$db", "$db.wal" -ErrorAction SilentlyContinue
Copy-Item (Join-Path $Root "data\dss_vn30.duckdb") $db
"bản sao DB: $db"

# 2. Streamlit (ẩn) với biến môi trường an toàn; biến đã đặt không bị .env ghi đè (app.config.load_env dùng setdefault)
$env:PYTHONPATH = $Root
$env:PYTHONIOENCODING = "utf-8"
$env:DUCKDB_PATH = $db
$env:JEV_BUDGET_USD = "0"
$env:ASSISTANT_BUDGET_USD = [string]$AssistantBudget
$env:DSS_DEMO_HOLDINGS = "FPT:1000,VCB:800,HPG:3000"
if ($NoAssistantKey) { $env:OPENROUTER_API_KEY = "" }
$log = Join-Path $Root "runs\public_demo_streamlit.log"
$st = Start-Process -FilePath $Python -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
    -ArgumentList "-m", "streamlit", "run", "app/ui/Home.py", "--server.port", "$Port", "--server.headless", "true", `
                  "--browser.gatherUsageStats", "false" -RedirectStandardOutput $log -RedirectStandardError "$log.err"
$ok = $false
foreach ($i in 1..60) {
    Start-Sleep -Seconds 1
    try { if ((Invoke-WebRequest "http://localhost:$Port/_stcore/health" -UseBasicParsing -TimeoutSec 2).Content -match "ok") { $ok = $true; break } } catch {}
}
if (-not $ok) { Stop-Process -Id $st.Id -Force -ErrorAction SilentlyContinue; throw "Streamlit không lên ở cổng $Port (xem $log.err)" }
"Streamlit chạy: http://localhost:$Port (PID $($st.Id))"
if ($NoTunnel) { "Dừng: Stop-Process -Id $($st.Id)"; return }

# 3. Đường hầm Cloudflare (chạy tiền cảnh; dòng 'https://....trycloudflare.com' là link công khai)
if (-not $Cloudflared) {
    # PATH của cửa sổ PowerShell mở TRƯỚC khi cài chưa có cloudflared → tìm thêm ở các chỗ cài mặc định (MSI của winget: Program Files (x86))
    $c = Get-Command cloudflared -ErrorAction SilentlyContinue
    $cands = @($(if ($c) { $c.Source }), "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe", "$env:ProgramFiles\cloudflared\cloudflared.exe",
               "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe", "$env:USERPROFILE\.tools\cloudflared\cloudflared.exe")
    $Cloudflared = ($cands | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1)
    if (-not $Cloudflared) { $Cloudflared = $cands[-1] }
}
if (-not (Test-Path $Cloudflared)) {
    Stop-Process -Id $st.Id -Force -ErrorAction SilentlyContinue
    throw "không thấy cloudflared ($Cloudflared). Cài: winget install --id Cloudflare.cloudflared (rồi mở PowerShell mới)"
}
"Đang mở đường hầm... link công khai là dòng https://<...>.trycloudflare.com bên dưới. Ctrl+C để tắt."
try { & $Cloudflared tunnel --no-autoupdate --url "http://localhost:$Port" }
finally { Stop-Process -Id $st.Id -Force -ErrorAction SilentlyContinue; "đã tắt Streamlit (PID $($st.Id))" }
