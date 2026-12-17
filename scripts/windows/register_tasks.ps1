# Đăng ký lịch tự động trên Windows Task Scheduler (p10, A73). Chạy trong PowerShell của người dùng (không cần quyền admin):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1 [-Start 2026-11-26] [-Python <đường dẫn python.exe>]
# Gỡ:  powershell -ExecutionPolicy Bypass -File scripts\windows\register_tasks.ps1 -Remove
#
# Hai tác vụ, thứ Hai–Sáu (không biết ngày lễ — hôm lễ bộ thu thập chỉ ghi giá không đổi, run_daily không có phiên mới):
#   DSS-VN30 Thu thap trong phien : 08:55, chạy scripts/intraday_collector.py đến hết phiên chiều rồi tự thoát (log runs\collector.log)
#   DSS-VN30 Cap nhat cuoi ngay   : 15:30, python -m app.data.jobs run_daily --check-retrain (log runs\run_daily_sched.log)
# Lưu ý: dự án nằm trên ổ ngoài; nếu ổ chưa cắm hoặc đổi ký tự ổ thì tác vụ lỗi (xem Task Scheduler > History).
# Tác vụ chạy ẩn (conhost --headless, p11); xem tiến độ ở runs\collector.log hoặc bảng collector_log trong data\intraday.sqlite.
param(
    [string]$Start = (Get-Date).AddDays(1).ToString("yyyy-MM-dd"),
    [string]$Python = "$env:USERPROFILE\.venvs\dss_vn30\Scripts\python.exe",
    [switch]$Remove
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$Names = @("DSS-VN30 Thu thap trong phien", "DSS-VN30 Cap nhat cuoi ngay")

if ($Remove) {
    foreach ($n in $Names) { if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) { Unregister-ScheduledTask -TaskName $n -Confirm:$false; "đã gỡ: $n" } }
    return
}
if (-not (Test-Path $Python)) { throw "không thấy python: $Python (dùng -Python <đường dẫn>)" }

function New-Job([string]$cmdline, [string]$logName) {
    # cmd /c: đặt thư mục làm việc và PYTHONPATH, ghi thêm log; PYTHONIOENCODING để log tiếng Việt không vỡ.
    # p11: chạy qua `conhost.exe --headless` → không có cửa sổ console. Bản cũ mở cửa sổ cmd đen; 26/11 cửa sổ bị đóng lúc 10:06
    # (mã thoát 0xC000013A = Ctrl+C/đóng console) nên mất giá trong phiên phần còn lại của ngày. Dừng tay: Task Scheduler > End.
    $arg = "--headless cmd.exe /c cd /d `"$Root`" && set PYTHONPATH=$Root&& set PYTHONIOENCODING=utf-8&& `"$Python`" $cmdline >> `"runs\$logName`" 2>&1"
    New-ScheduledTaskAction -Execute "conhost.exe" -Argument $arg -WorkingDirectory $Root
}
$days = @("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
# p17: -WakeToRun đánh thức máy khi tới giờ; -RestartCount/-RestartInterval chạy lại khi tiến trình lỗi (F02 trong reports/p17-audit-realtime.md)
$set = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries -WakeToRun `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Hours 7)

$t1 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At ([datetime]"$Start 08:55")
Register-ScheduledTask -TaskName $Names[0] -Action (New-Job "scripts\intraday_collector.py --every 15" "collector.log") -Trigger $t1 -Settings $set `
    -Description "DSS VN30: lấy bảng giá VCI mỗi 15 giây trong giờ giao dịch vào data\intraday.sqlite" -Force | Out-Null
$t2 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At ([datetime]"$Start 15:30")
Register-ScheduledTask -TaskName $Names[1] -Action (New-Job "-m app.data.jobs run_daily --check-retrain" "run_daily_sched.log") -Trigger $t2 -Settings $set `
    -Description "DSS VN30: tải dữ liệu ngày vào DuckDB và kiểm tra huấn luyện lại (champion/challenger)" -Force | Out-Null
Get-ScheduledTask -TaskName $Names | Select-Object TaskName, State, @{n = "Lần chạy kế tiếp"; e = { (Get-ScheduledTaskInfo $_).NextRunTime } }
