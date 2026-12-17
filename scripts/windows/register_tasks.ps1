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
    $arg = "--headless cmd.exe /c cd /d `"$Root`" && set PYTHONPATH=$Root&& set PYTHONIOENCODING=utf-8&& `"$Python`" $cmdline >> `"runs\$logName`" 2>&1"
    New-ScheduledTaskAction -Execute "conhost.exe" -Argument $arg -WorkingDirectory $Root
}
$days = @("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
$set = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries -WakeToRun `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit (New-TimeSpan -Hours 7)

$t1 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At ([datetime]"$Start 08:55")
Register-ScheduledTask -TaskName $Names[0] -Action (New-Job "scripts\intraday_collector.py --every 15" "collector.log") -Trigger $t1 -Settings $set `
    -Description "DSS VN30: lấy bảng giá VCI mỗi 15 giây trong giờ giao dịch vào data\intraday.sqlite" -Force | Out-Null
$t2 = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At ([datetime]"$Start 15:30")
Register-ScheduledTask -TaskName $Names[1] -Action (New-Job "-m app.data.jobs run_daily --check-retrain" "run_daily_sched.log") -Trigger $t2 -Settings $set `
    -Description "DSS VN30: tải dữ liệu ngày vào DuckDB và kiểm tra huấn luyện lại (champion/challenger)" -Force | Out-Null
Get-ScheduledTask -TaskName $Names | Select-Object TaskName, State, @{n = "Lần chạy kế tiếp"; e = { (Get-ScheduledTaskInfo $_).NextRunTime } }
