# Find or stop one Will-O service by the process itself.
#
#   powershell -NoProfile -File scripts\willo_service.ps1 find monitor   (exit 0 = running)
#   powershell -NoProfile -File scripts\willo_service.ps1 stop api       (exit 0 = stopped one)
#
# Window titles cannot be trusted for this: "cmd /K" renames the window, so
# STOP-WILLO.cmd's title search found nothing to stop and RUN-DASHBOARD.cmd
# started a second monitor beside the first (2026-10-23). The command line
# that started each service does not change, so that is what is matched.

param(
    [Parameter(Mandatory = $true)][ValidateSet("find", "stop")] [string]$Action,
    [Parameter(Mandatory = $true)][ValidateSet("api", "widget", "monitor", "watcher", "dashboard")] [string]$Service
)

$patterns = @{
    api       = 'uvicorn service\.app:app'
    widget    = 'http\.server 8090'
    monitor   = 'scripts\\monitor\.py'
    watcher   = 'scripts\\watch\.py'
    dashboard = 'streamlit run dashboard'
}

$found = @(Get-CimInstance Win32_Process |
    Where-Object { $_.Name -like 'python*' -and $_.CommandLine -match $patterns[$Service] })

if ($Action -eq "find") {
    if ($found.Count -gt 0) { exit 0 } else { exit 1 }
}

if ($found.Count -eq 0) { exit 1 }
foreach ($p in $found) {
    # The console window that runs it goes too, so no empty window is left.
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)" -ErrorAction SilentlyContinue
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    if ($parent -and $parent.Name -eq 'cmd.exe' -and $parent.CommandLine -match 'Will-O|streamlit') {
        Stop-Process -Id $parent.ProcessId -Force -ErrorAction SilentlyContinue
    }
}
exit 0
