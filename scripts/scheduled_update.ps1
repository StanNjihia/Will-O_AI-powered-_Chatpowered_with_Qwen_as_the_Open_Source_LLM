<#
Will-O scheduled update.

The entry point Task Scheduler calls, twice a day. Everything it does could be
typed by hand; it exists so the scheduled job is ONE stable command that cannot
drift from what a person would run, and so a run that fails at 01:00 leaves
evidence behind.

    powershell -ExecutionPolicy Bypass -File scripts\scheduled_update.ps1
    powershell -ExecutionPolicy Bypass -File scripts\scheduled_update.ps1 -Full

PowerShell rather than a .cmd batch file for one concrete reason: the obvious
way to timestamp a log in batch is WMIC, and WMIC has been removed from current
Windows 11 builds. The first version of this script produced log files named
after the unexpanded variable text. Get-Date has no such problem.

A failed run is the failure that matters. Will-O keeps serving the previous
index and answers perfectly well from it, so a broken updater is invisible from
the outside -- which is why the exit code goes to logs\last-run.txt, the one
file to read when asking "is the pipeline actually running?".
#>

[CmdletBinding()]
param(
    # Full re-pull instead of the incremental window. Worth running
    # occasionally: incremental keys off WordPress's modified date, so a post
    # edited outside the window, or re-categorised, can drift out of step.
    [switch]$Full,
    # Also re-read the local HTML dashboards. Off by default because they
    # change rarely and reading them is the slowest step.
    [switch]$Dashboards
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$logDir = Join-Path $root 'logs'
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }

# Wait for the network before starting.
#
# StartWhenAvailable means a run missed while the machine slept fires the
# moment it wakes -- and on the first overnight run that was BEFORE the network
# was ready. YouTube's feed returned 404, the pipeline aborted, and no articles
# were indexed that day. The feed was perfectly healthy minutes later.
#
# Up to two minutes, checking the API the ingest actually depends on rather
# than a generic ping: a machine can have a default route and still not resolve
# DNS yet.
$netUp = $false
foreach ($attempt in 1..12) {
    try {
        $probe = Invoke-WebRequest -Uri 'https://willowhealthmedia.org/wp-json/wp/v2/types' `
                                   -UseBasicParsing -TimeoutSec 10
        if ($probe.StatusCode -eq 200) { $netUp = $true; break }
    } catch { }
    Start-Sleep -Seconds 10
}

$started = Get-Date
$log = Join-Path $logDir ("update-{0:yyyy-MM-dd}.log" -f $started)

$argsList = @('scripts/update.py')
if ($Full)       { $argsList += '--full' }
if ($Dashboards) { $argsList += '--dashboards' }

Add-Content -Encoding utf8 $log ""
Add-Content -Encoding utf8 $log "================================================================"
Add-Content -Encoding utf8 $log ("[{0:yyyy-MM-dd HH:mm:ss}] starting: python {1}" -f $started, ($argsList -join ' '))
if (-not $netUp) {
    Add-Content -Encoding utf8 $log "WARNING: willowhealthmedia.org was unreachable after 2 minutes of waiting; running anyway"
}

# Record what the index held BEFORE, so the log answers the question anyone
# actually asks of it -- "did this run bring anything in?" -- without needing
# to open the database.
$before = ''
try {
    $before = & python -c "import sqlite3;c=sqlite3.connect('index/willo.db');r=c.execute('select max(published), count(*) from documents').fetchone();print(r[0], 'newest,', r[1], 'documents')"
} catch { }

# ErrorActionPreference is relaxed around the native call on purpose. In
# PowerShell 5.1, merging a native command's stderr into the success stream
# raises NativeCommandError, and with 'Stop' in force that ABORTS this script
# -- which is exactly what happened on the first run: update.py failed, and
# the failure took the logging down with it, so nothing recorded why. The
# thing that must survive a failed update is the record of it.
$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
# Captured rather than Tee'd. Tee-Object has no -Encoding in PS 5.1 and writes
# UTF-16LE, while Add-Content writes ANSI -- so the log came out half wide-char
# and every other line was unreadable. Capturing costs live streaming on a
# manual run and buys a log anyone can actually read at 09:00 the next day,
# which is the only time this file matters.
$output = & python @argsList 2>&1
$code = $LASTEXITCODE
$ErrorActionPreference = $prev
$output | ForEach-Object { $_.ToString() } |
    Out-File -FilePath $log -Append -Encoding utf8
$output | ForEach-Object { Write-Host $_ }

$after = ''
try {
    $after = & python -c "import sqlite3;c=sqlite3.connect('index/willo.db');r=c.execute('select max(published), count(*) from documents').fetchone();print(r[0], 'newest,', r[1], 'documents')"
} catch { }

$finished = Get-Date
$elapsed = [int]($finished - $started).TotalSeconds

Add-Content -Encoding utf8 $log ("index before : {0}" -f $before)
Add-Content -Encoding utf8 $log ("index after  : {0}" -f $after)
Add-Content -Encoding utf8 $log ("[{0:yyyy-MM-dd HH:mm:ss}] finished exit={1} in {2}s" -f $finished, $code, $elapsed)

Set-Content -Encoding utf8 (Join-Path $logDir 'last-run.txt') @"
last run   : $($finished.ToString('yyyy-MM-dd HH:mm:ss'))
exit code  : $code
elapsed    : ${elapsed}s
index before: $before
index after : $after
"@

# Keep a fortnight. Long enough to see a pattern of overnight failures, short
# enough that nobody has to think about it.
Get-ChildItem $logDir -Filter 'update-*.log' |
    Where-Object { $_.LastWriteTime -lt (Get-Date).AddDays(-14) } |
    Remove-Item -Force -ErrorAction SilentlyContinue

exit $code
