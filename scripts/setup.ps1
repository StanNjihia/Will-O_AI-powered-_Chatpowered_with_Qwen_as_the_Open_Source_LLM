<#
Set up Will-O on a Windows machine.

    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Quantisation Q8_0

Installs what is missing and leaves alone what is not. Safe to re-run: every
step checks first, so running it twice costs seconds rather than another 5 GB
download. That matters more than it sounds -- the usual reason a setup script
gets run twice is that something went wrong the first time, which is exactly
when you do not want it starting over.

What it does NOT do: install a GPU driver, or make an 8 GB model fit in a
4 GB card. It checks for both and tells you plainly.

For a Linux GPU server, use deploy/setup.sh instead.
#>

[CmdletBinding()]
param(
    # Q4_K_M (5.4 GB) fits an 8 GB card fully on GPU at 62-73 tok/s. Q8_0
    # (8.7 GB) is the better model and needs 12 GB -- below that Ollama splits
    # it across CPU and generation drops to ~7 tok/s.
    [ValidateSet('Q4_K_M', 'Q8_0')]
    [string]$Quantisation = 'Q4_K_M',

    # Skip the index build. Only sensible if you copied index/ from elsewhere
    # and know it matches this corpus.
    [switch]$SkipIndex
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$model = "hf.co/Qwen/Qwen3-8B-GGUF:$Quantisation"
$steps = 0
$skipped = 0

function Step($text)  { $script:steps++;  Write-Host "`n[$script:steps] $text" -ForegroundColor Cyan }
function Good($text)  { Write-Host "    ok   $text" -ForegroundColor Green }
function Skip($text)  { $script:skipped++; Write-Host "    --   $text (already done)" -ForegroundColor DarkGray }
function Warn2($text) { Write-Host "    !    $text" -ForegroundColor Yellow }
function Die($text)   { Write-Host "    FAIL $text" -ForegroundColor Red; exit 1 }

Write-Host "Will-O setup -- $root" -ForegroundColor White
Write-Host "Model: $model"

# ---------------------------------------------------------------------------
Step "Python"

# Refresh PATH from the registry. A program installed a moment ago by winget
# is not on the PATH this process inherited at launch, so without this the
# script installs Python and then reports that Python is missing.
function Update-PathFromRegistry {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User')
}

$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) {
        Die ("Python is not installed and winget is unavailable. Install " +
             "Python 3.12 from https://python.org/downloads (tick 'Add " +
             "python.exe to PATH') and run this again.")
    }
    Write-Host "    installing Python 3.12 via winget..."
    & winget install --id Python.Python.3.12 --exact --silent `
        --accept-source-agreements --accept-package-agreements
    Update-PathFromRegistry
    $py = Get-Command python -ErrorAction SilentlyContinue
    if (-not $py) {
        Die ("Python was installed but is not on PATH yet. Close this window, " +
             "open a new one, and run SETUP.cmd again -- the second run will " +
             "find it and pick up where this one stopped.")
    }
    Good "installed Python"
}
# Parsed from `python --version` rather than a `python -c` one-liner. Quoting
# a Python snippet containing single quotes inside a PowerShell double-quoted
# argument is a parse error in PS 5.1, and the failure is at parse time -- the
# whole script refuses to run, several lines away from the actual mistake.
$raw = (& python --version 2>&1 | Select-Object -First 1).ToString()
if ($raw -notmatch 'Python\s+(\d+)\.(\d+)') { Die "cannot read python version from '$raw'" }
$major = [int]$Matches[1]
$minor = [int]$Matches[2]
if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 11)) {
    Die "Python $major.$minor is too old; 3.11+ required."
}
Good "Python $major.$minor at $($py.Source)"

# ---------------------------------------------------------------------------
Step "GPU"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) -join '; '
    Good $gpu
    # Parse the first GPU's VRAM to check the chosen quantisation can fit.
    if ($gpu -match '(\d+)\s*MiB') {
        $vram = [int]$Matches[1]
        $needed = if ($Quantisation -eq 'Q8_0') { 11000 } else { 7000 }
        if ($vram -lt $needed) {
            Warn2 ("$Quantisation needs roughly ${needed}MiB and this card has ${vram}MiB. " +
                   "Ollama will split the model across CPU and generation drops to " +
                   "single-digit tokens/sec. Re-run with -Quantisation Q4_K_M, or accept it.")
        }
    }
} else {
    Warn2 ("No NVIDIA GPU detected. Qwen will run on CPU at roughly 7 tokens/sec " +
           "-- about 13 seconds per answer. Fine for development, not for readers. " +
           "Consider WILLO_PROVIDER=anthropic instead.")
}

# ---------------------------------------------------------------------------
Step "Ollama"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) {
        Die ("ollama is not installed and winget is unavailable. " +
             "Install it from https://ollama.com/download and re-run.")
    }
    Write-Host "    installing via winget (this takes a few minutes)..."
    & winget install --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
    Update-PathFromRegistry
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollama) { Die "Ollama installed but is not on PATH. Open a new terminal and re-run." }
    Good "installed $(& ollama --version)"
} else {
    Skip "$(& ollama --version)"
}

# ---------------------------------------------------------------------------
Step "Ollama service"
try {
    $null = Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -UseBasicParsing -TimeoutSec 5
    Skip "already serving on :11434"
} catch {
    Write-Host "    starting ollama serve..."
    Start-Process -FilePath $ollama.Source -ArgumentList 'serve' -WindowStyle Hidden
    $up = $false
    foreach ($i in 1..20) {
        Start-Sleep -Seconds 2
        try { $null = Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -UseBasicParsing -TimeoutSec 3; $up = $true; break } catch { }
    }
    if (-not $up) { Die "ollama did not come up on :11434" }
    Good "serving on :11434"
}

# ---------------------------------------------------------------------------
Step "Model: $model"
$tags = (Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' -UseBasicParsing).Content | ConvertFrom-Json
$have = $tags.models | Where-Object { $_.name -eq $model -or $_.name -eq "${model}:latest" }
if ($have) {
    Skip ("{0} already pulled ({1:N1} GB)" -f $model, ($have[0].size / 1GB))
} else {
    Write-Host "    pulling (~5 GB, this is the slow step)..."
    & ollama pull $model
    if ($LASTEXITCODE -ne 0) { Die "ollama pull failed" }
    Good "pulled"
}

# ---------------------------------------------------------------------------
Step "Python dependencies"
& python -m pip install --quiet --disable-pip-version-check -r requirements.txt
if ($LASTEXITCODE -ne 0) { Die "pip install failed" }
Good "requirements.txt satisfied"

# ---------------------------------------------------------------------------
Step "Index"
if ($SkipIndex) {
    Skip "-SkipIndex given"
} elseif (Test-Path 'index/willo.db') {
    Skip "index/willo.db exists -- run scripts/update.py to refresh it"
} else {
    Write-Host "    building from the WordPress API (a few minutes)..."
    & python scripts/update.py --full --dashboards
    if ($LASTEXITCODE -ne 0) { Die "index build failed" }
    Good "built"
}

# ---------------------------------------------------------------------------
Step "Preflight"
& python scripts/preflight.py
$pf = $LASTEXITCODE

Write-Host ""
Write-Host "Setup finished: $steps steps, $skipped already done." -ForegroundColor White
if ($pf -ne 0) {
    Write-Host "Preflight reported a problem -- see the FAIL lines above." -ForegroundColor Red
    exit 1
}
Write-Host @"

Start it with:
  python -m uvicorn service.app:app --host 127.0.0.1 --port 8079 --workers 1
  python -m http.server 8090 --directory widget     (the demo page)

Then open http://localhost:8090/demo.html
"@ -ForegroundColor Gray
exit 0
