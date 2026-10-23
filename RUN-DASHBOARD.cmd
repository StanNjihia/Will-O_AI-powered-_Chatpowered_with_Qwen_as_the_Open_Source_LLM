@echo off
REM ---------------------------------------------------------------------------
REM Will-O operations dashboard -- double-click to open.
REM
REM Shows uptime and incidents, traffic and readers turned away, answer speed,
REM visit length, and what readers asked that Willow has not covered. It reads
REM the files in logs\ and changes nothing, so it is safe to leave open.
REM
REM Local only: it listens on 127.0.0.1, because it shows reader questions.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
title Will-O dashboard

python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
  echo   Streamlit is not installed. Run:  python -m pip install streamlit
  pause
  exit /b 1
)

REM The monitor is what records downtime. Start it if RUN-WILLO did not.
REM Looked for by the process itself, not the window title: "cmd /K" renames
REM the window, the title check never matched, and a second monitor started
REM beside the first, doubling every alert (2026-10-23).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" find monitor
if errorlevel 1 start "Will-O monitor" "%~dp0scripts\run_monitor.cmd"

echo   Opening the dashboard at http://localhost:8501
start "Will-O dashboard" cmd /c "python -m streamlit run dashboard\app.py"
timeout /t 6 /nobreak >nul
start "" "http://localhost:8501"
