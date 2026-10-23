@echo off
REM Probes Will-O every 30 seconds and records uptime. Called by RUN-WILLO.cmd.
REM Without this running, downtime is not recorded and no alert is raised.
cd /d "%~dp0.."
title Will-O monitor
python scripts\monitor.py
echo.
echo   The monitor has stopped. The error, if any, is above.
pause
