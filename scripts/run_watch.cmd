@echo off
REM Watches willowhealthmedia.org, the YouTube channel and the Dashboards folder,
REM and updates Will-O when something new is published. Called by RUN-WILLO.cmd.
REM Without this running, new articles reach Will-O only at the nightly update.
cd /d "%~dp0.."
title Will-O watcher
python scripts\watch.py
echo.
echo   The watcher has stopped. The error, if any, is above.
pause
