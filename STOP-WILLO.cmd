@echo off
REM ---------------------------------------------------------------------------
REM Will-O -- stop the demo servers.
REM
REM Closes the two windows RUN-WILLO.cmd opened. Safe to run when nothing is
REM running: it simply reports that there was nothing to stop.
REM
REM Ollama is left alone on purpose. It is a background app you may be using
REM for other things, and stopping it here would be a surprise.
REM ---------------------------------------------------------------------------

setlocal
title Will-O

taskkill /FI "WINDOWTITLE eq Will-O API*" /T /F >nul 2>&1
if errorlevel 1 (set "API=nothing to stop") else (set "API=stopped")

taskkill /FI "WINDOWTITLE eq Will-O widget*" /T /F >nul 2>&1
if errorlevel 1 (set "WEB=nothing to stop") else (set "WEB=stopped")

taskkill /FI "WINDOWTITLE eq Will-O monitor*" /T /F >nul 2>&1
if errorlevel 1 (set "MON=nothing to stop") else (set "MON=stopped")

taskkill /FI "WINDOWTITLE eq Will-O dashboard*" /T /F >nul 2>&1
if errorlevel 1 (set "DASH=nothing to stop") else (set "DASH=stopped")

taskkill /FI "WINDOWTITLE eq Will-O watcher*" /T /F >nul 2>&1
if errorlevel 1 (set "WATCH=nothing to stop") else (set "WATCH=stopped")

echo.
echo   API server     : %API%
echo   Widget server  : %WEB%
echo   Monitor        : %MON%
echo   Dashboard      : %DASH%
echo   Watcher        : %WATCH%
echo.

if /i "%~1"=="/quiet" goto :eof
timeout /t 3 /nobreak >nul

