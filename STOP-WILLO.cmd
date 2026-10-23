@echo off
REM ---------------------------------------------------------------------------
REM Will-O -- stop the demo servers.
REM
REM Stops the API, widget, monitor, watcher and dashboard. Safe to run when nothing is
REM running: it simply reports that there was nothing to stop.
REM
REM Ollama is left alone on purpose. It is a background app you may be using
REM for other things, and stopping it here would be a surprise.
REM ---------------------------------------------------------------------------

setlocal
title Will-O

REM Each service is found by the command that started it, not its window
REM title: titles change, and the old title search stopped nothing
REM (2026-10-23). See scripts\willo_service.ps1.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" stop api
if errorlevel 1 (set "API=nothing to stop") else (set "API=stopped")

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" stop widget
if errorlevel 1 (set "WEB=nothing to stop") else (set "WEB=stopped")

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" stop monitor
if errorlevel 1 (set "MON=nothing to stop") else (set "MON=stopped")

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" stop dashboard
if errorlevel 1 (set "DASH=nothing to stop") else (set "DASH=stopped")

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\willo_service.ps1" stop watcher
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

