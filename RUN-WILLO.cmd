@echo off
REM ---------------------------------------------------------------------------
REM Will-O -- double-click this file to run the demo.
REM
REM Starts the two servers Will-O needs and opens the demo page:
REM
REM   1. the API      127.0.0.1:8079   answers questions, talks to Qwen
REM   2. the widget   localhost:8090   serves the page the widget sits on
REM
REM Ollama is NOT started here. It installs itself as a background app on
REM Windows and is normally already running; this script checks and tells you
REM if it is not, rather than starting a second copy.
REM
REM Everything is local. Nothing is published, and no reader can reach this.
REM Closing this window leaves the servers running -- use STOP-WILLO.cmd, or the
REM key press at the end of this script.
REM
REM Pass /quiet to skip opening the browser and the final prompt.
REM ---------------------------------------------------------------------------

setlocal
cd /d "%~dp0"
title Will-O

set "API_PORT=8079"
set "WEB_PORT=8090"
set "DEMO=http://localhost:%WEB_PORT%/demo.html"

echo.
echo   Will-O
echo   ======
echo.

REM --- 1. Python ------------------------------------------------------------
python --version >nul 2>&1
if errorlevel 1 (
  echo   [X] Python is not on PATH.
  echo       Run SETUP.cmd first, then try again.
  goto :fail
)
echo   [ok] Python

REM --- 2. The index ---------------------------------------------------------
REM Without this there is nothing to answer FROM. It is built by SETUP.cmd and
REM refreshed nightly; a missing one usually means setup never finished.
if not exist "index\willo.db" (
  echo   [X] No article index at index\willo.db
  echo       Build it with:  python scripts\update.py --full
  goto :fail
)
echo   [ok] Article index

REM --- 3. Ollama ------------------------------------------------------------
REM The model lives behind Ollama's local API. If this is down, Will-O starts
REM fine and then fails on the first question, which is a bad way to find out
REM in front of an audience.
curl -s -m 3 -o nul http://localhost:11434/api/tags
if errorlevel 1 (
  echo   [X] Ollama is not responding on port 11434.
  echo       Open the Ollama app from the Start menu, wait for the llama
  echo       icon in the system tray, then run this again.
  goto :fail
)
echo   [ok] Ollama

REM --- 4. Start the servers -------------------------------------------------
REM Each gets its own window, titled, so STOP-WILLO.cmd can find it and so a crash
REM is visible rather than silent. WILLO_ALLOWED_ORIGINS must name the page
REM the widget is served from or the browser blocks every request as a
REM cross-origin call -- the failure looks like "I can't reach my systems".
echo.
echo   Starting the API (this takes about 20 seconds: it loads the
echo   embedding model so the first reader does not have to wait)...

start "Will-O API" "%~dp0scripts\run_api.cmd"
start "Will-O widget" "%~dp0scripts\run_web.cmd"
REM Records uptime and raises alerts. Without it, downtime goes unrecorded.
start "Will-O monitor" "%~dp0scripts\run_monitor.cmd"
REM Updates Will-O when something new is published. Without it, new articles
REM wait for the nightly update.
start "Will-O watcher" "%~dp0scripts\run_watch.cmd"

REM --- 5. Wait for it to be ready ------------------------------------------
REM Polls /health rather than sleeping a fixed number of seconds: a cold start
REM on a busy laptop can take a while, and a fixed wait either wastes time or
REM opens the browser too early.
set /a TRIES=0
:wait
set /a TRIES+=1
curl -s -m 2 -o nul http://127.0.0.1:%API_PORT%/health && goto ready
if %TRIES% GEQ 60 (
  echo.
  echo   [X] The API did not come up. Look at the "Will-O API" window for
  echo       the error, and check nothing else is using port %API_PORT%.
  goto :fail
)
timeout /t 2 /nobreak >nul
goto wait

:ready
echo   [ok] API is answering
echo.
echo   Demo page:  %DEMO%
echo.

if /i "%~1"=="/quiet" goto :eof
start "" "%DEMO%"

echo   Leave the two server windows open while you demo.
echo.
echo   Press any key to STOP both servers.
pause >nul
call "%~dp0STOP-WILLO.cmd" /quiet
goto :eof

:fail
echo.
if /i "%~1"=="/quiet" exit /b 1
pause
exit /b 1

