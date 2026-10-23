@echo off
REM ---------------------------------------------------------------------------
REM Will-O newsroom test -- double-click to let colleagues on the OFFICE
REM network try Will-O from their own laptops and phones.
REM
REM Same servers as RUN-WILLO.cmd, with three differences:
REM
REM   * they listen on the office network, not only on this PC;
REM   * every question needs the tester passcode (NEWSROOM-PASSCODE.txt,
REM     created the first time this runs);
REM   * each answer carries thumbs up/down and a comment box, and what
REM     testers say lands in logs\feedback.jsonl and the dashboard's
REM     Feedback tab.
REM
REM Nothing here reaches the internet. Colleagues must be on the same Wi-Fi.
REM Before the first run, double-click OPEN-OFFICE-NETWORK.cmd once and click
REM Yes when Windows asks: it marks the office network Private and opens the
REM two ports to it.
REM ---------------------------------------------------------------------------

setlocal
cd /d "%~dp0"
title Will-O newsroom test

for /f "usebackq delims=" %%i in (`python scripts\newsroom_test_setup.py ip`) do set "LAN_IP=%%i"
for /f "usebackq delims=" %%i in (`python scripts\newsroom_test_setup.py code`) do set "WILLO_TESTER_CODE=%%i"
if not defined LAN_IP (
  echo   [X] Could not work out this PC's network address. Is Python installed?
  goto :fail
)

set "WILLO_HOST=0.0.0.0"
set "WILLO_ALLOWED_ORIGINS=http://%LAN_IP%:8090,http://localhost:8090,http://127.0.0.1:8090"
REM Keep rejected and accepted drafts for preference tuning (willo\draft_pairs.py).
REM Testers' questions are recorded during the test anyway; never set in production.
set "WILLO_SAVE_DRAFT_PAIRS=1"
set "LINK=http://%LAN_IP%:8090/newsroom.html"

call "%~dp0RUN-WILLO.cmd" /quiet
if errorlevel 1 goto :fail

echo.
echo   ============================================================
echo    Send colleagues on the office Wi-Fi:
echo.
echo      Link:      %LINK%
echo      Passcode:  %WILLO_TESTER_CODE%
echo.
echo    Their notes: logs\feedback.jsonl and the dashboard's
echo    Feedback tab (http://localhost:8501).
echo   ============================================================
echo.
echo   Keep this PC awake and plugged in while the newsroom tests.
echo.
start "" "http://localhost:8090/newsroom.html"
echo   Press any key to STOP Will-O.
pause >nul
call "%~dp0STOP-WILLO.cmd" /quiet
goto :eof

:fail
echo.
pause
exit /b 1
