@echo off
REM Serves the widget and the demo page in its own window. Called by RUN-WILLO.cmd.
REM
REM Plain static files. This exists because opening demo.html straight off the
REM disk gives it a file:// origin, which the browser will not let talk to the
REM API at all -- the widget looks broken for a reason that has nothing to do
REM with Will-O.

cd /d "%~dp0..\widget"
title Will-O widget

REM 127.0.0.1, not every interface. Without --bind, http.server listens on
REM 0.0.0.0, so anyone on the same Wi-Fi could browse this folder.
REM RUN-NEWSROOM-TEST.cmd opens it to the office network on purpose.
if not defined WILLO_HOST set "WILLO_HOST=127.0.0.1"
python -m http.server 8090 --bind %WILLO_HOST%

echo.
echo   The widget server has stopped. The error, if any, is above.
pause

