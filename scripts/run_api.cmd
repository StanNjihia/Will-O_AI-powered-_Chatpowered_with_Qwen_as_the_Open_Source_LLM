@echo off
REM Runs the Will-O API in its own window. Called by RUN-WILLO.cmd.
REM
REM This is a separate file rather than a long command inside RUN-WILLO.cmd's
REM `start` line on purpose: that line needed quotes inside quotes inside
REM quotes, and cmd parsed it into an empty shell that started nothing at all.
REM A file has no quoting problem.

cd /d "%~dp0.."
title Will-O API

REM The browser blocks every request whose origin is not named here, and the
REM failure surfaces to the reader as "I can't reach my systems right now" --
REM so this must match the address the demo page is served from.
REM RUN-NEWSROOM-TEST.cmd sets its own origins and host before calling this;
REM the defaults below are the local demo, reachable from this PC only.
if not defined WILLO_ALLOWED_ORIGINS set "WILLO_ALLOWED_ORIGINS=http://localhost:8090,http://127.0.0.1:8090"
if not defined WILLO_HOST set "WILLO_HOST=127.0.0.1"

python -m uvicorn service.app:app --host %WILLO_HOST% --port 8079 --workers 1

REM Only reached if uvicorn exits. Hold the window open so the traceback can
REM be read instead of vanishing with the window.
echo.
echo   The API has stopped. The error, if any, is above.
pause

