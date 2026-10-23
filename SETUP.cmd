@echo off
REM ---------------------------------------------------------------------------
REM Will-O setup -- double-click this file.
REM
REM This exists because scripts\setup.ps1 cannot simply be double-clicked:
REM Windows has no default action for .ps1 (it opens in an editor, or nothing),
REM and PowerShell's execution policy blocks unsigned scripts on a default
REM install. Both are sensible defaults and both mean "nothing happens" for
REM someone who was told to click the setup.
REM
REM A .cmd file DOES have a default action, so this one launches the real
REM script with the flags it needs, and holds the window open at the end so
REM the output can be read rather than vanishing.
REM ---------------------------------------------------------------------------

setlocal
cd /d "%~dp0"

echo.
echo   Will-O setup
echo   ============
echo.
echo   This will download and install, if they are not already present:
echo.
echo     - Python 3.12            ~30 MB
echo     - Ollama                 ~700 MB download, 2.8 GB installed
echo     - Qwen3-8B (Q4_K_M)      ~4.7 GB
echo     - Python packages        ~500 MB (PyTorch and friends)
echo     - Willow's article index built from the live site
echo.
echo   Roughly 6-8 GB in total on a fresh machine, and a good while on a
echo   slow connection. Nothing is downloaded twice: re-running this file
echo   skips whatever is already in place.
echo.
pause

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %*
set "CODE=%ERRORLEVEL%"

echo.
if "%CODE%"=="0" (
  echo   Setup finished.
) else (
  echo   Setup stopped with errors -- see the FAIL lines above.
)
echo.
pause
exit /b %CODE%
