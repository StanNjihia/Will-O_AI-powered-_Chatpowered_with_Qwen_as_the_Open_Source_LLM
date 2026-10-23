@echo off
REM ---------------------------------------------------------------------------
REM Will-O newsroom test -- run ONCE so colleagues on the office network can
REM reach this PC. Windows will ask "Do you want to allow this app to make
REM changes?" -- click Yes. That prompt is the administrator step.
REM
REM It does two things:
REM   1. marks the office network (WillowHM) as Private, i.e. trusted;
REM   2. allows ports 8079 and 8090 in from Private networks only.
REM
REM Undo later with CLOSE-OFFICE-NETWORK.cmd.
REM ---------------------------------------------------------------------------

net session >nul 2>&1
if errorlevel 1 (
  echo   Asking Windows for administrator rights...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)

echo.
echo   Marking the office network as Private...
powershell -NoProfile -Command "Get-NetConnectionProfile | Where-Object Name -eq 'WillowHM' | Set-NetConnectionProfile -NetworkCategory Private; Get-NetConnectionProfile | Format-Table Name,NetworkCategory -AutoSize"

echo   Allowing Will-O's two ports from Private networks...
powershell -NoProfile -Command "if (-not (Get-NetFirewallRule -DisplayName 'Will-O newsroom test' -ErrorAction SilentlyContinue)) { New-NetFirewallRule -DisplayName 'Will-O newsroom test' -Direction Inbound -Protocol TCP -LocalPort 8079,8090 -Profile Private -Action Allow | Out-Null }; Get-NetFirewallRule -DisplayName 'Will-O newsroom test' | Format-Table DisplayName,Enabled,Profile,Action -AutoSize"

echo.
echo   Done. Now double-click RUN-NEWSROOM-TEST.cmd.
echo.
pause
