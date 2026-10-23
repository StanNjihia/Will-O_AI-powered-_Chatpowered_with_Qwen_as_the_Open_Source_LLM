@echo off
REM Will-O newsroom test is over: remove the firewall rule that
REM OPEN-OFFICE-NETWORK.cmd added. Windows asks for administrator rights.
REM The network stays Private (that is the normal setting for an office).

net session >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b
)
powershell -NoProfile -Command "Remove-NetFirewallRule -DisplayName 'Will-O newsroom test' -ErrorAction SilentlyContinue; 'Firewall rule removed.'"
pause
