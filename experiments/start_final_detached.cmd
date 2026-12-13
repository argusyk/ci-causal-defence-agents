@echo off
rem Double-click after a reboot: restarts the D3 final run where it stopped (see start_final_detached.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_final_detached.ps1"
pause
