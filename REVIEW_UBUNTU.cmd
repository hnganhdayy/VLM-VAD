@echo off
powershell.exe -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\choose_video.ps1"
if errorlevel 1 pause
