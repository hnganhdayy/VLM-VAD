@echo off
wsl.exe -d Ubuntu-24.04 --cd "%CD%" -- bash review.sh
if errorlevel 1 pause
