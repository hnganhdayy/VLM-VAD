@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist runs\qwen290\results.json goto status
wsl.exe -d Ubuntu-24.04 --cd "%CD%" -- bash -c "mkdir -p runs/qwen290 && flock -n runs/qwen290/lock true"
if errorlevel 1 goto status
echo Resuming Qwen. Keep this window open.
wsl.exe -d Ubuntu-24.04 --cd "%CD%" -- bash scripts/qwen290.sh
:status
call TIEN_DO_QWEN.cmd
