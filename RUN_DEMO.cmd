@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Please create .venv first. See README.md.
  pause
  exit /b 1
)
.venv\Scripts\python.exe scripts\demo.py --config configs\portable.yaml
pause
