@echo off
cd /d "%~dp0"
if not exist venv (
  echo Run setup.bat first.
  pause
  exit /b 1
)
venv\Scripts\python.exe scripts\set_login.py --if-missing
if errorlevel 1 goto end
venv\Scripts\python.exe run.py %*
if not errorlevel 1 exit /b 0
:end
pause
