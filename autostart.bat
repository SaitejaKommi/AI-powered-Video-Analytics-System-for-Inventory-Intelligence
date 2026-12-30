@echo off
cd /d "%~dp0"
if not exist venv (
  echo Run setup.bat first.
  pause
  exit /b 1
)
echo Should the dashboard start by itself when this computer is signed in?
choice /c YN /m "Y = yes, N = no"
if errorlevel 2 (
  venv\Scripts\python.exe scripts\autostart.py off
) else (
  venv\Scripts\python.exe scripts\autostart.py on
)
pause
