@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python is not installed. Get it from python.org, then run this again.
  pause
  exit /b 1
)
if not exist venv py -3 -m venv venv
if errorlevel 1 goto failed
echo Installing. This downloads a lot the first time.
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
if not exist .env copy .env.example .env >nul
echo.
venv\Scripts\python.exe scripts\find_dvr.py
echo.
echo Fill in DVR_HOST and DVR_PASSWORD, then save and close Notepad.
start /wait notepad .env
venv\Scripts\python.exe scripts\check_camera.py
venv\Scripts\python.exe scripts\set_login.py --if-missing
pause
exit /b 0
:failed
echo.
echo Setup failed. Copy the error above and send it to Claude.
pause
exit /b 1
