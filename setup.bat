@echo off
echo ============================================
echo  Pose Action Recognition - one-time setup
echo ============================================
python --version
if errorlevel 1 (
  echo Python was not found. Install Python 3.10 or 3.11 and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
python -m venv venv
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. To use the project later, run:  venv\Scripts\activate
pause
