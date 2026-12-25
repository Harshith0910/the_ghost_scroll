@echo off
setlocal
cd /d "%~dp0"
echo === Ghost Scroll Setup ===
echo.

set "PY="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 -V >nul 2>nul && set "PY=py -3.12"
    if not defined PY (py -3.11 -V >nul 2>nul && set "PY=py -3.11")
    if not defined PY (py -3.10 -V >nul 2>nul && set "PY=py -3.10")
)
if not defined PY (
    where python >nul 2>nul
    if %errorlevel%==0 set "PY=python"
)
if not defined PY (
    echo [ERROR] Python not found. Install Python 3.12 from python.org and tick "Add to PATH".
    pause
    exit /b 1
)

echo Using interpreter: %PY%
%PY% -c "import sys; v=sys.version_info; print('Detected Python %d.%d.%d' % v[:3]); sys.exit(0 if (3,9)<=v[:2]<=(3,12) else 2)"
if %errorlevel%==2 (
    echo [WARNING] MediaPipe 0.10.x wheels target Python 3.9-3.12.
    echo If install fails below, install Python 3.12 and re-run setup.bat.
)

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
)

echo.
echo Installing dependencies ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Dependency install failed. Check the message above.
    echo Common fix: install Python 3.12 and delete the .venv folder before retrying.
    pause
    exit /b 1
)

echo.
echo Running offline gesture tests ...
".venv\Scripts\python.exe" test_gestures.py
if errorlevel 1 (
    echo [ERROR] Gesture tests failed.
    pause
    exit /b 1
)

echo.
echo === Setup complete! ===
echo Next: double-click run_practice.bat to test safely, or run.bat for live mouse control.
pause
