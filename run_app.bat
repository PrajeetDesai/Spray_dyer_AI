@echo off
cd /d "%~dp0"
echo ============================================================
echo   SDP1 Spray Dryer AI - Pure Python FastAPI + Plotly Dash
echo ============================================================
echo.
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH. Please install Python 3.12+.
    pause
    exit /b 1
)
echo Installing/checking Python dependencies...
python -m pip install -r backend\requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install Python dependencies.
    pause
    exit /b 1
)
echo.
echo Starting server at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
