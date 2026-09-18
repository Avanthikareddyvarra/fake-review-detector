@echo off
title Review Guard Backend Server
echo =======================================================
echo Starting Review Guard Backend Server...
echo =======================================================
echo.

cd /d "%~dp0"

IF NOT EXIST ".venv\Scripts\python.exe" (
    echo Error: Python environment not found! 
    echo Please make sure the .venv folder exists.
    pause
    exit /b
)

echo Starting Flask API on http://localhost:5000
echo Keep this window open while using the Chrome extension.
echo Press Ctrl+C to stop the server.
echo.

.venv\Scripts\python.exe backend\app.py

pause
