@echo off
title Dynamic Insurance Risk Profiler - InsurTech AI
echo ======================================================================
echo          Live Dynamic Insurance Premium Risk Profiler
echo               Enterprise InsurTech AI Application
echo ======================================================================
echo.

cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    echo [INFO] Activating virtual environment...
    call "venv\Scripts\activate.bat"
    echo [INFO] Launching Streamlit application in your default browser...
    streamlit run app.py
) else (
    echo [ERROR] Virtual environment not found in %~dp0venv.
    echo Please ensure Python and the virtual environment are installed.
    pause
)

