@echo off
setlocal EnableExtensions EnableDelayedExpansion
title Multimodal Fashion RecSys - One Click Run
chcp 65001 >nul
cd /d "%~dp0"

echo Fashion Recommendation System
echo Work dir: %CD%
echo.

:: Step 1: Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH. Please install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [1/5] Python OK
python --version

:: Step 2: Create venv if not exist
if not exist .venv\Scripts\python.exe (
    echo [2/5] Creating virtual env .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv.
        pause
        exit /b 1
    )
    echo   ... venv created.
) else (
    echo [2/5] Virtual env already exists, skip creation.
)
call .venv\Scripts\activate.bat

:: Step 3: Install requirements
echo [3/5] Installing dependencies (pip install -r requirements.txt) ...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
if errorlevel 1 (
    echo [WARNING] pip install exited non-zero, continuing anyway (may already be installed) ...
)

:: Step 4: Prepare data and run the evaluation pipeline
echo [4/5] Running data preparation and evaluation. Pretrained model weights must be available.
python scripts\rebuild_all.py --dataset-format C --dataset-path data\raw\images
set RC=%ERRORLEVEL%
if not "%RC%"=="0" (
    echo [ERROR] Rebuild pipeline failed with code %RC%. Continue to UI (may show stale error).
)

:: Step 5: Launch Streamlit web demo
echo [5/5] Starting Streamlit UI. Browser will open automatically shortly...
echo   Press Ctrl+C to stop server.
streamlit run app.py

:: Done
endlocal
