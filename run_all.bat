@echo off
setlocal EnableExtensions EnableDelayedExpansion
title Multimodal Fashion RecSys - One Click Run
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   MULTIMODAL FASHION RECOMMENDATION SYSTEM - WINDOWS 1-CLICK
echo ========================================================
echo   Work dir: %CD%
echo.

echo [1/6] Checking Python ...
where python >nul 2>&1
if errorlevel 1 goto :no_python
python --version
if errorlevel 1 goto :no_python
echo.

echo [2/6] Preparing virtual environment .venv ...
if exist ".venv\Scripts\python.exe" goto :venv_ready
echo   Creating .venv ...
python -m venv .venv
if errorlevel 1 goto :venv_failed
:venv_ready
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto :venv_failed
echo   Active python:
where python
echo.

echo [3/6] Installing dependencies ...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 echo [WARNING] pip install returned non-zero - continuing, dependencies may already be installed.
echo.

echo [4/6] Downloading pretrained weights if missing ...
set "HF_HUB_OFFLINE=0"
set "TRANSFORMERS_OFFLINE=0"
python scripts\download_weights.py
if errorlevel 1 echo [WARNING] Weight download returned non-zero - rebuild may still work if weights are cached.
echo.

echo [5/6] Running master rebuild pipeline ...
echo   dataset : data\raw\images
echo   steps   : prepare - embeddings - manifest - ground-truth - tune-alpha - evaluate
if exist "data\custom\metadata.csv" (
    python scripts\rebuild_all.py --dataset-format B --garment-mode filename
) else (
    python scripts\rebuild_all.py --dataset-format C --dataset-path data\raw\images
)
if errorlevel 1 echo [WARNING] Rebuild pipeline returned an error - the UI may show stale results.
echo.

echo [6/6] Starting Streamlit UI ...
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
echo   Press Ctrl+C in this window to stop the server.
echo.
streamlit run app.py
if errorlevel 1 goto :ui_failed
goto :done

:no_python
echo [ERROR] Python was not found in PATH.
echo         Install Python 3.10+ from https://www.python.org/downloads/
echo         During setup, tick "Add python.exe to PATH".
goto :fail

:venv_failed
echo [ERROR] Could not create or activate the virtual environment in .venv
echo         Delete the .venv folder and run this file again.
goto :fail

:ui_failed
echo [ERROR] Streamlit failed to start.
echo         Try: pip install -r requirements.txt
goto :fail

:fail
echo.
echo Something went wrong. This window will stay open so you can read the message.
pause
exit /b 1

:done
echo.
echo Finished.
pause
endlocal
