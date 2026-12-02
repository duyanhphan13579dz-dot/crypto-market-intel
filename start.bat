@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

cd /d "%~dp0"

set "PY_CMD=.venv\Scripts\python.exe"
if not exist "%PY_CMD%" (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python 3.10+ trong PATH.
        echo Cai Python tu https://www.python.org/downloads/ va chon "Add python.exe to PATH".
        exit /b 1
    )
    echo [SETUP] Dang tao .venv va cai dat thu vien...
    python -m venv .venv || exit /b 1
    "%PY_CMD%" -m pip install -r requirements.txt || exit /b 1
)

"%PY_CMD%" -c "import fastapi, uvicorn, google.genai" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Dang cai dat thu vien tu requirements.txt...
    "%PY_CMD%" -m pip install -r requirements.txt || exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy /Y ".env.example" ".env" >nul
        echo [SETUP] Da tao file .env tu .env.example. Dien GEMINI_API_KEY vao .env de chay Gemini live.
    )
)

set "FIRST=%~1"
if /I "%FIRST%"=="test" (
    "%PY_CMD%" -m pytest -v %2 %3 %4 %5 %6 %7 %8 %9
    exit /b %errorlevel%
)

if /I "%FIRST%"=="scan" goto :passthrough
if /I "%FIRST%"=="serve" goto :passthrough
if /I "%FIRST%"=="history" goto :passthrough
if /I "%FIRST%"=="report" goto :passthrough
if /I "%FIRST%"=="doctor" goto :passthrough
if /I "%FIRST%"=="reanalyze" goto :passthrough
if /I "%FIRST%"=="start" goto :passthrough

"%PY_CMD%" -m app.cli start %*
exit /b %errorlevel%

:passthrough
"%PY_CMD%" -m app.cli %*
exit /b %errorlevel%
