@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

cd /d "%~dp0"
echo ===================================================================
echo   Local Crypto Market Intelligence - Windows Launcher (CMD)
echo ===================================================================

set "PY_CMD="
if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python trong PATH va chua co .venv.
        echo Vui long cai Python 3.10+ tu https://www.python.org/downloads/
        echo sau do chay:
        echo   python -m venv .venv
        echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
        pause
        exit /b 1
    )
    echo [THONG BAO] Chua co .venv. Dang tao virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong the tao .venv.
        pause
        exit /b 1
    )
    set "PY_CMD=.venv\Scripts\python.exe"
    echo [THONG BAO] Dang cai dat thu vien tu requirements.txt...
    "%PY_CMD%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [LOI] Cai dat dependencies that bai.
        pause
        exit /b 1
    )
)

"%PY_CMD%" -c "import fastapi, uvicorn, google.genai" >nul 2>&1
if errorlevel 1 (
    echo [THONG BAO] Thieu thu vien trong .venv. Dang cai lai tu requirements.txt...
    "%PY_CMD%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [LOI] Khong the cai dat thu vien. Kiem tra ket noi mang.
        pause
        exit /b 1
    )
)

if not exist ".env" (
    echo [CANH BAO] Chua co file .env. Ban nen sao chep .env.example thanh .env va dien GEMINI_API_KEY.
    echo Ban van co the mo Web UI va dung che do Dry-run hoac Mock de kiem thu.
    echo.
)

echo [1/2] Kiem tra cau hinh he thong (doctor)...
"%PY_CMD%" -m app.cli doctor
echo.
echo [2/2] Khoi dong Local Web App (KHONG tu dong quet tin)...
echo Nhan Ctrl+C trong cua so nay de dung server.
echo.
"%PY_CMD%" -m app.cli serve --open

endlocal
