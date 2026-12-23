@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "run.py"
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "run.py"
    exit /b %errorlevel%
)

echo Khong tim thay moi truong ao .venv!
echo Hay chay lenh sau trong PowerShell de cai dat:
echo     python -m venv .venv
echo     .\.venv\Scripts\python -m pip install -r requirements.txt
pause
exit /b 1
