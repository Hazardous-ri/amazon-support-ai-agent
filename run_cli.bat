@echo off
setlocal
echo ===================================================
echo Starting Amazon AI Customer Support Interactive CLI...
echo ===================================================

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python cli.py
) else if exist "E:\anaconda3\python.exe" (
    E:\anaconda3\python.exe cli.py
) else (
    echo Python was not found on PATH. Please ensure Python is installed.
)
pause
