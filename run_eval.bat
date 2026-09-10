@echo off
setlocal
echo ===================================================
echo Running Headline Benchmark & Evaluation Harness...
echo ===================================================

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python run_eval.py
) else if exist "E:\anaconda3\python.exe" (
    E:\anaconda3\python.exe run_eval.py
) else (
    echo Python was not found on PATH. Please ensure Python is installed.
)
pause
