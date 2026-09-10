@echo off
setlocal
echo ===================================================
echo Starting Amazon AI Customer Support Web Dashboard...
echo ===================================================

where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python -m streamlit run app.py
) else if exist "E:\anaconda3\python.exe" (
    E:\anaconda3\python.exe -m streamlit run app.py
) else (
    echo Python was not found on PATH. Please ensure Python is installed.
)
pause
