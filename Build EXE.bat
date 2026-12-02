@echo off
rem Optional: builds dist\PlantarPoseAnalysis\PlantarPoseAnalysis.exe (for a PC without Python)
rem and points the Desktop shortcut at it. Takes 2-5 minutes.
cd /d "%~dp0"
set "PY="
for %%P in (".venv\Scripts\python.exe" "venv\Scripts\python.exe" "..\.venv\Scripts\python.exe" "..\venv\Scripts\python.exe") do (
    if not defined PY if exist "%%~P" set "PY=%%~P"
)
if defined PY (
    "%PY%" build_exe.py
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 build_exe.py
    ) else (
        python build_exe.py
    )
)
echo.
pause
