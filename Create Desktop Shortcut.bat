@echo off
title Plantar Pose Analysis - setup
rem One-time setup: installs missing packages, fetches the OpenPose model (105 MB, once) and puts
rem "Plantar Pose Analysis" on your Desktop. The older "Plantar Analysis" shortcut is left as it is.
rem It uses the project's virtual environment if there is one (.venv / venv in this
rem folder or the folder above), otherwise the Python on your PATH. If VS Code uses a
rem different Python, run create_desktop_shortcut.py from VS Code instead.
cd /d "%~dp0"
set "PY="
for %%P in (".venv\Scripts\python.exe" "venv\Scripts\python.exe" "..\.venv\Scripts\python.exe" "..\venv\Scripts\python.exe") do (
    if not defined PY if exist "%%~P" set "PY=%%~P"
)
if defined PY (
    "%PY%" create_desktop_shortcut.py
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 create_desktop_shortcut.py
    ) else (
        python create_desktop_shortcut.py
    )
)
echo.
pause
