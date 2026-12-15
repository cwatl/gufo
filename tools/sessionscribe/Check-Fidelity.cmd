@echo off
setlocal
rem Runs fidelity_check.py (Gemma 4 12B numerical fidelity; unattended, about an hour) with SessionScribe's Python if installed, otherwise the Windows "py" launcher.
cd /d "%~dp0"
set "PY="
for /d %%V in ("%LOCALAPPDATA%\Programs\SessionScribe\versions\*") do (
  if exist "%%~fV\.venv-sortformer\Scripts\python.exe" set "PY=%%~fV\.venv-sortformer\Scripts\python.exe"
)
if defined PY (
  "%PY%" "%~dp0fidelity_check.py" %*
) else (
  where py >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Install SessionScribe or Python 3.12, then run this again.
  ) else (
    py -3 "%~dp0fidelity_check.py" %*
  )
)
echo.
pause
