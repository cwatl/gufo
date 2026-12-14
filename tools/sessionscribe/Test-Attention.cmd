@echo off
setlocal
rem Runs the Gemma 4 extension's GPU attention test: every attention kernel shape (26B, 31B and,
rem with the 12B patch, the 12B's) against an FP64 calculation. Synthetic numbers only.
cd /d "%~dp0"
set "OUT=attention-test-%DATE:~-4%%DATE:~4,2%%DATE:~7,2%-%TIME:~0,2%%TIME:~3,2%.txt"
set "OUT=%OUT: =0%"
gemma4_attention_ops_test.exe > "%OUT%" 2>&1
set "CODE=%ERRORLEVEL%"
type "%OUT%"
echo.
if "%CODE%"=="0" (echo PASSED. Results saved to %OUT%) else (echo FAILED with code %CODE%. Results saved to %OUT%)
echo.
pause
