@echo off
setlocal
rem Runs the Gemma 4 extension's GPU attention test: every attention kernel shape (26B, 31B and,
rem with the 12B patch, the 12B's) against an FP64 calculation. Synthetic numbers only.
cd /d "%~dp0"
echo Running the Gemma 4 attention test. Each case prints a line as it finishes;
echo the 32K cases take longest. Results are also saved to attention-test-*.txt.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$out = 'attention-test-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt';" ^
  "& .\gemma4_attention_ops_test.exe 2>&1 | Tee-Object -FilePath $out;" ^
  "$code = $LASTEXITCODE; Write-Host '';" ^
  "if ($code -eq 0) { Write-Host ('PASSED. Results saved to ' + $out) } else { Write-Host ('FAILED with code ' + $code + '. Results saved to ' + $out) }"
echo.
pause
