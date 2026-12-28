@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  call setup.cmd lite
  if errorlevel 1 goto failed
)
echo Opening SumiSR on http://127.0.0.1:7861
".venv\Scripts\python.exe" app.py --open
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo Please see README_RU.md and the message above.
pause
popd
exit /b 1
