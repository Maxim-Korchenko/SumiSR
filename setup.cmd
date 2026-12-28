@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "SUMI_PY=.venv\Scripts\python.exe"
if exist "%SUMI_PY%" goto packages
if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" -m venv .venv
    if errorlevel 1 goto failed
    goto packages
)
for %%V in (3.13 3.12 3.11) do (
    py -%%V -V >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv
        if errorlevel 1 goto failed
        goto packages
    )
)
python -m venv .venv
if errorlevel 1 goto failed

:packages
"%SUMI_PY%" -c "import sys,struct;print(sys.version);sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)"
if errorlevel 1 goto version
"%SUMI_PY%" -m pip install --upgrade pip
if errorlevel 1 goto failed
"%SUMI_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
if /I "%~1"=="lite" goto ready
echo Installing PyTorch for NVIDIA Blackwell. This is a large download.
"%SUMI_PY%" -m pip install torch==2.9.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
"%SUMI_PY%" -c "import torch; print('PyTorch:',torch.__version__,'CUDA:',torch.version.cuda); print('Device:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'); raise SystemExit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto gpu
:ready
echo SumiSR ready. Use start.cmd to open the app.
popd
exit /b 0
:gpu
echo CUDA unavailable. Update your NVIDIA driver, restart Windows and repeat setup.cmd.
echo Lite can still run on CPU.
goto failed
:version
echo Use 64-bit Python 3.11, 3.12 or 3.13. See README_RU.md.
:failed
echo Setup incomplete. See the messages above.
popd
exit /b 1
