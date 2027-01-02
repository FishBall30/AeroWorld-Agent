@echo off
setlocal
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
pushd "%~dp0"
if errorlevel 1 exit /b 2
set "PY=%~dp0.venv\Scripts\python.exe"
echo [Studio] Checking local Python 3.12 and desktop dependencies...
if not exist "%PY%" if defined AEROWORLD_PYTHON set "PY=%AEROWORLD_PYTHON%"
if not exist "%PY%" if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
if not exist "%PY%" for %%I in (python.exe) do set "PY=%%~$PATH:I"
if not exist "%PY%" goto :missing
"%PY%" -B -c "import sys, tkinter, matplotlib, PIL, numpy, yaml, z3; print(sys.executable,sys.version); print('Tk',tkinter.TkVersion,'Matplotlib',matplotlib.__version__,'Z3',z3.get_version_string()); sys.exit(sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32)"
if errorlevel 1 goto :missing
echo [Studio] Starting offline...
"%PY%" -B -m desktop_app %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" goto :failed
echo [Studio] Closed.
popd
exit /b 0
:missing
echo Check .venv\Scripts\python.exe, Python 3.12 x64, Tcl/Tk and installed dependencies.
set "CODE=2"
:failed
echo [Studio] Failed with exit code %CODE%.
popd
if "%~1"=="" pause
exit /b %CODE%
