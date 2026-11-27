@echo off
setlocal
set "NLI_ROOT=%~dp0.."
py -3.11 -m venv "%NLI_ROOT%\.venv" || exit /b 1
"%NLI_ROOT%\.venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
"%NLI_ROOT%\.venv\Scripts\python.exe" -m pip install -r "%NLI_ROOT%\requirements.txt"
