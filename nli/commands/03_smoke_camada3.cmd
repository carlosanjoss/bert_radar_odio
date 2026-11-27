@echo off
setlocal
set "NLI_ROOT=%~dp0.."
cd /d "%NLI_ROOT%"
"%NLI_ROOT%\.venv\Scripts\python.exe" main.py smoke-c3
