@echo off
setlocal
set "NLI_ROOT=%~dp0.."
cd /d "%NLI_ROOT%"
set "PYTHONIOENCODING=utf-8"
"%NLI_ROOT%\.venv\Scripts\python.exe" scripts\classificar_eleicoes_hate.py --apply --camadas todas
