@echo off
setlocal
set "BERT_ROOT=%~dp0.."
cd /d "%BERT_ROOT%"
set "PYTHONIOENCODING=utf-8"
"%BERT_ROOT%\.venv\Scripts\python.exe" scripts\ingestar_inferir_eleicoes_c1_c2.py --apply
