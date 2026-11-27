@echo off
setlocal
set "BERT_ROOT=%~dp0.."
cd /d "%BERT_ROOT%"
"%BERT_ROOT%\.venv\Scripts\python.exe" verificar_normalizacao.py
