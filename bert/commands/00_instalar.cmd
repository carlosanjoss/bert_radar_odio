@echo off
setlocal
set "BERT_ROOT=%~dp0.."
py -3.11 -m venv "%BERT_ROOT%\.venv" || exit /b 1
"%BERT_ROOT%\.venv\Scripts\python.exe" -m pip install --upgrade pip
"%BERT_ROOT%\.venv\Scripts\python.exe" -m pip install -r "%BERT_ROOT%\requirements.txt"
