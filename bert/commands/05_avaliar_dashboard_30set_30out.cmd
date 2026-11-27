@echo off
setlocal
set "BERT_ROOT=%~dp0.."
cd /d "%BERT_ROOT%"
"%BERT_ROOT%\.venv\Scripts\python.exe" scripts\avaliar_periodo_dashboard.py --desde 2026-09-30 --ate 2026-10-30 --apply
