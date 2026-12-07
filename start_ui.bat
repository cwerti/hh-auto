@echo off
cd /d "%~dp0"
.\.venv\Scripts\python.exe -m src.cli web --open
pause
