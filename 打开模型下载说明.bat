@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYEXE=runtime\python\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"
"%PYEXE%" -X utf8 launcher.py --open-models
pause