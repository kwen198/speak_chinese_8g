@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYEXE=runtime\python\python.exe"
if not exist "%PYEXE%" (
  echo [!] Bundled runtime not found ^(runtime\python\python.exe^).
  echo     - End users: download the FULL package from GitHub Releases ^(it has runtime/ and bin/^).
  echo     - Developers: this is the SOURCE repo. Install deps, point config.yaml runtime
  echo       paths to your own Python/llama-server, then run:  python launcher.py
  where python >nul 2>nul && set "PYEXE=python" || (echo [x] No Python on PATH. & pause & exit /b 1)
)
"%PYEXE%" -X utf8 launcher.py %*
if errorlevel 1 pause