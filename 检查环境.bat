@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYEXE=runtime\python\python.exe"
if not exist "%PYEXE%" (
  echo [!] Bundled runtime not found ^(runtime\python\python.exe^).
  echo     - End users: please download the FULL package from GitHub Releases.
  echo     - Developers: falling back to system Python for the self-check.
  where python >nul 2>nul && set "PYEXE=python" || (echo [x] No Python on PATH. & pause & exit /b 1)
)
"%PYEXE%" -X utf8 launcher.py --check
pause