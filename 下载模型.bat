@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYEXE=runtime\python\python.exe"
if not exist "%PYEXE%" (
  echo [i] Bundled runtime not found, falling back to system python.
  where python >nul 2>nul && set "PYEXE=python" || (echo [x] No Python on PATH. & pause & exit /b 1)
)
set "SCRIPT="
for %%F in ("models\*.py") do set "SCRIPT=%%F"
if "%SCRIPT%"=="" (echo [x] download script not found under models\ & pause & exit /b 1)
"%PYEXE%" -X utf8 "%SCRIPT%" %*
if errorlevel 1 pause