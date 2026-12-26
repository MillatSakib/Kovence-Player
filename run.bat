@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found at .venv\Scripts\python.exe
    echo Run setup.ps1 first to create the environment.
    exit /b 1
)
set "PYTHONHOME="
set "CONDA_PREFIX="
set "CONDA_DEFAULT_ENV="
set "PYTHONPATH=%CD%\src"
".venv\Scripts\python.exe" -m livedub %*
