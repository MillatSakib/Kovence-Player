$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "[LiveDub Player] Creating virtual environment (.venv)..."
py -3 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

if (-not (Test-Path ".\bin\libmpv-2.dll")) {
    Write-Warning "bin\libmpv-2.dll not found! Download a Windows libmpv build and place libmpv-2.dll inside .\bin\"
}
Write-Host "[LiveDub Player] Setup complete! Run .\run.bat to launch."
