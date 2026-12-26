$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "[Kovence Player] Creating virtual environment (.venv)..."
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3 -m venv .venv
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    python -m venv .venv
} else {
    throw "Python 3 not found on PATH."
}
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
& $venvPy -m pip install -r requirements.txt
& $venvPy -m pip install -e .

if (-not (Test-Path ".\bin\libmpv-2.dll")) {
    Write-Warning "bin\libmpv-2.dll not found! Download a Windows libmpv build and place libmpv-2.dll inside .\bin\"
}
Write-Host "[Kovence Player] Setup complete! Run .\run.bat to launch."
