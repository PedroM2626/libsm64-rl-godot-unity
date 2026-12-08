# Creates venv_mlagents and installs the pinned training dependencies.
# ML-Agents 1.1.0 needs Python 3.10 (see setup_python310.ps1 to install it).
#
#   .\setup_training_env.ps1               training dependencies
#   .\setup_training_env.ps1 -Benchmark    also the PPO benchmark dependencies
#   .\setup_training_env.ps1 -Recreate     delete an existing venv_mlagents first
param(
    [switch]$Benchmark,
    [switch]$Recreate
)

Set-Location $PSScriptRoot
$venvPath = Join-Path $PSScriptRoot "venv_mlagents"
$venvPython = Join-Path $venvPath "Scripts\python.exe"

if ($Recreate -and (Test-Path $venvPath)) {
    Write-Host "Removing the old virtual environment..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $venvPath
}

if (Test-Path $venvPython) {
    & $venvPython -c "import sys; sys.exit(sys.version_info[:2] != (3, 10))"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "venv_mlagents was not made with Python 3.10. Run .\setup_training_env.ps1 -Recreate" -ForegroundColor Red
        exit 1
    }
}
else {
    $pythonExe = $null
    $pythonArgs = @()
    if (Test-Path "C:\Python310\python.exe") { $pythonExe = "C:\Python310\python.exe" }
    if (-not $pythonExe -and (Get-Command py -ErrorAction SilentlyContinue)) {
        & py -3.10 -c "pass" 2>$null
        if ($LASTEXITCODE -eq 0) { $pythonExe = "py"; $pythonArgs = @("-3.10") }
    }
    if (-not $pythonExe) {
        Write-Host "Python 3.10 not found. Run .\setup_python310.ps1 first." -ForegroundColor Red
        exit 1
    }

    Write-Host "Creating $venvPath with $pythonExe $pythonArgs" -ForegroundColor Cyan
    & $pythonExe @pythonArgs -m venv $venvPath
    if (-not (Test-Path $venvPython)) {
        Write-Host "Failed to create the virtual environment." -ForegroundColor Red
        exit 1
    }
}

$requirements = @("-r", "requirements.txt")
if ($Benchmark) { $requirements += @("-r", "requirements-benchmark.txt") }

Write-Host "Installing dependencies (this takes a few minutes)..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip --quiet
& $venvPython -m pip install @requirements
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installation failed." -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Done. Activate with .\venv_mlagents\Scripts\Activate.ps1 or run .\train_mario.ps1" -ForegroundColor Green
