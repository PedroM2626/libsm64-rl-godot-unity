# Creates venv_mlagents and installs the pinned training dependencies.
# ML-Agents 0.28 needs Python 3.8 or 3.9 (see setup_python38.ps1 to install 3.8).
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

if (-not (Test-Path $venvPython)) {
    $pythonExe = $null
    $pythonArgs = @()
    foreach ($candidate in "C:\Python38\python.exe", "C:\Python39\python.exe") {
        if (Test-Path $candidate) { $pythonExe = $candidate; break }
    }
    if (-not $pythonExe -and (Get-Command py -ErrorAction SilentlyContinue)) {
        foreach ($version in "-3.8", "-3.9") {
            & py $version -c "pass" 2>$null
            if ($LASTEXITCODE -eq 0) { $pythonExe = "py"; $pythonArgs = @($version); break }
        }
    }
    if (-not $pythonExe) {
        Write-Host "Python 3.8 or 3.9 not found. Run .\setup_python38.ps1 first." -ForegroundColor Red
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
