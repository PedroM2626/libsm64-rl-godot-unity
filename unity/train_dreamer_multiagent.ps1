# Trains the DreamerParkour scene with train_dreamer.py, using a preset for a large GPU.
# The number of Marios is set in the scene (Agent Count on DreamerEnvironment).
#
#   .\train_dreamer_multiagent.ps1     then press Play in the Unity Editor when asked
#   .\train_dreamer_multiagent.ps1 -Env Builds\Dreamer\DreamerParkour.exe -NoGraphics
param(
    [Alias("Env")][string]$EnvPath,
    [string]$RunId = "DreamerMultiAgent_$(Get-Date -Format 'yyyyMMdd_HHmmss')",
    [double]$TimeScale = 8,
    [int]$BatchSize = 0,
    [int]$SeqLen = 64,
    [int]$Horizon = 20,
    [int]$Capacity = 150000,
    [switch]$NoGraphics,
    [switch]$Resume
)

Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot "venv_mlagents\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if ($BatchSize -le 0) {
    & $python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    if ($LASTEXITCODE -eq 0) {
        $BatchSize = 2048
    } else {
        $BatchSize = 256
        Write-Host "No CUDA GPU found: using batch size $BatchSize." -ForegroundColor Yellow
    }
}

$trainArgs = @(
    "--run-id", $RunId,
    "--time-scale", $TimeScale,
    "--batch-size", $BatchSize,
    "--seq-len", $SeqLen,
    "--horizon", $Horizon,
    "--capacity", $Capacity,
    "--timeout", 600
)
if ($EnvPath) { $trainArgs += @("--env", $EnvPath) }
if ($NoGraphics) { $trainArgs += "--no-graphics" }
if ($Resume) { $trainArgs += "--resume" }

& $python train_dreamer.py @trainArgs
exit $LASTEXITCODE
