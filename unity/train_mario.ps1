# Trains with ML-Agents (by default PPO on the ParkourTraining scene).
#
#   .\train_mario.ps1                  then press Play in the Unity Editor when asked
#   .\train_mario.ps1 -Env Builds\Parkour\ParkourTraining.exe -NoGraphics
#   .\train_mario.ps1 -Resume          continue the run, or -Force to overwrite it
param(
    [string]$Config = "Assets/ParkourRL/Config/mario_parkour.yaml",
    [string]$RunId = "mario_parkour_v1",
    [Alias("Env")][string]$EnvPath,
    [switch]$NoGraphics,
    [switch]$Resume,
    [switch]$Force
)

Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot "venv_mlagents\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

$trainArgs = @($Config, "--run-id", $RunId)
if ($EnvPath) { $trainArgs += @("--env", $EnvPath) }
if ($NoGraphics) { $trainArgs += "--no-graphics" }
if ($Resume) { $trainArgs += "--resume" }
if ($Force) { $trainArgs += "--force" }

& $python -m mlagents.trainers.learn @trainArgs
exit $LASTEXITCODE
