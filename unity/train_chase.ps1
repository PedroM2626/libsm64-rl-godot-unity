# Trains the ChaseTraining scene (pursuers vs fugitives) with SAC.
# Takes the same switches as train_mario.ps1.
param(
    [string]$RunId = "chase_sac_v1",
    [Alias("Env")][string]$EnvPath,
    [switch]$NoGraphics,
    [switch]$Resume,
    [switch]$Force
)

& "$PSScriptRoot\train_mario.ps1" -Config "config/chase_training_sac.yaml" -RunId $RunId `
    -EnvPath $EnvPath -NoGraphics:$NoGraphics -Resume:$Resume -Force:$Force
exit $LASTEXITCODE
