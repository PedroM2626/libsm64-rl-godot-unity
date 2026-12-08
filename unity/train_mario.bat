@echo off
REM Trains the ParkourTraining scene with PPO.
REM Extra arguments go to mlagents-learn, e.g. --resume or --force.
cd /d "%~dp0"
set "PYTHON=%~dp0venv_mlagents\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -m mlagents.trainers.learn Assets/ParkourRL/Config/mario_parkour.yaml --run-id=mario_parkour_v1 %*
pause
