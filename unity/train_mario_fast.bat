@echo off
REM Faster PPO preset (see the config file) for the ParkourTraining scene.
REM Extra arguments go to mlagents-learn, e.g. --resume or --force.
cd /d "%~dp0"
set "PYTHON=%~dp0venv_mlagents\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -m mlagents.trainers.learn Assets/ParkourRL/Config/mario_parkour_fast.yaml --run-id=mario_parkour_fast %*
pause
