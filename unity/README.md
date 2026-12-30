# libsm64 RL: Unity

Reinforcement Learning with Super Mario 64's Mario physics in Unity.

> This is the `unity/` folder of
> [libsm64-rl-godot-unity](../README.md). Paths and commands in this document are
> relative to it.

This is **not** Super Mario 64 or a port of it. Through
[libsm64-unity](https://github.com/libsm64/libsm64-unity), Mario's movement code
runs inside Unity scenes built for training, and agents learn with Unity
ML-Agents, Stable-Baselines3 or the PyTorch trainers in this folder.

---

## Contents

- [Features](#features)
- [Project layout](#project-layout)
- [Requirements](#requirements)
- [Installation](#installation)
- [Training modes](#training-modes)
  - [1. Parkour](#1-parkour)
  - [2. Competitive parkour (PPO, SAC, DQN)](#2-competitive-parkour-ppo-sac-dqn)
  - [3. Dreamer parkour (world model)](#3-dreamer-parkour-world-model)
  - [4. Team battle](#4-team-battle)
  - [5. Chase (pursuer against fugitive)](#5-chase-pursuer-against-fugitive)
- [PPO benchmark](#ppo-benchmark)
- [Player builds](#player-builds)
- [Experiment tracking](#experiment-tracking)
- [Troubleshooting](#troubleshooting)
- [References and licenses](#references-and-licenses)

---

## Features

| Mode | Scene | Marios | Trainer |
|---|---|---|---|
| Parkour | `ParkourTraining.unity` | 4 parallel copies | ML-Agents PPO, with a curriculum |
| Competitive parkour | `CompetitiveParkour.unity` | 3 on the same map | SB3 PPO + SAC + DQN, or ML-Agents |
| Dreamer parkour | `DreamerParkour.unity` | 4 parallel copies | `train_dreamer.py` |
| Team battle | `TeamBattle.unity` | 5 against 5 | ML-Agents MA-POCA |
| Chase | `ChaseTraining.unity` | 1 against 1 | ML-Agents SAC |

Also included: a PPO benchmark across ML-Agents, SB3, RLlib and CleanRL, MLflow
and TensorBoard logging, and ONNX export.

---

## Project layout

```
unity/
├── Assets/
│   ├── ParkourRL/
│   │   ├── Scripts/            # one agent and one environment per mode
│   │   │   ├── Compare/        # the task shared with Godot (see ../comparison)
│   │   │   ├── Editor/         # player builds, scene builders and moving levels between engines
│   │   │   └── Eval/           # OnnxEvalRunner (benchmark evaluation)
│   │   ├── Scenes/
│   │   ├── Config/             # ML-Agents YAML files
│   │   └── Models/
│   └── libsm64-unity/          # vendored wrapper and native libraries
├── config/                     # chase_training_sac.yaml, team_battle_poca.yaml
├── benchmarks/                 # PPO benchmark runners and ppo_common.yaml
├── train_competitive_sb3.py    # PPO + SAC + DQN
├── train_dreamer.py            # simplified Dreamer
├── train_mlops.py              # mlagents-learn with MLflow tracking
├── benchmark_ppo.py            # benchmark entry point
├── evaluate.py                 # evaluation of benchmark checkpoints
├── train_*.ps1 / train_*.bat   # launchers
├── setup_*.ps1                 # Python installation and virtualenv
├── requirements.txt
└── requirements-benchmark.txt
```

---

## Requirements

- **Unity** 2022.3.62f3 (the version in `ProjectSettings/ProjectVersion.txt`)
- **Python** 3.10.1 to 3.10.12, the only versions ML-Agents 1.1.0 installs on (the
  pins were tested with 3.10.11). Python 3.10 stopped receiving security updates in
  October 2026
- The Unity side stays on the **ML-Agents 2.0.2** package, which speaks the same
  protocol as the 1.1.0 trainer and loads the ONNX models it exports
- **Super Mario 64 ROM (USA)**, not included, MD5
  `20b854b239203baf6c961b850a4a51a2`

---

## Installation

1. Clone the repository. The native libsm64 libraries are already in
   `Assets/libsm64-unity/Plugins`, so this folder needs no submodules.

   ```powershell
   git clone https://github.com/PedroM2626/libsm64-rl-godot-unity.git
   ```

2. Put the ROM in this folder as `unity/baserom.us.z64`.

3. Create the Python virtualenv `venv_mlagents` and install the dependencies:

   ```powershell
   .\setup_training_env.ps1
   ```

   Add `-Benchmark` for the benchmark dependencies, `-Recreate` to start over (also
   needed for a virtualenv made with an older Python). If Python 3.10 is not
   installed, run `.\setup_python310.ps1` first. To install by hand:
   `pip install -r requirements.txt`.

4. Open the `unity/` folder in the Unity Editor.

The commands below assume the virtualenv is active:

```powershell
.\venv_mlagents\Scripts\Activate.ps1
```

To train in the Editor, start the trainer first and press **Play** when it asks
for it. To train without the Editor, make a [player build](#player-builds) and
pass it with `--env`.

---

## Training modes

In every mode the joystick is relative to a virtual camera that points at the
current target (the goal, the opponent), so "forward" means "toward the target".
Mario has no Unity collider, so goals and checkpoints are detected by position.

### 1. Parkour

One Mario per arena learns to reach the goal platform. `ParkourEnvironment.cs`
creates 4 arenas; `MarioRLAgent.cs` is the agent.

```powershell
.\train_mario.ps1
```

`train_mario.ps1` runs `mario_parkour.yaml` with run id `mario_parkour_v1`; use
`-Config`, `-RunId`, `-Env`, `-NoGraphics`, `-Resume` and `-Force` to change
that. `train_mario.bat` does the same from `cmd`, and `train_mario_fast.bat`
uses `mario_parkour_fast.yaml`.

**Observations (30):**

| Field | Indices |
|---|---|
| Position relative to the arena | 0-2 |
| Vector and distance to the goal | 3-6 |
| Velocity | 7-9 |
| Airborne | 10 |
| 8 raycasts (distance, height difference) | 11-26 |
| Distance to the ground below | 27 |
| Jump button held | 28 |
| Elapsed time / 30 s | 29 |

**Actions:** 2 continuous (joystick X, Y) and 1 discrete branch (jump).

**Rewards:** progress toward the goal (1 per meter, negative when moving away) plus
+2 for every new 2 m milestone; progress toward the next platform (2 per meter) plus
+3 milestones; +15 for each platform reached; +50 at the goal. There is no penalty
for each step, for falling or for the timeout (30 s): ending the episode already
costs all the reward still to be earned.

**Curriculum:** `mario_parkour.yaml` and `mario_parkour_fast.yaml` define the
`spawn_lesson` environment parameter, which moves the spawn point farther from
the goal and, in later lessons, randomizes the platforms. Only the `ParkourTraining` scene reads it. The Dreamer, competitive,
team battle and chase scenes always spawn at their own points.

### 2. Competitive parkour (PPO, SAC, DQN)

The competitive Python adapter clips joystick values to the Unity range [-1, 1].
The action tests exercise all 18 DQN combinations. For the separate 24-observation
comparison task and cross-engine training, see the
[experiment guide](../comparison/EXPERIMENTS.md).

Three Marios on the same map, one per algorithm. `train_competitive_sb3.py`
trains them with Stable-Baselines3 through the low-level ML-Agents API.

```powershell
python train_competitive_sb3.py --time-scale 3.0
```

| Argument | Meaning | Default |
|---|---|---|
| `--env` | Unity player | Editor |
| `--run-id` | run name; models go to `models/<run-id>/` | timestamp |
| `--resume` | continue the run given by `--run-id` | off |
| `--force` | ignore previous models | off |
| `--tb-logdir` | TensorBoard directory | `./tensorboard_logs` |
| `--time-scale` | Unity time scale | `3.0` |
| `--no-graphics` | run the player without rendering | off |
| `--max-steps` | stop after N steps (0 = until Ctrl+C) | `0` |

ML-Agents has no DQN, so with `mario_competitive.yaml` the third slot is another
PPO. In the SB3 script DQN is real, with 18 discrete actions (3 × 3 stick
positions × jump); kick and stomp are only available to PPO and SAC. The SB3
ONNX files are for inference from Python, and the PPO and SAC ones also work with
`OnnxEvalRunner`. They are not ML-Agents models.

**Observations (42):**

| Field | Indices |
|---|---|
| Position relative to the arena | 0-2 |
| Vector and distance to the goal | 3-6 |
| Velocity | 7-9 |
| Airborne | 10 |
| 8 raycasts (distance, height difference) | 11-26 |
| Distance to the ground below | 27 |
| Elapsed time / 45 s | 28 |
| Ranking among the rivals | 29 |
| 3 rivals (direction X, Z, distance, progress difference) | 30-41 |

**Actions:** 2 continuous (joystick) and 3 discrete branches (jump, kick/punch,
crouch/stomp). libsm64 Marios do not collide with each other, so the attack
buttons only change Mario's own movement.

**Rewards:** progress toward the goal (3 per meter) plus +5 per new 1 m milestone; at
the goal +50 plus a bonus for time and for beating the Mario's own record. There is no
penalty for each step, for falling or for the timeout (45 s), and no reward for
beating rivals; the on-screen scoreboard only counts goals. Colors per model are set in
the Inspector (`ppoColor`, `sacColor`, `dqnColor`).

**Result so far:** not learned. After 1,000,000 steps with the rewards above (SB3 PPO, SAC
and DQN, one run), none of the three policies reached the goal in 200 evaluation
episodes: no episode ended with the goal bonus. What they learned is to pile up progress
reward quickly (about 190 for PPO in 19 decisions) and then end the episode, and PPO's
evaluation episodes were all the same. Whether that run is a shortcut or an unfinished
route was not looked into.

### 3. Dreamer parkour (world model)

Episode length counts decisions issued. A terminal observation adds the last reward
without an extra decision. The CPU tests exercise replay sampling, a world-model
update, an imagined rollout, actor and critic updates and checkpoint restoration.

`train_dreamer.py` is a **simplified Dreamer**, not DreamerV3: the latent state is
a diagonal Gaussian and none of the V3 robustness techniques (symlog, two-hot
targets, categorical latents) are used. It learns a recurrent world model (RSSM)
with observation, reward and continuation heads, and trains an actor and a critic
on trajectories imagined from replayed states. All Marios share the weights.

```powershell
python train_dreamer.py --time-scale 3.0
```

| Argument | Meaning | Default |
|---|---|---|
| `--env` | Unity player | Editor |
| `--run-id` | run name; models go to `models/<run-id>/` | timestamp |
| `--resume` | continue the run given by `--run-id` | off |
| `--force` | overwrite an existing run | off |
| `--tb-logdir` | TensorBoard directory | `./tensorboard_logs` |
| `--time-scale` | Unity time scale | `3.0` |
| `--batch-size` | sequences per world model update | `256` |
| `--seq-len` | sequence length | `50` |
| `--horizon` | imagination horizon | `15` |
| `--imagine-batch` | imagined trajectories per update | `256` |
| `--train-every` | environment steps between updates | `50` |
| `--capacity` | replay buffer size in steps | `200000` |
| `--max-steps` | stop after N steps (0 = until Ctrl+C) | `0` |
| `--device` | `cuda` or `cpu` | `cuda` if available |
| `--no-graphics` | run the player without rendering | off |
| `--timeout` | Unity connection timeout (s) | `300` |

`.\train_dreamer_multiagent.ps1` runs it with settings for a large GPU (batch 2048
with CUDA, 256 without). The number of Marios is not a trainer argument: set
**Agent Count** on the `DreamerEnvironment` object of the scene.

**Result so far:** not learned. The run was stopped at about 400,000 steps (4 parallel
Marios, about 4,000 steps per minute) and the last saved actor reached the goal in none of
100 evaluation episodes.

**Observations (47):**

| Field | Indices |
|---|---|
| Position | 0-2 |
| Vector and distance to the goal | 3-6 |
| Velocity | 7-9 |
| Previous velocity | 10-12 |
| Airborne, moving | 13-14 |
| 12 raycasts (distance, height difference) | 15-38 |
| Distance to the ground below | 39 |
| Elapsed time, ranking | 40-41 |
| Previous actions | 42-46 |

**Actions:** the same as competitive parkour.

**Rewards:** progress toward the goal (2.5 per meter) plus milestones of +3; a small
speed bonus while setting a new closest distance; +50 at the goal plus a time bonus.
No penalty for each step, for falling or for the timeout (60 s).

**TensorBoard metrics:** `world_model/{obs,reward,continue,kl,total}_loss`,
`policy/{actor_loss,critic_loss,returns_mean}`, `Rewards/*`, `EpisodeLength/*`.

### 4. Team battle

For a short end-to-end self-play test, build `TeamBattle.unity` with the headless
build method below and set `-buildOut Builds/TeamBattle/TeamBattle.exe`. Run from
`unity/` with the ML-Agents environment active.

```powershell
mlagents-learn config/team_battle_smoke.yaml --env Builds/TeamBattle/TeamBattle.exe --run-id team_smoke --no-graphics --time-scale 60 --base-port 6500
```

This preset uses batches of 256, 1,024 transitions per buffer, opponent snapshots
every 1,000 steps and team changes every 2,000 steps. The 6,000-step target tests
the training path and ONNX export. Use the full configuration for training.
If forcing CPU on a CUDA installation produces a mixed-device error, set
`$env:CUDA_VISIBLE_DEVICES = "-1"` in a separate PowerShell session before running
with `--torch-device cpu`. Close that session to restore normal GPU visibility.
The [experiment notes](../comparison/RESULTS.md) describe the measured run.


Two teams of 5 Marios, trained with MA-POCA (`TeamBattleEnvironment.cs`,
`TeamBattleAgent.cs`). Both teams share the behavior `MarioTeamBattle`.

```powershell
mlagents-learn config/team_battle_poca.yaml --run-id team_battle_v1
```

`Assets/ParkourRL/Config/mario_team_battle.yaml` is an alternative POCA config.

- Each Mario has 100 health. A kick/punch within 2 m does 20 damage, a stomp
  within 2.5 m does 15.
- A battle ends when a team is eliminated or after 120 s. The team with more
  survivors wins; equal numbers are a draw.
- **Observations (56):** position (3), velocity (3), airborne (1), 8 raycasts
  (16), ground distance (1), time (1), 5 teammate slots and 5 enemy slots
  (position X, Z and health, 30), own health (1).
- **Actions:** 2 continuous and 3 discrete branches.
- **Individual rewards:** +0.5 for landing a hit, -1 for being hit, -2 for being
  eliminated, -5 more for wandering twice the arena radius away, and 0.05 per meter
  gained on the nearest enemy (the same is lost when moving away). There is no penalty
  for each step or for time.
- **Team rewards:** +1 for each eliminated enemy; at the end the winner gets +10
  plus 0.25 per second left and the loser -3; a draw gives both +2.

### 5. Chase (pursuer against fugitive)

Two SAC policies, `ChasePursuer` and `ChaseFugitive`.

```powershell
.\train_chase.ps1
```

It takes the same switches as `train_mario.ps1`.

**Observations (31):**

| Field | Indices |
|---|---|
| Position relative to the arena | 0-2 |
| Velocity | 3-5 |
| Grounded | 6 |
| Vector and distance to the opponent | 7-10 |
| Opponent velocity | 11-13 |
| Elapsed time / 30 s | 14 |
| 8 raycasts (distance, height difference) | 15-30 |

**Actions (5 continuous):** joystick X, joystick Y, jump, kick/punch,
crouch/stomp. Buttons are pressed above 0.5.

**Rewards:** small terms for closing in (pursuer) or keeping away (fugitive), and
-0.05 for each step outside the arena. The pursuer wins by landing a kick (within 2 m) or a stomp (within
2.5 m): +8.8 for it and -9.2 for the fugitive. If the 30 s run out, the fugitive
gets +6 and the pursuer -6.

**Result so far:** the pursuer learned: it catches the fugitive in 55% of the episodes,
against 0% for random actions. The fugitive's side was not measured.

SAC updates the networks very often. To keep Unity responsive, the config uses
`time_scale: 1.0` and `steps_per_update: 4`, and the agents decide every 8 physics
steps.

---

## PPO benchmark

The same nominal PPO hyperparameters (`benchmarks/ppo_common.yaml`) in four
frameworks on `CompetitiveParkour`: 42 observations and a 5-value action
(joystick X, Y and three buttons pressed above 0). The budget is counted in
**transitions** (one Mario, one step): 3M transitions are about 1M environment
steps with 3 Marios.

| Canonical | SB3 | RLlib | CleanRL | ML-Agents |
|---|---|---|---|---|
| lr 3e-4 | `learning_rate` | `lr` | `learning_rate` | `learning_rate` |
| gamma 0.99 | `gamma` | `gamma` | `gamma` | `extrinsic.gamma` |
| GAE 0.95 | `gae_lambda` | `lambda` | `gae_lambda` | `lambd` |
| clip 0.2 | `clip_range` | `clip_param` | `clip_coef` | `epsilon` |
| entropy 0.01 | `ent_coef` | `entropy_coeff` | `ent_coef` | `beta` |
| value 0.5 | `vf_coef` | `vf_loss_coeff` | `vf_coef` | no equivalent |
| rollout 2048 per Mario | `n_steps` | `train_batch_size` 6144 | `num_steps` | `buffer_size` 6144 |
| minibatch 256 | `batch_size` | `sgd_minibatch_size` | 24 minibatches | `batch_size` |
| epochs 3 | `n_epochs` | `num_sgd_iter` | `update_epochs` | `num_epoch` |
| network 256 × 2 | `net_arch` | `fcnet_hiddens` | `HIDDEN=256` | `hidden_units` |

- **SB3, CleanRL, RLlib:** one policy shared by the three Marios, which are three
  sub-environments (`benchmarks/unity_vec_env.py`).
- **CleanRL:** a vendored copy of `ppo_continuous_action.py`
  (`benchmarks/_vendor/`), changed only in the hidden size.
- **ML-Agents:** `mlagents-learn` with a generated YAML. It cannot share weights
  across behaviors, so it trains three policies.
- Initialization and activations stay each framework's own.

```powershell
# Hyperparameters
python benchmark_ppo.py --list

# Smoke tests without Unity
python benchmark_ppo.py --framework sb3 --mock --mock-steps 512 --out benchmarks/runs/smoke
python benchmark_ppo.py --framework cleanrl --mock --mock-steps 2048 --out benchmarks/runs/smoke
python benchmark_ppo.py --framework rllib --mock --mock-steps 4096 --out benchmarks/runs/smoke

# Training runs (one port per framework, so they can run in parallel)
$exe = "Builds/CompetitiveHeadless/CompetitiveParkour.exe"
python benchmark_ppo.py --framework sb3 --seed 0 --out benchmarks/runs/v1 --env $exe --no-graphics
python benchmark_ppo.py --framework cleanrl --seed 0 --out benchmarks/runs/v1 --env $exe --no-graphics
python benchmark_ppo.py --framework rllib --seed 0 --out benchmarks/runs/v1 --env $exe --no-graphics

# ML-Agents: this writes the YAML and prints the mlagents-learn command to run
python benchmark_ppo.py --framework mlagents --seed 0 --out benchmarks/runs/v1 --env $exe --no-graphics

# Comparison table and plot of the training curves
python benchmarks/compare_ppo.py --dir benchmarks/runs/v1 --out benchmarks/runs/v1/compare.png
```

**Evaluation** uses one protocol for the four frameworks: Python runs the policy
deterministically and the Unity player records the official metrics. It needs a
player built to `Builds/EvalBuild/CompetitiveParkourEval.exe`.

```powershell
python evaluate.py --framework sb3 --checkpoint benchmarks/runs/v1/ppo_sb3_seed0.zip --env Builds/EvalBuild/CompetitiveParkourEval.exe --no-graphics --episodes 60 --time-scale 5.0 --additional-args -evalObserve 1 -evalEpisodes 60 -evalOut eval_sb3.csv
```

`--framework` is `sb3`, `cleanrl`, `rllib` or `mlagents`, with a `.zip`, `.pt`,
checkpoint folder or `.onnx` file as `--checkpoint`. `--additional-args` must come
last.

### Earlier results (not comparable with the current code)

These were measured before the fixes of December 2026. At that time the goal was
never detected (so success was always zero), the rewards were different, the SB3
runner mixed the three trajectories and the RLlib runner discarded part of the
data. They are kept only as a record; run the benchmark again for valid numbers.

Seed 0, 3M transitions, `time_scale 5.0`:

| Framework | Mean training reward | Last 50 | Eval mean return | Eval min distance to goal |
|---|---|---|---|---|
| ML-Agents | 103.0 | 138.1 | 54.6 | 30.6 m |
| CleanRL | 84.0 | 119.4 | 175.1 | 13.8 m |
| RLlib | 63.3 | 68.6 | 65.8 | 28.9 m |
| SB3 | 57.6 | 54.2 | 46.7 | 31.5 m |

---

## Player builds

A player build trains without the Editor. Build one from the command line, with
the Editor closed (adjust the path to your Unity installation):

```powershell
& "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" -batchmode -nographics -quit -projectPath . -executeMethod ParkourRL.HeadlessBuild.BuildCompetitive -buildOut Builds/CompetitiveHeadless/CompetitiveParkour.exe -logFile Builds/build.log
```

For another scene add, for example,
`-buildScene Assets/ParkourRL/Scenes/DreamerParkour.unity` and change
`-buildOut`. The method copies `baserom.us.z64` next to the executable; without
the ROM there, Mario does not move. The targets are Windows 64-bit.

---

## Experiment tracking

The Python trainers log to MLflow in `mlflow.db` and to TensorBoard.
`train_mlops.py` wraps `mlagents-learn` and logs the config and the resulting
ONNX models:

```powershell
python train_mlops.py --config Assets/ParkourRL/Config/mario_parkour.yaml --run-id parkour_v1
```

Arguments it does not know (`--resume`, `--force`, `--no-graphics`, …) go to
`mlagents-learn`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

```powershell
tensorboard --logdir tensorboard_logs
```

ML-Agents writes its own TensorBoard files to `results/`.

---

## Troubleshooting

| Symptom | What to do |
|---|---|
| The trainer times out waiting for Unity | start the trainer first, then press Play; check that the open scene matches the config |
| Mario spawns and does not move, or "ROM not found" | `baserom.us.z64` must be in `unity/` (Editor) or next to the player executable |
| `mlagents` does not install | use Python 3.10 (`.\setup_training_env.ps1 -Recreate`) |
| RLlib: `module 'pyarrow' has no attribute 'PyExtensionType'` | keep `pyarrow<21` from `requirements-benchmark.txt` |
| RLlib: `cannot import name 'packaging' from 'pkg_resources'` | keep `setuptools==69.5.1` from `requirements-benchmark.txt` |
| Unity stutters during chase training | lower `time_scale` or raise `steps_per_update` in `config/chase_training_sac.yaml` |

---

## References and licenses

- [ML-Agents Toolkit](https://github.com/Unity-Technologies/ml-agents) (Apache 2.0)
- [libsm64-unity](https://github.com/libsm64/libsm64-unity) (see
  [`LICENSE`](LICENSE))
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) (MIT)
- [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT)
- [PyTorch](https://pytorch.org/) (BSD)
- Super Mario 64 is property of Nintendo. This project is not affiliated with
  Nintendo and does not distribute the ROM.
