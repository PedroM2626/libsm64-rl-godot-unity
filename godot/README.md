# libsm64 RL: Godot

Reinforcement Learning with Super Mario 64's Mario physics in Godot.

> This is the `godot/` folder of
> [libsm64-rl-godot-unity](../README.md). Paths and commands in this document are
> relative to it.

This is **not** Super Mario 64 or a port of it. Through
[libsm64](https://github.com/libsm64/libsm64), Mario's movement code runs inside
ordinary Godot scenes, and agents learn tasks with it: running to a goal, chasing
and fleeing, and team battles. The project has three training environments,
training scripts for **Stable-Baselines3 (PPO)** and **RLlib (MAPPO with a
centralized critic)**, and **ONNX** export of the policies, which can run inside
Godot (section 8).

> **Credit to the original project:** the base of this folder (the `libsm64_godot`
> addon, the GDExtension, the demo scenes and the manual) is
> **[libsm64-godot](https://github.com/Brawmario/libsm64-godot)** by
> **Brawmario**, which in turn uses **[libsm64](https://github.com/libsm64/libsm64)**.
> The RL layer (`rl_parkour`, `rl_chase`, `rl_brawl`, `rl_common` and the Godot RL
> Agents / SB3 / RLlib integration) was built on top of it here. All the credit for
> the SM64 and Godot integration goes to the original authors, see
> [Credits](#credits).

---

## Contents

1. [Requirements](#1-requirements)
2. [Project layout](#2-project-layout)
3. [Getting started (Godot)](#3-getting-started-godot)
4. [The libsm64_godot addon](#4-the-libsm64_godot-addon)
5. [RL environments](#5-rl-environments)
6. [Training with Stable-Baselines3](#6-training-with-stable-baselines3)
7. [Multi-agent training with RLlib / MAPPO (brawl)](#7-multi-agent-training-with-rllib--mappo-brawl)
8. [Inference (using a trained model)](#8-inference-using-a-trained-model)
9. [Export and CI](#9-export-and-ci)
10. [Architecture notes](#10-architecture-notes)
11. [Troubleshooting](#11-troubleshooting)
12. [Credits](#credits)

---

## 1. Requirements

| Component | Version / detail |
|---|---|
| Godot Engine | **4.5.2** (the project uses `config/features=4.5`) |
| Compiled GDExtension | in `addons/libsm64_godot/extension/bin`; **the binaries are not in the repository**: copy them from a build of the original project or compile them (section 9) |
| Python (training) | **3.11**, in a virtualenv you create (see below) |
| Super Mario 64 ROM (USA) | SHA-256 `17ce0773…bb21d91` (see below; **not included**) |
| Godot .NET and .NET SDK 8 or newer | only to run trained ONNX policies inside Godot (section 8) |
| GPU | optional (PyTorch uses CUDA when available; CPU works) |

### Super Mario 64 ROM (USA)

For legal reasons the ROM is **not** distributed here (git ignores
`baserom.us.z64`). To run any scene you need a USA ROM of SM64 whose SHA-256 is
exactly:

```
17ce077343c6133f8c9f2d6d6d9a4ab62c8cd2aa57c40aea1f490b4c8bb21d91
```

Put the file in this folder (the Godot project root) as `baserom.us.z64`. The three
training scenes look for it in the project, in the working directory and next to
the executable (`rl_common/rl_arena.gd`). `LibSM64Global.load_rom_file()` checks
the hash.

### Python dependencies

There are two stacks, each in its own virtualenv:

| File | Used for |
|---|---|
| `requirements.txt` | Stable-Baselines3 training (section 6) |
| `requirements.rllib.txt` | RLlib MAPPO (section 7); includes the file above and pins Ray 2.48.0 |

```powershell
py -3.11 -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

On Linux/macOS: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

The pins start from `godot-rl==0.8.2`, which requires `stable-baselines3<=2.4.0`
and `gymnasium<=1.0.0`; the comments in the files explain the rest.

---

## 2. Project layout

```
.
├── addons/
│   ├── libsm64_godot/        # SM64 addon (original project by Brawmario)
│   │   ├── static/           # LibSM64Global (ROM, init/terminate)
│   │   ├── libsm64_mario/    # LibSM64Mario (Mario's Node3D)
│   │   ├── handlers/         # static surfaces and moving objects
│   │   ├── components/       # physical properties of the surfaces
│   │   └── extension/        # .gdextension (binaries in bin/, not in git)
│   └── godot_rl_agents/      # RL addon (controllers, sensors, sync, ONNX)
├── extension/                # C++ sources of the GDExtension (SConstruct, src/, doc_classes/)
├── libsm64_godot_demo/       # demo scenes of the original addon
├── rl_parkour/               # environment 1: run to the goal
├── rl_chase/                 # environment 2: chaser against runner
├── rl_brawl/                 # environment 3: multi-agent team battle
├── rl_compare/               # the task shared with Unity (see ../comparison)
├── level_tools/              # reads and builds scenes for ../comparison (export_level.py, import_scene.py)
├── rl_common/                # SB3 training (train_sb3.py) and arena setup (rl_arena.gd)
├── docs/                     # addon manual (manual.md and images)
├── export_presets.cfg        # Windows / Linux / macOS / Web presets
├── LibSM64 Godot RL.csproj   # C# solution for ONNX inference
├── requirements*.txt         # Python dependencies
├── logs/                     # TensorBoard and checkpoints (local, ignored by git)
└── models/checkpoints/       # model checkpoints (local, ignored by git)
```

Main scene of the Godot project: `res://libsm64_godot_demo/main.tscn`.

---

## 3. Getting started (Godot)

1. Open Godot **4.5.2** and import this folder.
2. Enable the `LibSM64 Godot` plugin in **Project > Project Settings > Plugins**
   (if an extension error shows up, reload the project).
3. Put the ROM in this folder as `baserom.us.z64`.
4. Run the demo scene (`libsm64_godot_demo/main.tscn`) or one of the training
   scenes:
   - `rl_parkour/main.tscn`
   - `rl_chase/chase_main.tscn`
   - `rl_brawl/brawl_main.tscn`

Without the ROM the scenes report `ROM not found` and do not create the world.

---

## 4. The libsm64_godot addon

The full addon documentation is in the original project and in
[`docs/manual.md`](docs/manual.md). These are the pieces the RL environments use:

- **`LibSM64Global`**: loads the ROM (`load_rom_file()` with a SHA-256 check) and
  creates and destroys the world (`init()` / `terminate()`).
- **`LibSM64Mario`** (`extends Node3D`): Mario; a scene can have several. The RL
  agents extend it through `RLMario` (see section 10).
- **`LibSM64StaticSurfacesHandler`**: loads the meshes of the
  `libsm64_static_surfaces` group as static collision (`load_static_surfaces()`).
- **`LibSM64SurfaceObjectsHandler`**: moving collision objects.
- **`LibSM64AudioStreamPlayer`**: the audio generated by libsm64.
- Mario's physics runs at **30 ticks/s** (`LibSM64.tick_delta_time`); use
  **simple, low-poly** meshes for collision.

---

## 5. RL environments

All environments follow the protocol of the **Godot RL Agents** addon
(`addons/godot_rl_agents`): each agent extends `AIController3D` and implements
`get_obs()`, `get_reward()`, `get_action_space()`, `set_action()` and `reset()`.
When an episode ends, the agent (parkour) or the environment (chase and brawl)
adds the final reward, sets `done` and respawns the Marios at once; the `sync`
node (default port **11008**) reads `reward` and `done` on the next step.

The `main` scenes create **`num_envs` (default 4)** copies of the environment side
by side. To speed up the physics, pass `--speedup=N` on the Godot command line
(`sync` overrides the `time_scale` of the scene). Time limits are counted in
**physics frames** (60 per second of game time); with `action_repeat=8` each agent
step lasts 8 frames.

Observations are in **[-1, 1]**: relative positions ÷ 30 m and velocities ÷ 30 m/s
(clamped), facing angle ÷ π, SM64 action id ÷ 511, an "in the air" bit and a ray
sensor (8×4 rays, 10 m range, 60°×60° cone) that follows Mario's position and
heading.

> **Models trained before 2026-12-08 no longer work:** the scale and meaning of the
> observations changed.

The action space is the same in the three environments (5 continuous channels):

| Channel | Effect |
|---|---|
| `stick_x`, `stick_y` | Mario's analog stick (-1 to 1) |
| `button_a` | jump (> 0 = pressed) |
| `button_b` | punch / attack (> 0 = pressed) |
| `button_z` | crouch / ground pound (> 0 = pressed) |

Implemented in `rl_parkour/mario_agent.gd` (`set_action()` sets `RLMario.rl_*`).

### 5.1 `rl_parkour`: run to the goal

- **Scene:** `rl_parkour/main.tscn` (environment `parkour_env.tscn`).
- **Agent:** `MarioAgent` (`mario_agent.gd`) with `RLMario` (`rl_mario.gd`).
- **Observation (41 values):** relative goal position (3), velocity (3), facing
  (1), action id (1), in the air (1), rays (32).
- **Reward:** `+0.5` per meter closer to the goal since the last decision (the same
  is lost when moving away, so going back and forth earns nothing); **+10** on
  arrival (< 2 m). Falling (`y < -10`) only ends the episode, with no penalty. The
  step that ends the episode gets only the final reward.
- **Episode end:** arrival, fall or 1000 frames (about 17 s).
- **Trained model:** `models/parkour.zip` (PPO, 1M steps) reaches the goal in every
  episode, in about 17 decisions, with the policy's mean or sampled actions.

  ![A trained agent climbing the three platforms to the goal](../docs/godot_parkour.gif)

  Play it through the Python bridge, which is also how the GIF was recorded:

  ```bash
  python rl_parkour/train.py --env_path export/win64/libsm64-godot-demo.exe --viz     --resume_model_path models/parkour.zip --inference --timesteps 2000
  ```

### 5.2 `rl_chase`: chase

- **Scene:** `rl_chase/chase_main.tscn` (environment `chase_env.tscn`).
- **Agent:** `ChaseAgent` (`chase_agent.gd`, extends `MarioAgent`), with
  `is_chaser` (its role) and a reference to the `enemy`.
- **Observation (42 values):** relative enemy position (3), the same 6 state values
  as parkour, a **role flag** (1 = chaser, 0 = runner), rays (32).
- **Reward:** chaser `+0.5` per meter closer to the runner and **+10** for a catch
  (< 2 m while pressing B or Z); runner `+0.01 × distance` and **-10** when caught.
  The runner also gets **-10** for falling: if falling were free, jumping off the arena
  would be the way out of being caught. The chaser gets nothing for falling.
- **Episode end:** catch, either agent falling or 900 frames (15 s), always for
  both agents at the same time.

### 5.3 `rl_brawl`: team battle (multi-agent)

- **Scene:** `rl_brawl/brawl_main.tscn` (environment `brawl_env.tscn`).
- **Teams:** configured in the editor through an array of `TeamConfig`
  (`team_name`, `team_color`, `team_texture`, `team_size`, `onnx_model_path`), see
  [`rl_brawl/README.md`](rl_brawl/README.md).
- **Agent:** `BrawlAgent` (extends `MarioAgent`); its Mario uses
  `apply_team_appearance()` (team color overlay).
- **Local observation (64 values):** velocity (3), facing (1), action id (1), in
  the air (1), health/8 (1), team (1), up to 4 enemies (relative position and
  health, 16), up to 2 allies (8), rays (32). Empty slots are zero.
- **Global state (9 per agent, for the centralized critic):** position relative to
  the arena center (3), velocity (3), health/8, alive, team. Dead agents zero
  everything but the team.
- **Reward:** `+1 × damage dealt`, `+5 × kills`, `-1 × damage taken`,
  `-5 × deaths` (adjustable weights: `damage_reward`, `kill_reward`,
  `damage_taken_penalty`, `death_penalty`, `survival_reward`), plus `0.1` per meter
  closer to the nearest enemy (`approach_reward`; without it, a new policy never
  lands a hit by chance and learns to stand still). Falling off the arena counts as
  a death.
- **Combat** (`brawl_env.gd`): attack with B or Z within `attack_range` after
  `attack_cooldown`; each hit does `damage_wedges` (1 by default). A match lasts
  until `max_episode_steps` (frames) or until at most one team is alive, and `done`
  applies to every agent of the arena at once (dead agents wait for the end). The
  script defaults are 2.0 m / 0.5 s / 900 frames, but the training scene
  `brawl_main.tscn` sets **1.0 m / 1.0 s / 1000 frames, with 2 teams of 3 Marios**.
- **Policies:** one per team (`team_0`, `team_1`, …), see section 7 and
  [`rl_brawl/README.rllib.md`](rl_brawl/README.rllib.md).

---

## 6. Training with Stable-Baselines3

One shared script serves the three environments:

```
rl_common/train_sb3.py            # implementation
rl_parkour/train.py               # thin wrappers
rl_chase/train.py
rl_brawl/train.py                 # one shared policy; for team policies see section 7
```

Usage (`python -m rl_common.train_sb3 ...` works too):

```bash
# Train in the editor (start the script, then press Play on the training scene)
python rl_parkour/train.py --timesteps 1000000 --experiment_dir logs/parkour --experiment_name run1

# Much faster: an exported binary, 8 instances, 16x physics
python rl_parkour/train.py --env_path export/win64/libsm64-godot-demo.exe \
  --n_parallel 8 --speedup 16 --timesteps 1000000 \
  --experiment_dir logs/parkour --experiment_name run1 \
  --save_model_path models/parkour_run1 --onnx_export_path models/parkour_run1.onnx
```

One export serves every environment: each `train.py` tells the binary which scene
to open (`--scene` changes it). Export from the command line, for example:

```bash
godot --headless --path . --export-release "Windows Desktop" export/win64/libsm64-godot-demo.exe
```

Parkour on a laptop (Windows, PPO on CPU), in environment steps per second:

| Setup | Steps/s |
|---|---|
| real time (`--speedup 1`), 1 instance | 29 |
| `--speedup 8`, 1 instance | 170 |
| `--speedup 16`, 4 instances | 326 |
| `--speedup 16`, 8 instances | 392 |

The path of the binary cannot contain spaces (a limitation of `godot-rl`).

Main flags: `--env_path` (binary; leave it out to train in the editor), `--viz`
(show the simulation), `--n_parallel`, `--speedup`, `--seed`,
`--resume_model_path` (continue or run inference), `--save_model_path`,
`--save_checkpoint_frequency`, `--onnx_export_path`, `--inference`,
`--linear_lr_schedule`, `--timesteps`.

Default hyperparameters (PPO, `MultiInputPolicy`): `lr=0.0003`, `n_steps=32`,
`ent_coef=0.0001`. TensorBoard logs go to `--experiment_dir`:

```bash
tensorboard --logdir logs
```

> **SB3 and Ray:** SB3 and `ray[rllib]` are alternative stacks (section 6 **or**
> section 7). The script warns if `ray` is installed in the same virtualenv.

---

When continuing with `--resume_model_path`, the trainer keeps the SB3 step
counter and may reuse the existing checkpoint folder. `--timesteps` specifies
additional training. A new run still needs an unused checkpoint folder. Checkpoints
are saved at least one vector step apart. For paired Godot and Unity runs, use
the [comparison commands](../comparison/EXPERIMENTS.md) from the repository root.
Those commands use a separate checkpoint directory, CSV log and cumulative
`--total` option.

## 7. Multi-agent training with RLlib / MAPPO (brawl)

Files: `rl_brawl/train_rllib_mappo.py`, `rl_brawl/rllib_config.yaml`,
`rl_brawl/rllib_models.py` (details in
[`rl_brawl/README.rllib.md`](rl_brawl/README.rllib.md)).

Use a separate virtualenv with `requirements.rllib.txt`.

```bash
# In the editor: start the trainer, then press Play on rl_brawl/brawl_main.tscn
python rl_brawl/train_rllib_mappo.py --experiment_dir logs/rllib

# With an exported binary (section 6), which is much faster
python rl_brawl/train_rllib_mappo.py --env_path export/win64/libsm64-godot-demo.exe --speedup 16 --experiment_dir logs/rllib
```

How it works:

- Each team is one RLlib policy (`team_0`, `team_1`, …). The agent to policy
  mapping follows the spawn order (`_spawn_teams()`), repeated per environment, so
  `--num_teams`, `--team_size` and `--num_envs` **must match the scene** (the
  defaults 2/3/4 match `brawl_main.tscn`).
- The algorithm is **MAPPO**: the actor sees the local observation and a
  **centralized critic** (`CentralCriticModel`) reads the global state.
- Default config (`rllib_config.yaml`): PPO with Torch, `[256, 256]` ReLU network,
  `lr=0.0003`, `train_batch_size=4000`, `sgd_minibatch_size=128`,
  `num_sgd_iter=10`, `clip_param=0.2`, `MeanStdFilter`, 1M timesteps.
- With `num_env_runners=0` the local worker connects on port **11008** (Godot
  running from the editor). At the end the policies of the best checkpoint are
  exported to ONNX (section 8). Metrics are written to the experiment directory
  (`result.json`, `progress.csv`, TensorBoard events).
- For RLlib a whole Godot instance is a single episode: the agents of an arena that
  finished early stay idle until the other arenas finish.
- Ray keeps its temporary files in its default location (`--ray_temp_dir` changes
  it).

---

## 8. Inference (using a trained model)

- **SB3, from Python:**
  `python rl_parkour/train.py --resume_model_path <model.zip> --inference --timesteps <n>`
  (the scene or binary has to run the same way as in training).
- **ONNX files:**
  - SB3: `--onnx_export_path` when training.
  - RLlib (brawl): `<trial folder>/onnx_export/team_N.onnx`, written after
    training. For an existing checkpoint:
    `python rl_brawl/train_rllib_mappo.py --export_checkpoint <checkpoint dir>`.
    The file takes `obs`, `state` and `state_ins` with a batch of 1, returns the 5
    action means and includes the observation filter.
  - MAPPO models trained before 2026-12-08 used `free_log_std`, which made
    `button_b` and `button_z` ignore the observations: train them again.
- **Watching a policy inside Godot:** the ONNX wrapper of the addon is written in
  **C#**, so use Godot **.NET**. Build the solution once (the editor does it when
  you press Play), then pass the model after `--`:

  ```bash
  dotnet build "LibSM64 Godot RL.sln"
  godot --path . --scene res://rl_parkour/main.tscn -- --onnx=models/parkour_run1.onnx
  ```

  The shipped parkour model reaches the goal in every episode this way too. This was
  not always so: the keys of `get_action_space()` used to be in the order `stick_x`,
  `stick_y`, `button_a`, ... while gymnasium 1.0 (pinned in `requirements.txt`) sorts the
  keys of a Dict space. A model outputs one value per action in the sorted order, so
  inside Godot it pressed the wrong buttons: Mario ran to the side and fell, while the
  same model reached the goal over the Python bridge. The keys are now written in
  alphabetical order, and `tests/test_action_order.py` checks that every agent keeps
  them so. A model trained with another gymnasium (older than 1.0 keeps the order of the
  dictionary) would be the other way round, so train with the pinned versions.

  `--onnx` drives every agent of the scene with one policy. For the brawl, a
  policy per team goes in **Onnx Model Path** on each `TeamConfig` of the
  environment. The standard (non .NET) Godot still trains and runs the demo, but
  cannot run ONNX models.

---

## 9. Export and CI

Presets (`export_presets.cfg`): **Windows Desktop** (`export/win64/`),
**Linux/X11** (`export/linux64/`), **macOS** (`export/macos/`) and three **Web**
variants.

The **CI** (`.github/`, at the repository root) compiles the GDExtension for
Windows, Linux, macOS and Web, exports the demo and uploads the artifacts. A tag
push also creates a GitHub release.

`extension/godot-cpp` and `extension/libsm64` are submodules, at the same commits
that version 2.7.2 of the original project uses. To compile by hand:

1. Fetch the submodules:

   ```bash
   git submodule update --init
   ```

2. Build [libsm64](https://github.com/libsm64/libsm64) and copy (do not move) the
   library from `extension/libsm64/dist/` to
   `addons/libsm64_godot/extension/bin`. Its Makefile builds without optimization, and
   the CI adds `-O2 -ffp-contract=off` to `CFLAGS` in it first: Mario then simulates
   about 1.3 times as fast, with the same physics. Do the same to train quickly:

   ```bash
   sed -i 's/^CFLAGS := /CFLAGS := -O2 -ffp-contract=off /' extension/libsm64/Makefile
   ```
3. In the `extension` folder, run `scons target=template_debug` (debug) or
   `scons target=template_release` (release). On Windows with MinGW add
   `use_mingw=yes`.

---

## 10. Architecture notes

- **Mario reset:** `RLMario.respawn()` destroys and recreates Mario, because
  teleporting him would keep the action, health and velocity of the previous
  episode. Exception: a Mario that has not ticked yet is only teleported, because
  deleting it crashes libsm64.
- **Inputs:** `RLMario` overrides `_make_mario_inputs()` to read `rl_stick` and
  `rl_button_*` instead of the keyboard.
- **No interpolation:** `RLMario` turns `interpolate` off and copies the state
  every physics frame, so observations and episode ends read the simulation and
  not the rendering.
- **Surfaces:** the `main` scenes place every arena first and then call
  `load_static_surfaces()` once (each call replaces the previous one).
- **Ray collision and fall floor:** `rl_common/rl_arena.gd` creates a collision
  body for every mesh (`RayCast3D` does not see meshes) and an invisible floor at
  `y = -15`. Without it libsm64 treats the void as a wall and Mario cannot fall.
- **Brawl:** the agents are created in code, so `sync` is only created after they
  exist.

---

## 11. Troubleshooting

| Symptom | What to do |
|---|---|
| `ROM not found` | put `baserom.us.z64` in this folder |
| `LibSM64...` classes not declared | the extension is not in `addons/libsm64_godot/extension/bin` (section 9) |
| `Couldn't connect to Python server` | start the training script and press Play again |
| Port 11008 already in use | stop the previous training run |
| `pyarrow requires NumPy 2.0 or newer` | install from `requirements.rllib.txt`, which pins `pyarrow` |
| `FileNotFoundError` with a very long path in Ray (Windows) | do not point `--ray_temp_dir` inside the project; the limit is 260 characters |

---

## Credits

- **[libsm64-godot](https://github.com/Brawmario/libsm64-godot)** (Brawmario):
  addon, GDExtension, demo scenes and manual. MIT license, © 2022 Renato
  Rotenberg (see [`LICENSE`](LICENSE)).
- **[libsm64](https://github.com/libsm64/libsm64)**: Mario's code as a library.
- **[Godot RL Agents](https://github.com/edbeeching/godot_rl_agents)** (Edward
  Beeching): `addons/godot_rl_agents` and the `godot-rl` package.
- **Super Mario 64** is property of Nintendo. This project is not affiliated with
  Nintendo and does not distribute the ROM.
