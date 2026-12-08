# Godot vs Unity on the same task

One parkour task, implemented twice, and one Python script that trains both with the same
Stable-Baselines3 PPO. The two sides are
[`godot/rl_compare`](../godot/rl_compare) and
[`unity/Assets/ParkourRL/Scripts/Compare`](../unity/Assets/ParkourRL/Scripts/Compare).

## The task

Run and jump over three platforms (two 2 m gaps, each platform 0.5 m higher than the one
before) to reach the goal. Coordinates and the physics are those of libsm64.

| | |
|---|---|
| Agents | 8 Marios per engine instance, each on its own copy of the course |
| Observations (13) | offset to the goal, position, velocity, facing (sin, cos), height above the floor, on the ground |
| Actions (5, continuous) | stick x, stick y, and the buttons A, B and Z, held while positive |
| Decision rate | every 4 libsm64 ticks (7.5 per second of game time) |
| Reward | meters of progress toward the goal, -0.02 per decision, +10 at the goal, -2 for falling |
| Episode end | goal (within 1.5 m), fall (below -5 m) or 300 decisions |

The constants live in `compare_task.gd` and `CompareTask.cs`, which must stay in step.

## Is it really the same environment?

`compare.py check` sends both engines the same random inputs and compares, episode by
episode, every observation and reward:

| | |
|---|---|
| Episodes played in both engines | 699 (23,578 decisions) |
| Identical (tolerance 0.001) | 672 |
| Different | 27, every one of them after Mario grabbed a ledge |
| Episodes without a ledge grab | 611, none different |

The one difference found is in climbing up from a ledge: the two projects ship different
builds of libsm64, and after a ledge grab the one used by Godot gets Mario back on his
feet sooner than the one used by Unity.

## Results

Three seeds per engine, 1,000,000 steps each, same PPO settings (see `compare.py`):

![Share of training episodes that reach the goal, by engine](learning_curves.png)

| Engine | Seed | Success, deterministic | Success, sampled | Decisions per episode, sampled | Training time |
|---|---|---|---|---|---|
| Godot | 0 | 100% | 100% | 18 | 12 min |
| Godot | 1 | 100% | 100% | 18 | 12 min |
| Godot | 2 | 100% | 99.5% | 37 | 15 min |
| Unity | 0 | 100% | 100% | 19 | 19 min |
| Unity | 1 | 100% | 100% | 17 | 19 min |
| Unity | 2 | 100% | 100% | 18 | 17 min |

- **Both engines learn the task**, in every run.
- **A policy plays the same in the engine it never saw.** Each of the six models was
  evaluated in the other engine: it reached the goal in every episode, and its
  deterministic mean return matched the one from its own engine within 0.000001.
- **Godot's mean curve is ahead** between about 300,000 and 600,000 steps. Three seeds are
  too few to say how much of that is luck, and nothing here shows what causes it.
- **Godot ran faster here**: with random actions, about 1,300 steps per second against
  750 for Unity. The times above come from one Windows PC that was running other training
  at the same moment, so read them as rough.

The fall penalty matters. With -10 instead of -2, the first Godot run learned to stand
still before the first gap (0% success after 1,000,000 steps) while the first Unity run
learned the course. That Unity policy scored the same in Godot, so the environment was not
what set them apart.

## Running it

Use the Python 3.10 environment of the Unity project and add godot-rl without its
dependencies (they would replace pinned versions):

```powershell
.\unity\venv_mlagents\Scripts\Activate.ps1
pip install godot-rl==0.8.2 --no-deps
```

Build both engines, with the ROM in `godot/` and `unity/` as usual. The Godot binary also
needs a copy of the ROM next to it, and its path cannot contain spaces:

```powershell
godot --headless --path godot --export-release "Windows Desktop" export/win64/libsm64-godot-demo.exe
Copy-Item godot\baserom.us.z64 godot\export\win64\
```

With the Unity Editor closed, from the `unity/` folder:

```powershell
& "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" -batchmode -nographics -quit -projectPath . -executeMethod ParkourRL.HeadlessBuild.BuildCompetitive -buildScene Assets/ParkourRL/Scenes/CompareTask.unity -buildOut Builds/CompareTask/CompareTask.exe -logFile Builds/compare_build.log
```

Then:

```powershell
$godot = "godot\export\win64\libsm64-godot-demo.exe"
$unity = "unity\Builds\CompareTask\CompareTask.exe"
python comparison\compare.py check --godot $godot --unity $unity
python comparison\compare.py train --engine godot --env $godot --seed 0
python comparison\compare.py train --engine unity --env $unity --seed 0
python comparison\compare.py report
```

`train` runs 1,000,000 steps, then plays 200 episodes with the policy's mean action and 200
with sampled actions. Models, episode logs and summaries go to `comparison/results/`
(not versioned).

To watch a trained policy in Godot (needs Godot .NET, see section 8 of the
[Godot README](../godot/README.md)):

```powershell
python comparison\compare.py export comparison\results\godot_seed0.zip comparison\results\policy.onnx
godot --path godot --scene res://rl_compare/main.tscn -- --onnx=../comparison/results/policy.onnx
```
