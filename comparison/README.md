# Godot vs Unity on the same tasks

Four tasks run on both engines. The original benchmark uses Stable-Baselines3 PPO.
See the [experiment guide](EXPERIMENTS.md) for automated grids, recovery and alternative
algorithms, and [results](RESULTS.md) for transfer tests and failure analysis.

The two implementations are
[`godot/rl_compare`](../godot/rl_compare) and
[`unity/Assets/ParkourRL/Scripts/Compare`](../unity/Assets/ParkourRL/Scripts/Compare).

The tasks are data, not code: each one is a JSON file that both engines read
([`tasks/`](tasks)). Coordinates and units are those of libsm64 (100 units are 1 m).

| Task | What it is | Size |
|---|---|---|
| `parkour` | Ten platforms with gaps and a narrow bridge | 10 waypoints, 400 decisions |
| `galaxy` | Four small planets with Mario Galaxy gravity: Mario runs around them and jumps from one to the next | 8 waypoints, 400 decisions |
| `shapes` | A sphere, a box, a torus and a hollow sphere, with a different gravity on each (weaker on the box, fading around the torus, weaker still inside the hollow one) | 17 waypoints, 700 decisions |
| `bob` | Bob-omb Battlefield of Super Mario 64, from your own ROM, from the start to the top of the mountain | about 100 waypoints, 1,200 decisions |

`bob` is not in the repository: the level belongs to Nintendo. Generate it from your own
ROM (see [Bob-omb Battlefield](#bob-omb-battlefield)).

## The setup

| | |
|---|---|
| Agents | 8 Marios per engine instance, each on its own copy of the course |
| Observations (24) | where the next waypoint is and where the one after it is, Mario's velocity, facing, height above the floor, on the ground, ten ground probes around him, share of waypoints reached; the vectors are in Mario's own frame, so that the same policy works on a planet |
| Actions (5, continuous) | stick x, stick y, and the buttons A, B and Z, held while positive |
| Decision rate | every 4 libsm64 ticks (7.5 per second of game time) |
| Reward | +0.01 per unit of progress toward the next waypoint (1 per meter), +1 for each waypoint, +10 at the goal |
| Episode end | goal, fall, or the decision limit |

There is no penalty for time, for each decision or for falling. A fall only ends the
episode, which already costs all the reward still to be earned. The waypoints are there so
that an agent that has not found the goal yet still has something to learn from.

A decision counts as a success when its reward is above 5, which only the goal gives.
"Course covered" is the share of waypoints reached.

The constants live in `compare_task.gd` and `CompareTask.cs`, which must stay in step.

### Galaxy gravity

Each planet pulls Mario toward its center, so his "up" is away from the center of the
nearest planet. libsm64 only knows one direction for gravity, so the code turns the
planet around Mario instead: for every Mario, the triangles of the planets within 8 m of
him are copied, rotated so that his local "up" becomes the world's, and loaded as his
collision surfaces. This runs once per tick for each Mario, with the same double-precision
math in the same order in both engines. A Mario farther than 15 m from every planet is
lost.

Planets do not have to be spheres, and gravity does not have to be as strong as libsm64's.
Every planet in a task file has a `shape` (default `sphere`):

| Shape | Fields | Up is |
|---|---|---|
| `sphere` | `radius` | away from the center |
| `box` | `size` (x, y, z) | away from the nearest point of the box: straight out of a face, diagonal off an edge or a corner |
| `torus` | `major` (ring radius), `minor` (tube radius); the ring lies flat, around the y axis | away from the nearest point of the ring |
| `hollow` | `radius` (outer), `inner`, `opening` (half angle in degrees, around the +y pole, default 40) | away from the center outside; toward the center in the cavity, so the inside wall is a floor |

All shapes except the sphere are built as triangles of at most 2 m, so that a Mario
always has ground within reach. Gravity strength is relative to libsm64's: `strength`
(default 1) scales it on the planet, `inner_strength` does it inside a hollow planet
(default: the same) and `falloff` (in units, default none) makes it fade linearly with the
distance from the surface, to nothing at that distance. The planet that pulls is the one
whose surface is nearest.

libsm64 has a fixed gravity, so a different strength is made by adding or taking away the
difference from Mario's vertical velocity on every tick he is in the air. Over a planet of
strength 0.3 he falls at a third of the speed and jumps three times as high; at 2 he falls
twice as fast. Both engines do it the same way, and `compare.py check` confirms the
results match.

## Is it really the same environment?

`compare.py check` sends both engines the same inputs and compares, decision by decision,
every observation and reward. It runs with random inputs, and with a pilot that heads for
the waypoints and so gets farther than random inputs can (`--pilot`), for 1,500
decisions per agent (12,000 total):

| Task | Inputs | Episodes played in both engines | Identical (tolerance 0.001) | Farthest it got |
|---|---|---|---|---|
| `parkour` | random | 504 | 504 | 0% of the waypoints |
| `parkour` | pilot | 212 | 212 | 90% |
| `galaxy` | random | 32 | 32 | 38% |
| `galaxy` | pilot | 114 | 114 (102 reach the goal) | 88% |
| `shapes` | pilot | 32 | 32 (13 reach the goal) | 94% |
| `bob` | pilot | 16 | 16 | 54% |

All compared episodes matched within tolerance. The pilot rerun also found no missing episodes.

## Results

Same PPO settings in both engines (see `compare.py`), 5 seeds per engine for Parkour and Galaxy and one for Shapes and Bob.
Success is measured on 200 episodes played with the policy's mean action ("deterministic")
and on 200 with actions sampled from the policy.

### Parkour (3,000,000 steps)

![Share of training episodes that reach the goal, by engine](learning_curves_parkour.png)

| Engine | Seeds that learn it | Mean success, deterministic | Mean success, sampled | Training time |
|---|---|---|---|---|
| Godot | 5 of 5 | 100% | 92.1% | 59–78 min (104 with the PC busy) |
| Unity | 3 of 5 | 60% | 46.1% | 56–61 min |

Godot learned the course with every seed. Unity learned it with seeds 0, 1 and 2 (sampled
success 66–93%), and with seeds 3 and 4 it stopped at about 68% of the course for the
whole run. Five seeds are few: 3 of 5 against 5 of 5 can be luck, and nothing here shows
what causes it.

### Galaxy (1,000,000 steps)

![Share of training episodes that reach the goal, by engine](learning_curves_galaxy.png)

| Engine | Mean success, deterministic | Mean success, sampled | Training time |
|---|---|---|---|
| Godot | 82.5% | 99.9% | 41–57 min |
| Unity | 85% | 100% | 27–37 min |

Both engines learn it with every seed. Three of the ten runs (Godot seeds 0 and 1, Unity
seed 1) have a mean action that stalls somewhere, so that their deterministic success is
only 25–75% while their sampled success is 100%.

### Shapes (3,000,000 steps, one seed)

This is the original run. The campaign later trained [five seeds per engine](RESULTS.md#shapes-with-five-seeds).

![Share of training episodes that reach the goal, by engine](learning_curves_shapes.png)

| Engine | Success, deterministic | Success, sampled | Course covered, sampled | Training time |
|---|---|---|---|---|
| Godot | 0% | 90% | 95.2% | 97 min |
| Unity | 50% | 88.5% | 94.9% | 54 min |

![Agents trained in Unity, playing in Godot: they cross the box, the torus and the hollow planet](../docs/shapes.gif)

Both engines learn to cross the sphere, the box, the torus and the hollow planet and to
reach the goal inside it about nine times in ten with sampled actions. As in the other
tasks the deterministic policy can stall (Godot's never reaches the goal), and one seed
is not enough to compare the engines.

### Bob-omb Battlefield (6,000,000 steps, one seed)

![Share of training episodes that reach the goal, by engine](learning_curves_bob.png)

| Engine | Success, deterministic | Success, sampled | Course covered, sampled | Training time |
|---|---|---|---|---|
| Godot | 0% | 18.5% | 77.1% | 195 min |
| Unity | 0% | 20.5% | 75.6% | 155 min |

The level is only partly learned: about one episode in five reaches the top with sampled
actions. The deterministic policy gets to 91–94% of the course and runs out of time. More
steps or more seeds would be needed to say more.

### Speed

Unity was faster, on average 1.3 times in parkour and 1.6 times in galaxy. The times come
from one Windows PC that was running other training at the same moment, so read them as
rough.

One engine instance steps its Marios one after the other on a single core, so
`train --processes N` starts N instances, each with a share of the task's Marios, and steps
them at the same time. The Marios stay the same in number (8 by default, which must divide
by N), so the configured PPO batch and rollout sizes stay fixed. Steps per second of the
environment alone (random actions, one i9 with 32 threads, noisy):

| Marios | Instances | Godot | Unity (time scale 100) |
|---|---|---|---|
| 8 | 1 | 1,700–1,950 | 2,100–2,450 |
| 8 | 4 | 2,700 | 3,060 |
| 32 | 1 | 2,270 | 3,130 |
| 32 | 8 | 6,570 | 8,020 |

With the 8 Marios of the tasks the gain is about 1.5 times, because each instance is left
with two; more Marios (change `agents` in the task file, which also changes the size of
every PPO update) make it larger. In Unity, with 8 Marios and the default time scale of 20,
more instances did not help (about 1,260 steps per second with 1, 2, 4 or 8), and 100 did,
so pass `--speedup 100` together with `--processes`. A 40,000-step run with 4 instances works from start to evaluation in both engines; a full-length training with 4 was not repeated. The
[campaign](EXPERIMENTS.md#full-campaign) trains Shapes and Bob at full length with 2 instances.
PPO's own update is a single thread on top of this and was not sped up. Running several
independent trainings at once uses more of the CPU: three together reached about 2.2 times the
total throughput of one (see [parallel training](RESULTS.md#parallel-training-and-cpu-affinity)).

Another cost was in Godot: `LibSM64.mario_tick` copies Mario's mesh, about a thousand
triangles, into Godot arrays on every tick, whether or not anyone draws it. The new
`LibSM64.mario_tick_state` returns only the state and the comparison uses it when running
without a window: about 15% more steps per second (1,690 to 1,940, median of five runs). The
physics are the same: `compare.py check` still finds every episode identical in both engines.

## A third engine

[`native/`](native) runs the same tasks without a game engine. It matches both engines on the four
tasks and steps them 3.6 to 16 times faster. [Training with it](native/README.md#train) in Parkour is more
than twice as fast, and its policies play the same in Godot and Unity.

## Moving levels between the engines

`export_level.py` turns a scene of either engine into a task file, which all of them can play:

```powershell
# What libsm64 collides with in the scene, and the names of its objects
python comparison\export_level.py unity --exe "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" --scene Assets/ParkourRL/Scenes/CompetitiveParkour.unity --list
# The task: where Mario starts and what he must reach, in order
python comparison\export_level.py unity --exe "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" --scene Assets/ParkourRL/Scenes/CompetitiveParkour.unity --spawn SpawnPoint --waypoints Platform_1 Platform_2 Goal --out comparison\tasks\local\competitive.json
# The same for Godot (.NET)
python comparison\export_level.py godot --exe <godot> --scene res://rl_parkour/parkour_env.tscn --spawn RLMario --waypoints MidPlatform Target --out comparison\tasks\local\godot_parkour.json
```

Then use `--task competitive`. The geometry comes from the group `libsm64_static_surfaces` in
Godot and from the `SM64StaticTerrain` components in Unity, as in the games. Close the Unity
Editor first, or use *Tools > SM64 > Export level geometry...* in it and pass the file with
`--raw`. An exported Godot player also works as `--exe`, but the resources that a scene uses
are then the ones it was exported with.

- A waypoint may be a marker, which is moved down to the floor, or a platform, which means its
  top. `--route` adds the waypoints of a walkable way between them. It only knows short jumps,
  so courses with long ones need their platforms named.
- The scene as saved is exported. What scripts build or move when the game starts is not in it,
  and the platforms that move are left out with a warning.
- Tasks have a surface type per triangle, but no terrain type or force. The exporter warns when
  a scene uses them.
- The start may move up to 8 units, because Godot keeps it in meters: a height of 15 came back
  as 15.000001, and Mario began in the air there and on the ground in the others.
- A floor exactly 200 units above another is at the height of the ground samples. There Unity
  can round the other way and see it when the others do not. The exporter warns about it;
  moving the floor by one unit is enough.

Six scenes were exported and played in the three engines, with the pilot and with random
actions (4,000 decisions each). All 24 comparisons with the native engine matched within
0.001 after raising a floor by one unit in the two scenes that had the tie above.

`import_scene.py` goes the other way, from a task file to a scene that can be edited:

```powershell
python comparison\import_scene.py unity --exe "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" --task parkour
python comparison\import_scene.py godot --exe <godot> --task bob
# After editing it: the same rewards and limits, with the new geometry, start and waypoints
python comparison\export_level.py unity --exe "C:\Program Files\Unity\Hub\Editor\2022.3.62f3\Editor\Unity.exe" --scene Assets/LocalLevels/parkour.unity --settings comparison\tasks\parkour.json --out comparison\tasks\local\parkour_edited.json
```

To take a Godot scene to Unity, or the opposite, export it and import the task.

- Scenes go to `godot/local_levels/` and `unity/Assets/LocalLevels/`, which git ignores because
  levels of the original game must not be shared. `--scene` saves elsewhere. An existing scene
  is only replaced with `--force`.
- Boxes become boxes. Other triangles are grouped into meshes: the ones that share corners and
  have the same surface type stay together. Each surface type has its color.
- `Markers/Spawn` and `Markers/Waypoint_000`, `_001`... are the start and the waypoints. They
  can be moved, added or deleted, and are exported where they are, without `--spawn` or
  `--waypoints`.
- Only the level is made: no Mario, textures or scripts.

### Planets

Tasks with gravity of their own, like `galaxy` and `shapes`, become objects under `Planets`, with
the script `level_planet.gd` in Godot and the component `LevelPlanet` in Unity. Their shape, size in
meters and gravity are edited in the inspector, and the object shows the surface that the task will
have. A new planet is a copy of one of these, or a `MeshInstance3D` or empty object with the script.

- The scene only shows the planets. Their gravity exists in the task, so play it there.
- A planet may be scaled evenly. Boxes may also be stretched and given quarter turns. The ring of a
  torus must lie flat and the opening of a hollow planet must point up, because tasks have nothing
  to say otherwise. The exporter refuses the rest.
- `--spawn` and `--waypoints` move a marker to the nearest planet. A planet itself cannot be a
  waypoint, and `--route` does not work on planets.
- The engines do not support other surfaces next to planets. The exporter leaves them out with a warning.
- Godot players exported before `level_planet.gd` existed cannot open these scenes. Use the editor
  or export the player again.

`galaxy` and `shapes` came back identical from both engines. A level with a box stretched and turned
in the Unity Editor played the same in the three engines (8,000 decisions).

Parkour and Bob-omb Battlefield were taken to both engines and back, and a Godot scene to Unity
and back. Every triangle returned (the faces of a box may be cut along the other diagonal), and
the native engine played the same episodes in the original and in the copy, with the pilot and
with random actions.

## Bob-omb Battlefield

```powershell
python comparison\import_level.py godot\baserom.us.z64
```

This reads the level from the ROM (US version) and writes `comparison/tasks/local/bob.json`
with its collision surfaces and a route from the start to the top. The folder is ignored by
git. The route is found on a grid of the floor, and a waypoint is added wherever the
straight line between two of them is not clear (no floor under it, or a wall at Mario's
width). Use it as `--task bob` in the commands below.

## Running it

Use the [Unity Python 3.10 environment](../unity/README.md) and keep its version constraints when installing the comparison tools.

```powershell
.\unity\venv_mlagents\Scripts\Activate.ps1
python -m pip install -c unity/requirements.txt -r comparison/requirements.txt
python -m pip check
```

Build both engines, with the ROM in `godot/` and `unity/` as usual. The Godot binary also
needs a copy of the ROM next to it, and its path cannot contain spaces:

```powershell
New-Item -ItemType Directory -Force godot/export/win64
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
python comparison\compare.py check --task parkour --godot $godot --unity $unity
python comparison\compare.py check --task galaxy --pilot --godot $godot --unity $unity
python comparison\compare.py train --task parkour --engine godot --env $godot --seed 0 --timesteps 3000000
python comparison\compare.py train --task parkour --engine unity --env $unity --seed 0 --timesteps 3000000
# faster, with the Marios shared among 4 instances of the player
python comparison\compare.py train --task parkour --engine unity --env $unity --seed 0 --timesteps 3000000 --processes 4 --speedup 100 --out comparison/results/parallel
python comparison\compare.py report --task parkour
```

`train` plays the 200 + 200 evaluation episodes when it ends. Models, episode logs and
summaries go to `comparison/results/<task>/` (not versioned).

To watch a trained policy in Godot (needs Godot .NET, see section 8 of the
[Godot README](../godot/README.md)):

```powershell
python comparison\compare.py export comparison\results\parkour\godot_seed0.zip comparison\results\policy.onnx
godot --path godot res://rl_compare/main.tscn -- --task=../comparison/tasks/parkour.json --onnx=../comparison/results/policy.onnx
```

Adding `--write-movie out.avi --fixed-fps 60` before the scene records it, which is how the
GIFs in the [README](../README.md) were made.

## Tests

`pytest tests` checks the task files, the level importer, the training scripts and that the
task code of the two engines (observations, geometry, loss conditions and planet math) gives the same
numbers (`tests/parity` runs the Unity C# next to the GDScript; one test checks where gravity points and how strong it is on every shape). Rewards and physics, which need the
ROM and both engines, are checked by `compare.py check`. Some tests need Godot or the
.NET SDK and are skipped without them.
