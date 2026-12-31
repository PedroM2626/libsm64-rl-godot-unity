# libsm64-rl-godot-unity

Reinforcement Learning with **Super Mario 64's Mario physics** in two engines,
Godot and Unity.

<p align="center">
  <img src="docs/parkour.gif" alt="A trained agent jumping across platforms to reach the goal" width="49%">
  <img src="docs/planets.gif" alt="Trained agents running between small planets with Mario Galaxy gravity" width="49%">
</p>

<p align="center">
  <img src="docs/shapes.gif" alt="Trained agents crossing a box, a torus and a hollow planet, each with its own gravity" width="75%">
</p>

*Policies trained on the [comparison tasks](comparison), playing in Godot: a course of
platforms (top left), four small planets with Galaxy-style gravity (top right) and a box,
a torus and a hollow planet with different gravity strengths (bottom).*

This is **not** the game, a port of it or an emulator. Both projects use
[libsm64](https://github.com/libsm64/libsm64), which exposes Mario's movement code
as a library, to drive a Mario inside scenes built for training agents. You need
your own ROM, which libsm64 reads Mario's model and animations from.

| Folder | Engine | Environments | Training | Documentation |
|---|---|---|---|---|
| [`godot/`](godot) | Godot 4.5.2 | parkour, chase, team battle | Stable-Baselines3 (PPO) and RLlib (MAPPO) | [`godot/README.md`](godot/README.md) |
| [`unity/`](unity) | Unity 2022.3.62f3 | parkour, competitive parkour, Dreamer, chase, team battle | ML-Agents, Stable-Baselines3 and a simplified Dreamer | [`unity/README.md`](unity/README.md) |

The two projects are independent: each has its own code, dependencies and
documentation, and the commands in each document are relative to its folder.
[`comparison/`](comparison) is the exception: it trains the same task in both
engines and compares them (see [`comparison/README.md`](comparison/README.md)). It also has a
prototype of a [faster engine](comparison/native/README.md) with no graphics. Levels can be
[moved between the engines](comparison/README.md#moving-levels-between-the-engines).

## Reproduce a comparison

Start with the [build and parity check](comparison/README.md#running-it). The
[experiment guide](comparison/EXPERIMENTS.md) covers checkpoints, recovery, hardware
metrics, multi-seed grids, PPO, SAC, recurrent PPO, staged training and evaluation
in the other engine. The [results and failure analysis](comparison/RESULTS.md)
separate completed measurements from the longer experiments.

With both players built and the comparison environment active, run this from the repository root.

```powershell
python comparison/suite.py --godot godot/export/win64/libsm64-godot-demo.exe --unity unity/Builds/CompareTask/CompareTask.exe --tasks parkour --seeds 0 --timesteps 40960 --episodes-per-env 1 --out comparison/results/quick
```

Open `comparison/results/quick/REPORT.md` for the results. Repeat the command to
resume unfinished work. The [full campaign](comparison/EXPERIMENTS.md#full-campaign)
runs 36 training jobs, one at a time or [several in parallel](comparison/EXPERIMENTS.md#parallel-campaign),
and can take days. Check saved progress with `python comparison/status.py`.

## What has been trained

The [comparison](comparison/README.md) tasks are where the two engines are measured
against each other with the same PPO. The original runs used five seeds for Parkour
and Galaxy and one seed each for Shapes and Bob. The table shows those runs. A newer
campaign has since finished five seeds of [Shapes](comparison/RESULTS.md#shapes-with-five-seeds)
and [Bob](comparison/RESULTS.md#bob-with-five-seeds), and one seed of five
[training methods](comparison/RESULTS.md#parkour-training-methods) in Parkour.

| Task | Godot | Unity |
|---|---|---|
| Parkour: ten platforms, 3M steps | learned by 5 of 5 seeds | learned by 3 of 5 seeds |
| Planets with Mario Galaxy gravity, 1M steps | learned by 5 of 5 seeds | learned by 5 of 5 seeds |
| Shapes, 3M steps, sampled actions | 90% success | 88.5% success |
| Bob-omb Battlefield of Super Mario 64 (from your own ROM), 6M steps, 1 seed | reaches the top in 18.5% of the episodes | 20.5% |

The scenarios of each project (parkour, chase, team battle) are only partly learned:
the Godot parkour is solved, the Godot chase and team battle learn to approach and fight
but fall a lot, and the Unity parkour reached the goal in 13% of the episodes after
10M steps. The Unity chase pursuer learned (it catches the fugitive in 55% of the
episodes, against 0% for random actions), the Unity team battle gave no clear result, and
the Unity competitive parkour (1M steps) and Dreamer (400k steps) never reached the goal. The rewards have no penalty for each step, for falling or for time, because
ending the episode already costs everything still to be earned; the exceptions are the
competitive modes, where being hit or caught must cost more than dying.

## Transfer between engines

The first 22 transfer evaluations cover Parkour, Galaxy and Shapes. All ten Parkour
policies and both of these Shapes policies retained their deterministic success rate after
switching engines. In Galaxy, nine of ten did. The [policy trace](comparison/RESULTS.md#why-matching-physics-can-still-give-different-outcomes)
shows how a small difference in observations grew into a different outcome even
though replaying the exact same actions passed the physics check. In the newer
campaign, deterministic success changed after the switch in seven of the ten Shapes policies,
one of the ten Bob policies and none of the Parkour ones.

## Tests

`pytest tests` runs the checks that need neither engine, and the ones that need Godot or
the .NET SDK when they are installed (see [`comparison/README.md`](comparison/README.md#tests)).
They also run in CI. For the full local suite use `python -m pytest tests -q -rs`
with pytest, Matplotlib and the training dependencies installed. The Unity action
adapter test needs `mlagents-envs`. The C# parity tests use the .NET SDK and the
Godot executable selected by the `GODOT` environment variable. The live physics
check requires both exported players and runs separately.

## Getting the code

```bash
git clone https://github.com/PedroM2626/libsm64-rl-godot-unity.git
```

The clone is a little over 300 MB, much of it training results of the Unity
project that are in the history.

Only the Godot project uses submodules, and only to compile its extension (see
[`godot/README.md`](godot/README.md#9-export-and-ci)):

```bash
git submodule update --init
```

## ROM

Both projects need the USA ROM of Super Mario 64, which is **not** included. It is
the same file for both (SHA-256
`17ce077343c6133f8c9f2d6d6d9a4ab62c8cd2aa57c40aea1f490b4c8bb21d91`). Put a copy
named `baserom.us.z64` in `godot/` and another in `unity/`.

## Python

Use one virtual environment per project, because the dependencies differ: Python
3.11 for Godot and 3.10 for Unity. The comparison runs both from the Unity one.

## History

This repository was formerly named `mario64-RL`. It joins `mario64-RL-godot` (in
`godot/`) and `mario64-RL-unity` (in `unity/`) with `git subtree`, without
squashing, so the commits of both are here.

Commits older than the merge have no folder prefix in their paths, so
`git log -- godot/<file>` does not show them. To see that history, start from the
last commit of each project and use the old path:

```bash
git log 5c86268 -- rl_parkour/mario_agent.gd                  # Godot
git log 25d855b -- Assets/ParkourRL/Scripts/MarioRLAgent.cs   # Unity
```

## Credits and licenses

The code written for this repository is under the MIT license ([`LICENSE`](LICENSE)).
The third-party code it includes keeps its own license:

- **Godot:** built on [libsm64-godot](https://github.com/Brawmario/libsm64-godot)
  by Brawmario. License in [`godot/LICENSE`](godot/LICENSE).
- **Unity:** uses [libsm64-unity](https://github.com/libsm64/libsm64-unity).
  License in [`unity/LICENSE`](unity/LICENSE).
- **Super Mario 64** is property of Nintendo. This project is not affiliated with
  or endorsed by Nintendo.
