# libsm64-rl-godot-unity

Reinforcement Learning with **Super Mario 64's Mario physics** in two engines,
Godot and Unity.

![Trained agents jumping across platforms to reach a goal](docs/agents.gif)

*A policy trained on the [comparison task](comparison), playing in Godot.*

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
engines and compares them (see [`comparison/README.md`](comparison/README.md)).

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
