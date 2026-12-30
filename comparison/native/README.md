# Native engine (prototype)

The comparison task without a game engine: a small Rust library that steps the Marios
straight through libsm64, inside the Python process. There is no window, network or clock.
It reads the same task files as Godot and Unity, and the physics is still libsm64's.

**Status.** The four tasks work: Parkour, Galaxy, Shapes and Bob. The engine is not connected to
`compare.py train` or to the campaign yet, so no policy has been trained with it.

## Build

You need Rust, your ROM as `godot/baserom.us.z64`, the Python environment of the
[comparison](../README.md#running-it) and the libsm64 submodule (`git submodule update --init`).
Run this from the repository root:

```powershell
cargo build --release --manifest-path comparison/native/Cargo.toml
python -m pip install --target comparison/native/tools/zig ziglang
python comparison/native/build_sm64.py
```

The last two commands are optional but give most of the speed. The usual libsm64 builds
Mario's mesh of about 750 triangles on every tick. `build_sm64.py` compiles a copy that skips
the mesh when nobody asks for it. It uses the Zig C compiler, or the one in `CC`, and leaves
the libraries of Godot and Unity alone. Without it, the engine uses the Godot project's libsm64.
Only Windows has been tested.

## Is it the same environment?

`check.py` plays the same inputs in the native engine and in a player, and compares every
observation and reward, like [`compare.py check`](../README.md#is-it-really-the-same-environment):

```powershell
python comparison/native/check.py --task parkour --pilot --godot $g --unity $u
```

Each row is 12,000 decisions per engine. No episode differed by more than the tolerance of
0.001. The table is for the libsm64 without the mesh. The last columns are the largest differences found.

| Task | Inputs | Episodes | Identical to Godot | Identical to Unity | Observation | Reward |
|---|---|---:|---:|---:|---:|---:|
| `parkour` | pilot | 212 | 212 | 212 | 3.0e-8 | 2.4e-6 |
| `parkour` | random | 504 | 504 | 504 | 0 | 2.5e-6 |
| `galaxy` | pilot | 114 (102 reach the goal) | 114 | 114 | 2.2e-5 | 2.5e-6 |
| `galaxy` | random | 32 | 32 | 32 | 6.6e-7 | 4.9e-6 |
| `shapes` | pilot | 32 (13 reach the goal) | 32 | 32 | 2.7e-6 | 1.8e-6 |
| `shapes` | random | 24 | 24 | 24 | 1.4e-6 | 4.9e-6 |
| `bob` | pilot | 16 | 16 | 16 | 8.2e-7 | 4.9e-6 |

## Speed

```powershell
python comparison/native/benchmark.py --task parkour --engine native
python comparison/native/benchmark.py --task parkour --engine godot --env $g --speedup 100
```

Decisions per second with one instance, 8 Marios, random actions and no learning. Median of
three runs of 4 s on 30 December 2026, on the efficiency cores of an i9-14900HX while the
campaign was training on the others. The native engine had one core and each player four.

| Task | Godot | Unity | Native | Native / Godot | Native / Unity |
|---|---:|---:|---:|---:|---:|
| `parkour` | 1,538 | 1,709 | 14,568 | 9.5 | 8.5 |
| `galaxy` | 458 | 895 | 7,254 | 15.8 | 8.1 |
| `shapes` | 393 | 893 | 6,358 | 16.2 | 7.1 |
| `bob` | 930 | 1,014 | 3,625 | 3.9 | 3.6 |

Two things account for most of it. The mesh is skipped, and each Mario's copy of the planets
is loaded only during his own tick: libsm64 searches every loaded surface, so the copies of
the other seven would slow him down.

These are preliminary. Training gains less, because PPO's own update takes the same time
with any engine. That has not been measured.

## Limits

- libsm64 keeps its state in globals, so a process holds one environment and uses one core.
  More cores need more processes.
- The rules are now written three times: `src/`, `compare_task.gd` and `CompareTask.cs`.
  Run `check.py` after changing any of them.
- The ground samples use double precision like the other engines. In single precision, a
  probe level with the top of a platform missed it.
