# Benchmark results and failure analysis

Snapshot from 14 December 2026, with the five-seed Shapes results and the parallel training
measurements added on 30 December. [Reproduction commands](EXPERIMENTS.md) and
[per-seed measurements](measurements.csv) accompany these results. The source-engine
scores come from the original saved runs. The transfer scores use the same saved
policies in the opposite engine without further learning.

## Does the policy transfer?

Each cell averages the success rate across the indicated training seeds. Each model
played 200 deterministic and 200 sampled episodes per evaluated engine. The 95%
intervals are bootstrap percentiles over seeds for sampled success. One seed cannot
estimate variation across training runs.

| Task | Trained in | Evaluated in | Seeds | Deterministic | Sampled | 95% interval |
|---|---|---|---:|---:|---:|---|
| Parkour | Godot | Godot | 5 | 100% | 92.1% | 87.6–96.1% |
| Parkour | Godot | Unity | 5 | 100% | 89.0% | 84.6–93.4% |
| Parkour | Unity | Unity | 5 | 60% | 46.1% | 13.1–79.1% |
| Parkour | Unity | Godot | 5 | 60% | 46.9% | 14.0–79.8% |
| Galaxy | Godot | Godot | 5 | 82.5% | 99.9% | 99.7–100% |
| Galaxy | Godot | Unity | 5 | 85% | 100% | 100–100% |
| Galaxy | Unity | Unity | 5 | 85% | 100% | 100–100% |
| Galaxy | Unity | Godot | 5 | 85% | 100% | 100–100% |
| Shapes | Godot | Godot | 1 | 0% | 90.0% | — |
| Shapes | Godot | Unity | 1 | 0% | 85.5% | — |
| Shapes | Unity | Unity | 1 | 50% | 88.5% | — |
| Shapes | Unity | Godot | 1 | 50% | 90.5% | — |

All 12 Parkour and Shapes models retained their deterministic success rates after
the switch. Nine of the ten Galaxy models did too. The Godot seed 0 Galaxy policy
scored 37.5% in the original evaluation and 50% in the transfer evaluation.
Differences in sampled success also reflect evaluation randomness. The historical
runs used PyTorch 2.2.0 CPU. The new checks used CPU inference with PyTorch 2.5.1,
Python 3.10.11, NumPy 1.23.5 and SB3 2.3.2 on Windows. The first Shapes transfer
reported a cloudpickle warning when restoring learning schedules. The policy loaded
and completed evaluation. Later runs used the newer installed cloudpickle.
These measurements do not isolate an engine effect on learning.

## Shapes with five seeds

The [campaign](EXPERIMENTS.md#full-campaign) trained Shapes from scratch with five seeds
per engine, 3 million steps, two processes and speedup 100. These are new models, separate
from the single-seed rows above. The [per-seed values](campaign_measurements.csv) use the
same columns as the original table.

| Trained in | Evaluated in | Seeds | Deterministic | Sampled | 95% interval |
|---|---|---:|---:|---:|---|
| Godot | Godot | 5 | 80.0% | 76.0% | 68.9–80.0% |
| Godot | Unity | 5 | 72.5% | 74.7% | 64.7–81.5% |
| Unity | Unity | 5 | 85.0% | 82.0% | 78.5–86.1% |
| Unity | Godot | 5 | 90.0% | 81.8% | 75.3–85.6% |

Every seed learned the course in both engines, with sampled success from 62% to 89.5% in
the engine it was trained in. The intervals of the two engines overlap, so five seeds do
not show a clear difference between them. Deterministic success changed after the switch
in seven of the ten models, by 12.5 or 25 percentage points. Each of the eight slots
accounts for 12.5 points, so that is one or two slots ending differently.

## Why matching physics can still give different outcomes

The Galaxy seed 0 policy trained in Godot reached the goal in three of eight Godot
slots and four of eight Unity slots on the first deterministic episode. Both PyTorch
2.2.0 and 2.5.1 reproduced this split. Slot 3 timed out in Godot and reached the goal
after 145 decisions in Unity.

With each engine feeding its own observations back to the same policy, the first
observed difference in slot 3 was about 1.49e-8 in a terrain probe at decision 1.
The action difference exceeded 0.001 at decision 87, followed by reward at 95,
observation at 96 and termination at 144 (zero-based). Replaying the Godot actions
in Unity over the same 400 decisions kept the maximum observation difference at
5.07e-7 and the maximum reward difference at 2.45e-6 or less. All termination flags
then agreed. This is consistent with small numerical differences accumulating through
policy feedback. It does not identify a specific engine operation as the cause.

Reproduce the comparison with a local copy of the original feed-forward PPO checkpoint.
Use the paths from the [experiment guide](EXPERIMENTS.md).

```powershell
python comparison/trace_policy.py comparison/results/final/galaxy/godot_seed0.zip --task galaxy --slot 3 --godot $g --unity $u
```

## Where the policies stop

`diagnose.py` replayed the first deterministic episode in each of eight Godot slots.
The last 100 decisions help distinguish standing still from movement without progress.
The progress reading is the fraction of waypoints reached before the last action.

- **Shapes.** All eight slots of the Godot seed 0 policy and four of the Unity seed 0
  policy stopped after waypoint 6 of 17, on the transition down the box. The failed
  episodes reached 700 decisions. Their final window showed no measurable motion
  at three decimal places in metres per decision. The other four Unity slots reached
  the goal. Both models were much more successful with sampled actions.
- **Parkour.** Unity seeds 3 and 4 timed out at waypoint 7 of 10 in every slot.
  In slot 0 they initiated 17 and 23 jumps respectively in the final window.
  Their average motion was 0.706 and 0.574 m per decision, but neither came within
  the 2 m waypoint radius. A detector based only on low speed would miss these failures.
- **Bob.** All eight slots of each seed 0 model timed out. Six Godot-trained slots
  reached 99.1% and two reached 78.3%. Six Unity-trained slots reached 67.9% and two
  reached 78.3%. These are first-episode observations. The historical 200-episode
  averages in the [original study](README.md#results) use a different evaluation.

## Physics and speed

The live pilot sent identical inputs to both players. Across 48,000 decisions there
were zero unmatched episodes and zero differences above 0.001. This includes partial
episodes at the time limit of the replay.

| Task | Episodes compared | Goals |
|---|---:|---:|
| Parkour | 212 | 1 |
| Galaxy | 114 | 102 |
| Shapes | 32 | 13 |
| Bob | 16 | 0 |

The table below measures a single 40,960-step PPO training segment in Parkour for
each configuration. It includes policy updates, excludes startup and evaluation,
and uses seed 0, eight agents and speedup 100. A transfer job ran concurrently.
Treat these figures as preliminary. They cannot establish a universal optimum.

| Processes | Godot steps/s | Unity steps/s |
|---:|---:|---:|
| 1 | 2,179 | 1,466 |
| 2 | 2,608 | 2,916 |
| 4 | 2,485 | 2,765 |
| 8 | 2,231 | 2,244 |

### Parallel training and CPU affinity

Measured on 30 December 2026 on an i9-14900HX with Bob, PPO, two processes per run and
speedup 100. Single runs trained 61,440 steps and the three parallel runs 81,920 each.
Every configuration was measured once, so small differences are not conclusive.

| Configuration | CPUs | Godot steps/s | Unity steps/s | Total steps/s |
|---|---|---:|---:|---:|
| One run | all 32 | 1,750 | 1,891 | — |
| One run | 0–15 | 1,903 | 2,015 | — |
| Two Godot runs and one Unity run together | 0–15 | 1,488 and 1,496 | 1,566 | 4,465 |

Three runs together gave 2.3 times the throughput of one pinned Godot run and 2.2 times
that of one pinned Unity run, although each was about 21–22% slower than alone. The total
divides all steps by the training time of the slowest run and excludes startup and evaluation.
Speeds on this laptop also vary between days. Shapes runs in the campaign ranged from 253
to 1,081 steps/s in Godot and from 461 to 2,226 in Unity with identical settings, so its
training times do not compare the engines.

## Other training paths

Both engines completed short Parkour runs of PPO, SAC and recurrent PPO at 4,096
steps, and staged PPO at 8,192 steps for both curriculum and randomized variants.
Each staged run loaded its preceding checkpoint at steps 2,048 and 4,096.
These small budgets test execution only. The full campaign runs separately.

Unity Team Battle connected both team IDs, trained MA-POCA with self-play and
exported an ONNX model at step 6,010 using the [short configuration](../unity/config/team_battle_smoke.yaml).
This validates the training path. A comparison against fixed opponents is still
needed to measure improvement. The competitive trainer now bounds joystick actions.
A Dreamer CPU test verifies a model update and restored actor parameters. The
historical zero-goal results in the [Unity README](../unity/README.md) remain the
last full results for those two separate scenes.

## Scope of this snapshot

The 36-run [campaign](EXPERIMENTS.md#full-campaign) has a separate output directory
and writes reports as the runs finish. As of 30 December 2026 its ten Shapes runs and their
transfers are complete, and Bob and the Parkour studies are pending. The first table
includes only the original transfer groups for Parkour, Shapes and Galaxy. Bob retains the original
source-engine results in the CSV. No incomplete training run contributes a score.
