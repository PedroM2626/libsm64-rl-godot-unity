# Running reproducible experiments

Run these commands in PowerShell at the repository root. First build the two players and
prepare the Python 3.10 environment as described in [Running it](README.md#running-it).
Use the same player builds throughout a study. Save new studies in separate directories.

```powershell
.\unity\venv_mlagents\Scripts\Activate.ps1
python -m pip install -c unity/requirements.txt -r comparison/requirements.txt
python -m pip check
$g = "godot/export/win64/libsm64-godot-demo.exe"
$u = "unity/Builds/CompareTask/CompareTask.exe"
python comparison/compare.py check --task shapes --pilot --godot $g --unity $u
```

The parity check fails on missing episodes, nonfinite differences, differing episode
lengths or a reward or observation difference above the tolerance (default 0.001).
It needs both local players. With 8 agents and 1,500 decisions each it compares 12,000
decisions. The Python tests exercise task math separately from live physics.

## Start small

```powershell
python comparison/suite.py --godot $g --unity $u --tasks parkour --seeds 0 --processes 1 2 4 8 --speedup 100 --timesteps 40960 --episodes-per-env 1 --out comparison/results/scaling
```

Each combination trains separately. The eight agents are split equally, so the process
count must be a positive divisor of eight. Workers have a 120-second response timeout.
The suite retries a failed training stage once by default. Set `--retries 0` to fail immediately.
To run just one engine use `--engines unity --unity $u`. Do not start two copies on the same
ports or write into the same run concurrently. Each engine needs its own copy of the ROM.

By default a training run uses the engine's base port (Godot 11300, Unity 5900) plus eight
times the seed, and one port per process from there. Different seeds of one engine can
therefore train at the same time with up to eight processes each. Two runs with the same
engine and seed share ports, so give one of them another `--port`. `campaign_fast.py` does
this by itself for the jobs of each phase. Evaluations always start
at the base port plus 80, so run them one at a time per engine or set `--port`.

`--cpu-affinity` pins the trainer and its players to the given logical CPUs, as a hex mask
(`0xFFFF` is CPUs 0 to 15) or a list (`0,1,2,3`). It is available in `compare.py train` and
`eval`, `suite.py`, `transfer.py` and both campaign scripts. On a hybrid Intel CPU, use it to
keep training on the performance cores. Which numbers those are depends on the processor.
The CPUs used are saved in the training JSON.

## Full campaign

```powershell
python comparison/import_level.py godot/baserom.us.z64
python comparison/campaign.py --godot $g --unity $u
```

The plan is **36 training runs and 36 cross-engine evaluations**. `campaign.py` executes them
sequentially, and the [parallel runner](#parallel-campaign) does the same work faster. Allow several days depending on hardware. The total training budget is 138 million steps
before PPO rollout rounding. Each trained model is evaluated in the source engine and
then in the other engine. Every evaluation uses 25 episodes per agent in each mode
(200 deterministic and 200 sampled for the default eight agents).

| Task | Algorithms and methods | Seeds | Processes | Steps per training run |
|---|---|---|---|---:|
| Shapes | PPO | 0–4 | 2 | 3,000,000 |
| Bob | PPO | 0–4 | 2 | 6,000,000 |
| Parkour | PPO | 0 | 1, 2, 4, 8 | 3,000,000 |
| Parkour | PPO with curriculum or randomized stages | 0 | 2 | 3,000,000 |
| Parkour | SAC or recurrent PPO | 0 | 2 | 3,000,000 |

The campaign uses speedup 100. It starts a fresh seed 0 for Shapes and Bob so their
five seeds share the same settings. The historical Galaxy models are covered by
[transfer evaluation](#transfer-evaluation). The single-seed Parkour studies are exploratory.

The default output directory is `comparison/results/campaign`. Run
`python comparison/status.py` from the root to see completed evaluations and the
latest saved step count without opening either player. It reads the on-disk state,
so it can lag live training by one checkpoint interval. Before the first checkpoint
it shows zero saved steps. It does not test whether a process is still running, and a
campaign that was killed leaves no error in its log. Check the process itself if the
saved steps stop increasing.
Intermediate stages appear while unfinished and are excluded from the count of 36.

To pause, create a file
named `PAUSE` there. A trainer saves a checkpoint at the next rollout boundary and exits.
An evaluation already in progress may finish first. Wait for the process to exit, remove
only the marker, then repeat the campaign command to resume. No background service is
required. After a restart of the computer, run the same command again.

```powershell
New-Item -ItemType File comparison/results/campaign/PAUSE
# After the campaign has exited and you are ready to continue
Remove-Item -LiteralPath comparison/results/campaign/PAUSE
python comparison/campaign.py --godot $g --unity $u
```

### Parallel campaign

```powershell
python comparison/campaign_fast.py --godot $g --unity $u --parallel 3
```

`campaign_fast.py` runs the same 36 jobs with the same training settings and output
directory. It continues a campaign started with `campaign.py`, skipping finished runs and
resuming checkpoints. Never run both at the same time. The `PAUSE` file works the same way.

| Phase | Jobs at a time |
|---|---:|
| Shapes, then Bob | `--parallel` (default 3) |
| Parkour with 1, 2, 4 and 8 processes | 1, because these runs measure speed |
| Parkour curriculum, randomized, SAC and recurrent PPO | `--parallel` |
| Evaluations in the other engine, after each phase | 1 |

- `--cpu-affinity` defaults to `0xFFFF`. Change it if CPUs 0 to 15 are not the ones you
  want. At least one of them must exist.
- `--speedup` defaults to 100. Keep it when continuing a campaign, because the suite
  rejects changed settings.
- If a job fails, the others in its phase still run. The campaign then stops before the
  evaluations. Run the command again to retry.
- Use the same Python environment for the whole campaign. The training JSON records the
  package versions.
- Runs that share the CPU report lower steps per second each. Do not compare those
  figures with runs trained alone. See the [measurements](RESULTS.md#parallel-training-and-cpu-affinity).

The process must outlive the window that started it. If that window closes, run the same
command again. Up to one checkpoint interval of each active run is repeated.

## Custom grids and training methods

```powershell
python comparison/suite.py --tasks shapes bob --seeds 0 1 2 3 4 --godot $g --unity $u --processes 2 --speedup 100 --out comparison/results/gravity
python comparison/suite.py --tasks parkour --algorithms ppo sac recurrent --seeds 0 --godot $g --unity $u --out comparison/results/algorithms
python comparison/suite.py --tasks parkour --strategies curriculum randomized --seeds 0 --godot $g --unity $u --out comparison/results/stages
```

- **PPO** uses the original settings in `compare.py`. **Recurrent PPO** uses an LSTM
  and resets its state independently for each agent that finishes an episode.
- **SAC** uses continuous actions, a 100,000-transition replay buffer and 1,024
  warm-up steps. Checkpoints include the replay buffer. The ONNX export command supports
  the original feed-forward PPO policy only.
- **Curriculum** trains on the first third of waypoints, then the first two thirds,
  then the full course. It keeps the geometry fixed. **Randomized** training samples
  two variants per seed with a lateral spawn offset of up to 40 units and a waypoint
  radius multiplier from 0.85 to 1.15. It returns to the original task for the final
  stage. Randomization happens between stages. Inspect generated tasks before using
  these perturbations on new levels.
- Stage targets are 25%, 50% and 100% of the cumulative budget. Each stage loads the
  previous model. PPO may round a target up to a full rollout. Use at least 8,192
  steps with the supplied eight-agent tasks. Compare the final original-task rows
  across methods. Scores on shortened courses measure different objectives.

### Recipes

`--recipes` changes how PPO learns without changing the task or its evaluation. Each recipe other
than `original` gets its own folder, such as `ppo-baseline-p1-hurry`. `compare.py train` has `--recipe`.

```powershell
python comparison/suite.py --engines native --tasks parkour --recipes original hurry --seeds 10 11 12 --out comparison/results/recipes/confirm
```

For Parkour use `hurry`, the most reliable in the [results](RESULTS.md#parkour-recipes). It did
[not help in Bob](RESULTS.md#bob-recipes). The default is still
`original`, to keep new runs comparable with the earlier ones. The list is `RECIPES` in `compare.py`.

## Recovery and outputs

Each group under `--out` has a task directory with `<engine>_seed<N>.csv`, `.zip` and
`.json` files. Intermediate models live in `checkpoints/`. The suite records its settings
in `configs/` and rejects changed configurations under the same run name. A completed
model and summary let it skip the run. A missing summary causes evaluation to be retried.
If the first checkpoint was never reached, the suite backs up the log and starts again.

```powershell
python comparison/compare.py train --task parkour --engine godot --env $g --seed 8 --timesteps 500000 --checkpoint-interval 50000 --out comparison/results/manual
python comparison/compare.py train --task parkour --engine godot --env $g --seed 8 --resume comparison/results/manual/parkour/godot_seed8.zip --timesteps 1000000 --total --out comparison/results/manual
```

Without `--total`, `--timesteps` is an additional budget. With `--total`, it is a
cumulative target. A new run refuses to overwrite an existing one. If recovery goes
back to an older checkpoint, rows after that step are archived in a `.bak` file.
The default checkpoint interval is 100,000 steps rounded up to the next rollout start.
A final ZIP is saved before evaluation. Only load trusted checkpoints. Resuming
restarts the player and episode state, so the continuation can differ from an
uninterrupted run. Time and throughput describe the latest training segment.
Keep the task, algorithm, agent count and player versions fixed when resuming.

## Transfer evaluation

```powershell
python comparison/transfer.py comparison/results/gravity/ppo-baseline-p2 comparison/results/cross --tasks shapes bob --godot $g --unity $u
python comparison/diagnose.py comparison/results/gravity/ppo-baseline-p2/shapes/godot_seed0.zip --task shapes --engine unity --env $u
```

`transfer.py` expects one folder per task containing the engine and seed ZIP files.
It evaluates each checkpoint in both players. Use `--cross-only` if source scores
already exist. For other algorithms pass `--algorithm sac` or `--algorithm recurrent`.
Use a fresh output path when changing checkpoints or evaluation settings. Existing
evaluation JSON files are skipped. An evaluation that takes more than two hours is stopped
with its player. Change that with `--timeout` (seconds). `diagnose.py` shows the first deterministic episode
of each agent, including distance to the next waypoint, motion, ground contact and jump
input over the last 100 decisions. `progress` there is measured before the last action.

## Reading the reports

```powershell
python comparison/suite.py --report-only --out comparison/results/gravity
python comparison/compare.py report --task shapes --out comparison/results/gravity/ppo-baseline-p2 --plot comparison/results/gravity/shapes.png
```

`REPORT.md` shows equal-weight seed means and a 95% percentile bootstrap interval for
sampled success. It uses 10,000 draws with replacement over training seeds and a fixed
bootstrap seed of 42. A single seed has no interval. Five seeds still give limited
precision. Repeated episodes from one model are not independent training replicates.

Training JSON records the Git commit and working tree status, task hash, package versions,
platform, CPU, CPU affinity, RAM and player filename. With `psutil`, the monitor samples system CPU and
the summed resident memory of the trainer and descendants about once per second.
Shared pages may be counted multiple times. GPU utilization is the highest device value
reported by `nvidia-smi` per sample across all applications. Missing sensors or short runs
can yield null values. Training throughput excludes player startup and final evaluation.
For controlled timing, close other workloads and repeat the same grid.

Keep ROMs, derived levels, models and generated logs local. See [measured results](RESULTS.md)
for a snapshot of the completed experiments.
