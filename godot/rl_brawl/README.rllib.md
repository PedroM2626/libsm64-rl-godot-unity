RLlib MAPPO training (team policies)

Setup:
- Use a Python 3.11 virtualenv of its own: `pip install -r requirements.rllib.txt` (from the `godot/` folder).

Train example (in-editor):
```bash
python rl_brawl/train_rllib_mappo.py --config_file rl_brawl/rllib_config.yaml --experiment_dir logs/rllib
```

Notes:
- The script uses `tune.Tuner` for Ray 2.x+ compatibility.
- The environment runner connects to Godot on port 11008 by default.
- Centralized critic (MAPPO) is implemented via `CentralCriticModel`, which utilizes the global `state` provided by the environment.
- After training, one ONNX file per team is written to `<trial folder>/onnx_export/team_N.onnx`. It takes `obs` (64 values), `state` (54 values) and `state_ins`, with a batch of 1, returns the 5 action means and has the `MeanStdFilter` built in. `state` only feeds the critic during training; it is an input because Godot sends it.
- `--export_checkpoint <checkpoint dir>` exports an existing checkpoint without starting Godot.
- `free_log_std` must stay `false`: with this action space it made the `button_b` and `button_z` outputs ignore the observations. Models trained with it on have to be trained again.
- Metrics are written to the experiment directory (`result.json`, `progress.csv`, TensorBoard events).
- Ray keeps its temporary files in its default location. `--ray_temp_dir` changes it; keep it short on Windows (260 character path limit).
