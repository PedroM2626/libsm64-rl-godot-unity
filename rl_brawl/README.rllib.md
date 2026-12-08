RLlib MAPPO training (team policies)

Setup:
- Use a Python 3.11 virtualenv of its own: `pip install -r requirements.rllib.txt` (from the repository root).

Train example (in-editor):
```bash
python rl_brawl/train_rllib_mappo.py --config_file rl_brawl/rllib_config.yaml --experiment_dir logs/rllib
```

Notes:
- The script uses `tune.Tuner` for Ray 2.x+ compatibility.
- Port calculation has been fixed to ensure workers connect to the correct Godot instance (11008 by default).
- Centralized critic (MAPPO) is implemented via `CentralCriticModel`, which utilizes the global `state` provided by the environment.
- ONNX policies are exported to the experiment directory after training. This is RLlib's own export and is not ready to use as is: it takes `obs` and `state` concatenated (118 values), only runs with a batch of 32 and leaves out the `MeanStdFilter`.
- Metrics are written to the experiment directory (`result.json`, `progress.csv`, TensorBoard events).
- Ray keeps its temporary files in its default location. `--ray_temp_dir` changes it; keep it short on Windows (260 character path limit).
