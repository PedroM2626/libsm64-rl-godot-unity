"""RLlib PPO (REAL framework) on Unity CompetitiveParkour.

- Env: benchmarks.unity_vec_env.UnityVectorEnv wrapped as an RLlib VectorEnv (the three
  Marios are three sub-environments of one policy), the same protocol as the SB3 and
  CleanRL runners.
- Training: native ray.rllib PPOConfig + Tuner.fit(). Hyperparameters come from
  benchmarks/ppo_common.yaml (lr, gamma, lambda, clip_param, entropy_coeff,
  vf_loss_coeff, 2048 steps per sub-environment, sgd_minibatch 256, num_sgd_iter 3,
  fcnet [256, 256] tanh, torch).
- Budget: stop={"timesteps_total": N}, with N the transition budget.
- The per-episode CSV used for the cross-framework comparison is written by the env.

Requires: pip install -r requirements-benchmark.txt
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from benchmarks.unity_shared import ACTION_SIZE, OBS_SIZE


def make_env_class():
    from ray.rllib.env.vector_env import VectorEnv

    class UnityRLlibVectorEnv(VectorEnv):
        def __init__(self, config=None):
            from benchmarks.unity_shared import CsvLogger
            from benchmarks.unity_vec_env import UnityVectorEnv

            config = config or {}
            self._unity = UnityVectorEnv(
                config.get("exe_path"),
                time_scale=config.get("time_scale", 3.0),
                worker_id=config.get("worker_id", 0),
                base_port=config.get("base_port", 5025),
                no_graphics=config.get("no_graphics", True),
                seed=config.get("seed", 0),
                timeout=config.get("timeout", 300),
            )
            super().__init__(self._unity.single_observation_space,
                             self._unity.single_action_space, self._unity.num_envs)
            self._csv = CsvLogger(config["csv_path"]) if config.get("csv_path") else None
            self._obs = None

        def vector_reset(self, *, seeds=None, options=None):
            self._obs, _ = self._unity.reset()
            return list(self._obs), [{} for _ in range(self.num_envs)]

        def reset_at(self, index=None, *, seed=None, options=None):
            # The Unity agent has already restarted; this is its first observation.
            return self._obs[index or 0], {}

        def vector_step(self, actions):
            obs, reward, terminated, truncated, infos = self._unity.step(actions)
            self._obs = obs
            out_obs = list(obs)
            for i, final in enumerate(infos["final_info"]):
                if final is None:
                    continue
                out_obs[i] = final["terminal_obs"]
                name = self._unity.behavior_names[i].split("?")[0]
                episode = final["episode"]
                if self._csv is not None:
                    self._csv.log(name, episode["r"], episode["l"])
                print(f"[rllib][{name}] episode reward={episode['r']:.2f} len={episode['l']}",
                      flush=True)
            return (out_obs, [float(r) for r in reward], [bool(t) for t in terminated],
                    [bool(t) for t in truncated], [{} for _ in range(self.num_envs)])

        def get_sub_environments(self):
            return []

        def stop(self):
            if self._csv is not None:
                self._csv.close()
            self._unity.close()

        close = stop

    return UnityRLlibVectorEnv


def rllib_config(env_cls, env_config, common, seed):
    from ray.rllib.algorithms.ppo import PPOConfig

    c = common["common"]
    r = common.get("rllib", {}) or {}
    cfg = PPOConfig()
    cfg = cfg.training(
        lr=c["learning_rate"],
        gamma=c["gamma"],
        lambda_=c["gae_lambda"],
        clip_param=c["clip_range"],
        vf_loss_coeff=c["vf_coef"],
        entropy_coeff=c["ent_coef"],
        grad_clip=c["max_grad_norm"],
        grad_clip_by="global_norm",
        train_batch_size=r.get("train_batch_size", 6144),
        sgd_minibatch_size=r.get("sgd_minibatch_size", c["minibatch_size"]),
        num_sgd_iter=r.get("num_sgd_iter", c["n_epochs"]),
        model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"},
    )
    cfg = cfg.framework(r.get("framework", "torch"))
    # num_envs_per_worker mirrors the three Marios of the VectorEnv, so one iteration
    # samples n_steps transitions from each of them.
    cfg = cfg.rollouts(
        num_rollout_workers=r.get("num_workers", 0),
        num_envs_per_worker=3,
        rollout_fragment_length=c["n_steps"],
    )
    cfg = cfg.debugging(seed=seed)
    cfg = cfg.environment(env=env_cls, env_config=env_config)
    return cfg


def run_mock(common, seed, mock_steps, out_dir):
    """Smoke test of the REAL RLlib PPO on a random env (no Unity)."""
    import gymnasium as gym
    from gymnasium import spaces
    from ray.rllib.algorithms.ppo import PPOConfig
    from benchmarks.unity_shared import CsvLogger, apply_seed

    apply_seed(seed)

    class RandomEnv(gym.Env):
        def __init__(self, config=None):
            super().__init__()
            self.rng = np.random.default_rng((config or {}).get("seed", 0))
            self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                                shape=(OBS_SIZE,), dtype=np.float32)
            self.action_space = spaces.Box(low=-1.0, high=1.0,
                                           shape=(ACTION_SIZE,), dtype=np.float32)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.rng.uniform(-1, 1, size=(OBS_SIZE,)).astype(np.float32), {}

        def step(self, action):
            obs = self.rng.uniform(-1, 1, size=(OBS_SIZE,)).astype(np.float32)
            return obs, float(self.rng.normal()), self.rng.random() < 0.02, False, {}

    c = common["common"]
    cfg = PPOConfig()
    cfg = cfg.training(lr=c["learning_rate"], gamma=c["gamma"], lambda_=c["gae_lambda"],
                       clip_param=c["clip_range"], vf_loss_coeff=c["vf_coef"],
                       entropy_coeff=c["ent_coef"], train_batch_size=2048,
                       sgd_minibatch_size=c["minibatch_size"], num_sgd_iter=c["n_epochs"],
                       model={"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"})
    cfg = cfg.framework("torch")
    cfg = cfg.rollouts(num_rollout_workers=0, rollout_fragment_length=512)
    cfg = cfg.environment(env=RandomEnv, env_config={"seed": seed})
    cfg = cfg.debugging(seed=seed)
    algo = cfg.build()
    for _ in range(max(1, mock_steps // 2048)):
        algo.train()
    os.makedirs(out_dir, exist_ok=True)
    algo.save(os.path.join(out_dir, f"ppo_rllib_seed{seed}"))
    logger = CsvLogger(os.path.join(out_dir, f"ppo_rllib_seed{seed}.csv"))
    logger.log("mock", 0.0, mock_steps)
    logger.close()
    algo.stop()
    print(f"[rllib] mock done: saved to {out_dir}")


def run_unity(common, seed, out_dir, env_path=None, time_scale=None, total_transitions=None,
              no_graphics=True, worker_id=0, base_port=5025):
    """REAL RLlib PPO (Tuner.fit()) on Unity."""
    import ray
    from ray import tune

    from benchmarks.unity_shared import apply_seed, maybe_mlflow_run

    apply_seed(seed)
    c = common["common"]
    budget = int(total_transitions or c["total_transitions"])
    time_scale = common["env"]["time_scale"] if time_scale is None else time_scale
    # Absolute paths: Ray workers must not depend on the launcher's working directory.
    out_dir = os.path.abspath(out_dir)
    if env_path:
        env_path = os.path.abspath(env_path)

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"ppo_rllib_seed{seed}.csv")
    env_config = {"exe_path": env_path, "time_scale": time_scale, "worker_id": worker_id,
                  "base_port": base_port, "no_graphics": no_graphics, "seed": seed,
                  "csv_path": csv_path}
    flat = {"framework": "rllib-real", "seed": seed,
            **{f"ppo_{k}": v for k, v in c.items() if k != "seeds"}}
    with maybe_mlflow_run(f"ppo_rllib_seed{seed}", "Mario_PPO_Benchmark", flat):
        if not ray.is_initialized():
            ray.init(num_gpus=0, include_dashboard=False)
        cfg = rllib_config(make_env_class(), env_config, common, seed)
        tuner = tune.Tuner(
            "PPO",
            param_space=cfg.to_dict(),
            run_config=ray.air.RunConfig(
                stop={"timesteps_total": budget},
                verbose=1,
                checkpoint_config=ray.air.CheckpointConfig(
                    checkpoint_frequency=0, checkpoint_at_end=True),
            ),
        )
        results = tuner.fit()
        # Fail loudly on trial errors (Tuner returns partial results otherwise).
        errors = [r for r in results if getattr(r, "error", None)]
        if errors:
            raise RuntimeError(f"RLlib trial(s) errored: {[str(e.error)[:2000] for e in errors]}")
        checkpoint = results[0].checkpoint
        if checkpoint is not None:
            import shutil

            dst = os.path.join(out_dir, f"ppo_rllib_seed{seed}_final")
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(checkpoint.path, dst)
            print(f"[rllib] final checkpoint -> {dst}")
    print(f"[rllib] unity done: {budget} transitions requested, csv -> {csv_path}")
