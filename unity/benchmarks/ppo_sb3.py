"""SB3 PPO runner for the cross-framework benchmark (shared policy).

- Mock mode: model.learn() on a random-reward gym env (no Unity needed).
- Unity mode: model.learn() on benchmarks.unity_vec_env.UnityVectorEnv wrapped as an
  SB3 VecEnv, so the three Marios are three separate environments in the rollout buffer.

Hyperparameters come from benchmarks/ppo_common.yaml.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from benchmarks.unity_shared import ACTION_SIZE, OBS_SIZE


def build_ppo(common, seed, env, logdir=None):
    from stable_baselines3 import PPO

    sb3_cfg = (common.get("sb3", {}) or {})
    c = common["common"]
    return PPO(
        sb3_cfg.get("policy", "MlpPolicy"),
        env,
        learning_rate=c["learning_rate"],
        n_steps=c["n_steps"],
        batch_size=c["minibatch_size"],
        n_epochs=c["n_epochs"],
        gamma=c["gamma"],
        gae_lambda=c["gae_lambda"],
        clip_range=c["clip_range"],
        ent_coef=c["ent_coef"],
        vf_coef=c["vf_coef"],
        max_grad_norm=c["max_grad_norm"],
        policy_kwargs={"net_arch": sb3_cfg.get("policy_kwargs", {}).get("net_arch", [256, 256])},
        device=sb3_cfg.get("device", "auto"),
        seed=seed,
        tensorboard_log=logdir,
        verbose=1,
    )


def run_mock(common, seed, mock_steps, out_dir, logdir=None):
    import gymnasium as gym
    from gymnasium import spaces
    from benchmarks.unity_shared import CsvLogger, apply_seed

    apply_seed(seed)

    class RandomRewardEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.observation_space = spaces.Box(low=-10.0, high=10.0,
                                                shape=(OBS_SIZE,), dtype=np.float32)
            self.action_space = spaces.Box(low=-1.0, high=1.0,
                                           shape=(ACTION_SIZE,), dtype=np.float32)
            self.rng = np.random.default_rng(seed)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return self.rng.uniform(-1, 1, size=(OBS_SIZE,)).astype(np.float32), {}

        def step(self, action):
            obs = self.rng.uniform(-1, 1, size=(OBS_SIZE,)).astype(np.float32)
            return obs, float(self.rng.normal()), self.rng.random() < 0.02, False, {}

    model = build_ppo(common, seed, RandomRewardEnv(), logdir=logdir)
    model.learn(total_timesteps=mock_steps)
    os.makedirs(out_dir, exist_ok=True)
    model.save(os.path.join(out_dir, f"ppo_sb3_seed{seed}.zip"))
    logger = CsvLogger(os.path.join(out_dir, f"ppo_sb3_seed{seed}.csv"))
    logger.log("mock", 0.0, mock_steps)
    logger.close()
    print(f"[sb3] mock done: {mock_steps} timesteps, saved to {out_dir}")


def make_vec_env(unity_env, csv_logger):
    """Wraps a UnityVectorEnv as a stable-baselines3 VecEnv."""
    from stable_baselines3.common.vec_env import VecEnv

    class UnitySB3VecEnv(VecEnv):
        def __init__(self):
            # VecEnv.__init__ calls get_attr("render_mode"), so set this first.
            self.render_mode = None
            super().__init__(unity_env.num_envs, unity_env.single_observation_space,
                             unity_env.single_action_space)
            self._actions = None

        def reset(self):
            return unity_env.reset()[0]

        def step_async(self, actions):
            self._actions = actions

        def step_wait(self):
            obs, reward, terminated, truncated, infos = unity_env.step(self._actions)
            out = [{} for _ in range(self.num_envs)]
            for i, final in enumerate(infos["final_info"]):
                if final is None:
                    continue
                name = unity_env.behavior_names[i].split("?")[0]
                episode = final["episode"]
                csv_logger.log(name, episode["r"], episode["l"])
                print(f"[sb3][{name}] episode reward={episode['r']:.2f} len={episode['l']}",
                      flush=True)
                out[i] = {"episode": dict(episode),
                          "terminal_observation": final["terminal_obs"],
                          "TimeLimit.truncated": final["truncated"]}
            return obs, reward, terminated | truncated, out

        def close(self):
            unity_env.close()

        def get_attr(self, attr_name, indices=None):
            return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

        def set_attr(self, attr_name, value, indices=None):
            setattr(self, attr_name, value)

        def env_method(self, method_name, *args, indices=None, **kwargs):
            raise NotImplementedError("The Unity sub-environments have no Python methods.")

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

    return UnitySB3VecEnv()


def run_unity(common, seed, out_dir, env_path=None, time_scale=None,
              total_transitions=None, logdir=None, no_graphics=False,
              worker_id=0, base_port=5005):
    from benchmarks.unity_shared import CsvLogger, apply_seed, maybe_mlflow_run
    from benchmarks.unity_vec_env import UnityVectorEnv

    apply_seed(seed)
    c = common["common"]
    budget = int(total_transitions or c["total_transitions"])
    time_scale = common["env"]["time_scale"] if time_scale is None else time_scale

    flat = {"framework": "sb3", "seed": seed,
            **{f"ppo_{k}": v for k, v in c.items() if k != "seeds"}}
    with maybe_mlflow_run(f"ppo_sb3_seed{seed}", "Mario_PPO_Benchmark", flat):
        os.makedirs(out_dir, exist_ok=True)
        unity_env = UnityVectorEnv(env_path, time_scale=time_scale, worker_id=worker_id,
                                   base_port=base_port, no_graphics=no_graphics, seed=seed)
        logger = CsvLogger(os.path.join(out_dir, f"ppo_sb3_seed{seed}.csv"))
        env = make_vec_env(unity_env, logger)
        model = None
        try:
            model = build_ppo(common, seed, env, logdir=logdir)
            print(f"[sb3] behaviors driven (shared PPO): {unity_env.behavior_names}")
            model.learn(total_timesteps=budget)
        finally:
            if model is not None:
                model.save(os.path.join(out_dir, f"ppo_sb3_seed{seed}.zip"))
            logger.close()
            env.close()
    print(f"[sb3] unity done: {model.num_timesteps} transitions, saved to {out_dir}")
