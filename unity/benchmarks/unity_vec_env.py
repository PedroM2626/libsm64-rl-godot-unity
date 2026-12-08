"""One Unity CompetitiveParkour instance exposed as a vector of independent environments.

Each Mario (one per behavior) is a sub-environment, so every framework that trains with
a shared policy (SB3, CleanRL, RLlib) sees three separate, correctly ordered
trajectories of the same data.

Interface (the subset of gymnasium's SyncVectorEnv that CleanRL's loop uses):
- reset(seed) -> (obs [num_envs, 42], {})
- step(actions [num_envs, 5]) -> (obs, reward, terminations, truncations, infos)
  A finished sub-environment resets by itself: its obs is already the first one of the
  next episode and infos["final_info"][i] holds
  {"episode": {"r": R, "l": L}, "terminal_obs": ..., "truncated": bool}.

ML-Agents only reports the agents that need something at a given step. When a Mario's
episode ends between two decisions, this class keeps stepping Unity (repeating the
actions of the others) until every Mario is waiting for an action again. Rewards
received during those extra steps are added to the current transition.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from benchmarks.unity_shared import (ACTION_SIZE, BEHAVIORS, OBS_SIZE, apply_seed,
                                     to_unity_action_tuple, wait_for_behaviors)


class UnityVectorEnv:
    def __init__(self, exe_path, behavior_names=BEHAVIORS, time_scale=3.0, worker_id=0,
                 base_port=5005, no_graphics=True, seed=0, timeout=300):
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
        from gymnasium import spaces

        apply_seed(seed)
        if exe_path:
            exe_path = os.path.abspath(exe_path)
        self.single_observation_space = spaces.Box(low=-10.0, high=10.0,
                                                   shape=(OBS_SIZE,), dtype=np.float32)
        self.single_action_space = spaces.Box(low=-1.0, high=1.0,
                                              shape=(ACTION_SIZE,), dtype=np.float32)
        channel = EngineConfigurationChannel()
        channel.set_configuration_parameters(time_scale=time_scale)
        self._env = UnityEnvironment(file_name=exe_path, worker_id=worker_id,
                                     base_port=base_port, seed=seed,
                                     side_channels=[channel],
                                     no_graphics=no_graphics, timeout_wait=timeout)
        self._env.reset()
        self.behavior_names = wait_for_behaviors(self._env, behavior_names)
        self.num_envs = len(self.behavior_names)
        self._actions = [np.zeros(ACTION_SIZE, dtype=np.float32)] * self.num_envs
        self._ep_rew = [0.0] * self.num_envs
        self._ep_len = [0] * self.num_envs
        self._obs = self._collect()[0]

    # -- helpers -----------------------------------------------------------
    def _send(self):
        """Sends the current action of every Mario that has a pending decision."""
        for i, name in enumerate(self.behavior_names):
            decisions, _ = self._env.get_steps(name)
            if len(decisions) > 0:
                self._env.set_actions(name, to_unity_action_tuple(self._actions[i]))

    def _collect(self, max_substeps=50):
        """Advances Unity until every Mario is waiting for an action."""
        obs = [None] * self.num_envs
        reward = [0.0] * self.num_envs
        done = [False] * self.num_envs
        truncated = [False] * self.num_envs
        terminal_obs = [None] * self.num_envs
        for _ in range(max_substeps):
            for i, name in enumerate(self.behavior_names):
                decisions, terminals = self._env.get_steps(name)
                if len(terminals) > 0:
                    reward[i] += float(terminals.reward[0])
                    done[i] = True
                    truncated[i] = bool(terminals.interrupted[0])
                    terminal_obs[i] = terminals.obs[0][0].astype(np.float32)
                    obs[i] = None  # an earlier observation belongs to the finished episode
                if len(decisions) > 0:
                    if not done[i]:
                        reward[i] += float(decisions.reward[0])
                    obs[i] = decisions.obs[0][0].astype(np.float32)
            if all(o is not None for o in obs):
                return np.stack(obs), reward, done, truncated, terminal_obs
            self._send()
            self._env.step()
        raise RuntimeError("A Mario stopped requesting decisions; check the player log.")

    # -- SyncVectorEnv-compatible API --------------------------------------
    def reset(self, seed=None):
        if seed is not None:
            apply_seed(seed)
        self._ep_rew = [0.0] * self.num_envs
        self._ep_len = [0] * self.num_envs
        return self._obs.copy(), {}

    def step(self, actions):
        self._actions = [np.asarray(a, dtype=np.float32) for a in actions]
        self._send()
        self._env.step()
        obs, reward, done, truncated, terminal_obs = self._collect()
        self._obs = obs

        final_info = [None] * self.num_envs
        for i in range(self.num_envs):
            self._ep_rew[i] += reward[i]
            self._ep_len[i] += 1
            if done[i]:
                final_info[i] = {
                    "episode": {"r": self._ep_rew[i], "l": self._ep_len[i]},
                    "terminal_obs": terminal_obs[i],
                    "truncated": truncated[i],
                }
                self._ep_rew[i], self._ep_len[i] = 0.0, 0

        done = np.array(done, dtype=bool)
        truncated = np.array(truncated, dtype=bool)
        return (obs.copy(), np.array(reward, dtype=np.float32),
                done & ~truncated, done & truncated, {"final_info": final_info})

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass
