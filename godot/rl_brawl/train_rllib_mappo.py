"""RLlib MAPPO training script for the Brawl multi-agent environment.

Based on the godot_rl rllib_example.py reference implementation.
Uses tune.Tuner with raw config dict to avoid PPOConfig translation issues.

Usage (from the godot/ folder):
  1. Run: python rl_brawl/train_rllib_mappo.py
  2. Press PLAY in the Godot editor on the brawl_main scene when Python starts waiting

When training ends, one ONNX file per team is written for Godot's ONNX inference mode.
To export an existing checkpoint without training:
  python rl_brawl/train_rllib_mappo.py --export_checkpoint <checkpoint_dir>
"""
import argparse
import os
import pathlib
import sys

import numpy as np
import torch

import ray
import yaml
from ray import tune
from ray.tune import RunConfig, CheckpointConfig
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import Policy, PolicySpec
from ray.rllib.utils.filter import MeanStdFilter

# Add repository root to path for local imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from godot_rl.core.godot_env import GodotEnv
from godot_rl.wrappers.petting_zoo_wrapper import GDRLPettingZooEnv
from rl_brawl.rllib_models import CentralCriticModel
from rl_common.launch import scene_arguments


def build_policy_names(num_teams: int, team_size: int, num_envs: int) -> list:
    """Build per-agent policy name list matching the order agents are spawned in Godot.

    In brawl_env.gd, _spawn_teams() iterates team_idx then member_idx, assigning
    policy_name = "team_%d" % team_idx. With 4 environments, the sync node discovers
    all agents via get_tree().get_nodes_in_group("AGENT") in tree order.

    Returns:
        A list of policy name strings, one per agent across all environments.
        e.g. for 2 teams of 3 across 4 envs: 24 entries.
    """
    per_env = []
    for team_idx in range(num_teams):
        for _member_idx in range(team_size):
            per_env.append(f"team_{team_idx}")
    # Repeat for all envs
    return per_env * num_envs


class GodotPolicy(torch.nn.Module):
    """A trained policy with the inputs and outputs that godot_rl's sync.gd uses.

    Inputs: obs [1, N], state [1, M], state_ins [1]. Outputs: output [1, actions],
    state_outs [1]. The observation normalization learned by MeanStdFilter is built in.
    """

    def __init__(self, policy):
        super().__init__()
        spaces = policy.observation_space.original_space
        obs_size = spaces["obs"].shape[0]
        self.action_count = len(policy.action_space)  # one continuous value each
        self.net = policy.model.policy_model

        mean = np.zeros(obs_size, dtype=np.float32)
        scale = np.ones(obs_size, dtype=np.float32)
        for connector in policy.agent_connectors.connectors:
            obs_filter = getattr(connector, "filter", None)
            if isinstance(obs_filter, MeanStdFilter):
                # The filter covers the flattened [obs | state] vector.
                if obs_filter.demean:
                    mean = np.asarray(obs_filter.running_stats.mean[:obs_size], dtype=np.float32)
                if obs_filter.destd:
                    std = np.asarray(obs_filter.running_stats.std[:obs_size])
                    scale = (1.0 / (std + 1e-8)).astype(np.float32)
        self.register_buffer("mean", torch.from_numpy(mean.copy()))
        self.register_buffer("scale", torch.from_numpy(scale.copy()))

    def forward(self, obs, state, state_ins):
        x = (obs - self.mean) * self.scale
        # `state` only feeds the critic, but Godot sends it: keep it a model input.
        x = x + 0.0 * state.sum(dim=1, keepdim=True)
        out, _ = self.net({"obs": x, "obs_flat": x}, [], None)
        # The output holds a (mean, log_std) pair per action.
        means = out.reshape(-1, self.action_count, 2)[:, :, 0]
        return means, state_ins


def export_onnx(policy, path: str) -> None:
    spaces = policy.observation_space.original_space
    model = GodotPolicy(policy).cpu().eval()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, spaces["obs"].shape[0]),
         torch.zeros(1, spaces["state"].shape[0]),
         torch.zeros(1)),
        path,
        opset_version=12,
        input_names=["obs", "state", "state_ins"],
        output_names=["output", "state_outs"],
    )
    print(f"Saved ONNX policy to {pathlib.Path(path).resolve()}")


def export_policies(checkpoint_dir: str, export_dir: str) -> None:
    """Export every policy of an algorithm checkpoint to ONNX.

    Only the policies are loaded. Restoring the whole Algorithm would create a new
    environment and wait for a Godot connection that no longer exists.
    """
    policies = Policy.from_checkpoint(os.path.abspath(checkpoint_dir))
    for policy_name, policy in policies.items():
        export_onnx(policy, os.path.join(export_dir, f"{policy_name}.onnx"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_file", default=os.path.join(SCRIPT_DIR, "rllib_config.yaml"), type=str)
    parser.add_argument("--restore", default=None, type=str)
    parser.add_argument("--experiment_dir", default="logs/rllib", type=str)
    parser.add_argument("--experiment_name", default="brawl_mappo", type=str)
    parser.add_argument("--ray_temp_dir", default=None, type=str, help="Defaults to Ray's own temp dir")
    parser.add_argument("--timesteps", default=None, type=int)
    parser.add_argument("--env_path", default=None, type=str, help="Exported binary (omit to use the editor)")
    parser.add_argument("--speedup", default=None, type=int, help="Physics speed of the exported binary")
    # Brawl team configuration (must match the Godot scene)
    parser.add_argument("--num_teams", default=2, type=int, help="Number of teams (must match Godot scene)")
    parser.add_argument("--team_size", default=3, type=int, help="Members per team (must match Godot scene)")
    parser.add_argument("--num_envs", default=4, type=int, help="Number of parallel envs (must match Godot scene)")
    parser.add_argument("--export_checkpoint", default=None, type=str,
                        help="Export the policies of this checkpoint to ONNX and exit")
    args, extras = parser.parse_known_args()

    # Load config from YAML
    with open(args.config_file) as f:
        exp = yaml.safe_load(f)

    is_multiagent = exp["env_is_multiagent"]

    env_config = exp["config"]["env_config"]
    if args.env_path:
        env_config["env_path"] = os.path.abspath(args.env_path)
    if args.speedup:
        env_config["speedup"] = args.speedup
    env_config.update(scene_arguments(env_config.get("env_path"), "res://rl_brawl/brawl_main.tscn"))

    # Register custom model for MAPPO central critic
    ModelCatalog.register_custom_model("central_critic_model", CentralCriticModel)

    if args.export_checkpoint:
        export_policies(args.export_checkpoint,
                        os.path.join(os.path.abspath(args.export_checkpoint), "onnx_export"))
        sys.exit(0)

    # ---- Register env creator ----
    # With num_workers=0, only the local worker (worker_index=0) runs.
    # Port = 0 * 1 + 0 + 11008 = 11008 (DEFAULT_PORT), matching Godot's default.
    env_name = "godot"

    class NumpyObsParallelEnv(ParallelPettingZooEnv):
        """Wraps ParallelPettingZooEnv to convert list observations to numpy arrays.

        Godot sends observations as JSON (Python lists). RLlib's `tree` library
        treats lists as sequences but numpy arrays as leaves, causing a structure
        mismatch during preprocessing. This wrapper converts to float32 arrays.
        """
        @staticmethod
        def _convert_obs(obs):
            if isinstance(obs, dict):
                return {k: np.array(v, dtype=np.float32) if isinstance(v, list) else v
                        for k, v in obs.items()}
            return obs

        def reset(self, **kwargs):
            obs, infos = super().reset(**kwargs)
            return {k: self._convert_obs(v) for k, v in obs.items()}, infos

        def step(self, actions):
            obs, rewards, terms, truncs, infos = super().step(actions)
            return {k: self._convert_obs(v) for k, v in obs.items()}, rewards, terms, truncs, infos

    def env_creator(env_config):
        index = env_config.worker_index * exp["config"].get("num_envs_per_env_runner", 1) + env_config.vector_index
        port = index + GodotEnv.DEFAULT_PORT
        seed = index
        if is_multiagent:
            pz_env = GDRLPettingZooEnv(config=env_config, port=port, seed=seed)
            return NumpyObsParallelEnv(pz_env)
        else:
            from godot_rl.wrappers.ray_wrapper import RayVectorGodotEnv
            return RayVectorGodotEnv(config=env_config, port=port, seed=seed)

    tune.register_env(env_name, env_creator)

    # ---- Build policy names without connecting to Godot ----
    # We build the per-agent policy mapping programmatically based on the known
    # team configuration, avoiding a temporary Godot connection that would send
    # a "close" message and shut down the Godot editor.
    policy_names = build_policy_names(args.num_teams, args.team_size, args.num_envs)
    unique_policies = sorted(set(policy_names))
    print(f"Policy mapping: {len(policy_names)} agents -> {unique_policies}")

    # ---- Build multiagent config ----
    def policy_mapping_fn(agent_id: int, episode, worker, **kwargs) -> str:
        return policy_names[agent_id]

    if is_multiagent:
        exp["config"]["multiagent"] = {
            "policies": {p: PolicySpec() for p in unique_policies},
            "policy_mapping_fn": policy_mapping_fn,
        }

    # Override timesteps if provided via CLI
    if args.timesteps:
        exp["stop"]["timesteps_total"] = args.timesteps

    # Disable new API stack to allow custom_model (ModelV2 API)
    exp["config"]["enable_rl_module_and_learner"] = False
    exp["config"]["enable_env_runner_and_connector_v2"] = False

    # ---- Initialize Ray and run training ----
    # Ray nests long file names under its temp dir. Keeping it inside the project
    # can exceed the 260 character path limit of Windows, so use Ray's default.
    ray.init(
        _temp_dir=os.path.abspath(args.ray_temp_dir) if args.ray_temp_dir else None,
        ignore_reinit_error=True,
    )

    tuner = None
    if not args.restore:
        tuner = tune.Tuner(
            trainable=exp["algorithm"],
            param_space=exp["config"],
            run_config=RunConfig(
                name=args.experiment_name,
                storage_path=os.path.abspath(args.experiment_dir),
                stop=exp["stop"],
                checkpoint_config=CheckpointConfig(
                    checkpoint_frequency=exp.get("checkpoint_frequency", 10),
                    checkpoint_at_end=True,
                ),
            ),
        )
    else:
        tuner = tune.Tuner.restore(
            trainable=exp["algorithm"],
            path=args.restore,
            resume_unfinished=True,
        )

    try:
        result = tuner.fit()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        result = None

    # ---- ONNX export ----
    if result is not None:
        try:
            best = result.get_best_result()
            if best.checkpoint:
                with best.checkpoint.as_directory() as checkpoint_dir:
                    export_policies(checkpoint_dir, os.path.join(best.path, "onnx_export"))
            else:
                print("No checkpoint found. Skipping ONNX export.")
        except Exception as e:
            print(f"Failed to export ONNX model: {e}")

    print("Training complete.")
