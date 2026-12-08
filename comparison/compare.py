"""Same task, same PPO, two engines. See comparison/README.md.

  python compare.py check --godot <exe> --unity <exe>
  python compare.py train --engine godot --env <exe> --seed 0
  python compare.py report
  python compare.py export results/godot_seed0.zip policy.onnx
"""
import argparse
import csv
import json
import pathlib
import sys
import time

import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
OBSERVATION_SIZE = 13
ACTION_SIZE = 5
# As in the two compare_task files.
MAX_DECISIONS = 300
POSITION_SCALE = 20.0
PLATFORMS = (((0.0, -0.5, 0.0), (8.0, 1.0, 8.0)),
             ((0.0, 0.0, 9.0), (6.0, 1.0, 6.0)),
             ((0.0, 0.5, 17.0), (6.0, 1.0, 6.0)))
ENGINES = ("godot", "unity")
# The reward of a decision is above this only when it reaches the goal.
SUCCESS_REWARD = 5.0

PPO_SETTINGS = dict(
    n_steps=256,
    batch_size=256,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    policy_kwargs=dict(net_arch=[64, 64]),
)


class GodotBackend:
    """godot/rl_compare, exported to a binary, driven through godot-rl."""

    def __init__(self, exe, port, seed, speedup):
        from godot_rl.core.godot_env import GodotEnv

        sys.path.insert(0, str(HERE.parent / "godot"))
        from rl_common.launch import scene_arguments

        self.env = GodotEnv(env_path=str(exe), port=port, seed=seed, speedup=speedup,
                            show_window=False, convert_action_space=True,
                            **scene_arguments(str(exe), "res://rl_compare/main.tscn"))
        self.num_envs = self.env.num_envs

    @staticmethod
    def _stack(observations):
        return np.array([o["obs"] for o in observations], dtype=np.float32)

    def reset(self):
        observations, _ = self.env.reset()
        return self._stack(observations)

    def step(self, actions):
        observations, rewards, terminated, _, _ = self.env.step(actions)
        return (self._stack(observations), np.array(rewards, dtype=np.float32),
                np.array(terminated, dtype=bool))

    def close(self):
        self.env.close()


class UnityBackend:
    """The CompareTask player, driven through the ML-Agents low level API."""

    def __init__(self, exe, port, seed, speedup):
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.side_channel.engine_configuration_channel import (
            EngineConfigurationChannel)

        channel = EngineConfigurationChannel()
        self.env = UnityEnvironment(file_name=str(exe), base_port=port, seed=seed,
                                    no_graphics=True, side_channels=[channel])
        channel.set_configuration_parameters(time_scale=float(speedup), target_frame_rate=-1)
        self.env.reset()
        self.behavior = next(iter(self.env.behavior_specs))
        decisions, _ = self.env.get_steps(self.behavior)
        # Slot i is always the same Mario, whatever order Unity reports the agents in.
        self.slot = {agent_id: i for i, agent_id in enumerate(sorted(decisions.agent_id))}
        self.num_envs = len(self.slot)
        self._order = list(decisions.agent_id)

    def _observations(self, steps):
        observations = np.zeros((self.num_envs, OBSERVATION_SIZE), dtype=np.float32)
        for row, agent_id in enumerate(steps.agent_id):
            observations[self.slot[agent_id]] = steps.obs[0][row]
        return observations

    def reset(self):
        self.env.reset()
        decisions, _ = self.env.get_steps(self.behavior)
        self._order = list(decisions.agent_id)
        return self._observations(decisions)

    def step(self, actions):
        from mlagents_envs.base_env import ActionTuple

        ordered = np.array([actions[self.slot[i]] for i in self._order], dtype=np.float32)
        self.env.set_actions(self.behavior, ActionTuple(continuous=ordered))
        self.env.step()
        decisions, terminals = self.env.get_steps(self.behavior)
        if len(decisions) != self.num_envs:
            raise RuntimeError(f"expected {self.num_envs} agents, got {len(decisions)}")
        self._order = list(decisions.agent_id)

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        for row, agent_id in enumerate(decisions.agent_id):
            rewards[self.slot[agent_id]] = decisions.reward[row]
        for row, agent_id in enumerate(terminals.agent_id):
            # The episode ended: its last reward replaces the 0 of the new one.
            rewards[self.slot[agent_id]] = terminals.reward[row]
            dones[self.slot[agent_id]] = True
        return self._observations(decisions), rewards, dones

    def close(self):
        self.env.close()


BACKENDS = {"godot": GodotBackend, "unity": UnityBackend}
DEFAULT_PORTS = {"godot": 11300, "unity": 5900}
DEFAULT_SPEEDUPS = {"godot": 32, "unity": 20}


class TaskVecEnv(VecEnv):
    """The Marios of one engine instance as a Stable-Baselines3 vector environment."""

    def __init__(self, backend):
        self.backend = backend
        self._actions = None
        super().__init__(backend.num_envs,
                         spaces.Box(-1.0, 1.0, (OBSERVATION_SIZE,), np.float32),
                         spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32))

    def reset(self):
        return self.backend.reset()

    def step_async(self, actions):
        self._actions = np.clip(actions, -1.0, 1.0)

    def step_wait(self):
        observations, rewards, dones = self.backend.step(self._actions)
        return observations, rewards, dones, [{} for _ in range(self.num_envs)]

    def close(self):
        self.backend.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))


class EpisodeLog(BaseCallback):
    """One CSV row per finished episode."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_training_start(self):
        self.file = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["timesteps", "return", "length", "success"])
        self.returns = np.zeros(self.training_env.num_envs)
        self.lengths = np.zeros(self.training_env.num_envs, dtype=int)

    def _on_step(self):
        rewards, dones = self.locals["rewards"], self.locals["dones"]
        self.returns += rewards
        self.lengths += 1
        for i in np.flatnonzero(dones):
            self.writer.writerow([self.num_timesteps, round(float(self.returns[i]), 3),
                                  int(self.lengths[i]), int(rewards[i] > SUCCESS_REWARD)])
            self.returns[i] = 0.0
            self.lengths[i] = 0
        return True

    def _on_training_end(self):
        self.file.close()


def evaluate(model, env, deterministic, episodes_per_env=25):
    """Each Mario contributes the same number of episodes, so short ones are not favored."""
    observations = env.reset()
    counts = np.zeros(env.num_envs, dtype=int)
    returns = np.zeros(env.num_envs)
    lengths = np.zeros(env.num_envs, dtype=int)
    finished = []
    while counts.min() < episodes_per_env:
        actions, _ = model.predict(observations, deterministic=deterministic)
        observations, rewards, dones, _ = env.step(actions)
        returns += rewards
        lengths += 1
        for i in np.flatnonzero(dones):
            if counts[i] < episodes_per_env:
                finished.append((returns[i], lengths[i], rewards[i] > SUCCESS_REWARD))
                counts[i] += 1
            returns[i] = 0.0
            lengths[i] = 0
    values = np.array(finished, dtype=float)
    return {"episodes": len(values), "success_rate": float(values[:, 2].mean()),
            "mean_return": float(values[:, 0].mean()), "mean_length": float(values[:, 1].mean())}


def make_env(engine, exe, port, seed, speedup):
    return TaskVecEnv(BACKENDS[engine](pathlib.Path(exe).resolve(), port, seed, speedup))


def train(args):
    import torch

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.engine}_seed{args.seed}"
    env = make_env(args.engine, args.env, args.port or DEFAULT_PORTS[args.engine] + args.seed,
                   args.seed, args.speedup or DEFAULT_SPEEDUPS[args.engine])
    try:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=0, **PPO_SETTINGS)
        start = time.time()
        model.learn(args.timesteps, callback=EpisodeLog(args.out / f"{name}.csv"))
        seconds = time.time() - start
        model.save(args.out / f"{name}.zip")
        summary = {
            "engine": args.engine, "seed": args.seed, "timesteps": int(model.num_timesteps),
            "train_seconds": round(seconds, 1),
            "deterministic": evaluate(model, env, True),
            "stochastic": evaluate(model, env, False),
        }
    finally:
        env.close()
    (args.out / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def play(args):
    """Evaluates a trained model in either engine, whichever it was trained in."""
    env = make_env(args.engine, args.env, DEFAULT_PORTS[args.engine] + 80, 0,
                   DEFAULT_SPEEDUPS[args.engine])
    try:
        model = PPO.load(args.checkpoint, device="cpu")
        summary = {"checkpoint": args.checkpoint.name, "engine": args.engine,
                   "deterministic": evaluate(model, env, True),
                   "stochastic": evaluate(model, env, False)}
    finally:
        env.close()
    print(json.dumps(summary, indent=2))


def episode_actions(mario, episode):
    """Random inputs held for a few decisions. The same in both engines for the n-th episode of
    a Mario, whenever it starts, so one difference does not spread to the episodes after it."""
    rng = np.random.default_rng((mario, episode))
    actions = []
    while len(actions) < MAX_DECISIONS:
        action = rng.uniform(-1.0, 1.0, ACTION_SIZE).astype(np.float32)
        actions += [action] * int(rng.integers(1, 8))
    return actions


def replay(engine, exe, decisions, port, speedup):
    """Returns {(mario, episode): [(observation or None for the last one, reward), ...]}."""
    env = make_env(engine, exe, port, 0, speedup)
    try:
        env.reset()
        count = env.num_envs
        episode = [0] * count
        script = [episode_actions(i, 0) for i in range(count)]
        current = [[] for _ in range(count)]
        finished = {}
        for _ in range(decisions):
            actions = np.array([script[i][len(current[i])] for i in range(count)])
            observations, rewards, dones, _ = env.step(actions)
            for i in range(count):
                # After the end of an episode the observation is already of the next one.
                current[i].append((None if dones[i] else observations[i].copy(), float(rewards[i])))
                if dones[i]:
                    finished[(i, episode[i])] = current[i]
                    episode[i] += 1
                    current[i] = []
                    script[i] = episode_actions(i, episode[i])
    finally:
        env.close()
    return finished


def first_difference(a, b, tolerance):
    for step, ((obs_a, reward_a), (obs_b, reward_b)) in enumerate(zip(a, b)):
        if abs(reward_a - reward_b) > tolerance or (obs_a is None) != (obs_b is None):
            return step
        if obs_a is not None and np.abs(obs_a - obs_b).max() > tolerance:
            return step
    return None if len(a) == len(b) else min(len(a), len(b))


def hanging_from_a_ledge(observation):
    """A Mario holding a ledge stands still, square to the platform, 0.1 m inside its edge."""
    x, y, z = observation[3:6] * POSITION_SCALE
    still = np.abs(observation[6:9]).max() < 1e-4
    square = np.abs(observation[9:11]).min() < 1e-3
    if not (still and square):
        return False
    for (cx, cy, cz), (width, height, depth) in PLATFORMS:
        inside_x, inside_z = width / 2 - abs(x - cx), depth / 2 - abs(z - cz)
        if abs(y - (cy + height / 2)) < 0.01 and min(inside_x, inside_z) > 0                 and abs(min(inside_x, inside_z) - 0.1) < 0.005:
            return True
    return False


def check(args):
    traces = {engine: replay(engine, getattr(args, engine), args.decisions,
                             DEFAULT_PORTS[engine] + 50, DEFAULT_SPEEDUPS[engine])
              for engine in ENGINES}
    common = sorted(set(traces["godot"]) & set(traces["unity"]))
    differences = {}
    for key in common:
        step = first_difference(traces["godot"][key], traces["unity"][key], args.tolerance)
        if step is not None:
            differences[key] = step
    def hangs(key, until=None):
        return any(obs is not None and hanging_from_a_ledge(obs)
                   for obs, _ in traces["godot"][key][:until])

    clean = [key for key in common if not hangs(key)]
    steps = sum(len(traces["godot"][key]) for key in common)
    print(f"Episodes played in both engines: {len(common)} ({steps} decisions)")
    print(f"Identical within {args.tolerance}:          {len(common) - len(differences)}")
    print(f"Different:                       {len(differences)}")
    print(f"  of which after a ledge grab:   {sum(hangs(k, s) for k, s in differences.items())}")
    print(f"Episodes with no ledge grab:     {len(clean)}, "
          f"{sum(key in differences for key in clean)} of them different")


def success_curve(path, edges):
    """Fraction of the training episodes that reached the goal, per slice of timesteps."""
    with open(path, encoding="utf-8") as file:
        rows = [(int(r["timesteps"]), int(r["success"])) for r in csv.DictReader(file)]
    steps, success = np.array(rows).T
    slices = np.digitize(steps, edges[1:-1])
    return np.array([success[slices == i].mean() if (slices == i).any() else np.nan
                     for i in range(len(edges) - 1)])


def plot(summaries, directory, path, width=25_000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = {"godot": "#257de0", "unity": "#f47230"}
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figure, axes = plt.subplots(figsize=(8, 4.2), dpi=160, facecolor="white")
    total = max(s["timesteps"] for s in summaries)
    edges = np.arange(0, total + width, width)
    middles = (edges[:-1] + edges[1:]) / 2
    ends = {}
    for engine in ENGINES:
        runs = [s for s in summaries if s["engine"] == engine]
        if not runs:
            continue
        curves = np.array([success_curve(directory / f"{engine}_seed{s['seed']}.csv", edges)
                           for s in runs]) * 100
        # The last slice holds only the few episodes past the budget.
        keep = middles < min(s["timesteps"] for s in runs) - width / 2
        mean = curves[:, keep].mean(axis=0)
        axes.fill_between(middles[keep], curves[:, keep].min(axis=0), curves[:, keep].max(axis=0),
                          color=colors[engine], alpha=0.12, linewidth=0)
        axes.plot(middles[keep], mean, color=colors[engine], linewidth=2,
                  solid_capstyle="round", solid_joinstyle="round", label=engine.capitalize())
        ends[engine] = (middles[keep][-1], mean[-1])

    # Names at the line ends, pushed apart when the lines meet.
    offsets = {engine: 0 for engine in ends}
    if len(ends) == 2 and abs(ends["godot"][1] - ends["unity"][1]) < 7:
        higher = max(ends, key=lambda e: ends[e][1])
        offsets = {e: 7 if e == higher else -7 for e in ends}
    for engine, (x, y) in ends.items():
        axes.plot(x, y, "o", color=colors[engine], markersize=6, markeredgecolor="white")
        axes.annotate(engine.capitalize(), (x, y), xytext=(9, offsets[engine]), va="center",
                      textcoords="offset points", color=ink, fontsize=10)

    seeds = len({s["seed"] for s in summaries})
    axes.set_title("Training episodes that reach the goal", loc="left", color=ink, fontsize=12,
                   pad=22)
    axes.text(0, 1.03, f"Mean of {seeds} seeds per engine; the band spans the lowest and highest",
              transform=axes.transAxes, color=muted, fontsize=9)
    axes.set_xlim(0, total * 1.09)
    axes.set_ylim(0, 102)
    axes.set_xticks(np.linspace(0, round(total, -5), 6))
    axes.xaxis.set_major_formatter(lambda v, _: "0" if v == 0 else "1M" if v == 1_000_000 else f"{v / 1000:,.0f}K")
    axes.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axes.set_xlabel("Environment steps", color=muted, fontsize=9)
    axes.grid(axis="y", color=grid, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(axis)
    axes.tick_params(colors=muted, labelsize=9, length=0)
    axes.legend(frameon=False, loc="upper left", labelcolor=muted, fontsize=9)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def percent(rate):
    """99.5% must not read as 100%."""
    return f"{100 * rate:.1f}".removesuffix(".0") + "%"


def report(args):
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.out.glob("*.json"))]
    if not summaries:
        sys.exit(f"No results in {args.out}")
    print("| Engine | Seed | Success, deterministic | Success, sampled | Decisions per episode, "
          "sampled | Training time |")
    print("|---|---|---|---|---|---|")
    for s in sorted(summaries, key=lambda s: (s["engine"], s["seed"])):
        print(f"| {s['engine'].capitalize()} | {s['seed']} "
              f"| {percent(s['deterministic']['success_rate'])} | {percent(s['stochastic']['success_rate'])} "
              f"| {s['stochastic']['mean_length']:.0f} | {s['train_seconds'] / 60:.0f} min |")
    print()
    for engine in ENGINES:
        runs = [s for s in summaries if s["engine"] == engine]
        if runs:
            print(f"{engine}: mean success {np.mean([s['deterministic']['success_rate'] for s in runs]):.1%} "
                  f"deterministic, {np.mean([s['stochastic']['success_rate'] for s in runs]):.1%} sampled")
    plot(summaries, args.out, args.plot)
    print(f"Plot: {args.plot}")


def export(args):
    """ONNX file that godot/rl_compare can play ("-- --onnx=<file>")."""
    from godot_rl.wrappers.onnx.stable_baselines_export import export_model_as_onnx

    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_model_as_onnx(PPO.load(args.checkpoint, device="cpu"), str(args.out), use_obs_array=True)
    print(f"Exported {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("check", help="Send both engines the same inputs and compare")
    sub.add_argument("--godot", required=True, help="Exported Godot binary")
    sub.add_argument("--unity", required=True, help="CompareTask player")
    sub.add_argument("--decisions", type=int, default=3000, help="Per Mario")
    sub.add_argument("--tolerance", type=float, default=0.001)
    sub.set_defaults(run=check)

    sub = commands.add_parser("train", help="Train and evaluate one engine")
    sub.add_argument("--engine", required=True, choices=ENGINES)
    sub.add_argument("--env", required=True, help="Exported Godot binary or Unity player")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--timesteps", type=int, default=1_000_000)
    sub.add_argument("--speedup", type=int, default=None)
    sub.add_argument("--port", type=int, default=None)
    sub.add_argument("--out", type=pathlib.Path, default=RESULTS)
    sub.set_defaults(run=train)

    sub = commands.add_parser("eval", help="Evaluate a model, also in the other engine")
    sub.add_argument("checkpoint", type=pathlib.Path)
    sub.add_argument("--engine", required=True, choices=ENGINES)
    sub.add_argument("--env", required=True, help="Exported Godot binary or Unity player")
    sub.set_defaults(run=play)

    sub = commands.add_parser("report", help="Table and learning curves of the finished runs")
    sub.add_argument("--out", type=pathlib.Path, default=RESULTS)
    sub.add_argument("--plot", type=pathlib.Path, default=HERE / "learning_curves.png")
    sub.set_defaults(run=report)

    sub = commands.add_parser("export", help="ONNX of a trained model, to watch it in Godot")
    sub.add_argument("checkpoint", type=pathlib.Path)
    sub.add_argument("out", type=pathlib.Path)
    sub.set_defaults(run=export)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
