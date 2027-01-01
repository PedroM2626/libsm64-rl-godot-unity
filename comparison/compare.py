"""Same tasks, same PPO, different engines. See comparison/README.md.

  python compare.py check --task parkour --godot <exe> --unity <exe>
  python compare.py train --task parkour --engine godot --env <exe> --seed 0
  python compare.py train --task parkour --engine native
  python compare.py report --task parkour
  python compare.py export results/parkour/godot_seed0.zip policy.onnx
"""
import argparse
import atexit
import csv
import json
import pathlib
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import suppress

import numpy as np
from metrics import Monitor, provenance
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_linear_fn
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
# As in compare_task.gd and CompareTask.cs. The last observation is the share of the
# waypoints already reached.
OBSERVATION_SIZE = 24
ACTION_SIZE = 5
ENGINES = ("godot", "unity")
# The engine of comparison/native has no player: its library is built in the repository.
ALL_ENGINES = (*ENGINES, "native")
# The reward of a decision is above this only when it reaches the goal.
SUCCESS_REWARD = 5.0


def find_task(name):
    """A task file, given as a path or as the name of a file in tasks/ or tasks/local/."""
    for path in (pathlib.Path(name), HERE / "tasks" / f"{name}.json",
                 HERE / "tasks" / "local" / f"{name}.json"):
        if path.is_file():
            return path.resolve()
    sys.exit(f"No task file for {name!r}")


def load_task(path):
    return json.loads(path.read_text(encoding="utf-8"))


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

# Changes to how PPO learns, for --recipe. The task, its physics and the evaluation stay the same.
#   ppo           settings that replace those above
#   anneal        lower the learning rate and the entropy bonus to zero along the training
#   reward_scale  multiplies the rewards that PPO sees (returns of the tasks are near 100)
#   step_reward   added to the reward of every decision that PPO sees, before the scale
# The training log and the results always have the rewards of the task.
RECIPES = {
    "original": {},
    "scaled": dict(reward_scale=0.05),
    "annealed": dict(anneal=True),
    "hurry": dict(step_reward=-0.05),
    "long-rollouts": dict(ppo=dict(n_steps=1024, batch_size=1024)),
    "scaled-annealed": dict(reward_scale=0.05, anneal=True),
}


class GodotBackend:
    """godot/rl_compare, exported to a binary, driven through godot-rl."""

    def __init__(self, exe, task, port, seed, speedup):
        from godot_rl.core.godot_env import GodotEnv

        sys.path.insert(0, str(HERE.parent / "godot"))
        from rl_common.launch import scene_arguments

        self.env = GodotEnv(env_path=str(exe), port=port, seed=seed, speedup=speedup,
                            show_window=False, convert_action_space=True, task=str(task),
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

    def __init__(self, exe, task, port, seed, speedup):
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.side_channel.engine_configuration_channel import (
            EngineConfigurationChannel)

        channel = EngineConfigurationChannel()
        self.env = UnityEnvironment(file_name=str(exe), base_port=port, seed=seed,
                                    no_graphics=True, side_channels=[channel],
                                    additional_args=["--task", str(task)])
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


def _serve(connection, engine, exe, task, port, seed, speedup):
    """Body of a worker process of ParallelBackend: one engine instance, driven by pipe."""
    backend = None
    try:
        backend = BACKENDS[engine](exe, task, port, seed, speedup)
        connection.send((True, backend.num_envs))
        while True:
            command, argument = connection.recv()
            if command == "close":
                return
            result = backend.reset() if command == "reset" else backend.step(argument)
            connection.send((True, result))
    except Exception:
        with suppress(OSError):
            connection.send((False, traceback.format_exc()))
    finally:
        connection.close()
        if backend is not None:
            backend.close()


def receive(pipe, timeout=120):
    try:
        if not pipe.poll(timeout):
            raise TimeoutError(f"Engine did not respond within {timeout}s")
        ok, value = pipe.recv()
    except (EOFError, ConnectionError) as exc:
        raise RuntimeError("Engine worker exited unexpectedly") from exc
    if not ok:
        raise RuntimeError(value)
    return value


class ParallelBackend:
    """Several instances of one engine, each with its share of the Marios, stepped together.

    One instance runs its Marios one after the other on a single core, so a few of them
    make better use of the machine. Each one is driven from a process of its own: the
    Python side of an engine (parsing observations) would otherwise share one interpreter.
    """

    def __init__(self, engine, exe, tasks, ports, seeds, speedup):
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        self.pipes, self.workers = [], []
        try:
            for task, port, seed in zip(tasks, ports, seeds, strict=True):
                ours, theirs = context.Pipe()
                worker = context.Process(target=_serve, args=(theirs, engine, exe, task, port, seed, speedup),
                                         daemon=True)
                try:
                    worker.start()
                finally:
                    theirs.close()
                self.pipes.append(ours)
                self.workers.append(worker)
            self.sizes = [receive(pipe) for pipe in self.pipes]
            self.num_envs = sum(self.sizes)
        except BaseException:
            self.close()
            raise

    def reset(self):
        for pipe in self.pipes:
            pipe.send(("reset", None))
        return np.concatenate([receive(pipe) for pipe in self.pipes])

    def step(self, actions):
        for pipe, part in zip(self.pipes, np.split(actions, np.cumsum(self.sizes)[:-1])):
            pipe.send(("step", part))
        results = [receive(pipe) for pipe in self.pipes]
        return tuple(np.concatenate(column) for column in zip(*results))

    def close(self):
        for pipe in self.pipes:
            with suppress(OSError):
                pipe.send(("close", None))
            pipe.close()
        self.pipes.clear()
        deadline = time.perf_counter() + 10
        for worker in self.workers:
            worker.join(max(0, deadline - time.perf_counter()))
            if worker.is_alive():
                worker.terminate()
                worker.join(3)
            if worker.is_alive():
                worker.kill()
                worker.join()
            worker.close()
        self.workers.clear()


def native_backend(*args):
    """comparison/native, which steps the Marios inside this process."""
    from native.engine import NativeBackend

    return NativeBackend(*args)


def player_of(engine, exe):
    """The file that runs the engine: only the native one has a default."""
    if exe:
        return pathlib.Path(exe).resolve()
    if engine != "native":
        raise ValueError(f"{engine} needs its player")
    from native.engine import library_path

    return library_path()


BACKENDS = {"godot": GodotBackend, "unity": UnityBackend, "native": native_backend}
# The native engine uses neither ports nor a clock.
DEFAULT_PORTS = {"godot": 11300, "unity": 5900, "native": 0}
DEFAULT_PORT_STRIDE = 8
DEFAULT_SPEEDUPS = {"godot": 32, "unity": 20, "native": 1}


def parse_cpu_affinity(spec):
    """Parse a hex bitmask (e.g. '0xFFFF') or comma-separated CPU indices (e.g. '0,1,2')."""
    text = str(spec).strip()
    if not text:
        raise ValueError("CPU affinity cannot be empty")
    if text.lower().startswith("0x"):
        mask = int(text, 16)
        if mask <= 0:
            raise ValueError("CPU affinity bitmask must be positive")
        return [i for i in range(mask.bit_length()) if (mask >> i) & 1]
    cpus = sorted({int(part.strip()) for part in text.split(",")})
    if not cpus or cpus[0] < 0:
        raise ValueError("CPU affinity indices must be nonnegative integers")
    return cpus


def apply_cpu_affinity(spec):
    """Pin the current process (and future child processes) to the requested logical CPUs."""
    if spec is None:
        return None
    cpus = parse_cpu_affinity(spec)
    import psutil
    proc = psutil.Process()
    available = set(proc.cpu_affinity())
    valid = [c for c in cpus if c in available]
    if not valid:
        raise ValueError(f"Requested CPUs {cpus} are not available in {sorted(available)}")
    proc.cpu_affinity(valid)
    return valid


def default_port(engine, seed):
    """Base port for a training run, spaced so adjacent seeds do not collide up to 8 processes."""
    return DEFAULT_PORTS[engine] + seed * DEFAULT_PORT_STRIDE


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


class Episodes:
    """Adds up what each Mario does until his episode ends."""

    def __init__(self, count, waypoints):
        self.waypoints = waypoints
        self.returns = np.zeros(count)
        self.lengths = np.zeros(count, dtype=int)
        self.reached = np.zeros(count)

    def step(self, observations, rewards, dones):
        """Returns {Mario: (return, length, success, share of the waypoints)} of the finished."""
        self.returns += rewards
        self.lengths += 1
        finished = {}
        for i in np.flatnonzero(dones):
            success = rewards[i] > SUCCESS_REWARD
            # The observation of a finished Mario is already the first of his next episode.
            share = 1.0 if success else self.reached[i]
            finished[i] = (float(self.returns[i]), int(self.lengths[i]), bool(success), float(share))
            self.returns[i] = self.lengths[i] = self.reached[i] = 0
        self.reached = np.maximum(self.reached, observations[:, -1])
        return finished


def save_model(model, path):
    tmp = path.with_suffix(".tmp.zip")
    model.save(tmp, include=["replay_buffer"] if hasattr(model, "replay_buffer") else None)
    tmp.replace(path)


def prepare_log(path, step):
    """Keep the original log if recovery rolls back uncheckpointed episodes."""
    if not path.exists():
        return
    tmp = path.with_suffix(".recovering")
    truncated = False
    with path.open(encoding="utf-8", newline="") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
        rows = csv.reader(src)
        writer = csv.writer(dst)
        header = next(rows, None)
        if header:
            writer.writerow(header)
        for row in rows:
            if len(row) == 5 and row[0].isdigit() and int(row[0]) <= step:
                writer.writerow(row)
            else:
                truncated = True
    if truncated:
        shutil.copy2(path, path.with_suffix(f".{time.time_ns()}.bak"))
        tmp.replace(path)
    else:
        tmp.unlink()


class EpisodeLog(BaseCallback):
    def __init__(self, path, waypoints, checkpoint, interval, pause_file=None, recipe=None):
        super().__init__()
        self.recipe = recipe or {}
        self.path = path
        self.waypoints = waypoints
        self.checkpoint = checkpoint
        self.interval = interval
        self.pause_file = pause_file
        self.file = None

    def _on_training_start(self):
        self.last = self.model.num_timesteps
        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if not self.file.tell():
            self.writer.writerow(["timesteps", "return", "length", "success", "progress"])
        self.episodes = Episodes(self.training_env.num_envs, self.waypoints)

    def _on_rollout_start(self):
        if self.recipe.get("anneal"):
            self.model.ent_coef = PPO_SETTINGS["ent_coef"] * self.model._current_progress_remaining
        due = self.model.num_timesteps - self.last >= self.interval
        pause = self.pause_file and self.pause_file.exists()
        if due or pause:
            self.file.flush()
            save_model(self.model, self.checkpoint)
            self.last = self.model.num_timesteps
            if pause:
                raise SystemExit(75)

    def _on_step(self):
        finished = self.episodes.step(self.locals["new_obs"], self.locals["rewards"], self.locals["dones"])
        for value, length, success, share in finished.values():
            self.writer.writerow([self.num_timesteps, round(value, 3), length, int(success),
                                  round(share, 4)])
        # SB3 stores this same array after the callback, so the log keeps the task's rewards.
        if "step_reward" in self.recipe:
            self.locals["rewards"] += self.recipe["step_reward"]
        if "reward_scale" in self.recipe:
            self.locals["rewards"] *= self.recipe["reward_scale"]
        return True

    def _on_training_end(self):
        self.file.close()


def evaluate(model, env, waypoints, deterministic, episodes_per_env=25):
    """Each Mario contributes the same number of episodes, so short ones are not favored."""
    observations = env.reset()
    counts = np.zeros(env.num_envs, dtype=int)
    episodes = Episodes(env.num_envs, waypoints)
    finished = []
    state = None
    starts = np.ones(env.num_envs, dtype=bool)
    while counts.min() < episodes_per_env:
        actions, state = model.predict(observations, state=state, episode_start=starts, deterministic=deterministic)
        observations, rewards, dones, _ = env.step(actions)
        starts = dones
        for i, episode in episodes.step(observations, rewards, dones).items():
            if counts[i] < episodes_per_env:
                finished.append(episode)
                counts[i] += 1
    values = np.array(finished, dtype=float)
    return {"episodes": len(values), "success_rate": float(values[:, 2].mean()),
            "progress": float(values[:, 3].mean()),
            "progress_histogram": np.bincount(np.rint(values[:, 3] * waypoints).astype(int), minlength=waypoints+1).tolist(),
            "mean_return": float(values[:, 0].mean()), "mean_length": float(values[:, 1].mean())}


def make_env(engine, exe, task, port, seed, speedup, processes=1):
    """The Marios of the task in one engine instance, or shared by `processes` of them."""
    exe = player_of(engine, exe)
    if processes < 1:
        raise ValueError("processes must be positive")
    if processes == 1:
        return TaskVecEnv(BACKENDS[engine](exe, task, port, seed, speedup))
    data = load_task(task)
    if data["agents"] % processes:
        sys.exit(f"The {data['agents']} Marios of the task do not divide among {processes} processes")
    folder = pathlib.Path(tempfile.mkdtemp(prefix="compare_"))
    atexit.register(shutil.rmtree, folder, True)
    tasks = []
    for k in range(processes):
        tasks.append(folder / f"{k}.json")
        tasks[k].write_text(json.dumps(dict(data, agents=data["agents"] // processes)), encoding="utf-8")
    return TaskVecEnv(ParallelBackend(engine, exe, tasks, [port + k for k in range(processes)],
                                      [seed + 1000 * k for k in range(processes)], speedup))


def train(args):
    import torch

    torch.set_num_threads(1)
    task = find_task(args.task)
    recipe = RECIPES[args.recipe]
    waypoints = len(load_task(task)["waypoints"])
    out = (args.out or RESULTS) / task.stem
    out.mkdir(parents=True, exist_ok=True)
    name = f"{args.engine}_seed{args.seed}"
    log, final, result = [out / f"{name}.{ext}" for ext in ("csv", "zip", "json")]
    checkpoint = out / "checkpoints" / f"{name}.zip"
    checkpoint.parent.mkdir(exist_ok=True)
    if not args.resume and any(p.exists() for p in (log, final, result, checkpoint)):
        sys.exit(f"Run {name} already exists. Use --resume or a fresh --out.")
    if args.resume and args.resume.resolve() not in (final.resolve(), checkpoint.resolve()) and any(
            path.exists() for path in (final, checkpoint, log, result)):
        sys.exit("Use a fresh --out to initialize from another run")
    if args.resume and not args.resume.is_file():
        sys.exit(f"Missing model: {args.resume}")
    if args.cpu_affinity is not None:
        apply_cpu_affinity(args.cpu_affinity)
    metadata = provenance(task, player_of(args.engine, args.env))
    speedup = args.speedup or DEFAULT_SPEEDUPS[args.engine]
    port = args.port or default_port(args.engine, args.seed)
    env = make_env(args.engine, args.env, task, port, args.seed, speedup, args.processes)
    callback = EpisodeLog(log, waypoints, checkpoint, args.checkpoint_interval, args.pause_file, recipe)
    try:
        cls = algorithm(args.algorithm)
        if args.resume:
            model = cls.load(args.resume, env=env, device="cpu")
            if model.policy.observation_space != env.observation_space:
                raise ValueError("Incompatible observation space")
        else:
            policy = "MlpLstmPolicy" if args.algorithm == "recurrent" else "MlpPolicy"
            settings = PPO_SETTINGS if args.algorithm != "sac" else dict(buffer_size=100_000,
                        learning_starts=1024, policy_kwargs=dict(net_arch=[64, 64]))
            settings = {**settings, **recipe.get("ppo", {})}
            if recipe.get("anneal"):
                settings["learning_rate"] = get_linear_fn(settings["learning_rate"], 0.0, 1.0)
            model = cls(policy, env, seed=args.seed, device="cpu", verbose=0, **settings)
        initial = model.num_timesteps
        if args.resume:
            prepare_log(log, initial)
            if final.exists() and args.resume.resolve() != final.resolve():
                final.replace(out / f"{name}.{time.time_ns()}.zip.bak")
        if result.exists():
            result.replace(out / f"{name}.{time.time_ns()}.bak")
        steps = max(0, args.timesteps - initial) if args.total else args.timesteps
        with Monitor() as monitor:
            start = time.perf_counter()
            if steps:
                model.learn(steps, callback=callback, reset_num_timesteps=False)
            seconds = time.perf_counter() - start
        save_model(model, final)
        summary = {
            "task": task.stem, "engine": args.engine, "seed": args.seed, "algorithm": args.algorithm,
            "recipe": args.recipe, "timesteps": int(model.num_timesteps), "initial_steps": initial,
            "train_seconds": round(seconds, 3), "processes": args.processes, "speedup": speedup,
            "steps_per_second": round((model.num_timesteps - initial) / seconds, 2) if steps and seconds else None,
            "resources": monitor.report(), "provenance": metadata,
            "deterministic": evaluate(model, env, waypoints, True, args.episodes_per_env),
            "stochastic": evaluate(model, env, waypoints, False, args.episodes_per_env),
        }
    finally:
        if callback.file:
            callback.file.close()
        env.close()
    atomic_json(result, summary)
    print(json.dumps(summary, indent=2))


def algorithm(name):
    if name == "sac":
        from stable_baselines3 import SAC
        return SAC
    if name == "recurrent":
        from sb3_contrib import RecurrentPPO
        return RecurrentPPO
    return PPO


def play(args):
    import torch
    from stable_baselines3.common.utils import set_random_seed
    torch.set_num_threads(1)
    if args.cpu_affinity is not None:
        apply_cpu_affinity(args.cpu_affinity)
    task = find_task(args.task)
    waypoints = len(load_task(task)["waypoints"])
    speedup = args.speedup or DEFAULT_SPEEDUPS[args.engine]
    env = make_env(args.engine, args.env, task, args.port or DEFAULT_PORTS[args.engine] + 80, 0,
                   speedup)
    try:
        model = algorithm(args.algorithm).load(args.checkpoint, device="cpu")
        set_random_seed(args.seed)
        summary = {"provenance": provenance(task, player_of(args.engine, args.env)), "checkpoint": args.checkpoint.name, "engine": args.engine, "task": task.stem,
                   "algorithm": args.algorithm, "evaluation_seed": args.seed,
                   "deterministic": evaluate(model, env, waypoints, True, args.episodes_per_env),
                   "stochastic": evaluate(model, env, waypoints, False, args.episodes_per_env)}
    finally:
        env.close()
    if args.output:
        atomic_json(args.output, summary)
    print(json.dumps(summary, indent=2))


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def episode_actions(mario, episode, length):
    """Random inputs held for a few decisions. The same in both engines for the n-th episode of
    a Mario, whenever it starts, so one difference does not spread to the episodes after it."""
    rng = np.random.default_rng((mario, episode))
    actions = []
    while len(actions) < length:
        action = rng.uniform(-1.0, 1.0, ACTION_SIZE).astype(np.float32)
        # Push forward more often than not, to get past the start of the course.
        if rng.random() < 0.6:
            action[1] = abs(action[1])
        actions += [action] * int(rng.integers(1, 8))
    return actions


def pilot(observation, mario, rng):
    """Inputs that head for the next waypoint, clumsier for each following Mario."""
    # The stick points the opposite way of the axes of the observations.
    target = -observation[[0, 2]]
    target = target / max(np.linalg.norm(target), 1e-6) + rng.normal(0.0, 0.1 * mario, 2)
    on_ground, ground_ahead, height = observation[12] > 0.5, observation[13], observation[1]
    jump = on_ground and (ground_ahead < -0.15 or height > 0.04 or rng.random() < 0.01 * mario)
    return np.array([*np.clip(target, -1.0, 1.0), 1.0 if jump else -1.0, -1.0, -1.0], dtype=np.float32)


def replay(engine, exe, task, decisions, port, speedup, drive=False, recorded=None):
    """Plays the same inputs in an engine: random ones, or the pilot's, or recorded ones.

    Returns ({(mario, episode): [(observation or None for the last one, reward), ...]},
    the inputs of every decision).
    """
    length = load_task(task)["max_decisions"]
    env = make_env(engine, exe, task, port, 0, speedup)
    try:
        observations = env.reset()
        count = env.num_envs
        episode = [0] * count
        script = [episode_actions(i, 0, length) for i in range(count)]
        rng = np.random.default_rng(0)
        current = [[] for _ in range(count)]
        finished, inputs = {}, []
        for step in range(decisions):
            if recorded is not None:
                actions = recorded[step]
            elif drive:
                actions = np.array([pilot(observations[i], i, rng) for i in range(count)])
            else:
                actions = np.array([script[i][len(current[i])] for i in range(count)])
            inputs.append(actions)
            observations, rewards, dones, _ = env.step(actions)
            for i in range(count):
                # After the end of an episode the observation is already of the next one.
                current[i].append((None if dones[i] else observations[i].copy(), float(rewards[i])))
                if dones[i]:
                    finished[(i, episode[i])] = current[i]
                    episode[i] += 1
                    current[i] = []
                    script[i] = episode_actions(i, episode[i], length)
        # Episodes still running are compared too, as far as they got.
        for i in range(count):
            if current[i]:
                finished[(i, episode[i])] = current[i]
    finally:
        env.close()
    return finished, inputs


def first_difference(a, b, tolerance):
    for step, ((obs_a, reward_a), (obs_b, reward_b)) in enumerate(zip(a, b)):
        delta = abs(reward_a - reward_b)
        if not np.isfinite(delta) or delta > tolerance or (obs_a is None) != (obs_b is None):
            return step
        if obs_a is not None and not np.all(np.abs(obs_a - obs_b) <= tolerance):
            return step
    return None if len(a) == len(b) else min(len(a), len(b))


def check(args):
    task = find_task(args.task)
    traces, inputs = {}, None
    for engine in ENGINES:
        traces[engine], inputs = replay(engine, getattr(args, engine), task, args.decisions,
                                        DEFAULT_PORTS[engine] + 50, DEFAULT_SPEEDUPS[engine],
                                        args.pilot, inputs)
    common = sorted(set(traces["godot"]) & set(traces["unity"]))
    missing = set(traces["godot"]) ^ set(traces["unity"])
    for key in sorted(missing)[:args.show]:
        absent = "unity" if key in traces["godot"] else "godot"
        print(f"Missing in {absent}: Mario {key[0]}, episode {key[1]}")
    print(f"Unmatched episodes: {len(missing)}")
    differences = {}
    for key in common:
        step = first_difference(traces["godot"][key], traces["unity"][key], args.tolerance)
        if step is not None:
            differences[key] = step
    steps = sum(len(traces["godot"][key]) for key in common)
    best = max((obs[-1] for key in common for obs, _ in traces["godot"][key] if obs is not None), default=0.0)
    print(f"Task: {task.stem}")
    print(f"Episodes played in both engines: {len(common)} ({steps} decisions)")
    print(f"Identical within {args.tolerance}:          {len(common) - len(differences)}")
    print(f"Different:                       {len(differences)}")
    print(f"Farthest the inputs got:         {best:.0%} of the waypoints")
    goals = sum(reward > SUCCESS_REWARD for key in common for _, reward in traces["godot"][key])
    print(f"Episodes that reach the goal:    {goals}")
    for key, step in list(differences.items())[:args.show]:
        if any(step >= len(trace[key]) for trace in traces.values()):
            print(f"  Episode {key} differs in length at decision {step}")
            continue
        a, b = traces["godot"][key][step], traces["unity"][key][step]
        print(f"  Mario {key[0]}, episode {key[1]}, decision {step}: rewards {a[1]:.4f} / {b[1]:.4f}")
        if a[0] is not None and b[0] is not None:
            worst = int(np.argmax(np.abs(a[0] - b[0])))
            print(f"    observation {worst}: {a[0][worst]:.4f} / {b[0][worst]:.4f}")
    if differences or missing or not common:
        sys.exit(1)


def success_curve(path, edges, measure):
    """Mean of a column of the episode log, per slice of timesteps."""
    with open(path, encoding="utf-8") as file:
        rows = [(int(r["timesteps"]), float(r[measure])) for r in csv.DictReader(file)]
    if not rows:
        return np.full(len(edges) - 1, np.nan)
    steps, success = np.array(rows).T
    slices = np.digitize(steps, edges[1:-1])
    return np.array([success[slices == i].mean() if (slices == i).any() else np.nan
                     for i in range(len(edges) - 1)])


def plot(summaries, directory, path, title):
    shortest = min(s["timesteps"] for s in summaries)
    width = max(1, min(25_000, shortest // 4), max(s["timesteps"] for s in summaries) // 40)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colors = {"godot": "#257de0", "unity": "#f47230", "native": "#2f9e62"}
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    figure, axes = plt.subplots(figsize=(8, 4.2), dpi=160, facecolor="white")
    total = max(s["timesteps"] for s in summaries)
    edges = np.arange(0, total + width, width)
    middles = (edges[:-1] + edges[1:]) / 2
    ends = {}
    measure = "success" if max(s["stochastic"]["success_rate"] for s in summaries) > 0 else "progress"
    for engine in ALL_ENGINES:
        runs = [s for s in summaries if s["engine"] == engine]
        if not runs:
            continue
        curves = np.array([success_curve(directory / f"{engine}_seed{s['seed']}.csv", edges, measure)
                           for s in runs]) * 100
        # The last slice holds only the few episodes past the budget.
        keep = middles < min(s["timesteps"] for s in runs) - width / 2
        if not keep.any():
            continue
        mean = curves[:, keep].mean(axis=0)
        axes.fill_between(middles[keep], curves[:, keep].min(axis=0), curves[:, keep].max(axis=0),
                          color=colors[engine], alpha=0.12, linewidth=0)
        axes.plot(middles[keep], mean, color=colors[engine], linewidth=2,
                  solid_capstyle="round", solid_joinstyle="round", label=engine.capitalize())
        valid = np.isfinite(mean)
        if valid.any():
            ends[engine] = (middles[keep][valid][-1], mean[valid][-1])

    # Names at the line ends, pushed apart when the lines meet.
    offsets, order = {engine: 0 for engine in ends}, sorted(ends, key=lambda e: ends[e][1])
    if len(ends) > 1 and min(ends[b][1] - ends[a][1] for a, b in zip(order, order[1:])) < 7:
        offsets = {e: 14 * i - 7 * (len(order) - 1) for i, e in enumerate(order)}
    for engine, (x, y) in ends.items():
        axes.plot(x, y, "o", color=colors[engine], markersize=6, markeredgecolor="white")
        axes.annotate(engine.capitalize(), (x, y), xytext=(9, offsets[engine]), va="center",
                      textcoords="offset points", color=ink, fontsize=10)

    seeds = ", ".join(f"{e}: {sum(s['engine'] == e for s in summaries)}" for e in ALL_ENGINES
                      if any(s["engine"] == e for s in summaries))
    heading = "episodes that reach the goal" if measure == "success" else "share of the course covered"
    axes.set_title(f"{title}: {heading} in training", loc="left", color=ink, fontsize=12, pad=22)
    axes.text(0, 1.03, f"Seeds ({seeds}). Shading spans the lowest and highest values.",
              transform=axes.transAxes, color=muted, fontsize=9)
    axes.set_xlim(0, total * 1.09)
    axes.set_ylim(0, 102)
    axes.xaxis.set_major_formatter(lambda v, _: "0" if v == 0
                                   else f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1000:.0f}K")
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
    task = find_task(args.task)
    directory = (args.out or RESULTS) / task.stem
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(directory.glob("*.json"))]
    if not summaries:
        sys.exit(f"No results in {directory}")
    print("| Engine | Seed | Success, deterministic | Success, sampled | Course covered, sampled "
          "| Decisions per episode, sampled | Steps | Training time |")
    print("|---|---|---|---|---|---|---|---|")
    for s in sorted(summaries, key=lambda s: (s["engine"], s["seed"])):
        print(f"| {s['engine'].capitalize()} | {s['seed']} "
              f"| {percent(s['deterministic']['success_rate'])} | {percent(s['stochastic']['success_rate'])} "
              f"| {percent(s['stochastic']['progress'])} | {s['stochastic']['mean_length']:.0f} "
              f"| {s['timesteps'] / 1e6:.1f}M | {s['train_seconds'] / 60:.0f} min |")
    print()
    for engine in ALL_ENGINES:
        runs = [s for s in summaries if s["engine"] == engine]
        if runs:
            print(f"{engine}: mean success {np.mean([s['deterministic']['success_rate'] for s in runs]):.1%} "
                  f"deterministic, {np.mean([s['stochastic']['success_rate'] for s in runs]):.1%} sampled")
    path = args.plot or HERE / f"learning_curves_{task.stem}.png"
    plot(summaries, directory, path, task.stem.capitalize())
    print(f"Plot: {path}")


def export(args):
    """ONNX file that godot/rl_compare can play ("-- --onnx=<file>")."""
    from godot_rl.wrappers.onnx.stable_baselines_export import export_model_as_onnx

    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_model_as_onnx(PPO.load(args.checkpoint, device="cpu"), str(args.out), use_obs_array=True)
    print(f"Exported {args.out}")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser("check", help="Send both engines the same inputs and compare")
    sub.add_argument("--task", default="parkour")
    sub.add_argument("--show", type=int, default=5, help="Differences to print")
    sub.add_argument("--pilot", action="store_true",
                     help="Head for the waypoints instead of sending random inputs")
    sub.add_argument("--godot", required=True, help="Exported Godot binary")
    sub.add_argument("--unity", required=True, help="CompareTask player")
    sub.add_argument("--decisions", type=positive, default=1500, help="Per Mario")
    sub.add_argument("--tolerance", type=float, default=0.001)
    sub.set_defaults(run=check)

    sub = commands.add_parser("train", help="Train and evaluate one engine")
    sub.add_argument("--task", default="parkour")
    sub.add_argument("--engine", required=True, choices=ALL_ENGINES)
    sub.add_argument("--env", help="Exported Godot binary or Unity player (not needed for native)")
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--resume", type=pathlib.Path, help="Continue training this model")
    sub.add_argument("--timesteps", type=positive, default=1_000_000)
    sub.add_argument("--speedup", type=positive, default=None)
    sub.add_argument("--processes", type=positive, default=1,
                     help="Instances of the engine to share the Marios of the task (faster on many cores)")
    sub.add_argument("--port", type=positive, default=None)
    sub.add_argument("--out", type=pathlib.Path)
    sub.add_argument("--algorithm", choices=("ppo", "sac", "recurrent"), default="ppo")
    sub.add_argument("--recipe", choices=RECIPES, default="original", help="Changes to how PPO learns")
    sub.add_argument("--total", action="store_true", help="Treat timesteps as a cumulative target")
    sub.add_argument("--checkpoint-interval", type=positive, default=100_000)
    sub.add_argument("--episodes-per-env", type=positive, default=25)
    sub.add_argument("--pause-file", type=pathlib.Path)
    sub.add_argument("--cpu-affinity", default=None,
                     help="Pin process tree to logical CPUs (e.g. 0xFFFF or 0,1,2,3)")
    sub.set_defaults(run=train)

    sub = commands.add_parser("eval", help="Evaluate a model, also in the other engine")
    sub.add_argument("checkpoint", type=pathlib.Path)
    sub.add_argument("--task", default="parkour")
    sub.add_argument("--engine", required=True, choices=ALL_ENGINES)
    sub.add_argument("--env", help="Exported Godot binary or Unity player (not needed for native)")
    sub.add_argument("--port", type=positive, default=None)
    sub.add_argument("--speedup", type=positive, default=None)
    sub.add_argument("--algorithm", choices=("ppo", "sac", "recurrent"), default="ppo")
    sub.add_argument("--episodes-per-env", type=positive, default=25)
    sub.add_argument("--seed", type=int, default=0)
    sub.add_argument("--output", type=pathlib.Path)
    sub.add_argument("--cpu-affinity", default=None,
                     help="Pin process tree to logical CPUs (e.g. 0xFFFF or 0,1,2,3)")
    sub.set_defaults(run=play)

    sub = commands.add_parser("report", help="Table and learning curves of the finished runs")
    sub.add_argument("--task", default="parkour")
    sub.add_argument("--out", type=pathlib.Path)
    sub.add_argument("--plot", type=pathlib.Path)
    sub.set_defaults(run=report)

    sub = commands.add_parser("export", help="ONNX of a trained model, to watch it in Godot")
    sub.add_argument("checkpoint", type=pathlib.Path)
    sub.add_argument("out", type=pathlib.Path)
    sub.set_defaults(run=export)

    args = parser.parse_args(argv)
    if getattr(args, "engine", "native") != "native" and not args.env:
        parser.error(f"--env is required for {args.engine}")
    if getattr(args, "recipe", "original") != "original" and args.algorithm != "ppo":
        parser.error("--recipe is for PPO")
    if getattr(args, "seed", 0) < 0:
        parser.error("--seed must be nonnegative")
    if getattr(args, "port", None) and args.port + getattr(args, "processes", 1) - 1 > 65535:
        parser.error("Port range exceeds 65535")
    args.run(args)


if __name__ == "__main__":
    main()
