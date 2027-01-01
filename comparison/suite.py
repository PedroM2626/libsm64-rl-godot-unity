"""Run a resumable grid of experiments and write a Markdown report."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from compare import ALL_ENGINES, ENGINES, RECIPES, RESULTS, atomic_json, find_task, load_task, player_of, positive


def interval(values):
    """Percentile bootstrap over independent training seeds."""
    if len(values) < 2:
        return "—"
    rng = np.random.default_rng(42)
    draws = rng.choice(values, (10000, len(values))).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return f"{lo:.1%}–{hi:.1%}"


def report(root, dest):
    groups = defaultdict(list)
    for path in sorted(root.rglob("*_seed*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "stochastic" not in data:
            continue
        source = path.stem.split("_seed")[0]
        groups[path.parent.relative_to(root).as_posix(), source, data["engine"]].append(data)
    rows = ["# Experiment results", "",
            "Mean success across seeds. Intervals use 10,000 bootstrap draws over seeds. "
            "A single seed has no interval. Throughput covers the latest training segment.", "",
            "| Experiment | Trained | Evaluated | Seeds | Deterministic | Sampled | 95% CI sampled | Steps/s |",
            "|---|---|---|---:|---:|---:|---|---:|"]
    for (name, source, target), runs in sorted(groups.items()):
        deterministic = [r["deterministic"]["success_rate"] for r in runs]
        sampled = [r["stochastic"]["success_rate"] for r in runs]
        speeds = [r["steps_per_second"] for r in runs if r.get("steps_per_second")]
        speed = f"{np.mean(speeds):.0f}" if speeds else "—"
        rows.append(f"| {name} | {source} | {target} | {len(runs)} | {np.mean(deterministic):.1%} "
                    f"| {np.mean(sampled):.1%} | {interval(sampled)} | {speed} |")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    tmp.write_text("\n".join(rows) + "\n", encoding="utf-8")
    tmp.replace(dest)


def phases(task, strategy, seed, folder, budget):
    """Return a schedule of (task file, cumulative target) pairs."""
    if strategy == "baseline":
        return [(task, budget)]
    data = load_task(task)
    rng = np.random.default_rng(seed)
    schedule = []
    for i in (1, 2):
        variant = dict(data)
        if strategy == "curriculum":
            count = max(1, len(data["waypoints"]) * i // 3)
            variant["waypoints"] = data["waypoints"][:count]
        else:
            # Vary the tolerated waypoint distance and the initial lateral offset.
            variant["waypoint_radius"] *= float(rng.uniform(0.85, 1.15))
            variant["spawn"] = list(data["spawn"])
            variant["spawn"][0] += int(rng.integers(-40, 41))
        path = folder / "tasks" / f"{task.stem}_stage{i}_seed{seed}.json"
        atomic_json(path, variant)
        schedule.append((path, budget * i // 4))
    return [*schedule, (task, budget)]


def run_stage(args, folder, task, budget, engine, algo, count, seed, previous, recipe="original"):
    directory = folder / task.stem
    name = f"{engine}_seed{seed}"
    final, result, log = [directory / f"{name}.{ext}" for ext in ("zip", "json", "csv")]
    checkpoint = directory / "checkpoints" / final.name
    config = dict(task_sha256=hashlib.sha256(task.read_bytes()).hexdigest(), algorithm=algo,
                  processes=count, seed=seed, speedup=args.speedup, episodes=args.episodes_per_env,
                  budget=budget)
    if recipe != "original":
        config["recipe"] = recipe
    manifest = directory / "configs" / result.name
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        sys.exit(f"Experiment settings changed for {manifest}. Choose a fresh --out.")
    if not manifest.exists() and any(p.exists() for p in (result, final, log, checkpoint)):
        sys.exit(f"Existing run without a suite manifest: {directory}")
    if result.exists() and final.exists():
        return final
    atomic_json(manifest, config)
    cmd = [sys.executable, str(Path(__file__).with_name("compare.py")), "train",
           "--task", str(task), "--engine", engine,
           "--algorithm", algo, "--seed", str(seed), "--processes", str(count),
           "--timesteps", str(budget), "--total", "--out", str(folder),
           "--checkpoint-interval", str(args.checkpoint_interval),
           "--episodes-per-env", str(args.episodes_per_env)]
    if recipe != "original":
        cmd.extend(["--recipe", recipe])
    if getattr(args, engine):
        cmd.extend(["--env", getattr(args, engine)])
    if args.speedup:
        cmd.extend(["--speedup", str(args.speedup)])
    if args.pause_file:
        cmd.extend(["--pause-file", str(args.pause_file)])
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])
    if args.cpu_affinity is not None:
        cmd.extend(["--cpu-affinity", str(args.cpu_affinity)])
    for attempt in range(args.retries + 1):
        resume = final if final.exists() else checkpoint if checkpoint.exists() else previous
        if not final.exists() and not checkpoint.exists() and log.exists():
            log.replace(log.with_suffix(f".{time.time_ns()}.bak"))
        print(f"{directory} {name} target={budget} attempt={attempt+1}", flush=True)
        status = subprocess.run(cmd + (["--resume", str(resume)] if resume else []))
        if status.returncode == 0:
            return final
        if status.returncode == 75 or attempt == args.retries:
            raise SystemExit(status.returncode)
        time.sleep(5)


def player_exists(engine, exe):
    return (bool(exe) or engine == "native") and player_of(engine, exe).is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "suite")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=["parkour"])
    parser.add_argument("--engines", choices=ALL_ENGINES, nargs="+", default=ENGINES)
    for engine in ENGINES:
        parser.add_argument("--" + engine)
    parser.add_argument("--native", help="Library of the native engine (default: the one built in the repository)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--processes", nargs="+", type=positive, default=[1])
    parser.add_argument("--algorithms", nargs="+", choices=["ppo", "sac", "recurrent"], default=["ppo"])
    parser.add_argument("--strategies", nargs="+", choices=["baseline", "curriculum", "randomized"],
                        default=["baseline"])
    parser.add_argument("--recipes", nargs="+", choices=RECIPES, default=["original"],
                        help="Changes to how PPO learns (see compare.py)")
    parser.add_argument("--timesteps", type=positive)
    parser.add_argument("--speedup", type=positive)
    parser.add_argument("--checkpoint-interval", type=positive, default=100000)
    parser.add_argument("--episodes-per-env", type=positive, default=25)
    parser.add_argument("--pause-file", type=Path)
    parser.add_argument("--port", type=positive, default=None)
    parser.add_argument("--cpu-affinity", default=None,
                        help="Pin process tree to logical CPUs (e.g. 0xFFFF or 0,1,2,3)")
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    dest = args.out / "REPORT.md"
    if args.report_only:
        report(args.out, dest)
        return
    if set(args.recipes) != {"original"} and args.algorithms != ["ppo"]:
        parser.error("--recipes are for PPO")
    if args.retries < 0 or min(args.seeds) < 0:
        parser.error("Seeds and retries must be nonnegative")
    for engine in args.engines:
        if not player_exists(engine, getattr(args, engine)):
            parser.error("Build comparison/native first" if engine == "native" else f"Set --{engine} to the player executable")
    tasks = [find_task(t) for t in args.tasks]
    for task in tasks:
        if any(load_task(task)["agents"] % n for n in args.processes):
            parser.error(f"Process counts must divide the number of agents in {task}")
    grid = itertools.product(tasks, args.algorithms, args.strategies, args.processes, args.recipes, args.seeds, args.engines)
    for task, algo, strategy, count, recipe, seed, engine in grid:
        folder = args.out / (f"{algo}-{strategy}-p{count}" + ("" if recipe == "original" else f"-{recipe}"))
        budget = args.timesteps or {"galaxy": 1000000, "bob": 6000000}.get(task.stem, 3000000)
        if strategy != "baseline" and budget < 8192:
            parser.error("Use at least 8192 steps for staged training")
        previous = None
        for variant, target in phases(task, strategy, seed, folder, budget):
            previous = run_stage(args, folder, variant, target, engine, algo, count, seed, previous, recipe)
            report(args.out, dest)


if __name__ == "__main__":
    main()
