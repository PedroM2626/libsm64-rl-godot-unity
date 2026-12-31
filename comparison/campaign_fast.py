"""Fast campaign runner: parallelizes independent runs while keeping scaling isolated.

- Shapes (already finished in the paused campaign) is verified via suite.py (skipped if done).
- Bob (5 seeds x 2 engines) runs up to `--parallel` jobs at a time (default 3).
- Parkour scaling (`--processes 1 2 4 8`) runs strictly sequentially (1 at a time).
- Parkour methods (curriculum, randomized, sac, recurrent) run up to `--parallel` jobs at a time.
- Cross-engine evaluations run sequentially per group at `--speedup 100` (eval uses fixed +80 port).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

from compare import ENGINES, RESULTS, default_port, find_task
from suite import report

HERE = Path(__file__).resolve().parent


def is_finished(out, task, engine, seed, count, algo, strategy):
    group = f"{algo}-{strategy}-p{count}"
    folder = out / "train" / group / task
    return (folder / f"{engine}_seed{seed}.zip").exists() and (folder / f"{engine}_seed{seed}.json").exists()


def job_ports(items):
    """Base port of each job, distinct per engine even when jobs share a seed."""
    used = dict.fromkeys(ENGINES, 0)
    ports = {}
    for item in items:
        engine = item[1]
        ports[item] = default_port(engine, used[engine])
        used[engine] += 1
    return ports


def run_train_job(players, out, task, engine, seed, count, algo, strategy, speedup, affinity, pause_file, port):
    cmd = [
        sys.executable, str(HERE / "suite.py"), *players,
        "--out", str(out / "train"),
        "--tasks", task, "--engines", engine, "--seeds", str(seed),
        "--processes", str(count), "--algorithms", algo, "--strategies", strategy,
        "--speedup", str(speedup), "--pause-file", str(pause_file),
        "--port", str(port),
    ]
    if affinity is not None:
        cmd.extend(["--cpu-affinity", str(affinity)])
    label = f"{algo}-{strategy}-p{count}/{task}/{engine}_seed{seed}"
    print(f"[TRAIN START] {label}", flush=True)
    res = subprocess.run(cmd)
    if res.returncode == 75:
        print(f"[TRAIN PAUSED] {label}", flush=True)
        return label, 75
    if res.returncode != 0:
        print(f"[TRAIN FAIL] {label} rc={res.returncode}", flush=True)
        return label, res.returncode
    print(f"[TRAIN DONE] {label}", flush=True)
    return label, 0


def run_parallel_phase(name, items, max_workers, players, out, speedup, affinity, pause_file):
    pending = [it for it in items if not is_finished(out, *it)]
    print(f"=== PHASE {name}: {len(items) - len(pending)}/{len(items)} already done, running {len(pending)} (workers={max_workers}) ===", flush=True)
    if not pending:
        return True
    if pause_file.exists():
        print("Pause marker present before phase.", flush=True)
        return False
    ports = job_ports(items)
    paused = False
    failed = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(run_train_job, players, out, *item, speedup, affinity, pause_file, ports[item])
            for item in pending
        ]
        for fut in as_completed(futures):
            label, rc = fut.result()
            if rc == 75:
                paused = True
            elif rc != 0:
                failed.append((label, rc))
    if paused:
        print(f"Phase {name} paused cleanly with checkpoints.", flush=True)
        return False
    if failed:
        raise RuntimeError(f"Phase {name} had failures: {failed}")
    return True


def run_transfers(groups, players, out, speedup, affinity):
    for task, count, algo, strategy in groups:
        group = f"{algo}-{strategy}-p{count}"
        train_dir = out / "train" / group
        if not (train_dir / task).exists():
            continue
        cmd = [
            sys.executable, str(HERE / "transfer.py"),
            str(train_dir), str(out / "transfer" / group),
            *players, "--tasks", task, "--algorithm", algo,
            "--speedup", str(speedup), "--cross-only",
        ]
        if affinity is not None:
            cmd.extend(["--cpu-affinity", str(affinity)])
        print(f"[EVAL] {group}/{task}", flush=True)
        subprocess.run(cmd, check=True)
        report(out, out / "REPORT.md")


def campaign_phases(parallel):
    """The phases as (name, jobs, simultaneous jobs, groups to evaluate afterwards)."""
    shapes_jobs = [("shapes", eng, s, 2, "ppo", "baseline") for s in range(5) for eng in ENGINES]
    bob_jobs = [("bob", eng, s, 2, "ppo", "baseline") for s in range(5) for eng in ENGINES]
    parkour_scaling = [("parkour", eng, 0, c, "ppo", "baseline") for c in (1, 2, 4, 8) for eng in ENGINES]
    parkour_methods = [
        ("parkour", eng, 0, 2, algo, strat)
        for algo, strat in (("ppo", "curriculum"), ("ppo", "randomized"), ("sac", "baseline"), ("recurrent", "baseline"))
        for eng in ENGINES
    ]

    return [
        ("shapes", shapes_jobs, parallel, [("shapes", 2, "ppo", "baseline")]),
        ("bob", bob_jobs, parallel, [("bob", 2, "ppo", "baseline")]),
        ("parkour-scaling", parkour_scaling, 1, [("parkour", c, "ppo", "baseline") for c in (1, 2, 4, 8)]),
        ("parkour-methods", parkour_methods, parallel,
         [("parkour", 2, "ppo", "curriculum"), ("parkour", 2, "ppo", "randomized"),
          ("parkour", 2, "sac", "baseline"), ("parkour", 2, "recurrent", "baseline")]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--godot", required=True)
    parser.add_argument("--unity", required=True)
    parser.add_argument("--out", type=Path, default=RESULTS / "campaign")
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--speedup", type=int, default=100)
    parser.add_argument("--cpu-affinity", default="0xFFFF")
    args = parser.parse_args()

    if args.parallel < 1:
        parser.error("--parallel must be positive")
    for task in ("parkour", "shapes", "bob"):
        find_task(task)

    players = ["--godot", args.godot, "--unity", args.unity]
    pause_file = args.out / "PAUSE"

    for name, jobs, workers, eval_groups in campaign_phases(args.parallel):
        ok = run_parallel_phase(name, jobs, workers, players, args.out, args.speedup, args.cpu_affinity, pause_file)
        if not ok:
            return
        run_transfers(eval_groups, players, args.out, args.speedup, args.cpu_affinity)

    report(args.out, args.out / "REPORT.md")
    print("Campaign complete.", flush=True)


if __name__ == "__main__":
    main()
