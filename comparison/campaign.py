"""Run the complete comparison plan sequentially on one machine."""
import argparse
from pathlib import Path
import subprocess
import sys

from suite import report
from compare import RESULTS, find_task

HERE = Path(__file__).resolve().parent


def jobs():
    # Re-run all seeds under one configuration, independently of historical runs.
    for task in ("shapes", "bob"):
        for seed in range(5):
            yield task, seed, 2, "ppo", "baseline"
    for count in (1, 2, 4, 8):
        yield "parkour", 0, count, "ppo", "baseline"
    for method in ("curriculum", "randomized"):
        yield "parkour", 0, 2, "ppo", method
    for algo in ("sac", "recurrent"):
        yield "parkour", 0, 2, algo, "baseline"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--godot", required=True)
    parser.add_argument("--unity", required=True)
    parser.add_argument("--out", type=Path, default=RESULTS / "campaign")
    parser.add_argument("--cpu-affinity", default=None,
                        help="Pin process tree to logical CPUs (e.g. 0xFFFF or 0,1,2,3)")
    args = parser.parse_args()
    players = ["--godot", args.godot, "--unity", args.unity]
    affinity = ["--cpu-affinity", str(args.cpu_affinity)] if args.cpu_affinity is not None else []
    for task in ("parkour", "shapes", "bob"):
        find_task(task)
    for task, seed, count, algo, strategy in jobs():
        if (args.out / "PAUSE").exists():
            print("Paused before next engine pair.")
            return
        stage = subprocess.run([sys.executable, str(HERE / "suite.py"), *players, "--out", str(args.out / "train"),
                        "--tasks", task, "--seeds", str(seed), "--processes", str(count),
                        "--algorithms", algo, "--strategies", strategy, "--speedup", "100",
                        "--pause-file", str(args.out / "PAUSE"), *affinity])
        if stage.returncode == 75:
            print("Paused with a checkpoint.")
            return
        stage.check_returncode()
        group = f"{algo}-{strategy}-p{count}"
        subprocess.run([sys.executable, str(HERE / "transfer.py"), str(args.out / "train" / group),
                        str(args.out / "transfer" / group), *players, "--tasks", task,
                        "--algorithm", algo, "--speedup", "100", *affinity, "--cross-only"], check=True)
        report(args.out, args.out / "REPORT.md")
    print("Campaign complete.")


if __name__ == "__main__":
    main()
