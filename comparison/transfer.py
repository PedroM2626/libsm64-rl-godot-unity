"""Evaluate every saved seed on each requested engine."""
import argparse
from pathlib import Path
import re
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", nargs="+", default=["parkour", "galaxy", "shapes", "bob"])
    parser.add_argument("--godot")
    parser.add_argument("--unity")
    parser.add_argument("--native", action="store_true", help="Also evaluate in the native engine")
    parser.add_argument("--episodes-per-env", type=int, default=25)
    parser.add_argument("--algorithm", choices=["ppo", "sac", "recurrent"], default="ppo")
    parser.add_argument("--speedup", type=int, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--cpu-affinity", default=None,
                        help="Pin process tree to logical CPUs (e.g. 0xFFFF or 0,1,2,3)")
    parser.add_argument("--cross-only", action="store_true")
    args = parser.parse_args()
    if not args.godot and not args.unity and not args.native:
        parser.error("Provide --godot, --unity or --native")
    for task in args.tasks:
        models = sorted((args.models / task).glob("*_seed*.zip"))
        if not models:
            parser.error(f"No checkpoints for {task}")
        for model in models:
            match = re.fullmatch(r"(godot|unity|native)_seed(\d+)", model.stem)
            if not match:
                continue
            source, seed = match.groups()
            for target in ("godot", "unity", "native"):
                exe = getattr(args, target)
                if not exe or (args.cross_only and target == source):
                    continue
                path = args.out / task / f"{model.stem}_to_{target}.json"
                if path.exists():
                    continue
                print(task, model.stem, target, flush=True)
                cmd = [sys.executable, str(Path(__file__).with_name("compare.py")), "eval",
                       str(model), "--task", task, "--algorithm", args.algorithm,
                       "--engine", target, "--output", str(path),
                       "--seed", seed, "--episodes-per-env", str(args.episodes_per_env)]
                if target != "native":
                    cmd.extend(["--env", exe])
                if args.speedup is not None:
                    cmd.extend(["--speedup", str(args.speedup)])
                if args.port is not None:
                    cmd.extend(["--port", str(args.port)])
                if args.cpu_affinity is not None:
                    cmd.extend(["--cpu-affinity", str(args.cpu_affinity)])
                subprocess.run(cmd, check=True, timeout=1800)
                from suite import report
                report(args.out, args.out / "REPORT.md")


if __name__ == "__main__":
    main()
