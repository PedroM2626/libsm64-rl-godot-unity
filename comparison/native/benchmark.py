"""Decisions per second of an engine alone, with random actions and no learning.

  python comparison/native/benchmark.py --task parkour --engine native
  python comparison/native/benchmark.py --task parkour --engine godot --env <exe> --speedup 100
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="parkour")
    parser.add_argument("--engine", choices=compare.ALL_ENGINES, default="native")
    parser.add_argument("--env", help="Player of Godot or Unity")
    parser.add_argument("--speedup", type=compare.positive, default=100)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--repeats", type=compare.positive, default=3)
    parser.add_argument("--cpu-affinity")
    parser.add_argument("--port-offset", type=int, default=60, help="Use another to run two players at once")
    args = parser.parse_args()
    if args.engine != "native" and not args.env:
        parser.error("Set --env to the player")
    compare.apply_cpu_affinity(args.cpu_affinity)
    env = compare.make_env(args.engine, args.env, compare.find_task(args.task),
                           compare.DEFAULT_PORTS[args.engine] + args.port_offset, 0, args.speedup)
    try:
        rng = np.random.default_rng(0)
        actions = rng.uniform(-1, 1, (512, env.num_envs, compare.ACTION_SIZE)).astype(np.float32)
        env.reset()
        for action in actions[:100]:
            env.step(action)
        speeds = []
        for _ in range(args.repeats):
            steps, start = 0, time.perf_counter()
            while (elapsed := time.perf_counter() - start) < args.seconds:
                env.step(actions[steps % len(actions)])
                steps += 1
            speeds.append(steps * env.num_envs / elapsed)
    finally:
        env.close()
    print(f"{args.engine}, {args.task}: median {np.median(speeds):,.0f} decisions/s "
          f"({min(speeds):,.0f} to {max(speeds):,.0f}), {args.repeats} runs of {args.seconds:g} s")


if __name__ == "__main__":
    main()
