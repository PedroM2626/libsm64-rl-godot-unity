"""Plays the same inputs in the native engine and in Godot or Unity, and compares every
observation and reward, like `compare.py check`.

  python comparison/native/check.py --task parkour --pilot --godot <exe> --unity <exe>
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare
from native.engine import NativeBackend, library_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="parkour")
    parser.add_argument("--godot")
    parser.add_argument("--unity")
    parser.add_argument("--decisions", type=compare.positive, default=1500)
    parser.add_argument("--tolerance", type=float, default=0.001)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--cpu-affinity")
    parser.add_argument("--port-offset", type=int, default=50, help="Use another to run two checks at once")
    args = parser.parse_args()
    players = {engine: getattr(args, engine) for engine in compare.ENGINES if getattr(args, engine)}
    if not players:
        parser.error("Set --godot, --unity or both")
    compare.apply_cpu_affinity(args.cpu_affinity)
    compare.BACKENDS["native"] = NativeBackend
    task = compare.find_task(args.task)

    native, inputs = compare.replay("native", library_path(), task, args.decisions, None, None, args.pilot)
    failed = False
    for engine, exe in players.items():
        other, _ = compare.replay(engine, exe, task, args.decisions, compare.DEFAULT_PORTS[engine] + args.port_offset,
                                  compare.DEFAULT_SPEEDUPS[engine], recorded=inputs)
        common = sorted(set(native) & set(other))
        missing = set(native) ^ set(other)
        different = {key: step for key in common
                     if (step := compare.first_difference(native[key], other[key], args.tolerance)) is not None}
        pairs = [(a, b) for key in common for a, b in zip(native[key], other[key])]
        rewards = max((abs(a[1] - b[1]) for a, b in pairs), default=0)
        observations = max((float(abs(a[0] - b[0]).max()) for a, b in pairs
                            if a[0] is not None and b[0] is not None), default=0)
        goals = sum(a[1] > compare.SUCCESS_REWARD for a, _ in pairs)
        print(f"native / {engine}, {task.stem}: {len(common)} episodes, {len(pairs)} decisions, {goals} goals")
        print(f"  unmatched {len(missing)}, different {len(different)}, largest difference: "
              f"observation {observations:.3g}, reward {rewards:.3g}")
        for (mario, episode), step in list(different.items())[:5]:
            print(f"  Mario {mario}, episode {episode} differs at decision {step}")
        failed |= bool(missing or different or not common)
    sys.exit(failed)


if __name__ == "__main__":
    main()
