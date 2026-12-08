"""Compare PPO benchmark runs from their CSV files.

Reads benchmarks/runs/<run>/*_seed<S>.csv files (written by every runner) and
prints a per-framework summary + saves a reward-curve plot (matplotlib).

Usage:
  python benchmarks/compare_ppo.py --dir benchmarks/runs/v1 --out benchmarks/runs/v1/compare.png
  python benchmarks/compare_ppo.py --dir benchmarks/runs/v1  # table only
"""
import argparse
import csv
import glob
import os
import re


def load_series(path):
    eps, rewards, trans = [], [], []
    cum = 0
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                r = float(row["reward"])
                ln = int(float(row.get("length", 1)))
            except (KeyError, ValueError):
                continue
            cum += ln
            eps.append(len(eps) + 1)
            rewards.append(r)
            trans.append(cum)
    return eps, rewards, trans


def moving_avg(xs, w=20):
    w = max(1, min(w, len(xs)))
    out = []
    for i in range(len(xs)):
        out.append(sum(xs[max(0, i - w + 1):i + 1]) / (i - max(0, i - w + 1) + 1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--window", type=int, default=20)
    args = p.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.dir, "*.csv")))
    # Exclude forensic appendices (e.g. *_overshoot.csv) from the official plot.
    files = [f for f in files if "overshoot" not in os.path.basename(f)]
    if not files:
        print(f"[X] No CSVs in {args.dir}")
        return 1
    print(f"{'framework':<12}{'seed':<6}{'episodes':<10}{'mean_r':<10}{'last50_r':<10}file")
    series = {}
    for fp in files:
        base = os.path.basename(fp)
        m = re.match(r"ppo_(\w+)_seed(\d+)\.csv", base)
        fw, seed = (m.group(1), m.group(2)) if m else ("?", "?")
        eps, rew, trans = load_series(fp)
        if not rew:
            print(f"{fw:<12}{seed:<6}{0:<10}{'-':<10}{'-':<10}{base} (empty/mock)")
            continue
        mean_r = sum(rew) / len(rew)
        last = sum(rew[-50:]) / len(rew[-50:])
        print(f"{fw:<12}{seed:<6}{len(rew):<10}{mean_r:<10.2f}{last:<10.2f}{base}")
        series.setdefault(fw, []).append((seed, trans, rew))

    if args.out and series:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            print("[!] matplotlib not installed — table only.")
            return 0
        plt.figure(figsize=(11, 6))
        for fw, runs in sorted(series.items()):
            # X = transitions (cumulative budget unit); aligns per-episode rows
            # with TB summary points (mlagents) on the same axis.
            curves = [(trans, moving_avg(rew, args.window)) for _, trans, rew in runs]
            if len(curves) == 1:
                plt.plot(*curves[0], linewidth=2.0, label=f"{fw} s{runs[0][0]}")
                continue
            for trans, curve in curves:
                plt.plot(trans, curve, alpha=0.35)
            # Seeds finish their episodes at different times: average them on a common grid.
            start = max(trans[0] for trans, _ in curves)
            end = min(trans[-1] for trans, _ in curves)
            grid = np.linspace(start, end, 500)
            mean_curve = np.mean([np.interp(grid, trans, curve) for trans, curve in curves], axis=0)
            plt.plot(grid, mean_curve, linewidth=2.5, label=f"{fw} mean({len(runs)})")
        plt.xlabel("transitions (agent-steps, budget unit)")
        plt.ylabel(f"reward (moving avg w={args.window})")
        plt.title("PPO benchmark")
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        plt.savefig(args.out, dpi=120)
        print(f"[OK] Plot saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
